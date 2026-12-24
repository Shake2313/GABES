"""Complex transverse Maxwell planes for the backend spatial reference.

The field has units sqrt(W/m²), with the optical plane carrier removed.
Use the complete additive polarization source or the susceptibility
at each material plane. The same material cannot enter through both paths.
"""

from dataclasses import dataclass

import numpy as np

from . import paraxial
from .fwm_spatial_contracts import LIMITS, Setup
from .quantum.contracts import readonly_array


@dataclass(frozen=True)
class PlaneStack:
    """Power and complex field at each z, including the medium boundaries.

    The segment arrays sample the material plane between the two vacuum
    half-steps. Their leading axis has one fewer entry than z_m. Positive
    material work adds optical power. Weak channels retain their trailing
    (output arm, incident arm) axes even for power diagnostics.
    """

    z_m: np.ndarray
    field: np.ndarray
    power_w: np.ndarray
    incident_material_intensity_w_m2: np.ndarray
    material_power_density_change_w_m2: np.ndarray
    material_power_change_w: np.ndarray
    power_balance_error_w: np.ndarray
    max_boundary_power_fraction: float


def _lagged_increment(incident, previous, half, source, dz):
    """Solve dA = dz [a (incident + dA/2) + R] at one material plane.

    Undo the second vacuum half-step on the previous exit before forming
    its midpoint M. Least squares over the entire plane extracts one
    complex coefficient a. The remainder R retains all spatial structure
    of the old source outside a*M, including at field nodes. This split
    leaves the prescribed-source fixed point invariant.
    """
    mid = .5*(paraxial._diffract(previous[0], half)
              + paraxial._diffract(previous[1], half.conj()))
    norm2 = np.vdot(mid, mid).real
    a = np.vdot(mid, source)/norm2 if norm2 > 0. else 0.
    # Near a pole move the entire source back into R. The inverse
    # denominator otherwise amplifies the update by at most a factor 10.
    if abs(1.-.5*dz*a) < .1:
        a = 0.
    residual = source - a*mid
    return dz*(a*incident + residual)/(1.-.5*dz*a)


def _weak_half(setup, grid, dz):
    """Signed diffraction and walk-off from a face to the material plane."""
    _, ks, kc = 2*np.pi/setup.wavelengths_m
    s = paraxial._half_diffraction(grid, ks, dz, slope_x=np.tan(setup.probe.angle_rad))
    c = paraxial._half_diffraction(grid, -kc, dz, slope_x=np.tan(setup.conjugate.angle_rad))
    return np.stack((s, c), axis=-1)[..., None]


def _propagate_planes(setup, grid, z_m, entrance, *, weak, source_per_m,
                      susceptibility, boundary_tolerance, lagged_field=None):
    if not isinstance(setup, Setup) or not isinstance(grid, paraxial.ParaxialGrid):
        raise TypeError("Setup and ParaxialGrid required")
    z = readonly_array(z_m, real=True)
    if (z.ndim != 1 or len(z) < 2 or z[0] != 0. or z[-1] != setup.cell.length_m
            or not np.allclose(np.diff(z), z[-1]/(len(z)-1), rtol=1e-10, atol=0)):
        raise ValueError("uniform z planes from zero to cell length required")
    if boundary_tolerance is not None and not 0 < boundary_tolerance < 1:
        raise ValueError("boundary_tolerance must be in (0, 1) or None")
    if susceptibility is not None and (source_per_m is not None or weak):
        raise ValueError("use one material model, pump susceptibility or explicit source")
    n = len(z)-1
    dz = z[-1]/n
    channels = (2, 2) if weak else ()
    shape = grid.shape + channels
    a = np.asarray(entrance, dtype=complex)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"finite entrance field of shape {shape} required")
    source = None if source_per_m is None else np.asarray(source_per_m, dtype=complex)
    if source is not None and (source.shape != (n,) + shape or not np.isfinite(source).all()):
        raise ValueError("one finite source_per_m array per z interval required")

    planes = None
    if susceptibility is not None and not callable(susceptibility):
        planes = np.asarray(susceptibility, dtype=complex)
        if planes.shape != (n,) + shape or not np.isfinite(planes).all():
            raise ValueError("one finite susceptibility array per z interval required")

    previous = None
    if lagged_field is not None:
        if weak or source is None or susceptibility is not None:
            raise ValueError("lagged_field requires an explicit pump source_per_m")
        previous = np.asarray(lagged_field, dtype=complex)
        if previous.shape != (n+1,) + shape or not np.isfinite(previous).all():
            raise ValueError("finite lagged_field at every pump face required")

    k = 2*np.pi/setup.wavelengths_m[0]
    if weak:
        half = _weak_half(setup, grid, dz)
    else:
        half = paraxial._half_diffraction(grid, k, dz)
    edge = paraxial._edge_mask(grid)
    fields = np.empty((n+1,) + shape, dtype=complex)
    powers = np.empty((n+1,) + channels)
    incident = np.empty((n,) + shape)
    work = np.zeros_like(incident)
    largest = 0.
    area = grid.pixel_area_m2
    with np.errstate(over="raise", invalid="raise"):
        for index in range(n+1):
            if index:
                step = index-1
                a = paraxial._diffract(a, half)
                incident[step] = abs(a)**2
                if source is not None:
                    if previous is None:
                        increment = dz*source[step]
                    else:
                        increment = _lagged_increment(a, previous[step:step+2], half,
                                                      source[step], dz)
                    # Signed midpoint work, including initially dark channels.
                    work[step] = ((2*a + increment).conj()*increment).real
                    a += increment
                elif susceptibility is not None:
                    chi = susceptibility if planes is None else lambda intensity: planes[step]
                    paraxial._material_step(a, incident[step], chi, k, dz)
                    work[step] = abs(a)**2 - incident[step]
                a = paraxial._diffract(a, half)
            if not np.isfinite(a).all():
                raise ValueError("nonfinite propagated field")
            fields[index] = a
            intensity = abs(a)**2
            total = intensity.sum(axis=(0, 1))
            powers[index] = total*area
            edge_fraction = np.divide(intensity[edge].sum(axis=0), total,
                                      out=np.zeros_like(total), where=total > 0)
            largest = max(largest, float(np.max(edge_fraction)))
            if boundary_tolerance is not None and largest > boundary_tolerance:
                raise ValueError(f"boundary power fraction {largest:.3g} at z={z[index]:.6g} m")
        material = np.asarray(work.sum(axis=(0, 1, 2))*area)
        error = np.asarray(powers[-1] - powers[0] - material)
        # Each driven column has its own power, including the dark output row.
        residual, scale = abs(error), powers[0]
        if weak:
            residual, scale = residual.sum(axis=0), scale.sum(axis=0)
        # A prescribed source may illuminate a completely dark entrance.
        # In this synthetic case measure roundoff against absolute work.
        tolerance = LIMITS.power_balance*scale
        if np.any(scale == 0):
            absolute_work = abs(work).sum(axis=(0, 1, 2))*area
            if weak:
                absolute_work = absolute_work.sum(axis=0)
            tolerance = np.where(scale == 0, 64*n*np.finfo(float).eps*absolute_work, tolerance)
        if np.any(residual > tolerance):
            raise ValueError("power balance error exceeds incident-power tolerance")
    for values in (fields, powers, incident, work, material, error):
        values.setflags(write=False)
    return PlaneStack(z, fields, powers, incident, work, material, error, largest)


def propagate_pump(setup, grid, z_m, entrance, *, source_per_m=None,
                   susceptibility=None, boundary_tolerance=1e-5, lagged_field=None):
    """Propagate a prescribed complex pump from the entrance to the exit.

    Supply a (ny, nx) entrance field and uniform z_m including both endpoints.
    Supply either source_per_m (nz, ny, nx) at segment midpoints or
    susceptibility as chi(intensity) or a fixed (nz, ny, nx) array of
    dimensionless chi. Positive imaginary susceptibility absorbs power.
    With neither, only vacuum diffraction acts. A source already includes the
    complex ik/2 factor. No scalar pump-index correction is applied downstream.
    With source_per_m, an optional (nz+1, ny, nx) lagged_field from
    the preceding iteration gives a preconditioned update using a single
    complex coefficient per layer and the full residual source. Evaluate
    convergence against the original map without lagged_field.
    Set boundary_tolerance=None for periodic analytic controls only.
    """
    return _propagate_planes(setup, grid, z_m, entrance, weak=False,
                             source_per_m=source_per_m, susceptibility=susceptibility,
                             boundary_tolerance=boundary_tolerance, lagged_field=lagged_field)
