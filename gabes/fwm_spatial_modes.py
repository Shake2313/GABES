"""Reciprocal weak-mode drive and collection on spatial Maxwell planes.

Each incident column carries a unit-power Gaussian in its own arm. The two
laboratory optical modes are sampled before conjugation. The propagated
basis is (probe, conjugate*), so a conjugate input uses u_c* and its
receiver uses u_c. Atomic drive and emission apply the moving grating
phases locally. No additional carrier ramp, mismatch or scalar overlap
acts on these paraxial envelopes.
"""

from dataclasses import dataclass

import numpy as np

from .fwm_spatial_beams import beam_field
from .fwm_spatial_contracts import LIMITS, Setup
from .fwm_spatial_pump import _propagate_planes
from .paraxial import ParaxialGrid
from .quantum.contracts import readonly_array
from .quantum.spatial_modes import TransverseModeGrid


# Coupling between the constant and normalized linear axial moments.
SLOPE_COUPLING = 1./np.sqrt(12.)


@dataclass(frozen=True)
class Receiver:
    """Rows and columns ordered (s, c*), with one watt per incident column.

    transfer is the complex collected amplitude relative to the entrance.
    whole_gain integrates the entire sampled weak arm, excluding the pump.
    modal_gain measures only the specified output mode in that arm.
    """

    transfer: np.ndarray
    whole_gain: np.ndarray
    modal_gain: np.ndarray


def _profiles(setup, grid, z_m):
    if not isinstance(setup, Setup):
        raise TypeError("a spatial Setup is required")
    _, ls, lc = setup.wavelengths_m
    return np.stack((beam_field(setup.probe, grid, z_m, ls),
                     beam_field(setup.conjugate, grid, z_m, lc)), axis=-1)


def _nambu_modes(modes, grid):
    """Verify the physical mode norms without rescaling clipped profiles."""
    if not isinstance(grid, ParaxialGrid):
        raise TypeError("a ParaxialGrid is required")
    modes = np.asarray(modes, dtype=complex)
    if modes.shape != grid.shape+(2,):
        raise ValueError("expected (ny, nx, 2) physical optical modes")
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    checked = TransverseModeGrid(
        np.column_stack((x.ravel(), y.ravel())),
        np.full(x.size, grid.pixel_area_m2), modes.reshape(-1, 2),
        "physical probe and conjugate profiles on the z-normal Maxwell grid")
    s, c = checked.mode_values_m_inverse.T
    return np.stack((s, c.conj()), axis=-1).reshape(modes.shape)


def incident_modes(setup, grid):
    """Diagonal unit-power entrance fields in (ny, nx, 2, 2) order."""
    return _nambu_modes(_profiles(setup, grid, 0.), grid)[..., None]*np.eye(2)


def slab_means(setup, grid, z, field):
    """Transport both faces to the common emission plane before averaging.

    For half-step H and U=H^2 this is H (a_k + U^dag a_{k+1}) / 2.
    The source is returned through the other H in propagate_weak.
    """
    from .fwm_spatial_pump import _weak_half
    from .paraxial import _diffract

    half = _weak_half(setup, grid, z[-1]/(len(z)-1))
    return np.stack([.5*(_diffract(a, half) + _diffract(b, half.conj()))
                     for a, b in zip(field[:-1], field[1:])])


def propagate_weak(setup, grid, z_m, entrance, *, source_per_m=None, boundary_tolerance=1e-5):
    """Walk off and diffract both weak rows and both incident columns.

    entrance has shape (ny, nx, 2, 2). The optional complete material dA/dz
    has shape (nz, ny, nx, 2, 2) on segment midplanes. Its second row is
    already conjugated, including the opposite Maxwell sign. The source
    carries the local pump phase and the carrier phases from the atoms.
    The return value uses the same PlaneStack power diagnostics as the pump.
    """
    return _propagate_planes(setup, grid, z_m, entrance, weak=True,
                             source_per_m=source_per_m, susceptibility=None,
                             boundary_tolerance=boundary_tolerance)


def project(weak, modes, grid):
    """Collect a (ny, nx, 2, 2) weak field in declared, normalized modes.

    modes has shape (ny, nx, 2) with physical complex profiles u_s and u_c
    in inverse metres. The reciprocal factor for the conjugate row is u_c.
    Both fields and modes omit the same plane carriers.
    """
    receiver = _nambu_modes(modes, grid).conj()
    weak = np.asarray(weak, dtype=complex)
    if weak.shape != grid.shape+(2, 2) or not np.isfinite(weak).all():
        raise ValueError("finite exit fields of shape (ny, nx, 2, 2) required")
    with np.errstate(over="raise", invalid="raise"):
        transfer = np.einsum("yxa,yxab->ab", receiver, weak)*grid.pixel_area_m2
        whole = np.sum(abs(weak)**2, axis=(0, 1))*grid.pixel_area_m2
        modal = abs(transfer)**2
        if np.any(modal-whole > LIMITS.mode*np.maximum(1., whole)):
            raise ValueError("projected mode exceeds whole-arm power")
    return Receiver(readonly_array(transfer), readonly_array(whole, real=True),
                    readonly_array(modal, real=True))


def readout(setup, grid, exit_field):
    """Project at the vapor exit onto the vacuum continuation of each input mode."""
    return project(exit_field, _profiles(setup, grid, setup.cell.length_m), grid)
