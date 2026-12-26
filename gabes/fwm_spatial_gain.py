"""Whole-arm log-gain influence of finite-cell flights at a solved pump.

The perturbation multiplies the density in the weak polarization only.
Hold the pump trajectory, collision rates and sampling basis fixed. This
is neither an additive split of log gain nor a temperature derivative.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import core
from .fwm_spatial_history import path_response
from .fwm_spatial_local import FieldSolution, _Material, _pump_discretization, _weak_key
from .fwm_spatial_modal_operator import _orbit_response, _orbit_samples, _weak_factor, modal_nodes
from .fwm_spatial_noise import WeakPlanes, detector_receiver
from .fwm_spatial_noise_solve import _plane_profiles
from .fwm_spatial_replay import _project


@dataclass(frozen=True)
class GainInfluence:
    """Signed derivatives for probe input, columns (probe, conjugate).

    chord has axes (translated chord, rotation, detector). flight sums
    over both dependent indices. starts indexes the first chord per
    transverse crossing, in the original lattice order. b is signed.
    """
    chord: np.ndarray
    starts: np.ndarray
    velocity_m_s: np.ndarray
    b_m: np.ndarray
    flight: np.ndarray
    standard_error: np.ndarray | None = None

    @property
    def vperp_m_s(self):
        return np.hypot(*self.velocity_m_s[:, :2].T)


def _receivers(solution, tolerance):
    op = solution.assembled_weak
    grid, basis, s = solution.grid, op.basis, solution.setup
    modes = np.stack([_plane_profiles(basis, grid, a) for a in (1, 2)], axis=-1)
    z = basis.z_m
    planes = replace(WeakPlanes.of(s, grid, len(z)-1), modes=modes, linear_moment=op.linear_moment)
    # Work in photon units relative to a one-watt incident probe.
    root = np.sqrt(s.wavelengths_m[1:]/s.wavelengths_m[1])
    out = solution.weak.field[-1, ..., 0]*np.sqrt(grid.pixel_area_m2)*root
    powers = np.sum(abs(out)**2, axis=(0, 1))
    if not np.all(powers > 0.):
        raise ValueError("log gain needs positive whole power in both arms")
    receivers = []
    for mask, power in zip(np.eye(2), powers):
        u = 2.*out*mask/power
        mu, _, _ = detector_receiver(planes, op.drive_adjoint, u, tolerance=tolerance)
        receivers.append(mu.reshape(len(z)-1, -1, 2))
    # Take the adjoint of the emission scale here so the path response
    # can stay in the gain solver's sqrt(W) coordinates.
    scale = (z[1]-z[0])*_weak_factor(s)*root
    return np.stack(receivers, axis=-1)*scale.conj()[:, None]


def _influence(material, basis, segment, pump, field, dual):
    path, t, ids, coords, weights, phase_z, copies = segment
    nodes, rule = modal_nodes(coords, "radau5")
    points, samples, layers = _orbit_samples(basis, coords, nodes, ids[0], copies)
    drive = np.einsum("nkam,nma->nka", samples, field[layers])
    sources, _, _ = _orbit_response(
        material.setup, material.response, path, t, material._pump_on_path(pump, coords),
        points, drive[..., None], phase_z, None, False)
    seen = np.einsum("nkam,nmad->nkad", samples[1:], dual[layers[1:]])
    area = (weights[:, None]*rule).ravel()/copies
    return np.einsum("n,nkad,nka->kd", area, seen.conj(), sources[..., 0]).real


def gain_influence(solution, controls, *, batches=None, tolerance=1.e-11):
    """Replay one column per rotation, with two whole-detector adjoints.

    Requires a converged global radial slab_mean or slab_linear solve
    with a cached operator and the same controls. Only the weak response
    weights vary. The pump and the modal normalization stay frozen.
    The adjoint uses the assembled operator. The forward field and the
    individual emissions use the direct mesh, including both axial moments
    for slab_linear. Check temporal compression separately.
    For cylinder_lattice_paths every translate has the very same velocity
    and consecutive translates form a single base flight. Only for
    gain_lattice_paths, supply its independent batch count to return
    a standard error. Leave batches=None for a single scrambled net.
    """
    if not isinstance(solution, FieldSolution) or not solution.fixed_point_converged:
        raise ValueError("converged gain solution required")
    op, record = solution.assembled_weak, solution._pump_record
    if not np.isfinite(tolerance) or not 0. < tolerance < 1.:
        raise ValueError("tolerance must be in (0, 1)")
    if (not getattr(op, "mean", False) or record.response is not path_response
            or len(record.groups) != 1 or record.groups[0].layer is not None
            or not hasattr(op.basis, "profiles") or controls.pump_map != "radial"):
        raise ValueError("cached global radial slab_mean or slab_linear solution required")
    if (record.discretization != _pump_discretization(controls)
            or solution._weak_record[0] != _weak_key(solution.setup, controls)):
        raise ValueError("controls differ from the gain solution")
    mat = _Material.from_controls(solution.setup, solution.grid, op.basis.z_m,
                                  record.groups, controls, record.response)
    with core.blas_single_thread():
        dual = _receivers(solution, tolerance)
        sampler = op.basis.for_paths(linear=op.linear_moment)
        # Face fields alone omit the feedback from the slope source.
        drive = solution._linear_drive if op.linear_moment else _project(op, solution.weak.field)
        field = drive[:, 0].reshape(-1, sampler.count, 2)
        chord, starts, velocities, impacts = [], [], [], []
        for seg in mat._segments(grouped=True):
            p = seg[0]
            if not velocities or velocities[-1] != p.velocity_m_s:
                vx, vy, _ = p.velocity_m_s
                x, y, _ = p.position_m
                starts.append(len(chord))
                velocities.append(p.velocity_m_s)
                if vx == vy == 0.:
                    raise ValueError("transverse crossing required to define signed impact")
                impacts.append((vx*y-vy*x)/np.hypot(vx, vy))
            chord.append(_influence(mat, sampler, seg, solution.pump.field, field, dual))
    chord = np.asarray(chord)
    flight = np.add.reduceat(chord.sum(axis=1), starts, axis=0)
    error = None
    if batches is not None:
        from .fwm_spatial_gain_sampling import batch_standard_error
        error = batch_standard_error(flight, batches)
    return GainInfluence(chord, np.array(starts), np.array(velocities), np.array(impacts),
                         flight, error)
