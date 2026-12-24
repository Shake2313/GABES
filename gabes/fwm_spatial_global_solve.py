"""Finite-cell, nonlocal small-signal FWM in the laboratory frame.

Optical boundary data enter at z=0. Atoms enter from either window or
the transverse boundary. A trial field is evaluated on *all* full paths
before propagation. This includes paths visiting a downstream point
before an upstream point. Neither density nor coherence is reset inside.
"""

from dataclasses import replace

import numpy as np

from . import constants
from .fwm_spatial_chords import CylinderPathSet, intersect_cell
from .fwm_spatial_contracts import LIMITS, Path, Setup
from .fwm_spatial_history import path_response
from .fwm_spatial_local import FieldSolution, _Group, _relative, _solve
from .paraxial import ParaxialGrid
from .quantum.contracts import readonly_array


def _cell_group(setup, rays):
    if not isinstance(rays, CylinderPathSet) or not rays.paths:
        raise ValueError("a nonempty cylinder inflow ensemble is required")
    if (rays.cell != setup.cell.sampled(rays.cell.radius_m)
            or rays.temperature_k != setup.temperature_k or rays.mass_kg != constants.MASS_85RB):
        raise ValueError("cylinder length or thermal distribution disagrees with setup")
    for path in rays.paths:
        if not isinstance(path, Path):
            raise TypeError("Path required")
        v = path.velocity_m_s
        hits = intersect_cell(rays.cell, path.position_m, v)
        scale = min(rays.cell.radius_m, rays.cell.length_m)
        if hits is None or (max(abs(hits[0]), abs(hits[1]-path.duration_s))
                            * np.linalg.norm(v) > scale*LIMITS.relative_boundary_hit):
            raise ValueError("a complete chord from first entry to first exit is required")
    # One representative per orbit. The group count alone multiplies it.
    paths = rays.paths if rays.rotations == 1 else rays.paths.bases
    return _Group(paths, rays.cell.radius_m, (0., 0.), rays.volume_m3, None, rays.rotations)


def solve_global(setup, grid, z_m, rays, controls, *, initial, response=path_response,
                 replay=None):
    """Use a converged local solution as the initial guess on this optical grid.

    Explicit initial=None requests a vacuum start for a convergence check.
    The initial fields are never used as boundary data. A reduced thermal
    radius changes the history and needs a separate refinement. A converged
    fixed point is only a solution on the supplied space and velocity grids.

    Pass fwm_spatial_replay.Replay for bounded radial replay, optional
    preconditioning and warm starts between different layer counts.
    """
    if not isinstance(setup, Setup) or not isinstance(grid, ParaxialGrid):
        raise TypeError("spatial Setup and ParaxialGrid required")
    if initial is not None and not isinstance(initial, FieldSolution):
        raise TypeError("initial must be a FieldSolution or None")
    z = readonly_array(z_m, real=True)
    group = _cell_group(setup, rays)
    coarse = density = None
    if replay is not None:
        from .fwm_spatial_replay import Replay
        from .fwm_spatial_reference import _can_rotate_density, _centred_density
        if not isinstance(replay, Replay):
            raise TypeError("replay must be Replay or None")
        replay.validate(rays, controls, response)
        if replay.coarse is not None:
            coarse = _cell_group(setup, replay.coarse)
        if _can_rotate_density(setup, grid, z, rays, controls):
            density = _centred_density(setup, grid, z, rays, controls)
    sol = _solve(setup, grid, z, (group,), controls, initial=initial, response=response,
                 replay=replay, coarse_group=coarse, density=density)
    info = dict(sol.diagnostics, sample_radius_m=group.radius,
                path_count=len(rays), total_weight=rays.total_weight,
                upstream_weight=sum(p.weight for p in rays if p.velocity_m_s[2] < 0),
                downstream_weight=sum(p.weight for p in rays if p.velocity_m_s[2] > 0),
                initial_guess="vacuum" if initial is None else "supplied")
    if initial is not None:
        previous = initial.pump.field
        if not np.array_equal(z, initial.pump.z_m):
            from .fwm_spatial_replay import _interpolate
            previous = _interpolate(z, initial.pump.z_m, previous)
            info["initial_guess"] = "interpolated"
        info["pump_change_from_initial"] = _relative(sol.pump.field, previous)
        if sol.weak is not None:
            info["transfer_change_from_initial"] = readonly_array(
                sol.receiver.transfer-initial.receiver.transfer)
            info["whole_gain_change_from_initial"] = readonly_array(
                sol.receiver.whole_gain-initial.receiver.whole_gain, real=True)
    return replace(sol, diagnostics=info)
