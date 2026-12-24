"""Opt-in radial replay for the finite-cell Spatial weak solve.

Use solve_global(..., replay=Replay(coarse=small_rays)) with both maps
radial, a nonnegative mode_order, Radau and cache_operator=False.
The smaller cylinder is an initializer and a right preconditioner only.
Every reported residual uses the original grid, atoms and physical planes.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .fwm_spatial_chords import CylinderPathSet
from .fwm_spatial_contracts import LIMITS, _scalar
from .fwm_spatial_history import path_response
from .fwm_spatial_modal_operator import _weak_factor, _weak_operator, _weak_source
from .fwm_spatial_modes import propagate_weak, slab_means
from .fwm_spatial_pump import _weak_half
from .paraxial import _diffract


@dataclass(frozen=True)
class Replay:
    """Options for bounded-memory replay, independent of the physical grid.

    coarse may have fewer rotations and representatives. It must cover
    the same cylinder. warm_pump also solves the coarse pump first on a
    cold start. An optional radius_m screens intermediate weak corrections
    only. The initial action and final check include all representatives.
    The solve recomputes pump histories, irrespective of reuse_pump_path.
    """

    coarse: CylinderPathSet | None = None
    warm_pump: bool = False
    radius_m: float | None = None

    def __post_init__(self):
        if self.coarse is not None and not isinstance(self.coarse, CylinderPathSet):
            raise TypeError("coarse must be a CylinderPathSet")
        if not isinstance(self.warm_pump, bool):
            raise TypeError("warm_pump must be a bool")
        if self.warm_pump and self.coarse is None:
            raise ValueError("warm_pump requires a coarse sample")
        if self.radius_m is not None:
            _scalar(self.radius_m, "radius_m", positive=True)

    def validate(self, rays, controls, response):
        if (controls.weak_map != "radial" or controls.pump_map != "radial"
                or controls.mode_order is None or controls.cache_operator):
            raise ValueError("replay requires radial pump and weak maps, mode_order "
                             "and cache_operator=False")
        if self.coarse is not None and self.coarse.cell != rays.cell:
            raise ValueError("coarse and full samples must cover the same cylinder")
        if self.radius_m is not None and response is not path_response:
            raise ValueError("screening requires the physical path_response")


def _interpolate(z, previous, field):
    """Transfer a guess between uniform face grids, keeping coincident faces."""
    if np.array_equal(z, previous):
        return field
    j = np.clip(np.searchsorted(previous, z), 1, len(previous)-1)
    f = ((z-previous[j-1])/(previous[j]-previous[j-1])).reshape(
        (len(z),)+(1,)*(field.ndim-1))
    return (1.-f)*field[j-1] + f*field[j]


def _green(operator):
    """Projected propagation from polarization to the next atomic drive.

    The additive material step is between equal FFT half steps H. A kick
    reaches face j+1+d through H^(2d+1), and slab mean j+d through H^(2d)
    with half weight at zero lag. One block per lag suffices on uniform z.
    """
    basis, grid, setup = operator.basis, operator.grid, operator.setup
    n = len(basis.z_m)-1
    dz = basis.z_m[-1]/n
    width = 2*basis.count
    result = np.zeros(((n+int(not operator.mean))*width, n*width), complex)
    profiles = basis.profiles.reshape(*grid.shape, basis.count)
    half = _weak_half(setup, grid, dz)
    for arm, factor in enumerate(_weak_factor(setup)):
        h = half[..., arm, :]
        phase = np.ones_like(h) if operator.mean else h.copy()
        for lag in range(n):
            advanced = _diffract(profiles, phase).reshape(-1, basis.count)
            block = (basis.profiles.conj().T @ advanced)*(basis.area*dz*factor)
            if operator.mean and lag == 0:
                block *= .5
            for j in range(n-lag):
                i = j+lag+int(not operator.mean)
                result[i*width+arm:(i+1)*width:2, j*width+arm:(j+1)*width:2] = block
            phase *= h*h
    return result


def _project(operator, field):
    if operator.mean:
        field = slab_means(operator.setup, operator.grid, operator.basis.z_m, field)
    return operator.basis.project(field, slabs=operator.mean).reshape(-1, 2)


def _solve_replay(operator, vacuum, guess, controls, coarse, radius, diagnostics):
    """Block generalized conjugate residual on the two projected columns.

    Write x = b + G s, s = K x. Right precondition with (I-G Kc)^-1.
    Orthogonalize the two residual directions together, carrying the
    identical combination of polarization vectors for the power ledger.
    Never use a projected residual to certify an optical field.
    """
    from .fwm_spatial_local import _relative

    basis = operator.basis
    b = _project(operator, vacuum.field)
    green = _green(operator)
    inverse = None
    if coarse is not None:
        system = np.eye(len(b), dtype=complex) - green @ coarse.matrix
        inverse = lu_factor(system, overwrite_a=True)
    calls = screened = 0

    def response(x, window=None):
        nonlocal calls, screened
        calls += 1
        screened += int(window is not None)
        return operator.evaluate(x.reshape(-1, basis.count, 2, 2), window)

    def planes(source):
        return propagate_weak(operator.setup, operator.grid, basis.z_m, vacuum.field[0],
                              source_per_m=_weak_source(operator.setup, basis, source),
                              boundary_tolerance=None)

    source = np.zeros((green.shape[1], 2), complex)
    residual = b.copy()
    if guess is not None and controls.max_calls > 1:
        x = _project(operator, guess)
        source = response(x)
        residual = b+green @ source-x
    target = LIMITS.residual*.01*max(np.linalg.norm(b), np.finfo(float).tiny)
    history = []
    error = np.inf
    while True:
        while calls < controls.max_calls-1 and np.linalg.norm(residual) > target:
            v = residual if inverse is None else lu_solve(inverse, residual)
            w = response(v, radius if calls else None)
            a = v-green @ w
            for q, y in history:
                coeff = q.conj().T @ a
                a -= q @ coeff
                w -= y @ coeff
            # Deflate a dependent or dark incident column.
            u, sigma, vh = np.linalg.svd(a, full_matrices=False)
            keep = sigma > np.finfo(float).eps*max(a.shape)*sigma[0]
            if not np.any(keep):
                break
            q = u[:, keep]
            y = w @ (vh[keep].conj().T/sigma[keep])
            step = q.conj().T @ residual
            residual -= q @ step
            source += y @ step
            history.append((q, y))
            if len(history) == 24:
                history.clear()

        stack = planes(source)
        exact = response(_project(operator, stack.field))
        check = planes(exact)
        error = max(_relative(check.field[..., j], stack.field[..., j]) for j in range(2))
        if error <= LIMITS.residual or calls >= controls.max_calls:
            break
        # Discard a screened Krylov space if its neglected tails matter.
        # Re-start at the measured residual, using full actions from here.
        radius = None
        history.clear()
        residual = _project(operator, check.field-stack.field)
        source = exact
    diagnostics.update(screened_passes=screened, full_passes=calls-screened,
                       green_bytes=green.nbytes, preconditioned=coarse is not None)
    return stack, error, calls


def _coarse_operator(coarse, pump, controls, diagnostics):
    if coarse is None:
        return None
    matrix = _weak_operator(coarse, pump.field, replace(
        controls, cache_operator=True, reuse_pump_path=True), bounded=True)
    d = coarse.diagnostics
    diagnostics.update(coarse_paths=d["operator_paths"], coarse_bytes=matrix.matrix.nbytes,
                       coarse_columns=d["operator_columns"], coarse_seconds=d["operator_build_s"])
    return matrix


def refinement_ladder(grid, levels, *, replay=Replay(), response=path_response):
    """Yield successive solutions for (setup, z_m, rays, controls) levels.

    Keep the transverse grid fixed. A new layer count interpolates both
    guesses. Changing the sampling seed or pump order invalidates the
    pump cache. A change of weak order alone retains a matching pump.
    Seed power alone rescales the budget without any atomic integration.
    Stop at the first unconverged level, including it in the output.
    """
    from .fwm_spatial_global_solve import solve_global
    from .fwm_spatial_local import local_budget

    previous = None
    for setup, z, rays, controls in levels:
        if (previous is not None and controls == last_controls and rays == last_rays
                and np.array_equal(z, previous.pump.z_m)
                and replace(previous.setup, seed_power_w=setup.seed_power_w) == setup):
            info = dict(previous.diagnostics, pump_reused=True, weak_reused=True,
                        initial_guess="supplied", pump_change_from_initial=0.,
                        operator_paths=0, operator_columns=0, weak_passes=0,
                        full_passes=0, screened_passes=0, weak_factorizations_per_pass=0,
                        operator_build_s=0., weak_path_seconds=0., coarse_paths=0,
                        coarse_seconds=0., coarse_columns=0, coarse_pump_calls=0,
                        transfer_change_from_initial=np.zeros_like(previous.receiver.transfer),
                        whole_gain_change_from_initial=np.zeros_like(previous.receiver.whole_gain))
            result = replace(previous, setup=setup, diagnostics=info, pump_calls=0, weak_calls=0,
                             budget=local_budget(previous.pump, previous.weak, setup.seed_power_w))
        else:
            result = solve_global(setup, grid, z, rays, controls, initial=previous,
                                  replay=replay, response=response)
        yield result
        if not result.fixed_point_converged:
            return
        previous, last_controls, last_rays = result, controls, rays
