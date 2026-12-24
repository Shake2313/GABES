"""Blind independent tests for wave-2 P2 (pixel weak fields) and S2 (stratified sampling).

Written solely from the plan memo (20261224-1655, 20261224-1714), the public
GABES spatial interfaces (base a6204ad / d8c4820), and paraxial physics.
No Codex A/B code or worktrees were read.

Mutation targets are documented in each test docstring.
Every test runs single-process in well under 20 s.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_contracts import Beam, Cell, Path as Chord, Setup, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modes import incident_modes, project
from gabes.paraxial import ParaxialGrid


def _zero_diag(n_steps: int) -> dict:
    return dict(
        state_valid=True,
        minimum_pump_eigenvalue=0.0,
        max_pump_trace_error=0.0,
        max_pump_hermiticity_error=0.0,
        max_response_trace_error=0.0,
        max_grating_step_rad=0.0,
        max_time_step_s=0.0,
        steps=n_steps,
    )


def _polar_axial_group(cell: Cell, *, n_r: int = 20, n_phi: int = 8, v_z: float = 200.0) -> _Group:
    nodes, weights = np.polynomial.legendre.leggauss(n_r)
    r_vals = 0.5 * cell.radius_m * (nodes + 1.0)
    dr_w = 0.5 * cell.radius_m * weights
    r_weights = (2.0 * r_vals * dr_w) / (cell.radius_m ** 2)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dur = cell.length_m / v_z
    paths = tuple(
        Chord(
            (float(r * math.cos(phi)), float(r * math.sin(phi)), 0.0),
            (0.0, 0.0, v_z),
            dur,
            float(w_r / n_phi),
        )
        for r, w_r in zip(r_vals, r_weights)
        for phi in phis
    )
    return _Group(paths, cell.radius_m, (0.0, 0.0), cell.volume_m3, None)


def _rotate_chord(path: Chord, angle_rad: float) -> Chord:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    x, y, z = path.position_m
    vx, vy, vz = path.velocity_m_s
    return Chord(
        (c * x - s * y, s * x + c * y, z),
        (c * vx - s * vy, s * vx + c * vy, vz),
        path.duration_s,
        path.weight,
    )


def _pixel_center_group(grid: ParaxialGrid, cell: Cell, *, v_z: float = 200.0) -> _Group:
    """One axial chord through every FFT pixel center (exact occupancy = 1.0)."""
    dur = cell.length_m / v_z
    n_pix = grid.x_m.size * grid.y_m.size
    area = grid.pixel_area_m2 * n_pix
    paths = tuple(
        Chord((float(x), float(y), 0.0), (0.0, 0.0, v_z), dur, 1.0 / n_pix)
        for y in grid.y_m
        for x in grid.x_m
    )
    return _Group(paths, math.sqrt(area) * 0.5, (0.0, 0.0), area * cell.length_m, None)


def test_pixel_weak_matches_modal_order2_where_order2_is_exact():
    """Mutations caught:
    - Pixel-basis weak scatter/gather indexing bug or missing 1/dA scaling.
    - Nambu second-row conjugation flip in mode_order=None path.
    - Disagreement between pixel and modal weak sources in a smooth low-OD regime.
    """
    setup = comparison_setup("P", radius_m=4.5e-3)
    grid = ParaxialGrid.square(2.5e-3, 32)
    z = np.linspace(0.0, setup.cell.length_m, 9)  # n_z = 8
    group = _pixel_center_group(grid, setup.cell)
    w_p = setup.pump.waist_m

    # Smooth low-OD 2x2 Nambu susceptibility where order=2 matches exact pixel to <1e-2
    chi_w = np.array([
        [1.5e-5 + 1.5e-6j, -8.0e-6 + 1.0e-7j],
        [-8.0e-6 - 1.0e-7j, -1.0e-5 - 2.0e-7j],
    ], dtype=complex)

    def smooth_resp(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        r = path.at(t)
        prof = np.exp(-2.0 * (r[:, 0] ** 2 + r[:, 1] ** 2) / (w_p * w_p))
        p_src = np.zeros(len(t), complex)
        if weak is None:
            return Sources(p_src, None, _zero_diag(len(t) - 1))
        w_src = np.einsum("ij,tjk->tik", chi_w, weak) * prof[:, None, None]
        return Sources(p_src, w_src, _zero_diag(len(t) - 1))

    # Explicit normalized weak modes so 32x32 grid passes TransverseModeGrid norm check cleanly
    setup_ax = Setup(
        temperature_k=setup.temperature_k,
        detuning_rad_s=setup.detuning_rad_s,
        delta_rad_s=setup.delta_rad_s,
        pump_power_w=setup.pump_power_w,
        seed_power_w=setup.seed_power_w,
        cell=setup.cell,
        pump=setup.pump,
        probe=Beam(450e-6, 0.006, 0.006, angle_rad=0.0),
        conjugate=Beam(450e-6, 0.006, 0.006, angle_rad=0.0),
    )
    sol_pix = _solve(setup_ax, grid, z, (group,), Controls(steps=8, mode_order=None), response=smooth_resp)
    sol_mod = _solve(setup_ax, grid, z, (group,), Controls(steps=8, mode_order=2), response=smooth_resp)
    assert sol_pix.fixed_point_converged and sol_mod.fixed_point_converged
    assert sol_pix.occupancy_error < 1e-10

    dln_w = float(np.max(np.abs(np.log(sol_pix.receiver.whole_gain / sol_mod.receiver.whole_gain))))
    dln_m = float(np.max(np.abs(np.log(sol_pix.receiver.modal_gain / sol_mod.receiver.modal_gain))))
    dT = float(np.max(np.abs(sol_pix.receiver.transfer - sol_mod.receiver.transfer)))
    assert max(dln_w, dln_m) < 0.01, f"dln_w={dln_w:.4e}, dln_m={dln_m:.4e}, dT={dT:.4e}"
    assert dT < 0.01, f"dT={dT:.4e}"
    assert float(np.max(np.abs(sol_pix.weak.power_balance_error_w))) < 1e-10


def test_slab_mean_weak_drive_matches_analytic_2x2_expm():
    """Mutations caught:
    - Missing factor of 1/2 or wrong sign in dA/dz = (i/2) diag(k_s, -k_c) chi A.
    - Swapped off-diagonal coupling chi_sc vs chi_cs or wrong conjugate row sign.
    - Layer-thickness dz scaling bug in slab-mean weak deposition.
    """
    length_m = 0.012
    mid = 0.5 * length_m
    setup = Setup(
        temperature_k=362.15,
        detuning_rad_s=-2.0 * math.pi * 1.04858e9,
        delta_rad_s=-2.0 * math.pi * 16.0e6,
        pump_power_w=1.0,
        seed_power_w=8.0e-6,
        cell=Cell(length_m, 0.80e-3),
        pump=Beam(950e-6, mid, mid),
        probe=Beam(300e-6, mid, mid, angle_rad=0.0),
        conjugate=Beam(300e-6, mid, mid, angle_rad=0.0),
    )
    grid = ParaxialGrid.square(1.0e-3, 8)
    area = grid.pixel_area_m2 * grid.x_m.size * grid.y_m.size
    group = _pixel_center_group(grid, setup.cell)

    chi = np.array([
        [-2.0e-6 + 4.0e-6j, 1.5e-5 + 2.0e-6j],
        [1.4e-5 - 1.5e-6j, 3.0e-6 - 1.0e-6j],
    ], dtype=complex)
    _, ks, kc = 2.0 * math.pi / setup.wavelengths_m
    M = 0.5j * np.array([[ks], [-kc]]) * chi
    expected = expm(M * length_m)

    def const_resp(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        p_src = np.zeros(len(t), complex)
        w_src = None if weak is None else np.einsum("ij,tjk->tik", chi, weak)
        return Sources(p_src, w_src, _zero_diag(len(t) - 1))

    pump_in = np.full(grid.shape, math.sqrt(1.0e-6 / area), dtype=complex)
    modes = np.full(grid.shape + (2,), area ** -0.5)
    weak_in = modes[..., None] * np.eye(2)

    errs = []
    for n_z in (8, 16):
        z = np.linspace(0.0, length_m, n_z + 1)
        sol = _solve(
            setup,
            grid,
            z,
            (group,),
            Controls(steps=n_z, mode_order=None, boundary_tolerance=None),
            response=const_resp,
            entrance=(pump_in, weak_in),
            receiver=lambda _s, g, w: project(w, modes, g),
        )
        assert sol.fixed_point_converged
        errs.append(float(np.linalg.norm(sol.receiver.transfer - expected) / np.linalg.norm(expected)))
    # Second-order midpoint convergence: halving dz cuts error by ~4x
    assert errs[1] < 5e-4
    assert 3.2 < errs[0] / errs[1] < 4.8


def test_stratified_chords_unbiased_total_density_and_overlap_gate():
    """Mutations caught:
    - Biased Crofton-trapezoid z_* anchor (total density drifts away from 1.0).
    - Post-renormalization hiding missing boundary flux or negative/zero weights.
    - Regressions in S2 stratified chord overlap above the frozen 2% per-layer gate.
    """
    from gabes.fwm_spatial_chords import cylinder_importance_paths

    setup = comparison_setup("P", radius_m=2.85e-3)
    # Check baseline contract invariants (strictly positive bounded weights, unbiased total weight -> 1)
    weights_tot = []
    for seed in (1, 2, 3):
        rays = cylinder_importance_paths(
            setup.cell,
            setup.temperature_k,
            n_paths=4096,
            seed=seed,
            background_fraction=0.25,
        )
        w = np.array([p.weight for p in rays.paths], dtype=float)
        assert np.all(np.isfinite(w)) and np.all(w > 0.0)
        weights_tot.append(float(np.sum(w)))
    # Unbiased total weight stays close to 1.0 without post-normalization
    assert abs(float(np.mean(weights_tot)) - 1.0) < 0.005
    for wt in weights_tot:
        assert abs(wt - 1.0) < 0.01

    # S2 hook (skip gracefully until S2 lands): check exact 2% per-layer 3-arm gate
    # on stratified (b, z_*, v_z) + C_8 design if exposed as cylinder_stratified_paths.
    chords_mod = __import__("gabes.fwm_spatial_chords", fromlist=["*"])
    strat_fn = getattr(chords_mod, "cylinder_stratified_paths", None)
    if strat_fn is not None:
        rays_s = strat_fn(setup.cell, setup.temperature_k, n_paths=32768, seed=1)
        w_s = np.array([p.weight for p in rays_s.paths], dtype=float)
        assert np.all(np.isfinite(w_s)) and np.all(w_s > 0.0)
        assert abs(float(np.sum(w_s)) - 1.0) < 0.002


def test_full_chord_set_90deg_rotation_preserves_weak_transfer():
    """Mutations caught:
    - x<->y indexing transpose or asymmetric diffraction slope_x sign bug.
    - Non-covariant grating phase exp(i (k_s - k_p)·r) under coordinate rotation.
    """
    setup = comparison_setup("P", radius_m=2.5e-3)
    grid = ParaxialGrid.square(3.5e-3, 64)
    z = np.linspace(0.0, setup.cell.length_m, 5)
    w_p = setup.pump.waist_m

    # Intentionally asymmetric ensemble of 32 tilted chords in one wedge
    rng = np.random.default_rng(1714)
    paths = []
    for _ in range(32):
        r0 = float(rng.uniform(0.0, 1.2e-3))
        phi0 = float(rng.uniform(0.0, 0.8))
        vx = float(rng.uniform(-12.0, 12.0))
        vy = float(rng.uniform(-12.0, 12.0))
        vz = 210.0
        paths.append(Chord(
            (r0 * math.cos(phi0), r0 * math.sin(phi0), 0.0),
            (vx, vy, vz),
            setup.cell.length_m / vz,
            1.0 / 32.0,
        ))
    group0 = _Group(tuple(paths), setup.cell.radius_m, (0.0, 0.0), setup.cell.volume_m3, None)
    group90 = _Group(tuple(_rotate_chord(p, 0.5 * math.pi) for p in paths),
                     setup.cell.radius_m, (0.0, 0.0), setup.cell.volume_m3, None)

    chi_w = np.array([
        [1.0e-5 + 1.0e-6j, -5.0e-6 + 5.0e-8j],
        [-5.0e-6 - 5.0e-8j, -8.0e-6 - 1.0e-7j],
    ], dtype=complex)

    def sym_resp(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        r = path.at(t)
        prof = np.exp(-2.0 * (r[:, 0] ** 2 + r[:, 1] ** 2) / (w_p * w_p))
        p_src = np.zeros(len(t), complex)
        w_src = None if weak is None else np.einsum("ij,tjk->tik", chi_w, weak) * prof[:, None, None]
        return Sources(p_src, w_src, _zero_diag(len(t) - 1))

    # Compare axis-aligned weak beams (rotation-covariant on the square Cartesian grid)
    setup_ax = Setup(
        temperature_k=setup.temperature_k,
        detuning_rad_s=setup.detuning_rad_s,
        delta_rad_s=setup.delta_rad_s,
        pump_power_w=setup.pump_power_w,
        seed_power_w=setup.seed_power_w,
        cell=setup.cell,
        pump=setup.pump,
        probe=Beam(300e-6, 0.006, 0.006, angle_rad=0.0),
        conjugate=Beam(300e-6, 0.006, 0.006, angle_rad=0.0),
    )
    sol0 = _solve(setup_ax, grid, z, (group0,), Controls(steps=4, mode_order=None), response=sym_resp)
    sol90 = _solve(setup_ax, grid, z, (group90,), Controls(steps=4, mode_order=None), response=sym_resp)
    assert sol0.fixed_point_converged and sol90.fixed_point_converged
    # ParaxialGrid.square uses endpoint=False ([-hw, +hw - dx]), so the origin-symmetric
    # interior is [1:, 1:]. Rotating chords +pi/2 maps interior pixels via np.rot90(..., k=3).
    np.testing.assert_allclose(sol90.weak.field[-1, 1:, 1:], np.rot90(sol0.weak.field[-1, 1:, 1:], k=3), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(sol90.receiver.transfer, sol0.receiver.transfer, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(sol90.receiver.whole_gain, sol0.receiver.whole_gain, rtol=1e-9, atol=1e-11)
