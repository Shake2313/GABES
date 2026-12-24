"""Blind independent tests for Controls(pump_map="radial", radial_order=8).

Written solely from the public GABES spatial interface (base a6204ad / b7bc9a9)
and paraxial Maxwell physics, without reading the implementation.

Mutation targets are documented in each test docstring.
Every test runs single-process in well under 20 s.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_contracts import Beam, Cell, Path as Chord, Setup, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modes import project
from gabes.fwm_spatial_pump import propagate_pump
from gabes.paraxial import ParaxialGrid


# Frozen byte-identical hashes captured from base a6204ad (= public main b7bc9a9)
# for the deterministic modal regression test below.
_MODAL_PUMP_SHA256 = "4333202e507cbf532585d168a76788a16f3883bc5ce42da0e1f0905e9cb20a72"
_MODAL_WEAK_SHA256 = "1b65a0aa254ed6003494dee3b1e748e32e9732a70b2190d5f66f8725987d4a48"
_MODAL_EXIT_POWER_W = 0.9225319955702318

# Fine split-step (n_z=128) reference constants on 96x96, half_width=4.5 mm,
# L=12 mm, w_p=950 um (converged to <1.2e-8 vs n_z=64).
_FINE_REF = {
    4.0: {"i_axis": 1.00611461, "i_pk": 1.02740622},
    0.0: {"i_axis": 0.98080437, "i_pk": 1.00000000},
    -4.0: {"i_axis": 0.95628839, "i_pk": 0.97355986},
}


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


def _lens_setup(*, radius_m: float = 4.5e-3, pump_offset: tuple[float, float] = (0.0, 0.0),
                pump_angle: float = 0.0) -> Setup:
    length_m = 0.012
    mid = 0.5 * length_m
    return Setup(
        temperature_k=362.15,
        detuning_rad_s=-2.0 * math.pi * 1.04858e9,
        delta_rad_s=-2.0 * math.pi * 16.0e6,
        pump_power_w=1.0,
        seed_power_w=8.0e-6,
        cell=Cell(length_m, radius_m),
        pump=Beam(950.0e-6, mid, mid, offset_xy_m=pump_offset, angle_rad=pump_angle),
        probe=Beam(300.0e-6, mid, mid, angle_rad=math.radians(0.45)),
        conjugate=Beam(300.0e-6, mid, mid, angle_rad=-math.radians(0.45)),
    )


def _polar_axial_group(cell: Cell, *, n_r: int = 24, n_phi: int = 8, v_z: float = 200.0) -> _Group:
    """Deterministic polar Gauss-Legendre axial chords covering r in [0, cell.radius_m]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_r)
    # Map [-1, 1] -> [0, R] with exact radial measure 2 r dr / R^2.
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


def _fine_split_step_reference(setup: Setup, grid: ParaxialGrid, phi_peak: float, n_z: int = 128):
    """Independent FFT split-step reference for a pure Gaussian phase sheet."""
    length_m = setup.cell.length_m
    w_p = setup.pump.waist_m
    k0 = 2.0 * math.pi / setup.wavelengths_m[0]
    chi0 = 2.0 * phi_peak / (k0 * length_m)
    dx = grid.x_m[1] - grid.x_m[0]
    dy = grid.y_m[1] - grid.y_m[0]
    r2 = grid.x_m[None, :] ** 2 + grid.y_m[:, None] ** 2
    chi_map = chi0 * np.exp(-2.0 * r2 / (w_p * w_p))
    dz = length_m / n_z
    kx = 2.0 * math.pi * np.fft.fftfreq(grid.shape[1], d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(grid.shape[0], d=dy)
    half_phase = np.exp(-0.25j * (kx[None, :] ** 2 + ky[:, None] ** 2) * dz / k0)
    mat = np.exp(0.5j * k0 * dz * chi_map)

    a = beam_field(setup.pump, grid, 0.0, setup.wavelengths_m[0], setup.pump_power_w).copy()
    i0_pk = float(np.max(np.abs(a) ** 2))
    p_in = float(np.sum(np.abs(a) ** 2) * grid.pixel_area_m2)
    for _ in range(n_z):
        a = np.fft.ifft2(np.fft.fft2(a) * half_phase)
        a = a * mat
        a = np.fft.ifft2(np.fft.fft2(a) * half_phase)
    p_out = float(np.sum(np.abs(a) ** 2) * grid.pixel_area_m2)
    my, mx = grid.shape[0] // 2, grid.shape[1] // 2
    i_axis = float(np.mean(np.abs(a[my - 1:my + 1, mx - 1:mx + 1]) ** 2))
    return i_axis / i0_pk, float(np.max(np.abs(a) ** 2)) / i0_pk, p_out / p_in - 1.0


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


def _solve_pump_only(setup: Setup, grid: ParaxialGrid, z: np.ndarray, group: _Group,
                     controls: Controls, response):
    """Run _solve with trivial uniform receiver when only pump fields are tested."""
    area = grid.pixel_area_m2 * grid.x_m.size * grid.y_m.size
    pump_in = beam_field(setup.pump, grid, 0.0, setup.wavelengths_m[0], setup.pump_power_w)
    modes = np.full(grid.shape + (2,), area ** -0.5)
    weak_in = modes[..., None] * np.eye(2)
    return _solve(
        setup,
        grid,
        z,
        (group,),
        controls,
        response=response,
        entrance=(pump_in, weak_in),
        receiver=lambda _s, g, w: project(w, modes, g),
    )


def test_controls_radial_defaults_and_validation():
    """Mutation caught: accidentally flipping default pump_map to 'radial' or skipping input validation."""
    default = Controls(steps=4)
    assert default.pump_map == "modal"
    radial = Controls(steps=4, pump_map="radial", radial_order=8)
    assert radial.pump_map == "radial"
    assert radial.radial_order == 8
    with pytest.raises(ValueError):
        Controls(steps=4, pump_map="unknown")
    for bad_order in (-1, True, False):
        with pytest.raises(ValueError):
            Controls(steps=4, pump_map="radial", radial_order=bad_order)


@pytest.mark.parametrize("phi_peak", [4.0, -4.0])
def test_gaussian_phase_lens_matches_fine_split_step_and_conserves_power(phi_peak):
    """Mutations caught:
    - Order-2/modal non-unitary phase truncation (spurious +63% focusing for both signs).
    - Missing factor of 2 in exp(i k chi dz / 2) or wrong sign of phase dispersion.
    - Non-unitary additive phase update violating exit power conservation (tol 1e-12).
    """
    # The last pixel edge is half a pixel inside +half_width; chords must stay inside it.
    setup = _lens_setup(radius_m=4.4e-3)
    grid = ParaxialGrid.square(4.5e-3, 96)
    z = np.linspace(0.0, setup.cell.length_m, 9)  # n_z = 8
    group = _polar_axial_group(setup.cell, n_r=24, n_phi=8)
    w_p = setup.pump.waist_m
    k0 = 2.0 * math.pi / setup.wavelengths_m[0]
    chi0 = 2.0 * phi_peak / (k0 * setup.cell.length_m)

    def lens_response(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        r = path.at(t)
        chi = chi0 * np.exp(-2.0 * (r[:, 0] ** 2 + r[:, 1] ** 2) / (w_p * w_p))
        w_src = None if weak is None else np.zeros_like(weak)
        return Sources(chi * pump, w_src, _zero_diag(len(t) - 1))

    # Cross-check embedded reference constants against live independent split-step
    i_axis_ref, i_pk_ref, dp_ref = _fine_split_step_reference(setup, grid, phi_peak, n_z=128)
    assert abs(i_axis_ref - _FINE_REF[phi_peak]["i_axis"]) < 1e-6
    assert abs(i_pk_ref - _FINE_REF[phi_peak]["i_pk"]) < 1e-6
    assert abs(dp_ref) < 1e-12

    pump_in = beam_field(setup.pump, grid, 0.0, setup.wavelengths_m[0], setup.pump_power_w)
    i0_pk = float(np.max(np.abs(pump_in) ** 2))
    p_in = float(np.sum(np.abs(pump_in) ** 2) * grid.pixel_area_m2)

    controls = Controls(steps=16, pump_map="radial", radial_order=8, boundary_tolerance=None)
    sol = _solve_pump_only(setup, grid, z, group, controls, lens_response)
    assert sol.fixed_point_converged

    exit_field = sol.pump.field[-1]
    my, mx = grid.shape[0] // 2, grid.shape[1] // 2
    i_axis = float(np.mean(np.abs(exit_field[my - 1:my + 1, mx - 1:mx + 1]) ** 2)) / i0_pk
    i_pk = float(np.max(np.abs(exit_field) ** 2)) / i0_pk
    p_out = float(sol.pump.power_w[-1])

    assert abs(i_axis / i_axis_ref - 1.0) < 0.005
    assert abs(i_pk / i_pk_ref - 1.0) < 0.005
    assert abs(p_out / p_in - 1.0) < 1e-12
    # Explicit sign-reversal check against the vacuum intensity ratio (0.98080437)
    vac_axis = _FINE_REF[0.0]["i_axis"]
    if phi_peak > 0:
        assert i_axis > vac_axis
        assert i_pk > 1.01
    else:
        assert i_axis < vac_axis
        assert i_pk < 0.99


def test_vacuum_limit_zero_source():
    """Mutations caught: nonzero radial ridge/bias when source is zero, or dark-wing division by zero."""
    setup = _lens_setup(radius_m=4.4e-3)
    grid = ParaxialGrid.square(4.5e-3, 64)
    z = np.linspace(0.0, setup.cell.length_m, 9)
    group = _polar_axial_group(setup.cell, n_r=12, n_phi=4)

    def zero_response(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        w_src = None if weak is None else np.zeros_like(weak)
        return Sources(np.zeros(len(t), complex), w_src, _zero_diag(len(t) - 1))

    pump_in = beam_field(setup.pump, grid, 0.0, setup.wavelengths_m[0], setup.pump_power_w)
    vac = propagate_pump(setup, grid, z, pump_in, boundary_tolerance=None)
    controls = Controls(steps=8, pump_map="radial", radial_order=8, boundary_tolerance=None)
    sol = _solve_pump_only(setup, grid, z, group, controls, zero_response)
    assert sol.fixed_point_converged
    np.testing.assert_allclose(sol.pump.field, vac.field, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sol.pump.power_w, vac.power_w, rtol=1e-12, atol=1e-12)


def test_weak_uniform_pump_constant_linear_susceptibility():
    """Mutations caught: wrong sign of Re(chi) phase shift, wrong sign of Im(chi) absorption,
    or missing factor of 1/2 in exp(i k chi L / 2) for a uniform linear medium.

    The medium ends at the glass, so the light must too: a Gaussian pump inside a
    4.4 mm cell instead of a plane wave that fills a periodic window.
    """
    setup = _lens_setup(radius_m=4.4e-3)
    grid = ParaxialGrid.square(4.5e-3, 64)
    z = np.linspace(0.0, setup.cell.length_m, 9)
    k0 = 2.0 * math.pi / setup.wavelengths_m[0]
    chi = -1.0e-6 + 5.0e-6j  # negative dispersion + positive absorption
    factor = np.exp(0.5j * k0 * chi * setup.cell.length_m)
    group = _polar_axial_group(setup.cell, n_r=24, n_phi=4)

    def linear_response(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        w_src = None if weak is None else np.zeros_like(weak)
        return Sources(chi * pump, w_src, _zero_diag(len(t) - 1))

    pump_in = beam_field(setup.pump, grid, 0.0, setup.wavelengths_m[0], setup.pump_power_w)
    vac = propagate_pump(setup, grid, z, pump_in, boundary_tolerance=None)
    controls = Controls(steps=8, pump_map="radial", radial_order=8, boundary_tolerance=None)
    sol = _solve_pump_only(setup, grid, z, group, controls, linear_response)
    assert sol.fixed_point_converged
    expected = vac.field[-1] * factor
    assert np.linalg.norm(sol.pump.field[-1] - expected) <= 1e-6 * np.linalg.norm(expected)
    assert abs(sol.pump.power_w[-1] / (vac.power_w[-1] * abs(factor)**2) - 1) <= 1e-6


@pytest.mark.parametrize("offset", [(50.0e-6, 0.0), (0.0, -50.0e-6)])
def test_rejects_displaced_pump_for_radial_map(offset):
    """Mutation caught: silently assuming SO(2) axisymmetry around z=0 when pump axis is displaced."""
    setup = _lens_setup(radius_m=2.0e-3, pump_offset=offset)
    grid = ParaxialGrid.square(2.5e-3, 32)
    z = np.linspace(0.0, setup.cell.length_m, 5)
    group = _polar_axial_group(setup.cell, n_r=6, n_phi=4)

    def zero_response(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        w_src = None if weak is None else np.zeros_like(weak)
        return Sources(np.zeros(len(t), complex), w_src, _zero_diag(len(t) - 1))

    controls = Controls(steps=4, pump_map="radial", radial_order=8, boundary_tolerance=None)
    with pytest.raises(ValueError):
        _solve_pump_only(setup, grid, z, group, controls, zero_response)


def test_rejects_tilted_pump():
    """Mutation caught: permitting nonzero pump angle_rad in Setup or radial pump propagation."""
    with pytest.raises(ValueError):
        _lens_setup(radius_m=2.0e-3, pump_angle=math.radians(0.2))


def test_azimuthal_rotation_invariance_about_pump_axis():
    """Mutations caught: non-axisymmetric x/y indexing bug, x<->y transpose, or residual m!=0 mode leak."""
    setup = _lens_setup(radius_m=3.5e-3)
    grid = ParaxialGrid.square(4.5e-3, 64)
    z = np.linspace(0.0, setup.cell.length_m, 9)
    w_p = setup.pump.waist_m
    k0 = 2.0 * math.pi / setup.wavelengths_m[0]
    chi0 = 2.0 * 2.5 / (k0 * setup.cell.length_m)

    # Deliberately asymmetric chord ensemble (one quadrant weighted, nonzero vx, vy)
    rng = np.random.default_rng(20261224)
    base_paths = []
    for _ in range(48):
        r0 = float(rng.uniform(0.0, 1.5e-3))
        phi0 = float(rng.uniform(0.0, 0.7))  # skewed into one narrow wedge!
        vx = float(rng.uniform(-15.0, 15.0))
        vy = float(rng.uniform(-15.0, 15.0))
        vz = 220.0
        base_paths.append(Chord((r0 * math.cos(phi0), r0 * math.sin(phi0), 0.0),
                                (vx, vy, vz), setup.cell.length_m / vz, 1.0 / 48.0))
    group0 = _Group(tuple(base_paths), setup.cell.radius_m, (0.0, 0.0), setup.cell.volume_m3, None)
    # Exact 90-degree rotation maps Cartesian grid pixels identically onto themselves
    group90 = _Group(tuple(_rotate_chord(p, 0.5 * math.pi) for p in base_paths),
                     setup.cell.radius_m, (0.0, 0.0), setup.cell.volume_m3, None)
    # Arbitrary random angle tests full SO(2) invariance within grid bilinear sampling accuracy
    rand_angle = float(rng.uniform(0.3, 2.0 * math.pi - 0.3))
    group_rand = _Group(tuple(_rotate_chord(p, rand_angle) for p in base_paths),
                        setup.cell.radius_m, (0.0, 0.0), setup.cell.volume_m3, None)

    def radial_kerr(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        r = path.at(t)
        prof = np.exp(-2.0 * (r[:, 0] ** 2 + r[:, 1] ** 2) / (w_p * w_p))
        w_src = None if weak is None else np.zeros_like(weak)
        return Sources((chi0 + 1.0e-6j) * prof * pump, w_src, _zero_diag(len(t) - 1))

    controls = Controls(steps=8, pump_map="radial", radial_order=8, boundary_tolerance=None)
    sol0 = _solve_pump_only(setup, grid, z, group0, controls, radial_kerr)
    sol90 = _solve_pump_only(setup, grid, z, group90, controls, radial_kerr)
    sol_rand = _solve_pump_only(setup, grid, z, group_rand, controls, radial_kerr)
    assert sol0.fixed_point_converged and sol90.fixed_point_converged and sol_rand.fixed_point_converged

    # The grid omits its +half_width edge, so a quarter turn maps only the interior onto itself.
    peak = abs(sol0.pump.field[-1]).max()
    inner = sol0.pump.field[-1][1:, 1:]
    assert abs(inner - np.rot90(inner)).max() <= 1e-10 * peak
    # Exact 90-degree chord rotation leaves output field unchanged to tight tolerance
    assert abs(sol90.pump.field[-1] - sol0.pump.field[-1]).max() <= 1e-9 * peak
    # Arbitrary chord rotation leaves output unchanged within grid-sampling tolerance
    rel_diff = float(np.linalg.norm(sol_rand.pump.field[-1] - sol0.pump.field[-1])
                     / np.linalg.norm(sol0.pump.field[-1]))
    assert rel_diff < 5e-3


def test_modal_default_byte_identical_to_a6204ad():
    """Mutation caught: any behavioral drift in the default pump_map='modal' path vs base a6204ad."""
    s_base = comparison_setup("P", radius_m=2.0e-3)
    g_base = ParaxialGrid.square(3.5e-3, 64)
    z_base = np.linspace(0.0, s_base.cell.length_m, 5)
    xs = np.linspace(-1.0e-3, 1.0e-3, 4)
    paths = tuple(
        Chord((float(x), float(y), 0.0), (0.0, 0.0, 200.0), s_base.cell.length_m / 200.0, 1.0 / 16.0)
        for x in xs for y in xs
    )
    group = _Group(paths, 2.0e-3, (0.0, 0.0), s_base.cell.volume_m3, None)
    w_p = s_base.pump.waist_m
    k0 = 2.0 * math.pi / s_base.wavelengths_m[0]
    chi_nl = (2.0 * 0.5 / (k0 * s_base.cell.length_m)) + 1.0e-6j

    def syn_resp(_setup, path, t, pump, weak=None, *, phase_z_m=None, stage_samples=None):
        r = path.at(t)
        prof = np.exp(-2.0 * (r[:, 0] ** 2 + r[:, 1] ** 2) / (w_p * w_p))
        p_src = chi_nl * prof * pump
        w_src = None if weak is None else (1.0e-6 * prof[:, None, None] * weak)
        return Sources(p_src, w_src, _zero_diag(len(t) - 1))

    controls = Controls(steps=8, mode_order=2)
    assert controls.pump_map == "modal"
    sol = _solve(s_base, g_base, z_base, (group,), controls, response=syn_resp)
    assert sol.fixed_point_converged
    p_hash = hashlib.sha256(np.ascontiguousarray(sol.pump.field).tobytes()).hexdigest()
    w_hash = hashlib.sha256(np.ascontiguousarray(sol.weak.field).tobytes()).hexdigest()
    assert p_hash == _MODAL_PUMP_SHA256
    assert w_hash == _MODAL_WEAK_SHA256
    assert float(sol.pump.power_w[-1]) == _MODAL_EXIT_POWER_W
