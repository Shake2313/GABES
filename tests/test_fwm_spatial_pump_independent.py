"""Independent checker oracle tests for Node D (gabes.fwm_spatial_pump).

All reference solutions are derived in closed form in this test without calling
the module's propagation helpers.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from gabes import paraxial
from gabes.fwm_spatial_contracts import Beam, Cell, Setup
from gabes.fwm_spatial_pump import _propagate_planes, propagate_pump


def _analytic_gaussian(grid, *, power_w, waist_m, z_rel_m, wavelength_m):
    k = 2.0 * math.pi / wavelength_m
    z_r = math.pi * waist_m * waist_m / wavelength_m
    w_z = waist_m * math.hypot(1.0, z_rel_m / z_r)
    inv_r = z_rel_m / (z_rel_m * z_rel_m + z_r * z_r)
    gouy = math.atan2(z_rel_m, z_r)
    r2 = grid.y_m[:, None] ** 2 + grid.x_m[None, :] ** 2
    amp0 = math.sqrt(2.0 * power_w / (math.pi * w_z * w_z))
    return amp0 * np.exp((-1.0 / (w_z * w_z) + 0.5j * k * inv_r) * r2 - 1j * gouy)


def _setup(length_m=0.10, angle_rad=0.0):
    return Setup(
        temperature_k=380.15,
        detuning_rad_s=2.0 * math.pi * 0.9e9,
        delta_rad_s=2.0 * math.pi * 8.0e6,
        pump_power_w=0.6,
        seed_power_w=8e-6,
        cell=Cell(length_m=length_m, radius_m=0.01),
        pump=Beam(530e-6, 0.0, 0.0),
        probe=Beam(330e-6, 0.0, 0.0, angle_rad=angle_rad),
        conjugate=Beam(330e-6, 0.0, 0.0, angle_rad=-angle_rad),
    )


def test_independent_vacuum_gaussian_matches_closed_form():
    length_m = 0.10
    s = _setup(length_m=length_m)
    wl = float(s.wavelengths_m[0])
    grid = paraxial.ParaxialGrid.square(2.4e-3, 128)
    z = np.linspace(0.0, length_m, 11)
    a0 = _analytic_gaussian(grid, power_w=0.6, waist_m=330e-6, z_rel_m=0.0, wavelength_m=wl)
    stack = propagate_pump(s, grid, z, a0, boundary_tolerance=1e-4)

    for idx, zi in enumerate(z):
        ref = _analytic_gaussian(grid, power_w=0.6, waist_m=330e-6, z_rel_m=float(zi), wavelength_m=wl)
        rel = float(np.linalg.norm(stack.field[idx] - ref) / np.linalg.norm(ref))
        assert rel < 1e-6, f"z={zi}: rel={rel:.3e}"
    assert float(np.max(np.abs(stack.power_balance_error_w))) <= 1e-10 * 0.6
    assert np.allclose(stack.material_power_change_w, 0.0, atol=1e-15)


@pytest.mark.parametrize("chi_const", [2e-6 + 5e-7j, -1.5e-6 - 4e-7j, 3e-6 + 0j])
def test_independent_constant_chi_matches_exact_exponential(chi_const):
    length_m = 0.02
    s = _setup(length_m=length_m)
    wl = float(s.wavelengths_m[0])
    k = 2.0 * math.pi / wl
    grid = paraxial.ParaxialGrid.square(1.5e-3, 32)
    z = np.linspace(0.0, length_m, 21)
    a0 = np.full(grid.shape, math.sqrt(100.0), dtype=complex)  # uniform plane wave, 100 W/m^2

    stack = propagate_pump(
        s, grid, z, a0,
        susceptibility=lambda intensity: chi_const,
        boundary_tolerance=None,
    )
    expected = a0 * np.exp(0.5j * k * chi_const * length_m)
    rel = float(np.linalg.norm(stack.field[-1] - expected) / np.linalg.norm(expected))
    assert rel < 1e-6

    p0 = float(stack.power_w[0])
    expected_mat = p0 * (math.exp(-k * chi_const.imag * length_m) - 1.0)
    assert float(stack.material_power_change_w) == pytest.approx(expected_mat, rel=1e-6, abs=1e-12)
    assert abs(float(stack.power_balance_error_w)) <= 1e-3 * p0


def test_independent_dark_entrance_source_and_walkoff_conjugate_sign():
    length_m = 0.012
    s = _setup(length_m=length_m, angle_rad=math.radians(0.45))
    wl_s, wl_c = float(s.wavelengths_m[1]), float(s.wavelengths_m[2])
    grid = paraxial.ParaxialGrid.square(2.4e-3, 128)
    z = np.linspace(0.0, length_m, 9)

    # Dark entrance with uniform additive source_per_m on pump
    s0 = 3.0 + 4.0j
    src = np.full((len(z) - 1,) + grid.shape, s0, dtype=complex)
    dark_stack = propagate_pump(
        s, grid, z, np.zeros(grid.shape, dtype=complex),
        source_per_m=src, boundary_tolerance=None,
    )
    expected_exit = np.full(grid.shape, s0 * length_m, dtype=complex)
    np.testing.assert_allclose(dark_stack.field[-1], expected_exit, rtol=1e-12, atol=1e-12)
    expected_pow = abs(s0 * length_m) ** 2 * grid.shape[0] * grid.shape[1] * grid.pixel_area_m2
    assert float(dark_stack.power_w[-1]) == pytest.approx(expected_pow, rel=1e-12)
    assert float(dark_stack.material_power_change_w) == pytest.approx(expected_pow, rel=1e-12)

    # Weak channel: conjugate row reverses diffraction phase while preserving +tan(theta) walk-off
    a_probe = _analytic_gaussian(grid, power_w=1.0, waist_m=300e-6, z_rel_m=0.0, wavelength_m=wl_s)
    a_conj_in = _analytic_gaussian(grid, power_w=1.0, waist_m=300e-6, z_rel_m=0.0, wavelength_m=wl_c)
    entrance = np.zeros(grid.shape + (2, 2), dtype=complex)
    entrance[..., 0, 0] = a_probe
    entrance[..., 1, 1] = a_conj_in
    wstack = _propagate_planes(
        s, grid, z, entrance,
        weak=True, source_per_m=None, susceptibility=None, boundary_tolerance=1e-4,
    )
    dx_s = length_m * math.tan(s.probe.angle_rad)
    dx_c = length_m * math.tan(s.conjugate.angle_rad)
    xs_mean = float(np.sum(np.abs(wstack.field[-1, ..., 0, 0]) ** 2 * grid.x_m[None, :]) / np.sum(np.abs(wstack.field[-1, ..., 0, 0]) ** 2))
    xc_mean = float(np.sum(np.abs(wstack.field[-1, ..., 1, 1]) ** 2 * grid.x_m[None, :]) / np.sum(np.abs(wstack.field[-1, ..., 1, 1]) ** 2))
    assert xs_mean == pytest.approx(dx_s, abs=1e-6)
    assert xc_mean == pytest.approx(dx_c, abs=1e-6)

    # Reversed diffraction check: conjugate field equals conjugated forward Gaussian shifted by dx_c
    r2_c = grid.y_m[:, None] ** 2 + (grid.x_m[None, :] - dx_c) ** 2
    k_c = 2.0 * math.pi / wl_c
    z_rc = math.pi * (300e-6) ** 2 / wl_c
    w_zc = 300e-6 * math.hypot(1.0, length_m / z_rc)
    inv_rc = length_m / (length_m * length_m + z_rc * z_rc)
    gouy_c = math.atan2(length_m, z_rc)
    ref_conj = np.conj(
        math.sqrt(2.0 / (math.pi * w_zc * w_zc))
        * np.exp((-1.0 / (w_zc * w_zc) + 0.5j * k_c * inv_rc) * r2_c - 1j * gouy_c)
    )
    rel_c = float(np.linalg.norm(wstack.field[-1, ..., 1, 1] - ref_conj) / np.linalg.norm(ref_conj))
    assert rel_c < 1e-4


def test_independent_rejects_bad_and_conflicting_inputs():
    s = _setup(length_m=0.01)
    grid = paraxial.ParaxialGrid.square(1.5e-3, 16)
    z = np.linspace(0.0, 0.01, 5)
    a0 = np.ones(grid.shape, dtype=complex)
    src = np.zeros((4,) + grid.shape, dtype=complex)
    with pytest.raises(ValueError):
        propagate_pump(s, grid, z, a0, source_per_m=src, susceptibility=lambda i: 0.0)
    with pytest.raises(ValueError):
        propagate_pump(s, grid, np.array([0.0, 0.002, 0.01]), a0)
    with pytest.raises(ValueError):
        a_bad = a0.copy()
        a_bad[0, 0] = np.nan
        propagate_pump(s, grid, z, a_bad)
