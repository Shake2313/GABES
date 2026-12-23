"""Independent checker oracle tests for Node G (gabes.fwm_spatial_modes).

Uses closed-form analytic Gaussian/Hermite-Gaussian modes and direct Riemann
sums without calling the module's helper functions as its own oracle.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from gabes import paraxial
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_modes import incident_modes, project, propagate_weak, readout


def _analytic_mode(grid, waist_m, z_rel_m, wavelength_m, x_center_m=0.0):
    k = 2.0 * math.pi / wavelength_m
    z_r = math.pi * waist_m * waist_m / wavelength_m
    w_z = waist_m * math.hypot(1.0, z_rel_m / z_r)
    inv_r = z_rel_m / (z_rel_m * z_rel_m + z_r * z_r)
    gouy = math.atan2(z_rel_m, z_r)
    r2 = grid.y_m[:, None] ** 2 + (grid.x_m[None, :] - x_center_m) ** 2
    amp0 = math.sqrt(2.0 / (math.pi * w_z * w_z))
    return amp0 * np.exp((-1.0 / (w_z * w_z) + 0.5j * k * inv_r) * r2 - 1j * gouy)


@pytest.mark.parametrize("label,half_w,n_pts", [("Sim", 0.0027, 64), ("P", 0.0048, 96)])
def test_independent_vacuum_identity_and_whole_ge_modal(label, half_w, n_pts):
    s = comparison_setup(label, radius_m=0.01)
    grid = paraxial.ParaxialGrid.square(half_w, n_pts)
    z = np.linspace(0.0, s.cell.length_m, 9)
    entrance = incident_modes(s, grid)
    stack = propagate_weak(s, grid, z, entrance, boundary_tolerance=1e-4)
    rec = readout(s, grid, stack.field[-1])

    assert float(np.max(np.abs(rec.transfer - np.eye(2)))) < 1e-6
    np.testing.assert_allclose(rec.whole_gain, np.eye(2), atol=1e-6)
    np.testing.assert_allclose(rec.modal_gain, np.eye(2), atol=1e-6)
    assert np.all(rec.whole_gain - rec.modal_gain >= -LIMITS.mode)


def test_independent_gauge_covariance_and_orthogonal_hg10_mode():
    s = comparison_setup("Sim", radius_m=0.01)
    _, wl_s, wl_c = s.wavelengths_m
    grid = paraxial.ParaxialGrid.square(0.0027, 64)
    z_m = s.cell.length_m
    dx_s = (z_m - s.probe.crossing_z_m) * math.tan(s.probe.angle_rad)
    dx_c = (z_m - s.conjugate.crossing_z_m) * math.tan(s.conjugate.angle_rad)
    u_s = _analytic_mode(grid, s.probe.waist_m, z_m - s.probe.focus_z_m, float(wl_s), dx_s)
    u_c = _analytic_mode(grid, s.conjugate.waist_m, z_m - s.conjugate.focus_z_m, float(wl_c), dx_c)
    modes = np.stack((u_s, u_c), axis=-1)

    z = np.linspace(0.0, z_m, 9)
    entrance = incident_modes(s, grid)
    stack = propagate_weak(s, grid, z, entrance, boundary_tolerance=1e-4)
    base = project(stack.field[-1], modes, grid)

    # Gauge rotation: u_s -> e^{i phi_s} u_s, u_c -> e^{i phi_c} u_c
    # Row 0 (probe) multiplies by e^{-i phi_s}; Row 1 (conjugate*) multiplies by e^{+i phi_c}.
    phi_s, phi_c = 0.73, -1.19
    rot_modes = np.stack((np.exp(1j * phi_s) * u_s, np.exp(1j * phi_c) * u_c), axis=-1)
    rotated = project(stack.field[-1], rot_modes, grid)
    expected_t = np.diag([np.exp(-1j * phi_s), np.exp(1j * phi_c)]) @ base.transfer
    np.testing.assert_allclose(rotated.transfer, expected_t, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rotated.whole_gain, base.whole_gain, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rotated.modal_gain, base.modal_gain, rtol=1e-12, atol=1e-12)

    # Orthogonal HG10 mode on the exit plane: modal == 0, whole == 1 (strictly whole > modal)
    hg_s = u_s * (2.0 * (grid.x_m[None, :] - dx_s) / s.probe.waist_m)
    hg_c = u_c * (2.0 * grid.y_m[:, None] / s.conjugate.waist_m)
    hg_s = hg_s / math.sqrt(float(np.sum(np.abs(hg_s) ** 2)) * grid.pixel_area_m2)
    hg_c = hg_c / math.sqrt(float(np.sum(np.abs(hg_c) ** 2)) * grid.pixel_area_m2)
    ortho = project(stack.field[-1], np.stack((hg_s, hg_c), axis=-1), grid)
    np.testing.assert_allclose(ortho.modal_gain, 0.0, atol=1e-10)
    np.testing.assert_allclose(ortho.whole_gain, np.eye(2), atol=1e-6)
    assert np.all(np.diag(ortho.whole_gain) - np.diag(ortho.modal_gain) > 0.99)


def test_independent_pair_phase_cancellation_and_cross_source_collection():
    s = comparison_setup("Sim", radius_m=0.01)
    _, wl_s, wl_c = s.wavelengths_m
    grid = paraxial.ParaxialGrid.square(0.0027, 64)
    z_m = s.cell.length_m
    z = np.linspace(0.0, z_m, 9)
    dz = z_m / (len(z) - 1)
    dx_s = (z_m - s.probe.crossing_z_m) * math.tan(s.probe.angle_rad)
    dx_c = (z_m - s.conjugate.crossing_z_m) * math.tan(s.conjugate.angle_rad)
    u_s_out = _analytic_mode(grid, s.probe.waist_m, z_m - s.probe.focus_z_m, float(wl_s), dx_s)
    u_c_out = _analytic_mode(grid, s.conjugate.waist_m, z_m - s.conjugate.focus_z_m, float(wl_c), dx_c)

    # Constant weak source along the conjugate* vacuum envelope driving probe row s <- c*
    g_cross = 12.0 * np.exp(1j * 0.4)
    src = np.zeros((len(z) - 1,) + grid.shape + (2, 2), dtype=complex)
    for idx in range(len(z) - 1):
        zm = 0.5 * (z[idx] + z[idx + 1])
        dxm = (zm - s.probe.crossing_z_m) * math.tan(s.probe.angle_rad)
        um = _analytic_mode(grid, s.probe.waist_m, zm - s.probe.focus_z_m, float(wl_s), dxm)
        src[idx, ..., 0, 1] = g_cross * um

    stack = propagate_weak(
        s, grid, z, np.zeros(grid.shape + (2, 2), dtype=complex),
        source_per_m=src, boundary_tolerance=None,
    )
    rec = project(stack.field[-1], np.stack((u_s_out, u_c_out), axis=-1), grid)
    assert rec.transfer[0, 1] == pytest.approx(g_cross * z_m, rel=1e-4)
    assert rec.whole_gain[0, 1] >= rec.modal_gain[0, 1] - LIMITS.mode
    assert np.allclose(rec.transfer[1, 0], 0.0, atol=1e-12)

    # Pair-phase cancellation: common phase phi cancels in s * c (i.e., u_s * (u_c*)*)
    phi = 1.234
    base_in = incident_modes(s, grid)
    shifted_in = base_in.copy()
    shifted_in[..., 0, 0] *= np.exp(1j * phi)
    shifted_in[..., 1, 1] *= np.exp(-1j * phi)
    st_shifted = propagate_weak(s, grid, z, shifted_in, boundary_tolerance=1e-4)
    r_shifted = readout(s, grid, st_shifted.field[-1])
    assert r_shifted.transfer[0, 0] * r_shifted.transfer[1, 1] == pytest.approx(1.0 + 0.0j, abs=1e-6)


def test_independent_rejects_unnormalized_and_bad_modes():
    s = comparison_setup("Sim", radius_m=0.01)
    grid = paraxial.ParaxialGrid.square(0.0027, 32)
    z_m = s.cell.length_m
    dx_s = (z_m - s.probe.crossing_z_m) * math.tan(s.probe.angle_rad)
    dx_c = (z_m - s.conjugate.crossing_z_m) * math.tan(s.conjugate.angle_rad)
    _, wl_s, wl_c = s.wavelengths_m
    u_s = _analytic_mode(grid, s.probe.waist_m, z_m - s.probe.focus_z_m, float(wl_s), dx_s)
    u_c = _analytic_mode(grid, s.conjugate.waist_m, z_m - s.conjugate.focus_z_m, float(wl_c), dx_c)
    good_exit = np.zeros(grid.shape + (2, 2), dtype=complex)
    good_exit[..., 0, 0] = u_s
    good_exit[..., 1, 1] = u_c.conj()

    # Scaled mode must be rejected (no silent normalization)
    with pytest.raises(ValueError):
        project(good_exit, np.stack((1.05 * u_s, u_c), axis=-1), grid)

    # Wrong shape / NaN exit field rejected
    with pytest.raises(ValueError):
        project(good_exit, np.zeros(grid.shape + (3,), dtype=complex), grid)
    bad_exit = good_exit.copy()
    bad_exit[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        project(bad_exit, np.stack((u_s, u_c), axis=-1), grid)
