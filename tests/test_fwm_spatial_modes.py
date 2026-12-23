"""Spatial weak-field controls with analytic optical modes and material work."""

from dataclasses import replace

import numpy as np
import pytest

from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_contracts import Beam, LIMITS, comparison_setup
from gabes.fwm_spatial_modes import incident_modes, project, propagate_weak, readout
from gabes.paraxial import ParaxialGrid


SIM = comparison_setup("Sim", radius_m=.006)


def _plane_grid():
    grid = ParaxialGrid.square(.5e-3, 16)
    u = np.ones(grid.shape + (2,), complex)/np.sqrt(grid.pixel_area_m2*np.prod(grid.shape))
    return grid, u


@pytest.mark.parametrize("setup", [
    SIM, comparison_setup("P", radius_m=.006),
    replace(SIM, probe=Beam(95e-6, .004, .008, (23e-6, 31e-6), .012),
            conjugate=Beam(80e-6, .009, .005, (32e-6, -16e-6), -.009)),
])
def test_vacuum_gouy_curvature_and_walkoff_in_both_arms(setup):
    grid = ParaxialGrid.square(1.65e-3, 128)
    z = np.linspace(0., setup.cell.length_m, 5)
    incident = incident_modes(setup, grid)
    out = propagate_weak(setup, grid, z, incident)
    _, ls, lc = setup.wavelengths_m
    for index, position in enumerate(z):
        s = beam_field(setup.probe, grid, position, ls)
        c = beam_field(setup.conjugate, grid, position, lc)
        for j, expected in enumerate((s, c.conj())):
            error = np.linalg.norm(out.field[index, :, :, j, j]-expected)
            assert error/np.linalg.norm(expected) < LIMITS.mode
    np.testing.assert_allclose(out.power_w, np.tile(np.eye(2), (len(z), 1, 1)), atol=LIMITS.mode)
    assert not np.any(out.material_power_density_change_w_m2)
    assert np.max(abs(out.power_balance_error_w)) < LIMITS.mode
    receiver = readout(setup, grid, out.field[-1])
    for matrix in (receiver.transfer, receiver.whole_gain, receiver.modal_gain):
        np.testing.assert_allclose(matrix, np.eye(2), atol=LIMITS.mode, rtol=0)


def test_gaussian_shifted_collection_and_orthogonal_output():
    grid = ParaxialGrid.square(.001, 80)
    w, d = .00015, .00010
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    u = np.sqrt(2/np.pi)/w*np.exp(-(x*x+y*y)/w**2)
    displaced = np.sqrt(2/np.pi)/w*np.exp(-((x-d)**2+y*y)/w**2)
    odd = 2*y/w*u
    exit_field = np.empty(grid.shape+(2, 2), complex)
    exit_field[..., 0, 0], exit_field[..., 0, 1] = 1j*displaced, odd
    exit_field[..., 1, 0], exit_field[..., 1, 1] = odd, -1j*u
    rec = project(exit_field, np.stack((u, 1j*u), axis=2), grid)
    expected = np.diag([1j*np.exp(-.5*(d/w)**2), 1.])
    np.testing.assert_allclose(rec.transfer, expected, atol=LIMITS.mode, rtol=0.)
    np.testing.assert_allclose(rec.whole_gain, 1., atol=LIMITS.mode, rtol=0.)
    np.testing.assert_allclose(rec.modal_gain, abs(expected)**2, atol=LIMITS.mode, rtol=0.)
    assert np.all(rec.whole_gain+LIMITS.mode >= rec.modal_gain)


@pytest.mark.parametrize("cancel", [False, True])
def test_finite_pair_phase_cancellation_and_pump_gauge(cancel):
    # Exactly close the transverse wavevector. Retain longitudinal mismatch.
    grid, u = _plane_grid()
    kp, ks, kc = 2*np.pi/SIM.wavelengths_m
    theta = SIM.probe.angle_rad
    angle = np.arcsin(-ks*np.sin(theta)/kc)
    dk = 2*kp-ks*np.cos(theta)-kc*np.cos(angle)
    length = (2*np.pi if cancel else 2.3)/dk
    setup = replace(SIM, conjugate=replace(SIM.conjugate, angle_rad=angle),
                    cell=replace(SIM.cell, length_m=length))
    z = np.linspace(0., length, 9)
    positions = np.zeros((len(z)-1, 3))
    positions[:, 2] = (z[1:]+z[:-1])/2
    grating = setup.grating_phases(positions)
    pair = grating[:, 0].conj()*grating[:, 1]
    entrance = u[..., None]*np.eye(2)
    for pump_phase in (0., .91):
        source = np.zeros((len(pair),)+entrance.shape, complex)
        drive = 5*np.exp(2j*pump_phase)*pair[:, None, None]*u[..., 0]
        source[..., 0, 1] = drive
        source[..., 1, 0] = drive.conj()
        result = propagate_weak(setup, grid, z, entrance, source_per_m=source,
                                boundary_tolerance=None)
        rec = project(result.field[-1], u, grid)
        # Exact discrete midpoint sum for a constant drive times exp(i dk z).
        factor = np.sinc(dk*length/(2*np.pi))/np.sinc(dk*z[1]/(2*np.pi))
        cross = 5*length*np.exp(1j*(2*pump_phase + dk*length/2))*factor
        expected = np.array([[1., cross], [cross.conjugate(), 1.]])
        np.testing.assert_allclose(rec.transfer, expected, rtol=0., atol=LIMITS.mode)
        np.testing.assert_allclose(result.material_power_change_w, abs(expected)**2-np.eye(2),
                                   atol=LIMITS.mode, rtol=0.)
        np.testing.assert_allclose(result.power_balance_error_w, 0., atol=LIMITS.mode)
        work = result.material_power_density_change_w_m2.sum(axis=(1, 2))*grid.pixel_area_m2
        np.testing.assert_allclose(work, np.diff(result.power_w, axis=0), atol=LIMITS.mode)
        phi = np.array([.2, -.7])
        rotated = project(result.field[-1], u*np.exp(1j*phi), grid)
        output_rotation = np.diag(np.exp(1j*phi*[-1, 1]))
        np.testing.assert_allclose(rotated.transfer, output_rotation@expected, atol=LIMITS.mode)
        if cancel:
            assert abs(rec.transfer[0, 1]) < LIMITS.mode


def test_rejects_clipped_modes_and_bad_arrays():
    grid, u = _plane_grid()
    with pytest.raises(ValueError, match="norm"):
        incident_modes(SIM, grid)
    weak = u[..., None]*np.eye(2)
    with pytest.raises(ValueError, match="norm"):
        project(weak, .99*u, grid)
    with pytest.raises(ValueError, match="modes"):
        project(weak, u[..., 0], grid)
    with pytest.raises(ValueError, match="exit"):
        project(weak*np.nan, u, grid)
    with pytest.raises(ValueError, match="source"):
        propagate_weak(SIM, grid, [0., SIM.cell.length_m], weak, source_per_m=weak)
