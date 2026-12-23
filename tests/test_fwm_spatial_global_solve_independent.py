"""Checker's exact boundary-value solution for axial atomic transport.

Atoms cross the cell along +z and -z at two speeds, enter empty at either
window and forget with a time TAU. Probe and conjugate are coupled with the
full vacuum mismatch. In the pump frame all equations have constant
coefficients; the upstream memories are fixed at the exit window, so the
answer needs a linear boundary-value solve instead of a march in z.
"""
import numpy as np
from scipy.linalg import expm

from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modes import project
from gabes.paraxial import ParaxialGrid

SIM = comparison_setup("Sim", radius_m=.004)
L, TAU = SIM.cell.length_m, 15e-6
KP, KS, KC = SIM.wavevectors_rad_m
QS, QC = KS - KP, KC - KP
K = np.linalg.norm(SIM.wavevectors_rad_m, axis=1)
CHI = np.array([[-1e-6 - 4e-6j, 5e-5 + 2e-5j], [4e-5 - 3e-5j, 2e-6 + 1e-6j]])
# (axial velocity, share of the density): the two directions differ on purpose.
CLASSES = ((110., .3), (290., .25), (-150., .35), (-330., .1))


def _exact(classes=CLASSES):
    n = len(classes)
    a = np.zeros((2 + 2*n, 2 + 2*n), complex)
    a[0, 0], a[1, 1] = 1j*QS[2], -1j*QC[2]
    coupling = .5j*np.array([K[1], -K[2]])[:, None]*CHI
    for i, (v, share) in enumerate(classes):
        s = slice(2 + 2*i, 4 + 2*i)
        a[:2, s] = share*coupling
        a[s, :2] = np.eye(2)/(v*TAU)
        a[s, s] = -np.eye(2)/(v*TAU)
    u = expm(a*L)
    back = [2 + 2*i + j for i, (v, _) in enumerate(classes) if v < 0 for j in (0, 1)]
    start = np.zeros((2 + 2*n, 2), complex)
    start[:2] = np.eye(2)
    if back:
        start[back] = -np.linalg.solve(u[np.ix_(back, back)], (u @ start)[back])
    out = (u @ start)[:2]
    return np.exp(-1j*np.array([QS[2], -QC[2]])*L)[:, None]*out


def _response(setup, path, t, pump, weak):
    diagnostics = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                       max_pump_hermiticity_error=0., max_response_trace_error=0.,
                       max_grating_step_rad=0., max_time_step_s=0., steps=len(t)-1)
    if weak is None:
        return Sources(np.zeros(len(t), complex), None, diagnostics)
    r = np.asarray(path.position_m) + t[:, None]*np.asarray(path.velocity_m_s)
    phase = np.exp(1j*np.stack((r @ QS, -(r @ QC)), axis=-1))[..., None]
    drive = weak*phase
    memory = np.zeros_like(drive)
    for i, h in enumerate(np.diff(t)/TAU):
        first = 1. + np.expm1(-h)/h
        memory[i+1] = (np.exp(-h)*memory[i] + (-np.expm1(-h) - first)*drive[i]
                       + first*drive[i+1])
    return Sources(np.zeros(len(t), complex), (CHI @ memory)*phase.conj(), diagnostics)


def _numeric(nz, classes=CLASSES, *, initial=None, relaxation=1.):
    grid = ParaxialGrid.square(1e-3, 8)
    z = np.linspace(0., L, nz + 1)
    area = grid.pixel_area_m2*64
    paths = tuple(Path((x, y, 0. if v > 0 else L), (0., 0., v), L/abs(v), share/64)
                  for x in grid.x_m for y in grid.y_m for v, share in classes)
    group = _Group(paths, np.sqrt(area)/2, (0., 0.), area*L, None)
    modes = np.full(grid.shape + (2,), area**-.5)
    pump = np.full(grid.shape, np.sqrt(SIM.pump_power_w/area))
    return _solve(SIM, grid, z, (group,), Controls(2*nz, relaxation=relaxation),
                  initial=initial, response=_response,
                  entrance=(pump, modes[..., None]*np.eye(2)),
                  receiver=lambda setup, grid, weak: project(weak, modes, grid))


def test_two_way_transport_with_pair_coupling_and_mismatch():
    exact = _exact()
    assert np.min(abs(exact)**2) > 1.
    errors = []
    for nz in (16, 32):
        solution = _numeric(nz)
        assert solution.fixed_point_converged and solution.occupancy_error < 1e-9
        errors.append(np.linalg.norm(solution.receiver.transfer - exact)/np.linalg.norm(exact))
    assert errors[1] < 4e-3
    assert 3.4 < errors[0]/errors[1] < 4.6


def test_reversed_motion_is_a_different_answer_and_is_found():
    """The solver must tell upstream from downstream memory."""
    reversed_classes = tuple((-v, share) for v, share in CLASSES)
    exact = _exact(reversed_classes)
    assert np.linalg.norm(exact - _exact()) > .05*np.linalg.norm(exact)
    solution = _numeric(32, reversed_classes)
    assert np.linalg.norm(solution.receiver.transfer - exact) < 4e-3*np.linalg.norm(exact)


def test_answer_does_not_depend_on_the_starting_field():
    cold = _numeric(16)
    other = _numeric(16, ((250., 1.),))
    warm = _numeric(16, initial=other, relaxation=.6)
    assert warm.fixed_point_converged
    np.testing.assert_allclose(warm.receiver.transfer, cold.receiver.transfer, rtol=2e-6)
