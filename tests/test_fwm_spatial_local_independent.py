"""Checker's analytic solution for the coupled local solver.

Atoms cross along +x and -x and remember the grating for a distance ELL. In
the pump frame the medium is translation invariant, so every transverse
Fourier component of (E_s e^{i q_s r}, E_c* e^{-i q_c r}) obeys a constant 2x2
equation in z. Its matrix exponential contains diffraction, walk-off, the full
vacuum mismatch and the motional averaging of the grating.
"""
import numba
import numpy as np
from scipy.linalg import expm

from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_history import Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modes import incident_modes
from gabes.paraxial import ParaxialGrid

SIM = comparison_setup("Sim", radius_m=.01)
L = SIM.cell.length_m
SPEED, ELL = 200., 30e-6
KP, KS, KC = SIM.wavevectors_rad_m
QS, QC = KS - KP, KC - KP
K = np.linalg.norm(SIM.wavevectors_rad_m, axis=1)
# Physical chi (s, c*) response before the signed i k/2 factors.
CHI = np.array([[-4e-7 - 5e-7j, 9e-6 + 4e-6j], [8e-6 - 5e-6j, 3e-7 + 2e-7j]])*11.


@numba.njit
def _memory(h, drive):
    out = np.zeros_like(drive)
    for i in range(len(h)):
        decay = np.exp(-h[i])
        first = 1. - (1. - decay)/h[i]
        out[i+1] = decay*out[i] + (1. - decay - first)*drive[i] + first*drive[i+1]
    return out


def _response(setup, path, t, pump, weak):
    """Exact exponential memory for linearly interpolated samples."""
    diagnostics = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
                       max_pump_hermiticity_error=0., max_response_trace_error=0.,
                       max_grating_step_rad=0., max_time_step_s=0., steps=len(t)-1)
    if weak is None:
        return Sources(np.zeros(len(t), complex), None, diagnostics)
    r = np.asarray(path.position_m) + t[:, None]*np.asarray(path.velocity_m_s)
    phase = np.exp(1j*np.stack((r @ QS, -(r @ QC)), axis=-1))[..., None]
    drive = weak*phase
    memory = _memory(np.diff(t)*SPEED/ELL, drive)
    return Sources(np.zeros(len(t), complex), (CHI @ memory)*phase.conj(), diagnostics)


def _solver(n, nz, steps):
    grid = ParaxialGrid.square(.0024, n)
    z = np.linspace(0., L, nz + 1)
    dx = grid.x_m[1] - grid.x_m[0]
    width = n*dx
    left = grid.x_m[0] - dx/2
    groups = []
    for j, mid in enumerate(.5*(z[1:] + z[:-1])):
        paths = [Path((left if s > 0 else left + width, y, mid), (s*SPEED, 0., 0.),
                      width/SPEED, .5/n) for y in grid.y_m for s in (1, -1)]
        groups.append(_Group(tuple(paths), width/2, (0., 0.), width**2, j))
    pump = beam_field(SIM.pump, grid, 0., SIM.wavelengths_m[0], SIM.pump_power_w)
    return grid, _solve(SIM, grid, z, groups, Controls(steps), response=_response,
                        entrance=(pump, incident_modes(SIM, grid)))


def _analytic(grid):
    n = len(grid.x_m)
    dx = grid.x_m[1] - grid.x_m[0]
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    f = 2*np.pi*np.fft.fftfreq(n, dx)
    shift = np.array([QS[0], -QC[0]])
    launch = incident_modes(SIM, grid)
    # Work on the envelopes' own Fourier grid and move the medium instead.
    out = np.zeros(grid.shape + (2, 2), complex)
    spectrum = np.fft.fft2(launch, axes=(0, 1))
    # E_c* carries the pump-frame wavevector of E_s at qx + QS - (-QC).
    offset = shift[0] - shift[1]
    ramp = np.exp(1j*offset*x)
    cstar = np.fft.fft2(launch[..., 1, :]*np.conj(ramp)[..., None], axes=(0, 1))
    slope = np.tan([SIM.probe.angle_rad, SIM.conjugate.angle_rad])
    for iy, qy in enumerate(f):
        for ix, qx in enumerate(f):
            qc = qx + offset
            medium = 1./(1. + (ELL*(qx + shift[0]))**2)
            free_s = 1j*QS[2] - 1j*slope[0]*qx - .5j*(qx*qx + qy*qy)/K[1]
            free_c = -1j*QC[2] - 1j*slope[1]*qc + .5j*(qc*qc + qy*qy)/K[2]
            m = np.diag([free_s, free_c]) + medium*(.5j*np.array([K[1], -K[2]])[:, None]*CHI)
            v = expm(m*L) @ np.stack((spectrum[iy, ix, 0], cstar[iy, ix]))
            out[iy, ix] = v*np.exp(-1j*np.array([QS[2], -QC[2]])*L)[:, None]
    field = np.fft.ifft2(out, axes=(0, 1))
    field[..., 1, :] *= ramp[..., None]
    return field


def _run(n, nz, steps):
    grid, solution = _solver(n, nz, steps)
    assert solution.fixed_point_converged and solution.occupancy_error < 1e-9
    exact = _analytic(grid)
    whole = np.sum(abs(exact)**2, axis=(0, 1))*grid.pixel_area_m2
    error = np.linalg.norm(solution.weak.field[-1] - exact)/np.linalg.norm(exact)
    return error, solution.receiver.whole_gain, whole


def test_moving_grating_memory_diffraction_and_mismatch_together():
    coarse, _, _ = _run(40, 8, 400)
    fine, got, exact = _run(80, 16, 800)
    # A real parametric gain with strong exchange between both arms.
    assert exact.min() > 6.
    np.testing.assert_allclose(got, exact, rtol=.06)
    assert fine < .04
    assert 3. < coarse/fine < 5.   # second order in the transverse mesh
