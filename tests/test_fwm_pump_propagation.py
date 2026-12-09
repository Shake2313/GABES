"""Limits of the coarse pump transverse-profile / self-focusing skeleton."""
import numpy as np
import pytest

from gabes import fwm_chi_gain
from gabes.fwm_pump_propagation import ResponseTable, mode_weighted_gain, propagate_pump

LAM, W0 = 795e-9, 500e-6
ZR = np.pi*W0**2/LAM
SCALES = np.geomspace(1e-3, 2.0, 12)


def _table(chi_of_f, drift=None):
    chi = np.array([chi_of_f(f) for f in SCALES], complex)
    if drift is None:
        drift = np.zeros((len(SCALES), 3, 2, 2), complex)
    return ResponseTable(SCALES, chi, drift)


def test_vacuum_diffraction_matches_gaussian_beam():
    pump = propagate_pump(_table(lambda f: 0j), 0.3, W0, LAM, ZR, nr=400, nz=400, r_max_factor=6)
    assert pump.intensity[-1, 0]/pump.intensity[0, 0] == pytest.approx(0.5, rel=2e-3)
    assert pump.power_W[-1] == pytest.approx(pump.power_W[0], rel=1e-4)


@pytest.mark.parametrize("sign, grows", [(-1, True), (+1, False)])
def test_saturable_index_lens_sign(sign, grows):
    # Saturable dispersion chi = sign*c/(1+f): sign<0 (blue-detuned) raises the
    # on-axis index and focuses; sign>0 (red-detuned) defocuses.
    table = _table(lambda f: sign*2e-5/(1 + f))
    pump = propagate_pump(table, 0.3, W0, LAM, 0.05, nz=200)
    ratio = pump.intensity[-1, 0]/pump.intensity[0, 0]
    vacuum = propagate_pump(_table(lambda f: 0j), 0.3, W0, LAM, 0.05, nz=200)
    base = vacuum.intensity[-1, 0]/vacuum.intensity[0, 0]
    assert bool(ratio > base) is grows
    assert pump.power_W[-1] == pytest.approx(pump.power_W[0], rel=1e-4)


def test_absorption_only_removes_power():
    pump = propagate_pump(_table(lambda f: 1e-6j), 0.3, W0, LAM, 0.0125, nz=100, lens=False)
    k = 2*np.pi/LAM
    assert pump.power_W[-1]/pump.power_W[0] == pytest.approx(np.exp(-k*1e-6*0.0125), rel=1e-3)


def test_uniform_response_reproduces_undepleted_transfer():
    rng = np.random.default_rng(3)
    drift0 = (rng.normal(size=(5, 2, 2)) + 1j*rng.normal(size=(5, 2, 2)))*60.
    drift = np.broadcast_to(drift0, (len(SCALES),) + drift0.shape).copy()
    table = ResponseTable(SCALES, np.zeros(len(SCALES), complex), drift)
    profile = np.linspace(0.4, 1.0, 16)
    pump = propagate_pump(table, 0.3, W0, LAM, 0.0125, nz=64, lens=False, absorption=False)
    g_s, g_c = mode_weighted_gain(table, pump, 330e-6, profile, conjugate_power_ratio=0.9)
    transfer, _ = fwm_chi_gain.undepleted_transfer(drift0, 0.0125, profile)
    np.testing.assert_allclose(g_s, np.abs(transfer[:, 0, 0])**2, rtol=1e-10)
    np.testing.assert_allclose(g_c, 0.9*np.abs(transfer[:, 1, 0])**2, rtol=1e-10)
