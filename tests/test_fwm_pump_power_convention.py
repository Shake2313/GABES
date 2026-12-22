"""B8 R04: pin the pump power, intensity and depletion conventions (tests only).

Track-b R04: peak I = 2P/(pi w^2), Omega = Gamma sqrt(I/(2 Isat)) with
Isat = 44.876 W/m^2 (Steck rev. 2.3.4); at 0.6 W and 530 um, I = 1359814.39 W/m^2 and
Omega/2pi = 707.759 MHz. Depletion scales only the off-diagonal couplings by
sqrt(remaining/budget): a quarter of the pump power left gives one half.
No factor is changed here.
"""
import numpy as np
import pytest

from scipy.linalg import expm

from gabes import beam, constants, fwm_chi_gain, kernels
from gabes.kernels import _depleted_coupling
from gabes.fwm_pump_propagation import ResponseTable, propagate_pump
from gabes.schemes import fwm

POWER, WAIST = .6, 530e-6
PEAK = 1359814.39
RABI_2PI_HZ = 707.759316e6


def test_peak_intensity_and_rabi_frequency():
    assert beam.peak_intensity(POWER, WAIST) == pytest.approx(PEAK, rel=1e-8)
    assert constants.I_SAT == pytest.approx(44.876)
    rabi = constants.rabi_freq(POWER, WAIST)
    assert rabi == pytest.approx(constants.GAMMA * np.sqrt(PEAK / (2 * constants.I_SAT)), rel=1e-8)
    assert rabi / (2 * np.pi) == pytest.approx(RABI_2PI_HZ, rel=1e-6)


def test_pump_propagation_starts_at_the_same_peak_intensity():
    table = ResponseTable(scales=np.array([1., 2.]), chi_pump=np.zeros(2, complex),
                          drift=np.zeros((2, 1, 2, 2), complex))
    field = propagate_pump(table, POWER, WAIST, 795e-9, .0125, nr=64, nz=2)
    assert field.i_ref == pytest.approx(PEAK, rel=1e-8)
    assert field.intensity[0, 0] == pytest.approx(PEAK, rel=1e-8)


def test_seeded_spectrum_uses_the_same_pump_rabi_frequency():
    scheme = fwm.FWMScheme()
    raw = scheme.compute(dict(scheme.defaults()))
    assert raw["input_pump_power_W"] == POWER and raw["w_pump_m"] == WAIST
    assert raw["Op_A_2pi_GHz"] * 1e9 == pytest.approx(RABI_2PI_HZ, rel=1e-6)


def _coupling(profile, remaining, budget):
    return _depleted_coupling(profile, remaining, budget)


@pytest.mark.parametrize("remaining, scale", [(.15, .5), (.6, 1.), (0., 0.), (.9, 1.)])
def test_quarter_power_left_halves_the_coupling_numpy_and_jit(remaining, scale):
    budget = .6
    numpy_value = kernels._depleted_coupling(1., np.array([remaining]), budget)
    assert numpy_value[0] == pytest.approx(scale, rel=1e-15)
    compiled = kernels.njit()(_coupling)
    assert compiled(1., remaining, budget) == pytest.approx(scale, rel=1e-15)


def test_depletion_scales_off_diagonals_only_in_numpy_and_compiled_paths():
    drift = np.array([[[-40. + 300j, 600. + 50j], [600. - 50j, -30. - 200j]]])
    profile = np.ones(32)
    seed, pump, length = 1e-6, 2e-4, .0125
    gs, gc, transfer, remaining, record = kernels.depleted_transfer_from_drift(
        drift, length, profile, pump, seed, conjugate_power_ratio=1., record_segments=True)
    assert remaining[0] < pump and record["depletion_scale"][0, -1] < 1.
    dz = record["segment_length_m"]
    for step, scale in zip(record["transfer"][0], record["coupling_scale"][0]):
        local = drift[0].copy()
        local[0, 1] *= scale
        local[1, 0] *= scale
        np.testing.assert_allclose(step, expm(local * dz), rtol=1e-10, atol=1e-14)
    compiled_s, compiled_c, clipped = fwm_chi_gain.propagate(drift, length, profile, pump, seed)
    assert not clipped[0]
    np.testing.assert_allclose(compiled_s, gs, rtol=3e-13)
    np.testing.assert_allclose(compiled_c, gc, rtol=3e-13)
