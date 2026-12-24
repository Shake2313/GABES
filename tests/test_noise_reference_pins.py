"""Pins of the noise readouts before the shared noise module (main b7bc9a9).

Each value is the current output of one noise path, not a claim that it is
right. A refactor onto the shared adjoint source or the one-line squeezing law
must reproduce them to RTOL; a value change needs a user decision and its own
commit. Conditions follow the study: 0.9 GHz, +8 MHz, 121 C, 12.5 mm, 8 uW.
"""
import numpy as np
import pytest

from gabes import constants as c
from gabes.fwm_experiment_noise import effective_parameters
from gabes.fwm_quantum import kinetic
from gabes.fwm_quantum import readout as fr
from gabes.fwm_quantum.inputs import ReducedPowerInputs
from gabes.jasperse import jasperse_distributed_noise
from gabes.observables import seeded_dc_readout
from gabes.psr_homodyne import psr_homodyne_readout
from gabes.psr_spectrum import PSR_NAMBU_MODES, PSR_RF_FRAME
from gabes.quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
from gabes.quantum.readout import DetectorResponse, bright_seed_intensity_difference
from gabes.quantum.traveling import (
    LocalNambuGenerator, NambuTransfer, constant_segment, ordered_noise_difference)
from sabes.noise import EOMNoiseBudget

RTOL = 1e-9
TWO_PI = 2*np.pi


def _detector(rf_hz, efficiencies=(.8694, .8694), balance=1., delay_s=0., electronics=0.):
    rf = np.array(rf_hz, float)
    response = np.stack([np.ones(len(rf), complex), np.exp(1j*TWO_PI*rf*delay_s)], axis=-1)
    return DetectorResponse(AnalysisFrequencyAxis.from_hz(rf), efficiencies, response, balance,
                            np.full(len(rf), float(electronics)), "pin")


def _ideal(gain):
    a, b = np.sqrt(gain), np.sqrt(gain-1)
    zero = np.zeros((1, 2, 2), complex)
    return NambuTransfer(GeneratorFrequencyAxis([0.], "static"), [1, -1], ("probe", "conjugate"),
                         [[[a, b], [b, a]]], zero, zero)


def effective_two_arm_model():
    out = []
    for gp, gc in ((15., 14.2), (5., 4.1), (15., 15.3)):
        p = effective_parameters(np.array([gp]), np.array([gc]))
        r = jasperse_distributed_noise(p["effective_squeeze"], p["probe_transmission"],
                                       p["conjugate_transmission"], probe_efficiency=.8694,
                                       conjugate_efficiency=.8694)
        out.append(float(r["squeezing_degree_dB"][0]))
    return out


def legacy_dc_closure():
    r = seeded_dc_readout(np.array([15., 5.]), np.array([14.2, 4.1]), .8694, .8694)
    return np.ravel(r.diagnostic_db).tolist()


def collinear_four_level_cell():
    inputs = ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
        uniform_area_m2=np.pi*(330e-6)**2/2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=TWO_PI*.9e9, two_photon_rad_s=TWO_PI*8e6,
        transit_rate_s_inverse=TWO_PI*100e3)
    out = kinetic.thermal_pump_cell(inputs, kinetic.CarrierGeometry.vacuum_beams(inputs),
                                    fr.longitudinal_maxwell_quadrature(394.15, 16), _detector((1e6, 4e6)))
    return [out["probe_power_gain"], out["conjugate_power_gain"], *out["spectrum"].quantum_db]


def detector_response_cases():
    flux = np.sqrt(8e-6/(c.HBAR*c.OMEGA_D1))
    cases = ((15., 1., dict()), (15., 1.5, dict(efficiencies=(.8694, .8), balance=1.1)),
             (5., 3., dict(efficiencies=(.7, .9), balance=.9, delay_s=20e-9, electronics=1e-24)))
    out = []
    for gain, fano, options in cases:
        spectrum, _ = bright_seed_intensity_difference(_ideal(gain), flux, _detector((1e6, 3e6), **options),
                                                       seed_fano=fano)
        out += [*spectrum.quantum_db, *spectrum.total_db]
    return out


def psr_homodyne_phases():
    rng = np.random.default_rng(1)
    signs = np.array([1., 1., -1., -1.])
    swap = np.kron([[0, 1], [1, 0]], np.eye(2))
    plus = (rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)))*.3
    minus = swap@plus.conj()@swap
    drift = np.array([minus, (plus+minus)/2, plus])
    ordered = []
    for m in drift:
        values, vectors = np.linalg.eigh(ordered_noise_difference(m, signs))
        ordered.append([(vectors*np.maximum(s*values, 0))@vectors.conj().T for s in (1, -1)])
    ordered = np.array(ordered)
    local = LocalNambuGenerator(GeneratorFrequencyAxis(TWO_PI*np.array([-1e6, 0., 1e6]), PSR_RF_FRAME),
                                signs, PSR_NAMBU_MODES, drift, ordered[None, :, 0], ordered[None, :, 1], ("test",))
    r = psr_homodyne_readout(constant_segment(local, 1.), detection_efficiency=.8,
                             phase_degrees=[0., 37., 90.])
    return [*r["noise_a"][0], *r["minimum_variance"]]


def sabes_unpaired_mode_budget():
    budget = EOMNoiseBudget(modes=(), desired_twin_detector_power_w=2e-4, unwanted_detector_power_w=1e-5,
                            rin_db_per_hz=-150., rin_per_hz=1e-15, analysis_bandwidth_hz=1e5,
                            twin_shot_psd_a2_per_hz=3.2e-23, unwanted_shot_psd_a2_per_hz=1.6e-24,
                            classical_rin_psd_a2_per_hz=4e-26)
    return [budget.shot_noise_only_db(-7.8), budget.rin_loaded_db(-7.8)]


PINS = {
    "effective_two_arm_model": [
        -8.064349214413669, -6.625723758168678, -7.004458628212777,
    ],
    "legacy_dc_closure": [
        -8.249077749014235, -6.819655761351562,
    ],
    "collinear_four_level_cell": [
        1.1579510451771937, 0.16308271039270097, -1.026887898611846, -1.0223862687362777,
    ],
    "detector_response_cases": [
        -7.943104116221233, -7.943104116221233, -7.943104116221233, -7.943104116221233,
        -7.073538475322954, -7.073538475322954, -7.073538475322954, -7.073538475322954,
        -4.090197009200002, 1.0427021730075694, -3.1448416260790775, 1.3551059088932225,
    ],
    "psr_homodyne_phases": [
        3.894494831862125, 3.7658314068012766, 2.1930887738441784, 2.0533627341967957,
    ],
    "sabes_unpaired_mode_budget": [
        -6.8681861318648485, -6.843121012353192,
    ],
}


@pytest.mark.parametrize("path", [
    effective_two_arm_model, legacy_dc_closure, collinear_four_level_cell, detector_response_cases,
    psr_homodyne_phases, sabes_unpaired_mode_budget], ids=lambda f: f.__name__)
def test_noise_path_keeps_its_value(path):
    np.testing.assert_allclose(path(), PINS[path.__name__], rtol=RTOL, atol=1e-12)
