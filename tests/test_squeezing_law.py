"""The one-line squeezing law against every existing microscopic readout."""
import numpy as np
import pytest

import test_noise_reference_pins as pins
from gabes import constants as c
from gabes import detection
from gabes.psr_homodyne import psr_homodyne_readout
from gabes.psr_spectrum import PSR_NAMBU_MODES, PSR_RF_FRAME
from gabes.quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
from gabes.quantum.readout import DetectorResponse, bright_seed_cell, bright_seed_intensity_difference
from gabes.quantum.traveling import LocalNambuGenerator, constant_segment, ordered_noise_difference

RTOL = 1e-12
TWO_PI = 2*np.pi


def _covariance(transfer, index, mirror):
    """Vacuum-input V in the order (probe, conjugate, probe^dagger, conjugate^dagger)."""
    v = np.zeros((4, 4), complex)
    main, partner = np.ix_([0, 3], [0, 3]), np.ix_([2, 1], [2, 1])
    ordered = [np.sum(transfer.vacuum_output(), axis=0)[k]/2 for k in (index, mirror)]
    v[main], v[partner] = ordered[0], ordered[1].conj()
    return v


def _dispersive_generator():
    """A physical two-mode generator with RF dispersion, detuning and asymmetric loss."""
    rf = TWO_PI*np.array([-4e6, -1e6, 0., 1e6, 4e6])
    signs = np.array([1., -1.])
    drift, noises = [], []
    for w in rf:
        x = w/(TWO_PI*8e6)
        m = np.array([[-.1+.9j*x-.2j, 1.3/(1-1j*x)+.1j], [1.2/(1-1j*x)-.2j, .05+.3j*x+.4j]])
        values, vectors = np.linalg.eigh(ordered_noise_difference(m, signs))
        drift.append(m)
        noises.append([(vectors*(np.maximum(s*values, 0)+.07))@vectors.conj().T for s in (1, -1)])
    noises = np.array(noises)
    return AnalysisFrequencyAxis(rf), LocalNambuGenerator(
        GeneratorFrequencyAxis(rf, "test"), signs, ("probe", "conjugate"), drift,
        noises[None, :, 0], noises[None, :, 1], ("test",))


def test_vacuum_and_coherent_light_read_one():
    zero = detection.excess_covariance(np.eye(4)/2)
    w = detection.intensity_difference_weights([3+1j, 2.], [1., .5j], .8)
    assert detection.squeezing_ratio(zero, w, [.9, .7, .9, .7]) == 1.


@pytest.mark.parametrize("gain,eta", [(1., .3), (5., .7), (15., .8694), (200., 1.)])
def test_ideal_amplifier_closed_form(gain, eta):
    """Textbook value ``1 - eta + eta/(2G-1)`` for equal efficiencies."""
    a, b = np.sqrt(gain), np.sqrt(gain-1)
    transfer = np.array([[a, b], [b, a]])
    v = np.zeros((4, 4))
    v[np.ix_([0, 3], [0, 3])] = v[np.ix_([2, 1], [2, 1])] = transfer@transfer.T/2
    w = detection.intensity_difference_weights([a, b], [1., 1.], 1.)
    value = detection.squeezing_ratio(detection.excess_covariance(v), w, [eta]*4)
    assert value == pytest.approx(1-eta+eta/(2*gain-1), rel=1e-11)


def test_dispersive_cell_and_detector_agree():
    axis, local = _dispersive_generator()
    rf = np.array([1e6, 4e6])
    response = np.stack([np.ones(2), .8*np.exp(1j*TWO_PI*rf*6e-9)], axis=-1)
    electronics = np.array([1e-23, 3e-23])
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz(rf), [.9, .75], response, 1.15, electronics, "test")
    cell = bright_seed_cell(local, axis, .7, 4e6*np.exp(.4j), detector)
    spectrum = cell["spectrum"]
    v = np.array([_covariance(cell["transfer"], 2+k, 2-k) for k in (1, 2)])
    w = detection.intensity_difference_weights(cell["output_carriers_sqrt_flux"], response, 1.15)
    excess = detection.excess_covariance(v)
    eta = [.9, .75, .9, .75]
    np.testing.assert_allclose(detection.squeezing_ratio(excess, w, eta), spectrum.quantum_ratio, rtol=RTOL)
    np.testing.assert_allclose(
        detection.squeezing_ratio(excess, w, eta, added=electronics/spectrum.sql_psd_A2_Hz),
        spectrum.total_ratio, rtol=RTOL)


@pytest.mark.parametrize("fano,delay", [(1., 0.), (3., 0.), (3., 20e-9)])
def test_seed_excess_enters_through_the_covariance(fano, delay):
    """``C(0) = (F-1)/4 v v^dagger`` with ``v = (1,0,1,0)``: both sidebands of one modulation."""
    gain, rf, seed = 6., 3e6, 2e6
    a, b = np.sqrt(gain), np.sqrt(gain-1)
    response = np.array([[1., np.exp(1j*TWO_PI*rf*delay)]])
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz([rf]), [.8, .9], response, .95, [0.], "test")
    old, carriers = bright_seed_intensity_difference(pins._ideal(gain), seed, detector, seed_fano=fano)
    transfer = np.array([[a, 0, 0, b], [0, a, b, 0], [0, b, a, 0], [b, 0, 0, a]])
    v = np.array([1., 0., 1., 0.])
    out = transfer@((fano-1)/4*np.outer(v, v)+np.eye(4)/2)@transfer.T
    w = detection.intensity_difference_weights(carriers, response[0], .95)
    value = detection.squeezing_ratio(detection.excess_covariance(out), w, [.8, .9, .8, .9])
    assert value == pytest.approx(old.quantum_ratio[0], rel=RTOL)


def test_psr_homodyne_agrees():
    rng = np.random.default_rng(3)
    signs = np.array([1., 1., -1., -1.])
    swap = np.kron([[0, 1], [1, 0]], np.eye(2))
    plus = (rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)))*.3
    drift = np.array([swap@plus.conj()@swap, plus.real, plus])
    drift[1] = (drift[0]+drift[2])/2
    ordered = []
    for m in drift:
        values, vectors = np.linalg.eigh(ordered_noise_difference(m, signs))
        ordered.append([(vectors*np.maximum(s*values, 0))@vectors.conj().T for s in (1, -1)])
    ordered = np.array(ordered)
    transfer = constant_segment(LocalNambuGenerator(
        GeneratorFrequencyAxis(TWO_PI*np.array([-1e6, 0., 1e6]), PSR_RF_FRAME), signs, PSR_NAMBU_MODES, drift,
        ordered[None, :, 0], ordered[None, :, 1], ("test",)), 1.)
    phase = np.array([0., 37., 90.])
    old = psr_homodyne_readout(transfer, detection_efficiency=.8, phase_degrees=phase, carrier_phase_rad=.3)
    v = np.sum(transfer.vacuum_output(), axis=0)[2]/2
    excess = detection.excess_covariance(v[np.ix_([1, 3], [1, 3])])
    w = detection.homodyne_weights(np.deg2rad(phase)+.3)
    np.testing.assert_allclose(detection.squeezing_ratio(excess, w, [.8, .8]), old["noise_a"][0], rtol=RTOL)


def test_reference_that_contains_added_noise():
    ratio, shot, unpaired, rin = .2, 3e-23, 4e-24, 1e-24
    law = ratio+(unpaired+rin)/shot
    assert detection.referenced_ratio(ratio, shot) == ratio
    assert detection.referenced_ratio(ratio, shot, in_reference_psd=unpaired, outside_psd=rin) == pytest.approx(
        law/(1+unpaired/shot), rel=1e-14)


def test_signal_shot_noise_is_the_schottky_value():
    """``I0`` times ``2 e^2`` is the weighted Schottky PSD of the detected currents."""
    beta, h, g, eta = np.array([4e6+1e6j, 3e6]), np.array([1., .8j]), 1.1, np.array([.9, .7])
    w = detection.intensity_difference_weights(beta, h, g)
    signal_shot = np.sum(np.tile(eta, 2)*np.abs(w)**2)/2
    currents = c.ELEMENTARY_CHARGE*eta*np.abs(beta)**2
    assert 2*c.ELEMENTARY_CHARGE**2*signal_shot == pytest.approx(
        detection.weighted_shot_noise_current_psd(*currents, weight=g, probe_response=h[0],
                                                  conjugate_response=h[1]), rel=1e-14)


def test_invalid_readouts_are_refused():
    excess, w = np.zeros((2, 2)), [1., 1.]
    with pytest.raises(ValueError, match="signal light"):
        detection.squeezing_ratio(excess, w, [0., 0.])
    with pytest.raises(ValueError, match="between 0 and 1"):
        detection.squeezing_ratio(excess, w, [1.1, 1.])
    with pytest.raises(ValueError, match="Hermitian"):
        detection.squeezing_ratio([[0., 1.], [1j, 0.]], [1., 1.], [1., 1.])
    with pytest.raises(ValueError, match="non-negative"):
        detection.squeezing_ratio(excess, w, [1., 1.], added=-.1)
    assert detection.squeezing_ratio(excess, w, [0., 1.]) == 1.
