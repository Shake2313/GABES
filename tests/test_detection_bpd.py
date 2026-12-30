"""Shared photodetector operations of the balanced-detector design (BD03).

Closed-form values come from ``references/balanced_detectors/reference_values.json``,
which was calculated without this code. C numbers: docs/sabes_bpd/design.md section 4.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gabes import constants, detection as D

REFERENCE = json.loads((Path(__file__).parents[1]/"references"/"balanced_detectors"
                        / "reference_values.json").read_text(encoding="utf-8"))
exact = lambda value: pytest.approx(value, rel=1e-12, abs=0)  # noqa: E731


def _rows(name):
    return {row["id"]: row for row in REFERENCE[name]}


def _two_poles(low_hz, high_hz):
    natural = math.sqrt(low_hz*high_hz)
    return natural, (low_hz+high_hz)/natural


def test_c01_the_signal_is_compressed_before_the_direct_current():
    for n in (1, 2, 3.5):
        loss, small_signal = D.photodiode_compression(1e-3, 0.1, n)
        assert small_signal == exact((n+1)*loss)
        # The small-signal loss is the derivative of P(1 - eps), checked by differences.
        step = 1e-6
        current = [p*(1-D.photodiode_compression(p, 0.1, n)[0]) for p in (1e-3-step, 1e-3+step)]
        assert 1-(current[1]-current[0])/(2*step) == pytest.approx(small_signal, rel=1e-4)
    assert D.photodiode_compression(0.0, 1.0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        D.photodiode_compression(-1.0, 1.0)


def test_c04_masalov_stage_peaks_when_only_the_input_capacitance_grows():
    for row in REFERENCE["tia_capacitance_scaling"]:
        natural, damping = row["natural_frequency_hz"], row["damping_p"]
        corner, peak, at = D.transimpedance_figures(natural, damping)
        assert corner == exact(row["f3db_hz"])
        assert 20*math.log10(peak) == pytest.approx(row["peak_db"], rel=1e-12, abs=1e-12)
        if row["peak_frequency_hz"]:
            assert at == exact(row["peak_frequency_hz"])
        # The closed forms against the transfer itself.
        assert abs(D.transimpedance_shape(corner, natural, damping)) == exact(math.sqrt(0.5))
        axis = np.linspace(0, 3*natural, 30001)
        assert np.abs(D.transimpedance_shape(axis, natural, damping)).max() == pytest.approx(peak, rel=1e-7)


def test_c04_component_form_scales_as_the_design_states():
    feedback, bandwidth = 1e5, 1e9
    # A flat stage at k = 1, then the same R_F and C_F with more input capacitance.
    natural, target = 4e6, math.sqrt(2)
    feedback_c = (target/natural-1/bandwidth)/(2*math.pi*feedback)
    input_c = bandwidth/(2*math.pi*feedback*natural**2)-feedback_c
    assert D.transimpedance_parameters(feedback, bandwidth, input_c, feedback_c) == (
        exact(natural), exact(target))
    total = input_c+feedback_c
    # C_in >> C_F and GBW >> f* is the limit of the reference rows; here the total is scaled.
    got = D.transimpedance_parameters(feedback, bandwidth, 2*total-feedback_c, feedback_c)
    row = _rows("tia_capacitance_scaling")["cin_x2.0"]
    assert got == (exact(row["natural_frequency_hz"]), exact(row["damping_p"]))


def test_c04b_an_overdamped_stage_neither_peaks_nor_slows_down():
    rows = _rows("tia_overdamped")
    low, high, feedback = 4e6, 20e6, 1e5
    natural, damping = _two_poles(low, high)
    assert D.transimpedance_figures(natural, damping) == (exact(rows["poles_4_20MHz"]["f3db_hz"]), 1.0, 0.0)
    for share in (0.1, 0.3, 0.5, 0.7):
        # The amplifier and capacitances that give these poles for this split of C_in + C_F.
        own = 1-share
        gbw = (low+high+math.sqrt((low+high)**2-4*own*low*high))/(2*own)
        total = gbw/(low*high*2*math.pi*feedback)
        assert D.transimpedance_parameters(feedback, gbw, share*total, own*total) == (
            exact(natural), exact(damping))
        doubled = D.transimpedance_parameters(feedback, gbw, 2*share*total, own*total)
        corner, peak, _ = D.transimpedance_figures(*doubled)
        assert corner == exact(rows[f"cin_share_{share}_doubled"]["f3db_hz"])
        assert peak == 1.0 and corner > rows["poles_4_20MHz"]["f3db_hz"]


def test_band_integrals_match_quadrature_and_bound_the_voltage_noise():
    natural, damping = _two_poles(4e6, 20e6)
    flat, quadratic = D.transimpedance_band_integrals(natural, damping)
    # f = f* tan(u) maps all positive frequencies to a finite interval.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    u, w = 0.25*np.pi*(nodes+1), 0.25*np.pi*weights
    f, jacobian = natural*np.tan(u), natural/np.cos(u)**2
    power = np.abs(D.transimpedance_shape(f, natural, damping))**2
    assert flat == exact(np.sum(w*jacobian*power))
    assert quadratic == pytest.approx(np.sum(w*jacobian*f**2*power), rel=1e-10)
    # C21: all of the data-sheet 1.0 mV rms as A + B f^2.
    white = REFERENCE["dark_rms_bound"]["nep_current_asd"]**2
    bound = ((1e-3/1e5)**2-white*flat)/quadratic
    assert bound == pytest.approx(2.0e-37, rel=5e-3)
    assert math.sqrt(white/bound) == pytest.approx(3.9e6, rel=5e-3)


def test_noise_coefficients_from_components():
    johnson = REFERENCE["johnson_noise_1e5_ohm_296K_a_per_rthz"]
    white, quadratic = D.transimpedance_noise_coefficients(1e5, 296.0)
    assert math.sqrt(white) == exact(johnson) and quadratic == 0.0
    white, quadratic = D.transimpedance_noise_coefficients(
        1e5, 296.0, current_noise_a_per_rthz=1.7e-12, voltage_noise_v_per_rthz=4e-9,
        input_capacitance_f=20e-12, feedback_capacitance_f=0.4e-12)
    assert white == exact(1.7e-12**2+johnson**2+(4e-9/1e5)**2)
    assert quadratic == exact((2*math.pi*20.4e-12*4e-9)**2)
    psd = D.amplifier_noise_psd([1e6, 2e6], white, quadratic)
    assert psd[1]-psd[0] == pytest.approx(3e12*quadratic, rel=1e-10)


def test_c05_c09_c10_common_mode_rejection_with_one_arm_as_the_reference():
    rows = _rows("cmrr")
    db = lambda *args, **kw: 20*math.log10(float(np.ravel(D.common_mode_rejection(*args, **kw))[0]))  # noqa: E731
    for name in ("magnitude_0.01", "magnitude_0.05", "magnitude_0.0562"):
        row = rows[name]
        # A mismatch of the response, of the current and of the weight are the same thing here.
        low = 1-row["relative_gain_mismatch"]
        assert db([[1, low]], (1e-5, 1e-5)) == exact(row["cmrr_db"])
        assert db([[1, 1]], (1e-5, 1e-5*low)) == exact(row["cmrr_db"])
        assert db([[1, 1]], (1e-5, 1e-5), low) == exact(row["cmrr_db"])
    for name in ("rc_0.1ns_1MHz", "rc_0.1ns_4MHz", "rc_1ns_1MHz", "rc_1ns_4MHz"):
        row = rows[name]
        h = D.photodiode_arm_response(row["frequency_hz"], time_constants_s=(
            0.0, row["time_constant_mismatch_s"]))
        assert db(h, (1.0, 1.0)) == exact(row["cmrr_db"])
    row = rows["delay_0p01rad_1MHz"]
    delay = row["path_difference_m"]/constants.C_LIGHT
    assert db(D.photodiode_arm_response(1e6, (0.0, delay)), (1.0, 1.0)) == exact(row["cmrr_db"])
    assert np.isinf(D.common_mode_rejection([[1, 1]], (1e-5, 1e-5))).all()
    with pytest.raises(ValueError):
        D.common_mode_rejection([[1, 1]], (0.0, 1e-5))


def test_c12_electronic_noise_as_an_equivalent_loss():
    """Appel 2007: electronics at 1/(S - 1) of the shot noise act as eta = (S - 1)/S."""
    for clearance_db, eta in ((10, 0.900), (15, 0.968)):
        total_over_dark = 10**(clearance_db/10)
        equivalent = (total_over_dark-1)/total_over_dark
        assert equivalent == pytest.approx(eta, abs=5e-4)
        # The same number from the readout law: a squeezed ratio read against a trace
        # that also holds the electronics is that ratio after the equivalent loss.
        shot, dark = total_over_dark-1, 1.0
        for ratio in (0.1, 0.7):
            assert D.referenced_ratio(ratio, shot, in_reference_psd=dark) == exact(
                1-equivalent+equivalent*ratio)


def test_c14_reference_of_a_coherent_beam_split_in_half():
    for row in REFERENCE["reference_bias"]:
        h = np.sqrt([[row["probe_response_sq"], row["conjugate_response_sq"]]])
        factor = float(D.split_reference_factor(h, (row["probe_power_uw"], row["conjugate_power_uw"]))[0])
        assert factor == exact(row["signal_shot_over_reference"])
        assert 10*math.log10(factor) == pytest.approx(row["bias_db"], rel=1e-9, abs=1e-12)
        # A coherent signal at its own shot noise reads that factor on the split reference.
        assert D.referenced_ratio(1.0, 3.7e-23, signal_over_reference=factor) == exact(factor)
    assert D.split_reference_factor([[1, 1], [0.3+0.4j, 0.5]], (1.4e-4, 8e-5)).tolist() == [1.0, 1.0]
    # The electronic weight counts like a response.
    assert D.split_reference_factor([[1, 1]], (1.4e-4, 8e-5), 0.9) == exact(
        D.split_reference_factor([[1, 0.9]], (1.4e-4, 8e-5)))
    with pytest.raises(ValueError):
        D.split_reference_factor([[1, 1]], (0.0, 0.0))


def test_existing_operations_keep_their_bits():
    f = np.array([1e5, 7.3e5, 4e6])
    delays, gains = (1.3e-9, -0.4e-9), (0.97, 1.02+0.01j)
    assert D.photodiode_arm_response(f, delays, gains=gains).tobytes() == \
        D.delayed_arm_response(f, delays, gains).tobytes()
    for ratio, shot, inside, outside in ((0.16, 3.7e-23, 1e-25, 2e-24), (0.7, 1.1e-22, 0.0, 0.0)):
        old = (ratio*shot+inside)/(shot+inside)+outside/(shot+inside)
        assert D.referenced_ratio(ratio, shot, in_reference_psd=inside, outside_psd=outside) == old


@pytest.mark.parametrize("call", [
    lambda: D.transimpedance_shape([np.nan], 1e6, 1.0),
    lambda: D.transimpedance_shape([1e6], 0.0, 1.0),
    lambda: D.transimpedance_parameters(1e5, 1e9, 0.0, 0.0),
    lambda: D.transimpedance_figures(1e6, -1.0),
    lambda: D.transimpedance_noise_coefficients(1e5, -1.0),
    lambda: D.photodiode_arm_response([1e6], time_constants_s=(-1e-9, 0.0)),
    lambda: D.common_mode_rejection([[1, 1, 1]], (1.0, 1.0)),
])
def test_bad_inputs_are_refused(call):
    with pytest.raises(ValueError):
        call()
