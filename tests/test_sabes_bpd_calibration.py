"""What bench traces of the balanced detector fix (BD06, constraints C19 and C20).

Each row of docs/sabes_bpd/design.md section 6 has a test that shows what is fixed and
what is not. All traces are synthetic, from a detector whose parameters are known.
"""
import math

import numpy as np
import pytest

from gabes import constants, detection as D
from sabes import balanced_detector as B
from sabes import bpd_calibration as Q

AXIS = np.linspace(1e5, 5e6, 25)
MONITOR = B.sa.PDB450A_MONITOR_GAIN_V_PER_A
POWERS = np.array([20e-6, 50e-6, 90e-6, 140e-6, 200e-6])
PROBE = B.DiodeArm(responsivity_a_per_w=0.581, time_constant_s=1.4e-9)
CONJUGATE = B.DiodeArm(responsivity_a_per_w=0.566, time_constant_s=0.9e-9, delay_s=0.8e-9)


def truth(**changes):
    arms = {"probe": PROBE, "conjugate": CONJUGATE, **changes}
    return B.BalancedPhotodetector.from_calibration(
        stage=B.AmplifierStage(9.1e6, 2.6, 3.1e-24, 1.9e-37), **arms)


def dark(own):
    return own.power_gain(AXIS)*own.dark_psd(AXIS)


def one_arm(own, arm, *, rin=0.0, powers=POWERS):
    """(Monitor voltage, spectra) of one arm; ``rin`` is the noise of the laser."""
    current = own.responsivities_a_per_w[arm]*powers
    transfer = own.power_gain(AXIS)*np.abs(own.arm_response(AXIS)[:, arm])**2
    light = D.shot_noise_current_psd(current)[:, None]+rin*current[:, None]**2
    return current*MONITOR, dark(own)+transfer*light


def sweep(own, arm, **options):
    monitor, spectra = one_arm(own, arm, **options)
    return Q.arm_sweep(AXIS, monitor, spectra, powers_w=options.get("powers", POWERS))


def tones(own, currents=(6e-5, 6e-5), depth=1e-3):
    vectors = own.arm_response(AXIS)*np.asarray(currents)*depth
    gain = own.power_gain(AXIS)
    return Q.common_mode(AXIS, gain*np.abs(vectors[:, 0])**2, gain*np.abs(vectors[:, 1])**2,
                         gain*np.abs(vectors[:, 0]-vectors[:, 1])**2)


def test_c19_one_arm_sweeps_return_the_transfer_and_the_responsivity():
    own = truth()
    for arm, given in enumerate((PROBE, CONJUGATE)):
        for rin in (0.0, 3e-15):
            got = sweep(own, arm, rin=rin)
            expected = own.power_gain(AXIS)*np.abs(own.arm_response(AXIS)[:, arm])**2
            assert got.transfer_v2_per_a2 == pytest.approx(expected, rel=1e-10)
            assert got.dark_v2_per_hz == pytest.approx(dark(own), rel=1e-9)
            assert got.responsivity_a_per_w == pytest.approx(given.responsivity_a_per_w, rel=1e-12)
            assert got.laser_rin_per_hz == pytest.approx(np.full(len(AXIS), rin), abs=1e-23)
    # Without a power meter the responsivity stays open.
    monitor, spectra = one_arm(own, 0)
    assert Q.arm_sweep(AXIS, monitor, spectra).responsivity_a_per_w is None


def test_c19_common_modulation_returns_rejection_ratio_and_the_size_of_the_phase():
    own, currents = truth(), (6e-5, 5.7e-5)
    h, got = own.arm_response(AXIS), tones(truth(), currents)
    assert got.rejection == pytest.approx(D.common_mode_rejection(h, currents), rel=1e-10)
    assert got.magnitude_ratio*currents[0]/currents[1] == pytest.approx(
        np.abs(h[:, 1]/h[:, 0]), rel=1e-12)
    phase = np.angle(h[:, 1]/h[:, 0])
    assert got.phase_magnitude_rad == pytest.approx(np.abs(phase), rel=1e-9)
    # The same three tones come from the mirrored pair: the sign is not in them.
    mirrored = tones(truth(probe=B.DiodeArm(time_constant_s=1.4e-9),
                           conjugate=B.DiodeArm(time_constant_s=1.4e-9, delay_s=1e-9)))
    direct = tones(truth(probe=B.DiodeArm(time_constant_s=1.4e-9),
                         conjugate=B.DiodeArm(time_constant_s=1.4e-9, delay_s=-1e-9)))
    for name in ("rejection", "phase_magnitude_rad", "magnitude_ratio"):
        assert getattr(mirrored, name) == pytest.approx(getattr(direct, name), rel=1e-9)


def test_a_known_path_adds_the_sign_and_leaves_delay_and_rc_mixed():
    length = 0.30
    for shift in (0.8e-9, -0.8e-9):
        arm = B.DiodeArm(time_constant_s=1.4e-9, delay_s=shift)
        longer = B.DiodeArm(time_constant_s=1.4e-9, delay_s=shift+length/constants.C_LIGHT)
        own = truth(probe=B.DiodeArm(time_constant_s=1.4e-9), conjugate=arm)
        after = truth(probe=B.DiodeArm(time_constant_s=1.4e-9), conjugate=longer)
        phase = Q.signed_phase(AXIS, tones(own).phase_magnitude_rad,
                               tones(after).phase_magnitude_rad, length)
        assert phase == pytest.approx(2*np.pi*AXIS*shift, rel=1e-9)
    # 1 ns of delay and 1 ns of RC turn the phase alike far below 1/(2 pi RC).
    low = np.array([1e4, 1e5])
    delay, rc = (np.angle(D.photodiode_arm_response(low, **{key: (0.0, 1e-9)})[:, 1])
                 for key in ("delays_s", "time_constants_s"))
    assert delay == pytest.approx(rc, rel=1e-6)


def test_exchanged_beams_split_optics_from_detector():
    optical, diode = (0.93, 0.88), (0.57, 0.552)
    direct = [t*k for t, k in zip(optical, diode)]
    exchanged = [optical[1]*diode[0], optical[0]*diode[1]]
    detector_ratio, optical_ratio = Q.exchanged_arms(direct, exchanged)
    assert detector_ratio == pytest.approx(diode[1]/diode[0], rel=1e-12)
    assert optical_ratio == pytest.approx(optical[1]/optical[0], rel=1e-12)


def test_the_dark_trace_alone_leaves_the_transfer_and_the_noise_mixed():
    own = truth()
    result = Q.calibrate(AXIS, 1e5, "synthetic", dark_v2_per_hz=dark(own))
    assert result.fixed == ("output dark noise",) and "Z apart from A and B" in result.open
    # Twice the transfer with half the noise gives the same trace.
    other = B.BalancedPhotodetector.from_calibration(
        stage=B.AmplifierStage(9.1e6, 2.6, 3.1e-24/2, 1.9e-37/2))
    assert 2*other.power_gain(AXIS)*other.dark_psd(AXIS) == pytest.approx(dark(own), rel=1e-12)
    # With the transfer from the sweeps, A and B follow.
    white, quadratic = Q.noise_coefficients(AXIS, dark(own), own.power_gain(AXIS))
    assert (white, quadratic) == (pytest.approx(3.1e-24, rel=1e-10), pytest.approx(1.9e-37, rel=1e-10))


def test_balanced_light_checks_the_split_reference():
    own, currents = truth(), (4e-5, 4e-5)
    h2 = np.abs(own.arm_response(AXIS))**2
    trace = dark(own)+own.power_gain(AXIS)*D.shot_noise_current_psd(h2@np.array(currents))
    result = Q.calibrate(AXIS, 1e5, "synthetic", dark_v2_per_hz=dark(own), probe=sweep(own, 0),
                         conjugate=sweep(own, 1), balanced=(*currents, trace))
    assert result.reference_check == pytest.approx(np.ones(len(AXIS)), rel=1e-9)
    with pytest.raises(ValueError, match="compared"):
        Q.calibrate(AXIS, 1e5, "synthetic", balanced=(*currents, trace))


def test_a_twin_power_sweep_splits_the_ratio_from_the_floor():
    own = truth()
    probe, conjugate = sweep(own, 0), sweep(own, 1)
    total = np.array([2e-5, 5e-5, 8e-5, 1.2e-4])
    half = 0.5*own.power_gain(AXIS)*(np.abs(own.arm_response(AXIS))**2).sum(axis=1)
    scatter = 2e-14             # pump light that stays when the seed changes
    spectra = dark(own)+scatter+0.31*half*D.shot_noise_current_psd(total)[:, None]
    ratio, _, floor = Q.twin_sweep(AXIS, total, spectra, probe, conjugate)
    assert ratio == pytest.approx(np.full(len(AXIS), 0.31), rel=1e-9)
    # The floor is the sum of both; the dark trace takes the electronics out.
    assert floor-dark(own) == pytest.approx(np.full(len(AXIS), scatter), rel=1e-6)


def test_c19_the_measured_route_repeats_the_detector_that_made_the_traces():
    own, length = truth(), 0.3
    after = truth(conjugate=B.DiodeArm(0.566, time_constant_s=0.9e-9,
                                       delay_s=0.8e-9+length/constants.C_LIGHT))
    result = Q.calibrate(AXIS, 1e5, "synthetic traces", dark_v2_per_hz=dark(own), probe=sweep(own, 0),
                         conjugate=sweep(own, 1), modulation=tones(own), delayed=tones(after),
                         extra_path_m=length)
    got = B.BalancedPhotodetector.from_calibration(measured=result.detector)
    assert got.route_label == "measured"
    powers = (1.2e-4, 0.9e-4)
    assert got.responsivities_a_per_w == (pytest.approx(0.581, rel=1e-12), pytest.approx(0.566, rel=1e-12))
    assert got.clearance_db(AXIS, powers) == pytest.approx(own.clearance_db(AXIS, powers), abs=1e-8)
    a, b = got.arm_response(AXIS), own.arm_response(AXIS)
    assert a[:, 1]/a[:, 0] == pytest.approx(b[:, 1]/b[:, 0], rel=1e-9)
    assert "sign of the phase between the arms" not in result.open
    assert "path delay apart from the RC of a diode" in result.open
    # C20: nothing beyond the traces.
    with pytest.raises(B.NotAvailable):
        got.detector_response([5.1e6])


def test_uncertainties_cover_the_scatter_of_noisy_traces():
    """300 repeated benches with 1000 averages per point."""
    own, rng, averages = truth(), np.random.default_rng(5), 1000
    monitor, clean = one_arm(own, 0, rin=3e-15)
    expected = own.power_gain(AXIS)*np.abs(own.arm_response(AXIS)[:, 0])**2
    pulls = []
    for _ in range(300):
        noisy = clean*rng.gamma(averages, 1/averages, clean.shape)
        got = Q.arm_sweep(AXIS, monitor, noisy, relative_sigma=averages**-0.5)
        pulls.append((got.transfer_v2_per_a2-expected)/got.transfer_sigma)
    pulls = np.array(pulls)
    assert abs(pulls.mean()) < 0.05 and pulls.std() == pytest.approx(1.0, abs=0.05)
    # Without a stated uncertainty the scatter about the fit gives the scale.
    free = Q.arm_sweep(AXIS, monitor, noisy)
    assert 0.2 < np.median(free.transfer_sigma/got.transfer_sigma) < 5


def test_modulation_noise_on_a_matched_pair_gives_zero_and_impossible_tones_are_refused():
    p = np.array([1.0, 1.0])
    got = Q.common_mode([1e6, 2e6], p, p*1.0002, [0.0, 1e-12])
    assert got.phase_magnitude_rad.tolist() == [0.0, 0.0] and np.isinf(got.rejection[0])
    with pytest.raises(ValueError, match="larger than the sum"):
        Q.common_mode([1e6, 2e6], p, p, [4.5, 1.0])


@pytest.mark.parametrize("call", [
    lambda: Q.arm_sweep(AXIS, [0.1, 0.2, 0.3], np.ones((3, len(AXIS)))),
    lambda: Q.arm_sweep(AXIS, [0.1, 0.2, 0.3, 0.3], np.ones((4, len(AXIS)))),
    lambda: Q.arm_sweep(AXIS, [0.1, 0.2, 0.3, 0.4], np.ones((4, 3))),
    lambda: Q.arm_sweep(AXIS, [0.1, 0.2, 0.3, 0.4], np.ones((4, len(AXIS)))*np.array([[4], [3], [2], [1]])),
    lambda: Q.signed_phase(AXIS, AXIS*0, AXIS*0, 0.0),
    lambda: Q.exchanged_arms((1.0, 1.0), (0.0, 1.0)),
    lambda: Q.calibrate(AXIS, 1e5, "synthetic"),
    lambda: Q.calibrate(AXIS, 1e5, "", dark_v2_per_hz=np.ones(len(AXIS))),
])
def test_traces_that_fix_nothing_are_refused(call):
    with pytest.raises(ValueError):
        call()


def test_the_monitor_gives_the_current():
    own = truth()
    monitor, spectra = one_arm(own, 0)
    double = Q.arm_sweep(AXIS, monitor, spectra, monitor_gain_v_per_a=2*MONITOR)
    # A wrong Monitor gain goes straight into the transfer: it is a data-sheet value.
    assert double.transfer_v2_per_a2 == pytest.approx(2*sweep(own, 0).transfer_v2_per_a2, rel=1e-9)
    assert math.isclose(MONITOR, 1e4/0.53)
