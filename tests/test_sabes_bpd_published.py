"""The balanced-detector module against published numbers (BD09).

Each expected value is a printed one, or follows from a printed formula with the numbers
of that source. Records: references/balanced_detectors/papers.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gabes import constants, decibel, detection as D, spectrum_analyzer as sa
from sabes import bpd_calibration
from sabes.balanced_detector import GAIN_SETTINGS, BalancedPhotodetector, NotAvailable, gain_map

PAPERS = Path(__file__).parents[1]/"references"/"balanced_detectors"/"papers"
SIM = (111e-6, 109e-6)


def paper(name):
    return json.loads((PAPERS/f"{name}.json").read_text(encoding="utf-8"))


def result(record, experiment, quantity):
    chosen = next(e for e in record["experiments"] if e["experiment_id"] == experiment)
    return next(r["value"] for r in chosen["results"] if r["quantity"] == quantity)


def rejection_db(**options):
    h = D.photodiode_arm_response(1e6, **options)
    return 20*math.log10(D.common_mode_rejection(h, (1.0, 1.0))[0])


def test_c06_jasperse_2011_equation_5_with_unequal_arms():
    """NF = 1 + 2(G - 1)[G(eta_a - eta_b)^2 - eta_b^2]/[G eta_a + (G - 1) eta_b]."""
    for gain, a, b in ((15, 0.9, 0.8), (4, 0.95, 0.85), (9, 0.7, 0.9), (2, 1.0, 1.0)):
        ch, sh = math.sqrt(gain), math.sqrt(gain-1)
        transfer = np.array([[ch, 0, 0, sh], [0, ch, sh, 0], [0, sh, ch, 0], [sh, 0, 0, ch]])
        law = D.squeezing_ratio(D.excess_covariance(0.5*transfer@transfer.T),
                                D.intensity_difference_weights((ch, sh), (1, 1), 1.0), (a, b, a, b))
        assert law == pytest.approx(
            1+2*(gain-1)*(gain*(a-b)**2-b**2)/(gain*a+(gain-1)*b), abs=1e-13)


def test_c10_hobbs_1997_path_for_forty_decibels_at_one_megahertz():
    """Eq. (16): 0.01 rad at 1 MHz is 48 cm of path. The 2019 PDB4xx manual shows about 480 mm."""
    for length in (0.48, 0.477):
        assert rejection_db(delays_s=(0.0, length/constants.C_LIGHT)) == pytest.approx(40.0, abs=0.1)


def test_c05_thorlabs_rejection_bounds_the_mismatch_of_the_magnitudes():
    """More than 25 dB: the two arms agree within 5.6 %."""
    bound = 10**(-25/20)
    assert bound == pytest.approx(0.056, abs=5e-4)
    assert rejection_db(gains=(1.0, 1.0-bound)) == pytest.approx(25.0, abs=1e-9)


def test_c12_appel_2007_equivalent_efficiency():
    """Eq. (12)-(14): eta_eq = (S - 1)/S with S = (shot + dark)/dark."""
    own = BalancedPhotodetector.from_calibration()
    clearance = 10**(own.clearance_db([1e5], SIM)[0]/10)
    s = clearance+1
    # Read against a trace that holds the dark noise, squeezing of 0.2 looks like after eta_eq.
    seen = D.referenced_ratio(0.2, clearance, in_reference_psd=1.0)
    assert seen == pytest.approx(1-(s-1)/s*(1-0.2), rel=1e-12)


def test_c03_clearance_of_the_sim_2025_operating_point():
    """220 uW in total at the photodiodes; both conventions of the amplifier noise.

    The electronics rise as A + B f^2, so the clearance falls with frequency. With a flat
    noise it was 11.26 and 10.48 dB at every frequency.
    """
    for data_sheet_noise, expected in ((True, (22.59, 16.73)), (False, (21.81, 15.95))):
        own = BalancedPhotodetector.from_calibration(data_sheet_noise=data_sheet_noise)
        assert own.clearance_db([1e5, 1e6], SIM) == pytest.approx(expected, abs=5e-3)


def test_c15_gains_that_can_hold_the_sim_2025_operating_point():
    """The paper used 1e5 V/A. At 220 uW in total only that and 1e6 V/A have a window."""
    windows = gain_map(BalancedPhotodetector.from_calibration(), SIM, analysis_frequency_hz=1e5,
                       noise_peak_factor=0.0)
    usable = [w.gain_v_per_a for w in windows if w.floor_w < sum(SIM) < w.ceiling_w]
    assert usable == [1e5, 1e6]


def test_the_gain_table_repeats_its_two_records():
    manual, web = paper("thorlabs_pdb4xx_manual_2014"), paper("thorlabs_pdb450a_web_table")
    for gain, row in GAIN_SETTINGS.items():
        name = f"{gain:.0e}"
        assert row.bandwidth_hz == pytest.approx(1e6*result(manual, f"gain_{name}", "bandwidth"))
        assert row.rf_swing_v == result(manual, f"gain_{name}", "rf_swing")
        assert row.output_noise_rms_v == pytest.approx(
            1e-3*result(manual, f"gain_{name}", "output_noise_rms"))
        assert row.nep_w_per_rthz == pytest.approx(1e-12*result(web, f"nep_{name}", "nep"))


def fig3a(quantity):
    """(MHz, dBm, error dB) of one trace read off Sim et al. (2025) Fig. 3(a)."""
    chosen = next(e for e in paper("sim_2025_scirep")["experiments"]
                  if e["experiment_id"] == "fig3a_traces")
    return [(float(r["basis"].split()[0]), r["value"], round(r["upper"] - r["value"], 1))
            for r in chosen["results"] if r["quantity"] == quantity]


def test_the_sim_2025_dark_table_is_the_recorded_reading():
    assert list(bpd_calibration.SIM_2025_FIG3A_ELEC) == fig3a("electronic_noise_level")
    for _, value, error in fig3a("electronic_noise_level") + fig3a("sql_level"):
        assert 0.2 < error <= 0.6


def test_an_analyser_trace_returns_through_the_divider_to_its_level():
    """V^2/Hz at the open RF output, back through gabes.spectrum_analyzer, gives the dBm read."""
    levels = np.array([-89.7, -79.9])
    v2 = bpd_calibration.analyser_trace_v2_per_hz(levels, 30e3)
    loaded, _ = sa.current_psd_to_loaded_power_psd(v2 / 1e10, 1e5, gain_convention="open_circuit")
    np.testing.assert_allclose(decibel.watt_to_dbm_array(loaded * 30e3), levels, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        bpd_calibration.analyser_trace_v2_per_hz(-90.0, 0.0)


def test_the_published_dark_is_one_more_source_and_enters_no_caller():
    measured = bpd_calibration.sim_2025_dark()
    assert measured.fixed == ("output dark noise",)
    assert "analyser floor" in measured.detector.source
    own = BalancedPhotodetector.from_calibration(measured=measured.detector)
    assert own.routes["electronics"] == "measured"
    assert {k: v for k, v in own.routes.items() if k != "electronics"} == {
        "responsivity": "datasheet", "transfer": "datasheet",
        "arm magnitude": "datasheet", "arm phase": "datasheet"}
    assert BalancedPhotodetector.from_calibration().routes["electronics"] == "datasheet"
    # 0.85 pA/rtHz at 150 kHz, the trace ends at 4 MHz and the table with it.
    assert math.sqrt(own.dark_psd([1.5e5])[0]) == pytest.approx(0.8452e-12, rel=1e-3)
    assert np.isnan(own.dark_psd([4.0e6])[0])
    with pytest.raises(NotAvailable):
        own.detector_response([4.0e6], powers_w=SIM)


def test_the_published_dark_rises_where_the_data_sheet_route_stays_flat():
    """Evidence for D1 and D2 of BD10; it decides nothing.

    From 0.3 MHz to 3.95 MHz the shot noise (SQL - Elec.) falls 2.5 dB against 2.9 dB of the
    one-pole 4 MHz response, while Elec. rises by 10 dB. At 150 kHz Elec. lies 6.3 dB under
    the data-sheet NEP times 0.53 A/W.
    """
    elec, sql = dict((f, v) for f, v, _ in fig3a("electronic_noise_level")), \
        dict((f, v) for f, v, _ in fig3a("sql_level"))

    def shot_dbm(f):
        return decibel.watt_to_dbm(decibel.dbm_to_watt(sql[f]) - decibel.dbm_to_watt(elec[f]))

    pole_db = decibel.power_db(sa.single_pole_power_response(3.95e6, 4e6)
                               / sa.single_pole_power_response(0.3e6, 4e6))
    assert shot_dbm(0.3) - shot_dbm(3.95) == pytest.approx(2.51, abs=0.01)
    assert pole_db == pytest.approx(-2.93, abs=0.01)
    assert elec[3.95] - elec[0.3] == pytest.approx(10.4, abs=1e-9)
    stock = BalancedPhotodetector.from_calibration(data_sheet_noise=True)
    published = BalancedPhotodetector.from_calibration(measured=bpd_calibration.sim_2025_dark().detector)
    gap = decibel.power_db(stock.amplifier_noise_a_per_rthz ** 2 / published.dark_psd([1.5e5])[0])
    assert gap == pytest.approx(6.31, abs=0.01)


def test_the_data_sheet_law_draws_the_published_dark_on_the_analyser():
    """A + B f^2 with the NEP as its band figure, through the one-pole response and the
    DSA875 floor added once, against every Elec. point of Fig. 3(a) within its reading
    error plus 0.6 dB. Before, a flat noise was 7.5 dB high at 150 kHz and 5 dB low at 4 MHz.
    """
    own = BalancedPhotodetector.from_calibration()
    f, level, error = (np.array(column) for column in zip(*fig3a("electronic_noise_level")))
    f = f * 1e6
    per_v2, _ = sa.current_psd_to_loaded_power_psd(1.0, 1.0, gain_convention="open_circuit")
    detector_w = own.power_gain(f) * own.dark_psd(f) * per_v2 * 30e3
    floor_w = decibel.dbm_to_watt(-138.0) * 30e3
    drawn = decibel.watt_to_dbm_array(detector_w + floor_w)
    assert np.all(np.abs(drawn - level) <= error + 0.6)
    assert np.sqrt(np.mean((drawn - level) ** 2)) < 0.4



def test_c03_clearance_of_the_sim_2025_operating_point_with_the_published_dark():
    """At 150 kHz: 17.6 dB from SABES shot noise, 16.7 dB from the two read traces.

    The 0.9 dB between them is the SABES shot noise of 220 uW above the read SQL - Elec.
    """
    own = BalancedPhotodetector.from_calibration(measured=bpd_calibration.sim_2025_dark().detector)
    assert own.clearance_db([1.5e5], SIM)[0] == pytest.approx(17.57, abs=0.01)
    elec, sql = (decibel.dbm_to_watt(dict((f, v) for f, v, _ in fig3a(q))[0.15])
                 for q in ("electronic_noise_level", "sql_level"))
    assert decibel.power_db((sql - elec) / elec) == pytest.approx(16.71, abs=0.01)
