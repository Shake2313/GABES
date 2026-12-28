"""Fits of etalon transmission scans on synthetic data (ET10).

    python -m pytest -q tests/test_sabes_etalon_scan.py

All scans here are made up from the calibrated filter. Acceptance on real scans
belongs to the calibration campaign.
"""
import math
import tracemalloc

import numpy as np
import pytest

from sabes.beamline import build_source_chain
from sabes.calibration import default_calibration
from sabes.devices import EtalonFilter
from sabes.etalon_scan import (Estimate, ScanRefused, StageScan, carrier_ratio, fit_stage,
                               fit_temperature_scan, read_scan, two_stage_test)

RATE = -2.39e9
NOISE = 0.01
FREQUENCY = np.linspace(-20e9, 20e9, 401)
STAGE = EtalonFilter(17e9, 0.95e9, peak_transmission=0.80, leak=0.0765)
FILTER = build_source_chain().etalon_filters[0]
CARRIER_OFFSET = -FILTER.center_offset_hz


def _curve(center, stage=STAGE, frequency=FREQUENCY):
    return np.array([stage.transmission(nu - center) for nu in frequency])


def _scans(seed, temperatures=(40.0, 40.5, 41.0, 41.5), sigma=NOISE, power=1):
    noise = np.random.default_rng(seed)
    return [StageScan(FREQUENCY,
                      _curve(-3e9 + RATE * (t - 40.0)) ** power
                      + noise.normal(0.0, NOISE, FREQUENCY.size), t, sigma)
            for t in temperatures]


def test_pulls_of_the_five_parameters():
    truth = np.array([17e9, 0.95e9, 0.80, 0.0765, RATE])
    pulls = []
    for seed in range(100):
        fit = fit_stage(_scans(seed))
        found = (fit.fsr_hz, fit.fwhm_hz, fit.peak_transmission, fit.floor,
                 fit.temperature_rate)
        pulls.append([(e.value - t) / e.sigma for e, t in zip(found, truth)])
    mean, spread = np.mean(pulls, axis=0), np.std(pulls, axis=0, ddof=1)
    assert np.all(np.abs(mean) < 0.3), mean
    assert np.all((spread > 0.8) & (spread < 1.2)), spread


def test_long_trace_needs_little_memory():
    frequency = np.linspace(-20e9, 20e9, 100_000)
    noise = np.random.default_rng(3).normal(0.0, NOISE, frequency.size)
    scan = StageScan(frequency, _curve(-3e9, frequency=frequency) + noise, 40.0, NOISE)
    tracemalloc.start()
    fit = fit_stage([scan])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100e6
    assert abs(fit.fsr_hz.value - 17e9) < 5.0 * fit.fsr_hz.sigma
    assert abs(fit.fwhm_hz.value - 0.95e9) < 5.0 * fit.fwhm_hz.sigma


def test_noise_is_found_when_it_is_not_given():
    fit = fit_stage(_scans(1, sigma=None))
    assert 0.7 < fit.reduced_chi_square < 1.4
    assert fit.fsr_hz.value == pytest.approx(17e9, rel=1e-3)
    with pytest.raises(ScanRefused, match="give sigma"):
        fit_stage([StageScan(FREQUENCY, np.full(FREQUENCY.shape, 0.5), 40.0)])


def test_order_count_ambiguity_is_reported_with_every_rate():
    """Two scans 5 K apart: one more or one fewer peak in between fits as well."""
    fit = fit_stage(_scans(2, temperatures=(40.0, 45.0)))
    assert fit.temperature_rate is None
    rates = [rate.value for rate in fit.rate_candidates]
    assert len(rates) == 2
    assert rates[1] - rates[0] == pytest.approx(-17e9 / 5.0, rel=1e-3)
    assert min(abs(rate - RATE) for rate in rates) < 5e6
    # A third scan in between settles it.
    settled = fit_stage(_scans(2, temperatures=(40.0, 41.0, 45.0)))
    assert settled.temperature_rate.value == pytest.approx(RATE, rel=2e-3)


def test_one_temperature_gives_no_rate():
    fit = fit_stage(_scans(3, temperatures=(40.0,)))
    assert fit.rate_candidates == () and fit.temperature_rate is None


def test_temperature_scan_at_one_laser_frequency():
    temperature = np.linspace(30.0, 50.0, 801)
    signal = np.array([STAGE.transmission(-RATE * (t - 38.0)) for t in temperature])
    signal += np.random.default_rng(4).normal(0.0, NOISE, signal.size)
    fit = fit_temperature_scan(temperature, signal, Estimate(17e9, 2e7), sigma=NOISE)
    assert abs(fit.temperature_rate.value - RATE) < 4.0 * fit.temperature_rate.sigma
    assert abs(fit.fwhm_hz.value - 0.95e9) < 4.0 * fit.fwhm_hz.sigma
    assert fit.temperature_rate.sigma > 2e7 / 17e9 * abs(fit.temperature_rate.value)


@pytest.mark.parametrize("stages", [2, 1])
def test_two_stages_are_refused_when_declared_and_when_found(stages):
    match = "one stage" if stages == 2 else "line shape"
    with pytest.raises(ScanRefused, match=match):
        fit_stage(_scans(5, power=2), stages=stages)


def test_two_detuned_stages_are_refused():
    noise = np.random.default_rng(6)
    signal = _curve(0.0) * _curve(0.6e9) + noise.normal(0.0, NOISE, FREQUENCY.size)
    with pytest.raises(ScanRefused, match="line shape"):
        fit_stage([StageScan(FREQUENCY, signal, 40.0, NOISE)])


def test_a_scan_shorter_than_one_spacing_is_refused():
    frequency = np.linspace(-3e9, 3e9, 301)
    signal = _curve(0.0, frequency=frequency)
    signal = signal + np.random.default_rng(7).normal(0.0, NOISE, signal.size)
    with pytest.raises(ScanRefused, match="less than one spacing"):
        fit_stage([StageScan(frequency, signal, 40.0, NOISE)], fsr_hz=17e9)


def test_csv_reading():
    text = "Frequency (GHz);T (%);sigma\r\n" + "\r\n".join(
        f"{x / 1e9:.6f};{100 * y:.6f};1.0" for x, y in zip(FREQUENCY, _curve(0.0)))
    for data in (text, text.encode("utf-16"), text.encode("cp949")):
        scan = read_scan(data, 40.0, percent=True)
        np.testing.assert_allclose(scan.frequency_hz, FREQUENCY, atol=1e3)
        np.testing.assert_allclose(scan.transmission, _curve(0.0), atol=1e-8)
        np.testing.assert_allclose(scan.sigma, 0.01)
    assert read_scan("1,0.5\n2,0.6\n", 40.0).sigma is None
    with pytest.raises(ScanRefused, match="no numeric rows"):
        read_scan("a,b\nc,d\n", 40.0)


@pytest.mark.parametrize("value, compatible", [
    (0.0266, ("ideal Airy",)), (0.1196, ("fitted floor",)), (0.07, ())])
def test_one_stage_ratio_separates_ideal_from_floor(value, compatible):
    peak = Estimate(0.80, 0.008)
    answer = carrier_ratio(Estimate(value * 0.80, 0.004), peak, FILTER, CARRIER_OFFSET)
    assert answer.predicted["ideal Airy"] == pytest.approx(0.027, abs=1e-3)
    assert answer.predicted["fitted floor"] == pytest.approx(0.120, abs=1e-3)
    assert answer.ratio.value == pytest.approx(value) and not answer.is_upper_limit
    assert answer.compatible == compatible
    assert "return" not in repr(answer)


def test_ratio_at_the_noise_floor_is_only_an_upper_limit():
    answer = carrier_ratio(Estimate(0.04, 0.004), Estimate(0.80, 0.008), FILTER,
                           CARRIER_OFFSET, instrument_floor=0.04)
    assert answer.is_upper_limit
    assert answer.ratio.value == pytest.approx((0.04 + 0.012) / 0.80)
    assert answer.compatible == ("ideal Airy",)


@pytest.mark.parametrize("before, after, floor, verdict", [
    (0.0050, 0.0010, 1e-4, "seen"), (0.0050, 0.0049, 1e-4, "not seen"),
    (0.0010, 0.0002, 2e-3, "not testable")])
def test_two_stage_test(before, after, floor, verdict):
    result = two_stage_test(Estimate(before, 1e-4), Estimate(after, 1e-4), "isolator",
                            instrument_floor=floor)
    assert result.returning_light == verdict
    assert (result.share is None) is (verdict != "seen")
    if verdict == "seen":
        assert result.share == pytest.approx(0.8)
        assert result.difference.sigma == pytest.approx(math.sqrt(2) * 1e-4)


def test_returning_light_is_never_claimed_from_one_stage():
    with pytest.raises(ScanRefused, match="two stages"):
        two_stage_test(Estimate(0.005, 1e-4), Estimate(0.001, 1e-4), "gap", stages=1)
    with pytest.raises(ValueError, match="change must be"):
        two_stage_test(Estimate(0.005, 1e-4), Estimate(0.001, 1e-4), "coating")
    assert not hasattr(fit_stage(_scans(8)), "returning_light")


def test_fitted_values_are_only_proposed():
    before = default_calibration().to_dict()
    proposal = fit_stage(_scans(9)).proposal("synthetic scan")
    assert set(proposal) == {"etalon_fsr_hz", "etalon_fwhm_hz", "etalon_peak_transmission",
                             "etalon_leak"}
    for record in proposal.values():
        assert record.evidence["role"] == "proposal" and not record.applicable
        assert record.evidence["uncertainty"] > 0.0 and "Not applied" in record.note
    assert default_calibration().to_dict() == before
