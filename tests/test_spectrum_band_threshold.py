"""Band, crossing and refinement share one roundoff-aware threshold side."""

import numpy as np
import pytest

from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.spectrum_analysis import (
    THRESHOLD_ROUNDOFF_RTOL, SpectralTrace, analyze_squeezing_bands)

ULP_BELOW_ONE = np.nextafter(1., 0.)
ULP_ABOVE_ONE = np.nextafter(1., 2.)


def _trace(ratio, valid=None, converged=None):
    axis = AnalysisFrequencyAxis.from_hz(np.arange(1, len(ratio) + 1) * 1e6)
    return SpectralTrace(axis, np.asarray(ratio, float), "source", "unit test",
                         valid=valid, converged=converged)


def test_zero_density_vacuum_roundoff_is_not_a_band():
    # The reproduced zero-density beta ratio.
    ratio = [1., .9999999999999998, 1., ULP_BELOW_ONE, 1.]
    result = analyze_squeezing_bands(_trace(ratio))
    assert result.status == "no_squeezing"
    assert result.bands == ()
    assert result.minimum_ratio == .9999999999999998          # raw value kept
    assert result.threshold_rtol == THRESHOLD_ROUNDOFF_RTOL


@pytest.mark.parametrize("value", [ULP_BELOW_ONE, 1., ULP_ABOVE_ONE])
def test_one_ulp_either_side_of_threshold_counts_as_equality(value):
    result = analyze_squeezing_bands(_trace([1.2, value, 1.2]))
    assert result.bands == ()


def test_strict_rtol_zero_recovers_the_raw_comparison():
    result = analyze_squeezing_bands(_trace([1., .9999999999999998, 1.]), threshold_rtol=0.)
    assert len(result.bands) == 1


def test_exact_threshold_sample_is_an_exact_crossing_edge():
    result = analyze_squeezing_bands(_trace([1.3, ULP_ABOVE_ONE, .5, .4, ULP_BELOW_ONE, 1.3]))
    (band,) = result.bands
    assert band.lower.refinement_status == band.upper.refinement_status == "exact_sample"
    assert (band.lower.frequency_hz, band.upper.frequency_hz) == (2e6, 5e6)
    assert band.width_hz == 3e6


def test_true_narrow_dip_is_kept():
    ratio = [1., 1., 1 - 1e-6, 1., 1.]
    result = analyze_squeezing_bands(_trace(ratio))
    (band,) = result.bands
    assert band.sample_count == 1
    assert band.minimum_ratio == 1 - 1e-6
    assert band.lower.refinement_status == "exact_sample"


def test_interpolated_crossing_uses_raw_ratios():
    result = analyze_squeezing_bands(_trace([2., .5, .5, 2.]))
    (band,) = result.bands
    assert band.lower.refinement_status == "interpolated"
    assert band.lower.frequency_hz == pytest.approx(1e6 + (1. - 2.) / (.5 - 2.) * 1e6)


def test_invalid_and_unconverged_gaps_censor_edges():
    ratio = [.5, .5, np.nan, .5, .5, .5]
    converged = np.array([True, True, True, True, False, True])
    result = analyze_squeezing_bands(_trace(ratio, converged=converged))
    kinds = [(b.lower.kind, b.upper.kind) for b in result.bands]
    assert kinds == [("domain", "invalid"), ("invalid", "unconverged"), ("unconverged", "domain")]
    assert result.status == "bands_found"
    assert result.invalid_sample_count == 1 and result.unconverged_sample_count == 1
    assert all(b.width_hz is None for b in result.bands)


def test_refinement_treats_roundoff_equality_as_the_crossing():
    # Continuous provider whose plateau sits one ulp below threshold on
    # x in [0.4, 0.6] of the lower bracket; raw bisection would walk past it.
    def provider(f_hz):
        if f_hz <= 2e6:
            x = (f_hz - 1e6) / 1e6
            if .4 <= x <= .6:
                return ULP_BELOW_ONE
            return 2. - 1.5 * x if x < .4 else .5 + 1.25 * (1 - x)
        return provider(4e6 - f_hz)

    result = analyze_squeezing_bands(_trace([provider(f) for f in (1e6, 2e6, 3e6)]),
                                     crossing_evaluator=provider, crossing_tolerance_hz=1.)
    (band,) = result.bands
    assert band.lower.bracket_hz[0] == band.lower.bracket_hz[1]
    assert .4 <= (band.lower.frequency_hz - 1e6) / 1e6 <= .6
    assert result.rf_refinement_status == "refined"


def test_evaluator_must_agree_with_the_sampled_side():
    ratio = [2., .5, ULP_BELOW_ONE, 2.]
    sampled = dict(zip((1e6, 2e6, 3e6, 4e6), ratio))
    with pytest.raises(ValueError, match="bracket"):
        analyze_squeezing_bands(_trace(ratio),
                                crossing_evaluator=lambda f: 1 - 1e-11 if f == 3e6 else sampled.get(f, 1.5),
                                crossing_tolerance_hz=1.)


def test_rtol_is_bounded_to_roundoff():
    with pytest.raises(ValueError, match="rtol"):
        analyze_squeezing_bands(_trace([1., .9, 1.]), threshold_rtol=1e-9)
