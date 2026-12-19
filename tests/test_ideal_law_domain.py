"""B8 R01: domain of the ideal lossless twin-beam law and its consumers."""
import numpy as np
import pytest

from gabes import observables
from gabes.observables import (
    IDEAL_LAW_LOSSLESS_DOMAIN, IDEAL_LAW_NO_LIGHT, IDEAL_LAW_OUTSIDE_DOMAIN,
    NOISE_STATUS_IDEAL_ZERO, gain_referred_noise_dB, ideal_twin_beam_domain,
    ideal_twin_beam_noise, noise_ratio_dB,
)
from gabes.schemes import fwm


@pytest.mark.parametrize("gains, law, status", [
    ((.5, 0.), .5, IDEAL_LAW_OUTSIDE_DOMAIN),     # pure attenuation
    ((2., 1.), 1. / 3., IDEAL_LAW_LOSSLESS_DOMAIN),
    ((1., 1.), 0., IDEAL_LAW_OUTSIDE_DOMAIN),     # equal gains
    ((0., 0.), 0., IDEAL_LAW_NO_LIGHT),           # dark: zero through the floor
    ((1e6, 1e6 - 1.), 1. / (2e6 - 1.), IDEAL_LAW_LOSSLESS_DOMAIN),
])
def test_law_values_are_unchanged_and_domain_is_reported(gains, law, status):
    assert ideal_twin_beam_noise(*gains) == pytest.approx(law, rel=1e-12, abs=0.)
    assert ideal_twin_beam_domain(*gains) == status


def test_finite_compatibility_of_the_algebraic_api():
    # Track-b R01: (.5, 0) at eta = .9 gives -2.596373 dB; equal gains at eta = 1 give -inf.
    assert gain_referred_noise_dB(.5, 0., .9) == pytest.approx(-2.596373, abs=1e-6)
    assert gain_referred_noise_dB(1., 1., 1.) == -np.inf
    assert gain_referred_noise_dB(2., 1., 1.) == pytest.approx(10 * np.log10(1 / 3))
    # The zero-ratio utility is kept: an exact zero is -inf, not a finite stand-in.
    assert noise_ratio_dB(0.) == -np.inf
    assert np.isnan(noise_ratio_dB(-1e-3))
    assert NOISE_STATUS_IDEAL_ZERO == "IDEAL_ZERO"


def test_domain_handles_arrays_and_invalid_inputs():
    status = ideal_twin_beam_domain([2., np.nan, -1., 3.], [1., 1., 0., 2. + 1e-12])
    assert list(status) == [IDEAL_LAW_LOSSLESS_DOMAIN, IDEAL_LAW_OUTSIDE_DOMAIN,
                            IDEAL_LAW_OUTSIDE_DOMAIN, IDEAL_LAW_LOSSLESS_DOMAIN]


def test_legacy_algebra_path_labels_its_domain():
    center = fwm.branch_center_GHz(.9, -1)
    raw = fwm.compute_spectrum(
        .9, coarse_points=3, fine_points=0, scan_min=center - .005, scan_max=center + .005,
        velocity_step=200., velocity_cutoff=.1, excess_noise_model=False)
    legacy = raw["legacy_gain_diagnostic"]
    assert legacy["model"] == "historical two-gain algebra"
    assert "G_s - G_c = 1" in legacy["domain"]
    np.testing.assert_array_equal(legacy["domain_status"],
                                  ideal_twin_beam_domain(raw["G_s"], raw["G_c"]))


# R01b: consumers of the law see it only inside the domain.

@pytest.mark.parametrize("gains, eta, readout, status", [
    ((.5, 0.), .9, np.nan, IDEAL_LAW_OUTSIDE_DOMAIN),      # no false sub-SQL value
    ((1., 1.), 1., np.nan, IDEAL_LAW_OUTSIDE_DOMAIN),      # equal gains: not an ideal zero
    ((0., 0.), 1., np.nan, IDEAL_LAW_NO_LIGHT),            # dark: no light, not -inf
    ((2., 1.), .9, 10 * np.log10(.9 / 3 + .1), observables.IDEAL_LAW_AVAILABLE),
])
def test_ideal_law_readout_masks_outside_the_domain(gains, eta, readout, status):
    value, unmasked, label = observables.ideal_law_readout(*gains, eta)
    assert label == status
    assert unmasked == gain_referred_noise_dB(*gains, eta)
    if np.isnan(readout):
        assert np.isnan(value)
    else:
        assert value == pytest.approx(readout, rel=1e-12)


def test_exact_zero_inside_the_domain_stays_ideal_zero(monkeypatch):
    # An exact zero can only reach the readout through the zero-ratio utility;
    # force one inside the domain to check that it keeps -inf and IDEAL_ZERO.
    monkeypatch.setattr(observables, "gain_referred_noise_dB",
                        lambda gs, gc, eta: np.full(np.shape(gs), -np.inf))
    value, unmasked, status = observables.ideal_law_readout(np.array([2., 0.]), np.array([1., 0.]), 1.)
    assert value[0] == -np.inf and list(status) == [NOISE_STATUS_IDEAL_ZERO, IDEAL_LAW_NO_LIGHT]
    assert np.isnan(value[1]) and unmasked[1] == -np.inf


def test_legacy_operating_point_reports_the_domain_status():
    center = fwm.branch_center_GHz(.9, -1)
    raw = fwm.compute_spectrum(
        .9, coarse_points=3, fine_points=0, scan_min=center - .005, scan_max=center + .005,
        velocity_step=200., velocity_cutoff=.1, excess_noise_model=False)
    point = fwm.operating_point(raw, (raw["probe_axis_GHz"][1] - center) * 1e3)
    assert point["gain_referred_noise_status"] == IDEAL_LAW_OUTSIDE_DOMAIN
    assert np.isnan(point["gain_referred_noise_dB"])
