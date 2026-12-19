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
