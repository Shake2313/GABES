"""Seed-leak fixture vs observables' canonical covariance (DAG R13b)."""
import math

import numpy as np
import pytest

from gabes import observables
from gabes_lab.pipelines.squeezing.variable_audit import scan_variable_audit as audit


def rows():
    return {(r["leak_fraction_of_seed"], r["weight"]): r
            for r in audit.seed_leak_covariance_comparison()}


def test_review_numbers_at_five_times_the_seed():
    # Track-B R13: η = .8694, G = 14, f = 5.
    by = rows()
    dc = by[(5.0, "DC-balanced")]
    assert dc["weight_value"] == pytest.approx(19 / 13)
    assert dc["fixture_dB"] == pytest.approx(-5.322255, abs=5e-7)
    assert dc["canonical_dB"] == pytest.approx(1.489, abs=5e-4)
    raw = by[(5.0, "raw (w=1)")]
    assert raw["fixture_dB"] == pytest.approx(raw["canonical_dB"], abs=1e-9)
    assert raw["fixture_dB"] == pytest.approx(-5.32225, abs=5e-6)
    shot = by[(5.0, "shot-optimal")]
    assert shot["weight_value"] == pytest.approx(1.20894, abs=5e-6)
    assert shot["fixture_dB"] == pytest.approx(-5.515128, abs=5e-7)
    assert by[(5.0, "canonical-optimal")]["weight_value"] == pytest.approx(1.04349, abs=5e-6)


def test_models_agree_without_leak_at_dc_and_unit_weight():
    by = rows()
    for name in ("raw (w=1)", "DC-balanced"):
        r = by[(0.0, name)]
        assert r["fixture_dB"] == pytest.approx(-7.88346, abs=5e-6)
        assert r["canonical_dB"] == pytest.approx(r["fixture_dB"], abs=1e-9)


def test_leak_adds_independent_variance_to_the_probe_arm_only():
    G, eta = 14.0, audit.ETA
    base = observables.ideal_twin_beam_moments(G, eta, eta, bright_seed_limit=True)
    for r in audit.seed_leak_covariance_comparison():
        f = r["leak_fraction_of_seed"]
        assert r["leak_variance"] == pytest.approx(eta * f)
        assert r["canonical_covariance"] == pytest.approx(float(base.cov))       # 2η²G(G−1)
        assert r["fixture_covariance"] == pytest.approx(eta * eta * (G - 1))
        # Independent check of the canonical ratio from the moment formulas.
        w = r["weight_value"]
        nu = eta * (2 * G - 1) + (1 - eta)
        var = eta * G * nu + eta * f + w * w * eta * (G - 1) * nu - 2 * w * 2 * eta**2 * G * (G - 1)
        shot = eta * (G + f) + w * w * eta * (G - 1)
        assert r["canonical_dB"] == pytest.approx(10 * math.log10(var / shot), abs=1e-9)


def test_canonical_optimum_is_the_lowest_canonical_ratio():
    by = rows()
    for f in audit.LEAK_FRACTIONS:
        best = by[(f, "canonical-optimal")]["canonical_dB"]
        for name in audit.LEAK_WEIGHTS:
            assert best <= by[(f, name)]["canonical_dB"] + 1e-12
        w0 = by[(f, "canonical-optimal")]["weight_value"]
        G, eta = 14.0, audit.ETA
        base = observables.ideal_twin_beam_moments(G, eta, eta, bright_seed_limit=True)
        leaked = observables.TwinBeamMoments(
            mean_s=base.mean_s + eta * f, mean_c=base.mean_c, var_s=base.var_s + eta * f,
            var_c=base.var_c, cov=base.cov, source=base.source, environment=base.environment,
            covariance_origin=base.covariance_origin, bright_seed_limit=True)
        for w in (0.98 * w0, 1.02 * w0):
            assert float(observables.difference_noise(leaked, w)) > float(
                observables.difference_noise(leaked, w0))


def test_unphysical_equivalent_efficiency_is_not_reported():
    by = rows()
    dc = by[(5.0, "DC-balanced")]                 # above SQL: η_eq < 0
    assert dc["equivalent_status"] == "no_physical_equivalent_efficiency"
    assert dc["canonical_equivalent_eta"] is None and dc["canonical_equivalent_extra_loss_pct"] is None
    for r in by.values():
        if r["canonical_equivalent_eta"] is not None:
            assert 0.0 <= r["canonical_equivalent_eta"] <= 1.0


def test_existing_fixture_rows_are_untouched():
    old = {(r["leak_fraction_of_seed"], r["weight"]): r["xi_dB"] for r in audit.seed_leak_fixture()}
    for (f, name), r in rows().items():
        if name in audit.LEAK_WEIGHTS:
            assert r["fixture_dB"] == pytest.approx(old[(f, name)], abs=1e-12)
