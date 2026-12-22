"""Budker NMOR: finite-difference slope trust beside the analytic slope (DAG R09)."""
import numpy as np
import pytest

from gabes.schemes import magneto_budker as budker


def _raw(step_ut, points=3):
    return budker.compute(dict(budker_detuning_max_mhz=1200.0, budker_detuning_points=points,
                               budker_local_step_ut=step_ut))


def test_review_centre_slopes_at_two_steps():
    # Track-B R09: default Rb85 D1 F=3, ±1200 MHz, three detunings, B = 0.
    fine = budker.derivative_trust(_raw(1e-5))
    centre = fine["points"][0]
    assert centre["point"] == "centre" and centre["detuning_mhz"] == 0.0
    assert centre["analytic_slope_rad_per_t"] == pytest.approx(-7.979295e6, rel=1e-6)
    assert centre["fine_slope_rad_per_t"] == pytest.approx(-8.101754e6, rel=1e-6)
    assert centre["fine_vs_analytic"] == pytest.approx(-0.01535, abs=1e-4)   # +1.535 % in magnitude
    assert centre["nested_relative_change"] == pytest.approx(0.0405, abs=1e-4)
    assert centre["nested_passed"] and "agrees with the analytic slope" in centre["status"]
    coarse = budker.derivative_trust(_raw(1e-4))["points"][0]
    assert coarse["fine_slope_rad_per_t"] == pytest.approx(-1.207775e7, rel=1e-6)
    assert coarse["fine_vs_analytic"] == pytest.approx(-0.5136, abs=1e-4)
    assert not coarse["nested_passed"] and "refine the derivative step" in coarse["status"]
    assert np.sign(coarse["fine_slope_rad_per_t"]) == np.sign(coarse["analytic_slope_rad_per_t"])


def test_wings_are_reported_and_step_is_not_changed():
    raw = _raw(1e-5)
    trust = budker.derivative_trust(raw)
    labels = [item["point"] for item in trust["points"]]
    assert labels == ["centre", "lower wing", "upper wing"]
    assert [item["detuning_mhz"] for item in trust["points"][1:]] == [-1200.0, 1200.0]
    assert trust["step_ut"] == raw["local_step_ut"] == 1e-5
    assert "never refined automatically" in trust["step_source"]
    # Existing trust mask and slopes are untouched.
    np.testing.assert_array_equal(trust["samples_nested_passed"], int(np.sum(raw["slope_valid"])))


def test_observables_show_the_comparison():
    raw = _raw(1e-4)
    view = budker.observables(raw, {}, include_figures=False)
    readout = view["magneto_readout"]["derivative_trust"]
    assert readout["points"][0]["nested_passed"] is False
    markdown = view["tables"][0]["markdown"]
    assert "| Derivative step source |" in markdown
    assert "| Finite difference vs analytic slope |" in markdown
    assert "Slope at centre (+0 MHz)" in markdown and "refine the derivative step" in markdown
    assert view["magneto_readout"]["slope_rad_per_t"][1] is None    # still masked as before
    assert view["magneto_readout"]["derivative_role"] == "backend_comparison_only"
    assert view["magneto_readout"]["analytic_reference_scheme"] == "UnifiedMagnetoScheme"


def test_xm_zero_crossing_centre_and_wings_match_analytic_slope():
    """Closing evidence for DAG XM: sign, magnitude and error at centre, wings and a zero-crossing."""
    # Sample densely enough to locate a genuine sign change (zero crossing) in analytic slope.
    raw = budker.compute(dict(
        budker_detuning_max_mhz=1200.0, budker_detuning_points=41,
        budker_local_step_ut=1e-5, budker_doppler="off",
    ))
    trust = budker.derivative_trust(raw)
    analytic = np.asarray(raw["backend"]["rotation_slope_rad_per_t"][2], dtype=float)
    fine = np.asarray(raw["slope_rad_per_t"], dtype=float)
    valid = np.asarray(raw["backend"]["slope_valid"][2], dtype=bool) & np.asarray(raw["slope_valid"], dtype=bool)
    assert valid.any()

    # Centre and both wings must agree in sign and within tolerance.
    for pt in trust["points"]:
        assert pt["analytic_slope_rad_per_t"] is not None
        assert np.sign(pt["fine_slope_rad_per_t"]) == np.sign(pt["analytic_slope_rad_per_t"])
        assert abs(pt["fine_vs_analytic"]) <= budker.SLOPE_RTOL

    # Check a zero-crossing neighborhood (sign change in analytic slope across adjacent detunings).
    signs = np.sign(analytic)
    crossings = np.flatnonzero(signs[:-1] * signs[1:] < 0)
    assert crossings.size >= 1, "expected at least one analytic slope zero-crossing"
    idx = int(crossings[0])
    for k in (idx, idx + 1):
        assert np.isfinite(fine[k]) and np.isfinite(analytic[k])
        assert np.sign(fine[k]) == np.sign(analytic[k])
        rel = abs(fine[k] - analytic[k]) / max(abs(analytic[k]), np.finfo(float).tiny)
        assert rel <= budker.SLOPE_RTOL, (k, fine[k], analytic[k], rel)


def test_xm_public_scheme_ui_and_sabes_have_zero_budker_references():
    """Closing evidence for DAG XM: no public scheme, UI, SABES or app entry imports magneto_budker."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    checked = [
        root / "streamlit_app.py",
        root / "gabes" / "schemes" / "__init__.py",
        root / "gabes" / "schemes" / "magneto_unified.py",
        *sorted((root / "gabes_ui").rglob("*.py")),
        *sorted((root / "sabes").rglob("*.py")),
    ]
    hits = [
        str(p.relative_to(root)) for p in checked
        if "magneto_budker" in p.read_text(encoding="utf-8", errors="replace")
    ]
    assert hits == [], f"Unexpected magneto_budker callers: {hits}"
