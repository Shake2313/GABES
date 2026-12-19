"""Seed-leak report sentences come from the computed rows (DAG R13a)."""
import math

import pytest

from gabes_lab.pipelines.squeezing.variable_audit import scan_variable_audit as audit


def legacy_rows(G=14.0, eta=audit.ETA):
    """The fixture exactly as sec_seed computed it before the extraction."""
    Gc, rows = G - 1.0, []
    for f in audit.LEAK_FRACTIONS:
        mean_s, mean_c, cov = eta * (G + f), eta * Gc, eta * eta * Gc
        for name, w in (("raw (w=1)", 1.0), ("DC-balanced", mean_s / mean_c),
                        ("shot-optimal", math.sqrt(mean_s / mean_c))):
            shot = mean_s + w * w * mean_c
            rows.append((f, name, 10 * math.log10(max((shot - 2.0 * w * cov) / shot, 1e-30))))
    return rows


def by_key(rows):
    return {(r["leak_fraction_of_seed"], r["weight"]): r for r in rows}


def test_fixture_rows_are_unchanged_by_the_extraction():
    rows = by_key(audit.seed_leak_fixture())
    for f, name, xi in legacy_rows():
        assert rows[(f, name)]["xi_dB"] == xi


@pytest.mark.parametrize("fraction, unit, dc, shot", [
    (0.0, -7.88346, -7.88346, -7.89882), (5.0, -5.32225, -5.32225, -5.51513)])
def test_weights_at_zero_and_fivefold_leak(fraction, unit, dc, shot):
    rows = by_key(audit.seed_leak_fixture())
    values = [rows[(fraction, w)]["xi_dB"] for w in audit.LEAK_WEIGHTS]
    assert values == pytest.approx([unit, dc, shot], abs=5e-6)


def test_prose_quotes_the_rows_and_drops_the_false_equality():
    rows = audit.seed_leak_fixture()
    lines = audit.leak_explanation(rows)
    text = "\n".join(lines)
    # The three weights do not agree to three decimals: shot-optimal is lower.
    assert "소수점 셋째 자리까지 같다" not in text
    assert "누설 0×P₀" in text and "-7.883 dB" in text and "-7.899 dB" in text
    assert "누설 10×P₀" in text and "가장 낮은 값은 shot-optimal" in text
    assert "w=1과 DC 상쇄 가중은 모든 누설에서 같은 값" in text
    example = by_key(rows)[(1.0, "DC-balanced")]
    assert f"{example['leak_pct_of_probe_arm']:.1f}% 누설은 {example['penalty_dB']:.2f} dB" in text
    assert f"{example['equivalent_extra_loss_pct']:.1f} %p" in text


def test_prose_reports_equality_only_when_the_rows_agree():
    rows = [dict(leak_fraction_of_seed=f, weight=w, xi_dB=-3.0, penalty_dB=0.0,
                 leak_pct_of_probe_arm=0.0, equivalent_extra_loss_pct=0.0)
            for f in (0.0, 5.0) for w in audit.LEAK_WEIGHTS]
    text = "\n".join(audit.leak_explanation(rows))
    assert text.count("소수점 셋째 자리까지 같다") == 2
