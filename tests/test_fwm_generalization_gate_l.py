"""Gate L of the FWM generalization DAG (node G0).

⟦AI⟧ Recomputes the frozen legacy outputs and compares them with the committed
manifest in tests/fixtures/fwm_gate_l/ (docs/fwm_generalization/G0_freeze.md):

- both tests/capture_baseline.py configs and the sas, lambda, eit, at, cpt and
  rydberg_eit defaults (the historical 1119-array snapshot);
- the remaining registered scheme defaults (fwm, magneto, hanle, eia, nmor, psr);
- Zeeman24 outputs; the five existing gain calibrations, in and outside their
  measured interval; parameter schemas, units, defaults and presets; preset runs;
- rejection states (refused inputs and readout refusals).

Both layers fail on a missing numeric or strict leaf and on any changed number,
unit, default, preset value, status or rejection code or model ID. Display text
(labels, help, Markdown, prose) and leaves added after the freeze are reported, not
failed (STRING_RULE). The portable layer compares roundoff-dominated elements
(NOISE_RULE), ratios over a denominator at roundoff (CONDITIONING_RULE) and numerical
checks at roundoff scale (FLOOR_RULE) by their own rules
and every other float within SUMMARY_RTOL.

The portable layer runs everywhere. The bit layer (every SHA-256 and every
scalar bit) runs only in the environment that wrote the manifest; elsewhere
freeze the base and compare the head with `python -m gabes_lab.tools.fwm_gate_l`
(--write/--check on a git-ignored folder). Regenerating the committed manifest
changes a fixture and needs a recorded user decision.

    python -m pytest -q tests/test_fwm_generalization_gate_l.py
"""
import functools
import sys
from pathlib import Path

import pytest

from gabes_lab.tools import fwm_gate_l as gate

MANIFEST_DIR = Path(__file__).resolve().parent / "fixtures" / "fwm_gate_l"
pytestmark = pytest.mark.xdist_group("fwm_generalization_gate_l")


@functools.lru_cache(maxsize=None)
def _stored():
    return gate.load_manifest(MANIFEST_DIR)


@functools.lru_cache(maxsize=None)
def _fresh(group):
    frozen, _ = gate.freeze((group,), reference=_stored()[1])
    return frozen


def _group_cases(group):
    _, stored = _stored()
    return {case_id: record for case_id, record in stored.items() if record["group"] == group}


def test_manifest_covers_every_group_and_the_1119_legacy_arrays():
    heads, stored = _stored()
    assert set(heads) == set(gate.GROUPS)
    for group, head in heads.items():
        assert head["schema"] == gate.SCHEMA
        assert head["base"] == gate.BASE_SHA
        assert head["group"] == group
        assert head["summary_rtol"] == gate.SUMMARY_RTOL
        assert head["excluded"] == gate.EXCLUDED_SUFFIXES
        assert head["rules"] == gate.rules()
    assert heads["legacy_1119"]["counts"]["legacy_1119"] == 1119
    assert set(stored) == set(gate.cases())


def test_capture_configs_match_the_regression_baseline():
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import capture_baseline
    import test_regression

    assert gate.CAPTURE_CONFIGS == capture_baseline.CONFIGS == test_regression.CONFIGS
    assert gate.CAPTURE_WINDOW_GHZ == capture_baseline.WINDOW_GHZ == test_regression.WINDOW_GHZ


def test_five_calibration_models_and_every_registered_scheme_are_frozen():
    from gabes import schemes
    from gabes.fwm_gain_calibration import MODELS

    case_ids = set(gate.cases())
    assert len(MODELS) == 5
    assert {f"calibration/{i}/{label}" for i in range(5)
            for label in ("default_tpd", "extrapolated_tpd")} <= case_ids
    for name in schemes.REGISTRY:
        assert f"schema/{name}" in case_ids
        assert f"default/{name}" in case_ids


def test_canonical_encoding_separates_kind_dtype_and_shape():
    import numpy as np

    a = np.zeros(4)
    digests = {gate.sha256(*gate.encode(value)) for value in (
        a, a.reshape(2, 2), a.astype(np.float32), [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0],
        0.0, np.float64(0.0), 0, False, "0", None)}
    assert len(digests) == 11
    record = gate.freeze_result({"x": 1.5, "y": [1, 2], "z": "s", "w": np.ones(2),
                                 "runtime_seconds": 0.25})
    assert set(record["floats"]) == {"/x"}
    assert set(record["arrays"]) == {"/y", "/w"}
    assert record["exact"]["n"] == 1


# ---------------------------------------------------------------- rules on toy results
def _gate(old, new, *, bit=False, noise=None):
    stored = gate.freeze_result(old)
    if noise is not None:
        stored["noise"] = noise
    fresh = gate.freeze_result(new, noise=noise)
    info = []
    problems = gate.compare({"toy": stored}, {"toy": fresh}, bit=bit, scope="gate", info=info)
    return problems, info


def _toy(**changes):
    import numpy as np

    result = {
        "label": "Squeezing [dB]", "help": "10 log10(NF) from the effective model",
        "tables": [{"markdown": "| a | b |\n|---|---|"}], "metric_value": "-1.10 dB",
        "unit": "dB", "status": "AVAILABLE", "model_id": "zeeman24_b0",
        "rejection": {"type": "ValueError", "message": "Unknown model: 'x'"},
        "defaults": {"noise_channel": "Experimental Jasperse", "temp_c": 113.0},
        "count": 3, "flags": [True, False], "gain": 1.25, "trace": np.linspace(0.0, 1.0, 5),
    }
    for key, value in changes.items():
        if value is None:
            result.pop(key)
        else:
            result[key] = value
    return result


def test_string_rule_by_shape_key_and_place():
    cls = gate.string_class
    assert cls("/observables/metrics[0]/label", "str", "Squeezing [dB]") == "display"
    assert cls("/x/markdown", "str", "| a |") == "display"
    assert cls("/x/value", "str", "1.11") == "display"
    assert cls("/x/status", "str", "UNAVAILABLE") == "strict"
    assert cls("/x/model_id", "str", "zeeman24_b0") == "strict"
    assert cls("/x/unit", "str", "10⁻¹⁴ Hz⁻¹") == "strict"
    assert cls("/defaults/noise_channel", "str", "Experimental Jasperse") == "strict"
    assert cls("/param_schema[3]/choices[1]", "str", "Quadrature phase scan") == "strict"
    assert cls("/param_schema[6]/group", "str", "Cell & beams") == "display"
    assert cls("/x/n", "int", 3) == "strict"


@pytest.mark.parametrize("change", [
    dict(label="Squeezing degree [dB]"), dict(help="new help"),
    dict(tables=[{"markdown": "| a | c |\n|---|---|"}]), dict(metric_value="-1.1 dB"),
    dict(rejection={"type": "ValueError", "message": "Unknown gain model: 'x'"}),
    dict(new_readout={"status": "OK", "value": 2.5, "label": "New"}),
])
def test_display_edits_and_added_leaves_pass_both_layers(change):
    for bit in (False, True):
        problems, info = _gate(_toy(), _toy(**change), bit=bit)
        assert not problems, problems
        assert info


@pytest.mark.parametrize("change", [
    dict(unit="mdB"), dict(status="UNAVAILABLE"), dict(model_id="zeeman24_b1"),
    dict(rejection={"type": "KeyError", "message": "Unknown model: 'x'"}),
    dict(defaults={"noise_channel": "Effective inverse", "temp_c": 113.0}),
    dict(defaults={"noise_channel": "Experimental Jasperse", "temp_c": 114.0}),
    dict(count=4), dict(flags=[True, True]), dict(gain=1.2500001), dict(gain=None),
    dict(model_id=None), dict(trace=None),
])
def test_codes_units_defaults_numbers_and_missing_leaves_fail(change):
    for bit in (False, True):
        problems, _ = _gate(_toy(), _toy(**change), bit=bit)
        assert problems, change


def test_noise_rule_relaxes_only_the_marked_elements():
    import numpy as np

    base = np.array([1.0, 2.0, 1e-14, 4.0, 5.0])
    noise = {"/x": dict(size=5, noisy=[[2, 4]], loud=[[2, 3]], tol=1e-6, envelope=2e-14,
                        clean=gate._packed(base[[0, 1, 4]]), quiet=gate._packed(base[[3]]),
                        loud_summary=gate._packed(base[[2]]))}

    def run(**elements):
        fresh = base.copy()
        for index, value in elements.items():
            fresh[int(index[1:])] = value
        return _gate({"x": base}, {"x": fresh}, noise=noise)[0]

    assert not run(e2=-1.7e-14, e3=4.0 * (1 + 1e-7))   # roundoff element and sensitive one
    assert run(e2=1e-11)                                # roundoff element left its envelope
    assert run(e3=4.0 * (1 + 1e-5))                     # sensitive element beyond its tolerance
    assert run(e0=1.0 + 1e-8)                           # well-conditioned element beyond 1e-9
    assert _gate({"x": base}, {"x": np.where(np.arange(5) == 2, -1.7e-14, base)})[0]  # unmarked


def test_floor_rule_keeps_checks_at_roundoff_scale():
    assert not _gate({"trace_error": 2.0 ** -51}, {"trace_error": 2.0 ** -52})[0]
    # frozen at the classification cut: may move a little past it, not past 1e-9
    assert not _gate({"max_abs_difference": 9.995e-11}, {"max_abs_difference": 1.0529e-10})[0]
    assert _gate({"max_abs_difference": 9.995e-11}, {"max_abs_difference": 2e-9})[0]
    assert _gate({"trace_error": 2.0 ** -51}, {"trace_error": float("nan")})[0]
    assert _gate({"transmission": 2.0 ** -51}, {"transmission": 2.0 ** -52})[0]


def test_conditioning_rule_checks_huge_relative_errors_for_scale_only():
    import numpy as np

    base = {"signal_linearity_relative_error": np.array([0.5, 2.22e14, 0.25, 0.125]),
            "transmission": np.array([0.5, 2.22e14, 0.25, 0.125])}
    noise, _ = gate.classify_noise(base, [base])          # the perturbation moved nothing
    entry = noise["/signal_linearity_relative_error"]
    assert entry["noisy"] == [[1, 2]] and entry["loud"] == [[1, 2]]
    assert "/transmission" not in noise                     # only relative errors and ratios

    def run(value, other=0.5, key="signal_linearity_relative_error"):
        fresh = dict(base)
        fresh[key] = np.array([other, value, 0.25, 0.125])
        return _gate(base, fresh, noise=noise)[0]

    assert not run(1.11e14)                                 # the Windows value
    assert run(1e16)                                        # beyond 10x the frozen magnitude
    assert run(np.inf)                                      # denominator hit zero
    assert run(1.11e14, other=0.5 * (1 + 1e-8))             # small element keeps rtol 1e-9
    assert run(1.11e14, key="transmission")                 # not a conditioning key


def test_conditioning_elements_do_not_make_a_leaf_roundoff_as_a_whole():
    import numpy as np

    base = {"x_ratio": np.array([3e7, 4e7, 1.0, 2.0])}
    noise, _ = gate.classify_noise(base, [base])
    assert noise["/x_ratio"]["loud"] == [[0, 2]]


def test_classify_noise_marks_roundoff_dominated_elements():
    import numpy as np

    base = {"x": np.array([1.0, 1e-14, 3.0, 4.0, 5.0]), "y": np.array([1e-14, -2e-14]),
            "s": "ok", "n": 2}
    moved = {"x": np.array([1.0 + 1e-16, -3e-15, 3.0, 4.0, 5.0]), "y": np.array([3e-15, -2e-14]),
             "s": "ok", "n": 3}
    noise, decided = gate.classify_noise(base, [moved])
    assert noise["/x"]["noisy"] == [[1, 2]] and noise["/x"]["loud"] == [[1, 2]]
    assert noise["/y"]["loud"] == [[0, 2]]       # half the leaf: roundoff as a whole
    assert decided == ["/n"]


def test_null_rule_one_leaf_and_free_elements():
    import numpy as np

    nan = float("nan")
    record = gate.freeze_result({"asd": [1.0, None, 3.0], "codes": [1, None]})
    assert set(record["arrays"]) == {"/asd"} and "/asd[1]" not in record["floats"]
    assert record["arrays"]["/asd"][:3] == ["numlist", "list", [3]]
    rest = [5.0, 6.0, 7.0, 8.0]
    base = {"asd": [1.0, None, 3.0, 4.0] + rest}
    runs = [{"asd": [1.0, 2.5e4, 3.0, 4.0] + rest}]   # one run: the null element came out finite
    noise, decided = gate.classify_noise(base, runs)
    assert noise["/asd"]["free"] == [[1, 2]] and not decided

    def run(values):
        return _gate(base, {"asd": values + rest}, noise=noise)[0]

    assert not run([1.0, 8e4, 3.0, 4.0])              # the free element finite (another platform)
    assert not run([1.0, None, 3.0, 4.0])
    assert run([1.0, 8e4, 3.0, 4.0 * (1 + 1e-8)])     # other elements keep rtol 1e-9
    assert run([1.0, 8e4, nan, 4.0])                  # and their NaN positions


def test_noise_floor_rule_marks_unmoved_elements_at_the_leaf_roundoff_level():
    import numpy as np

    base = {"rate": np.array([1e-14, 0.0, 1e-5, -2e-5, 3e-5, 4e-5])}
    moved = {"rate": np.array([-2e-14, 0.0, 1e-5, -2e-5, 3e-5, 4e-5])}
    noise, _ = gate.classify_noise(base, [moved])
    assert noise["/rate"]["loud"] == [[0, 2]]          # the exact zero joins the moved element

    def run(**elements):
        fresh = base["rate"].copy()
        for index, value in elements.items():
            fresh[int(index[1:])] = value
        return _gate(base, {"rate": fresh}, noise=noise)[0]

    assert not run(e1=3e-14)                           # Windows: roundoff instead of exact 0
    assert run(e1=1e-12)                               # beyond 10x the level seen
    assert run(e2=1e-5 * (1 + 1e-7))                   # real elements keep their tolerance
    # loud elements not small against the leaf: no floor
    tail = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    big = {"x_error": np.array([0.3, 0.0] + tail)}
    noise, _ = gate.classify_noise(big, [{"x_error": np.array([0.2, 0.0] + tail)}])
    assert noise["/x_error"]["loud"] == [[0, 1]]


# Leaves that a user decision changed after the freeze. The fixtures keep the old
# record; exactly these may differ. 2027-01-01: 24-level is the default gain model.
DECIDED = {
    "presets_units": {"schema/fwm/defaults/seeded_gain_model", "schema/fwm/param_schema[18]/default",
                      "schema/fwm/param_schema[18]/choices[]",
                      *(f"schema/fwm/presets[{i}]/values/seeded_gain_model" for i in range(4))},
    "zeeman24": {"zeeman24/default/observables/model_transition/status"},
}


def _undecided(group, problems):
    changed = {p.split(": strict leaf changed")[0] for p in problems}
    assert DECIDED.get(group, set()) <= changed, "a decided change is gone; remove it from DECIDED"
    return [p for p in problems if p.split(": strict leaf changed")[0] not in DECIDED.get(group, set())]


@pytest.mark.parametrize("group", gate.GROUPS)
def test_gate_l_portable(group):
    info = []
    problems = gate.compare(_group_cases(group), _fresh(group), bit=False, scope="gate", info=info)
    problems = _undecided(group, problems)
    assert not problems, "\n".join(problems[:40])


@pytest.mark.parametrize("group", gate.GROUPS)
def test_gate_l_bit_identical(group):
    heads, _ = _stored()
    recorded = heads[group]["environment"]
    if recorded != gate.environment():
        pytest.skip(f"bit layer recorded in {recorded}; here {gate.environment()}. "
                    "Compare base and head locally with python -m gabes_lab.tools.fwm_gate_l.")
    problems = gate.compare(_group_cases(group), _fresh(group), bit=True, scope="gate")
    problems = _undecided(group, problems)
    assert not problems, "\n".join(problems[:40])
