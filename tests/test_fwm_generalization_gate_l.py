"""Gate L of the FWM generalization DAG (node G0).

⟦AI⟧ Recomputes the frozen legacy outputs and compares them with the committed
manifest in tests/fixtures/fwm_gate_l/ (docs/fwm_generalization/G0_freeze.md):

- both tests/capture_baseline.py configs and the sas, lambda, eit, at, cpt and
  rydberg_eit defaults (the historical 1119-array snapshot);
- the remaining registered scheme defaults (fwm, magneto, hanle, eia, nmor, psr);
- Zeeman24 outputs; the five existing gain calibrations, in and outside their
  measured interval; parameter schemas, units, defaults and presets; preset runs;
- rejection states (refused inputs and readout refusals).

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
    frozen, _ = gate.freeze((group,))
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


@pytest.mark.parametrize("group", gate.GROUPS)
def test_gate_l_portable(group):
    problems = gate.compare(_group_cases(group), _fresh(group), bit=False)
    assert not problems, "\n".join(problems[:40])


@pytest.mark.parametrize("group", gate.GROUPS)
def test_gate_l_bit_identical(group):
    heads, _ = _stored()
    recorded = heads[group]["environment"]
    if recorded != gate.environment():
        pytest.skip(f"bit layer recorded in {recorded}; here {gate.environment()}. "
                    "Compare base and head locally with python -m gabes_lab.tools.fwm_gate_l.")
    problems = gate.compare(_group_cases(group), _fresh(group), bit=True)
    assert not problems, "\n".join(problems[:40])
