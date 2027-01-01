"""Model-transition registry and the FWM seeded-gain transition record."""
import json
from pathlib import Path

import numpy as np
import pytest

from gabes import model_transition as mt
from gabes.schemes import fwm
from gabes.schemes.fwm import readout

ROOT = Path(__file__).resolve().parents[1]


def _checklist_items():
    data = json.loads((ROOT / "docs" / "checklist.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in data["items"] if "id" in item}


def test_registry_ids_and_gate_references_resolve_in_the_canonical_checklist():
    items = _checklist_items()
    for transition in mt.TRANSITIONS.values():
        assert transition.checklist_item in items
        for gate in transition.gates:
            item_id, *keys = gate.checklist_ref.split(".")
            node = items[item_id]
            for key in keys:
                node = node[key]
            assert node


def test_stage_two_map_registers_every_retirement_and_distinct_diagnostic():
    by_scheme = {}
    for transition in mt.TRANSITIONS.values():
        by_scheme.setdefault(transition.scheme, []).append(transition)
    assert {"fwm", "sas", "magneto", "psr", "rydberg_eit"} <= set(by_scheme)
    distinct = [t for t in mt.TRANSITIONS.values() if t.candidate is None]
    assert {t.scheme for t in distinct} == {"psr", "rydberg_eit"}
    assert all(not t.gates and not t.open_gates for t in distinct)
    # Registry only: every replacement gate stays open until the checklist records evidence.
    assert all(g.status == mt.GATE_OPEN for t in mt.TRANSITIONS.values() for g in t.gates)
    assert mt.FWM_SEEDED_GAIN.candidate_built and not mt.OD_SAS_JOINT_FINITE.candidate_built
    with pytest.raises(ValueError):
        mt.Transition("x", "psr", ("a",), None, gates=(mt.Gate("g", "x"),))


def test_gate_and_record_validation():
    with pytest.raises(ValueError):
        mt.Gate("g", "x", status=mt.GATE_PASSED)
    with pytest.raises(ValueError):
        mt.Gate("g", "x", status="maybe")
    with pytest.raises(ValueError):
        mt.resolve(mt.FWM_SEEDED_GAIN, requested="a", applied="b", status=mt.FALLBACK)
    with pytest.raises(ValueError):
        mt.resolve(mt.FWM_SEEDED_GAIN, requested="a", applied="b", status="other")


def test_fwm_gates_stay_open_until_evidence_is_recorded():
    assert mt.FWM_SEEDED_GAIN.open_gates == ("fast_gate", "residual_gate")
    assert mt.FWM_SEEDED_GAIN.legacy == (fwm.SEEDED_GAIN_LUMPED,)
    assert mt.FWM_SEEDED_GAIN.candidate == fwm.SEEDED_GAIN_ZEEMAN24


@pytest.mark.parametrize("requested, fixture, calibrated, applied, status", [
    (fwm.SEEDED_GAIN_LUMPED, False, False, fwm.SEEDED_GAIN_LUMPED, mt.LEGACY),
    (fwm.SEEDED_GAIN_ZEEMAN24, False, False, fwm.SEEDED_GAIN_ZEEMAN24, mt.CANDIDATE_DEFAULT),
    (fwm.SEEDED_GAIN_ZEEMAN24, True, False, fwm.SEEDED_GAIN_LUMPED, mt.FALLBACK),
    (fwm.SEEDED_GAIN_ZEEMAN24, False, True, fwm.MODEL_LAB_CURRENT, mt.CALIBRATED),
])
def test_seeded_gain_selection_matrix(requested, fixture, calibrated, applied, status):
    zeeman_ran = requested == fwm.SEEDED_GAIN_ZEEMAN24 and not fixture and not calibrated
    record = readout._seeded_gain_transition(
        dict(seeded_gain_model=requested, legacy_coupling_fixture=fixture),
        gain_active=calibrated, gain_model=fwm.MODEL_LAB_CURRENT, zeeman_ran=zeeman_ran)
    assert (record["applied"], record["status"]) == (applied, status)
    assert record["open_gates"] == ["fast_gate", "residual_gate"]
    if status == mt.FALLBACK:
        assert "legacy_coupling_fixture" in record["reason"]
    if status == mt.CALIBRATED:
        assert record["calibration_basis"] == fwm.SEEDED_GAIN_LUMPED


def test_zeeman_calibration_has_no_lumped_basis():
    record = readout._seeded_gain_transition(
        {}, gain_active=True, gain_model=fwm.MODEL_ZEEMAN, zeeman_ran=False)
    assert record["calibration_basis"] is None


@pytest.fixture(scope="module")
def lumped_case():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    return scheme, params, scheme.compute(params)


def test_lumped_readout_records_the_legacy_model_without_changing_values(lumped_case):
    scheme, params, raw = lumped_case
    selected = fwm.seeded_operating_readout(raw, params)
    record = selected["model_transition"]
    assert (record["requested"], record["applied"], record["status"]) == (
        fwm.SEEDED_GAIN_LUMPED, fwm.SEEDED_GAIN_LUMPED, mt.LEGACY)
    again = fwm.seeded_operating_readout(raw, params)
    np.testing.assert_array_equal(selected["gain_curve"]["G_s"], again["gain_curve"]["G_s"])


def test_calibrated_readout_records_the_lumped_basis(lumped_case):
    scheme, params, raw = lumped_case
    params = dict(params, experimental_gain_calibration=True)
    record = fwm.seeded_operating_readout(raw, params)["model_transition"]
    assert record["status"] == mt.CALIBRATED


def test_default_readout_records_the_candidate():
    """User decision 2027-01-01; the open gates now block the removal of lumped only."""
    scheme = fwm.FWMScheme()
    params = scheme.defaults()
    assert mt.FWM_SEEDED_GAIN.default_switched == "2027-01-01"
    record = fwm.seeded_operating_readout(scheme.compute(params), params)["model_transition"]
    assert (record["applied"], record["status"]) == (fwm.SEEDED_GAIN_ZEEMAN24, mt.CANDIDATE_DEFAULT)


def test_view_and_details_carry_the_transition(lumped_case):
    scheme, params, raw = lumped_case
    view = scheme.headless_observables(raw, params)
    assert view["model_transition"]["status"] == mt.LEGACY
    tables = {table["title"]: table["markdown"] for table in view["tables"]}
    assert ("| Gain model transition | legacy: lumped_legacy; open gates fast_gate, residual_gate |"
            in tables["Model diagnostics"])


def test_explicit_none_request_reads_as_the_legacy_model():
    record = readout._seeded_gain_transition(
        {"seeded_gain_model": None}, gain_active=False, gain_model=None, zeeman_ran=False)
    assert record["requested"] == "lumped_legacy" and record["status"] == mt.LEGACY
