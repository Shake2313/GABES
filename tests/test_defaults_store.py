"""Named defaults preserve input settings and reject incompatible snapshots."""
import copy

import pytest

from gabes import schemes
from gabes.schemes.base import ParamSpec
from gabes.schemes.fwm import FIDELITY_ULTRA, FWMScheme
from gabes.schemes.sas import AUTO_WEAK_PROBE, LEGACY_WEAK_PROBE
from gabes_ui.defaults_store import (
    MAX_PAYLOAD_BYTES,
    DefaultValidationError,
    create_default,
    default_filename,
    dump_default,
    parse_default,
)


class ExampleScheme:
    name = "example"

    def param_schema(self):
        return [
            ParamSpec("power", "Power", "Fields", 2.5, 0.0, 10.0, 0.1),
            ParamSpec("count", "Count", "Numerics", 3, 1, 9, 1),
            ParamSpec("enabled", "Enabled", "Mode", False, control="checkbox"),
            ParamSpec("mode", "Mode", "Mode", "a", choices=("a", "b")),
            ParamSpec("source", "Source", "Provenance", "unspecified", hidden=True),
            ParamSpec("result", "Result", "Readout", None, control="derived_slider"),
        ]


@pytest.fixture
def example():
    return ExampleScheme()


@pytest.mark.parametrize("scheme", schemes.all_schemes(), ids=lambda item: item.name)
def test_registered_defaults_round_trip(scheme):
    inputs = scheme.defaults()
    record = create_default(scheme, "실험 설정", inputs)
    assert parse_default(scheme, dump_default(record).encode("utf-8")) == record
    assert record["params"] == inputs
    assert not any(spec.name in record["params"] for spec in scheme.param_schema()
                   if spec.control == "derived_slider")


@pytest.mark.parametrize("legacy_params", [
    {"legacy_gain_calibration_fixture": False, "gain_closure_enabled": False},
    {"legacy_gain_calibration_fixture": True},
    {"gain_closure_enabled": True},
])
def test_inactive_fwm_replay_flags_migrate_on_read_only(legacy_params):
    scheme = FWMScheme()
    expected = create_default(scheme, "Older settings", {"temp_c": 101.0})
    raw = dict(expected, params=dict(expected["params"], **legacy_params))
    before = copy.deepcopy(raw)
    assert parse_default(scheme, raw) == expected
    assert raw == before
    with pytest.raises(DefaultValidationError, match="Unknown input parameters"):
        create_default(scheme, raw["name"], raw["params"])


def test_fwm_legacy_migration_does_not_accept_unknown_or_invalid_inputs():
    scheme = FWMScheme()
    record = create_default(scheme, "Older settings", {})
    with pytest.raises(DefaultValidationError, match="Unknown input parameters: unknown"):
        parse_default(scheme, dict(record, params={
            "gain_closure_enabled": False, "unknown": True,
        }))
    with pytest.raises(DefaultValidationError):
        parse_default(scheme, dict(record, params={"gain_closure_enabled": "false"}))


def test_fwm_saved_settings_drop_the_legacy_solver_tier():
    scheme = FWMScheme()
    expected = create_default(scheme, "Older settings", {"temp_c": 101.0})
    raw = dict(expected, params=dict(expected["params"], resolution=FIDELITY_ULTRA))
    assert parse_default(scheme, raw) == expected


def test_sas_weak_probe_profile_is_replay_metadata():
    from gabes.schemes.sas import GAUSSIAN_TRANSIT_NTOTAL_MODEL, PUMPED_MAXWELL, _weak_probe_profile
    from gabes_ui.controls import param_visible

    scheme = schemes.get("sas")
    profile = next(spec for spec in scheme.param_schema() if spec.name == "weak_probe_profile")
    assert not param_visible(scheme.name, profile)
    defaults = dict(scheme.defaults(), pump_power_mw=0.0, scan_points=401)
    assert scheme.compute(defaults)["probe_model"] == GAUSSIAN_TRANSIT_NTOTAL_MODEL
    assert _weak_probe_profile(dict(defaults, pump_power_mw=0.5))["applied"] == PUMPED_MAXWELL
    saved = create_default(scheme, "Archive grid", dict(defaults, od_model="d20_d2sb", weak_probe_profile=LEGACY_WEAK_PROBE))
    restored = parse_default(scheme, dump_default(saved))["params"]
    assert scheme.compute(restored)["probe_model"] == "weak_probe_legacy"


def test_old_sas_snapshot_without_profile_replays_on_the_legacy_grid():
    scheme = schemes.get("sas")
    record = create_default(scheme, "OD settings", {"pump_power_mw": 0.0, "scan_points": 401})
    assert record["params"]["weak_probe_profile"] == AUTO_WEAK_PROBE
    old = copy.deepcopy(record)
    del old["params"]["weak_probe_profile"]
    del old["params"]["od_model"]

    restored = parse_default(scheme, old)["params"]
    assert restored == {**record["params"], "weak_probe_profile": LEGACY_WEAK_PROBE, "od_model": "pre_d20"}
    assert "weak_probe_profile" not in old["params"]
    assert scheme.compute(restored)["probe_model"] == "weak_probe_legacy"


def test_snapshot_preserves_hidden_metadata_and_fills_new_parameters(example):
    record = create_default(example, "  Today  ", {"power": 4.25, "source": "Measured"})
    assert record["name"] == "Today"
    assert record["params"] == {
        "power": 4.25, "count": 3, "enabled": False, "mode": "a", "source": "Measured",
    }
    assert parse_default(example, record) == record
    assert parse_default(example, b"\xef\xbb\xbf" + dump_default(record).encode()) == record


@pytest.mark.parametrize("name", ["", " \t ", "a" * 81, "line\nbreak", "null\x00", 1])
def test_invalid_default_names(example, name):
    with pytest.raises(DefaultValidationError):
        create_default(example, name, {})


@pytest.mark.parametrize("key,value", [
    ("power", True), ("power", "2.5"), ("power", float("nan")),
    ("power", float("inf")), ("power", -0.1), ("power", 10.1),
    ("count", 1.5), ("count", False), ("count", 10**1000),
    ("enabled", 1), ("enabled", "false"),
    ("mode", "unregistered"), ("source", {"code": "no"}),
    ("result", 42), ("unknown", 7),
])
def test_parameter_schema_validation(example, key, value):
    with pytest.raises(DefaultValidationError):
        create_default(example, "Test", {key: value})


def test_integer_numbers_and_precise_float_settings_are_preserved(example):
    record = create_default(example, "Precise", {"count": 4.0, "power": 1.23456789})
    assert type(record["params"]["count"]) is int
    assert record["params"]["power"] == 1.23456789


@pytest.mark.parametrize("field,value", [
    ("format", "arbitrary"), ("version", 2), ("version", True),
    ("version", 1.0), ("scheme", "other"), ("params", []),
])
def test_incompatible_records_fail_before_application(example, field, value):
    record = create_default(example, "Test", {})
    record[field] = value
    with pytest.raises(DefaultValidationError):
        parse_default(example, record)


def test_missing_or_extra_record_fields_are_rejected(example):
    record = create_default(example, "Test", {})
    for modified in [{key: value for key, value in record.items() if key != "params"},
                     dict(record, extra="unused")]:
        with pytest.raises(DefaultValidationError):
            parse_default(example, modified)


@pytest.mark.parametrize("payload", [b"\xff", "{", "[]", "null", "1", '{"a":1,"a":2}',
                                    '{"power":NaN}', '{"power":Infinity}', "1" * 5000])
def test_invalid_json_is_rejected(example, payload):
    with pytest.raises(DefaultValidationError):
        parse_default(example, payload)


def test_oversized_file_and_browser_records_are_rejected(example):
    with pytest.raises(DefaultValidationError):
        parse_default(example, " " * (MAX_PAYLOAD_BYTES + 1))
    record = create_default(example, "Test", {})
    record["params"]["source"] = "x" * MAX_PAYLOAD_BYTES
    with pytest.raises(DefaultValidationError):
        parse_default(example, record)
    with pytest.raises(DefaultValidationError):
        create_default(example, "Test", record["params"])


def test_parser_does_not_mutate_browser_record(example):
    record = create_default(example, "Test", {})
    del record["params"]["enabled"]
    original = copy.deepcopy(record)
    loaded = parse_default(example, record)
    assert record == original
    assert loaded["params"]["enabled"] is False


@pytest.mark.parametrize("name,expected", [
    ("2026-10-13 experiment", "2026-10-13 experiment.json"),
    ("실험 설정", "실험 설정.json"),
    ("folder/name:one?", "folder-name-one-.json"),
    ("CON", "default-CON.json"), ("nul.txt", "default-nul.txt.json"),
    ("Today.json", "Today.json"), ("....", "default.json"),
])
def test_download_filenames_are_portable(name, expected):
    assert default_filename(name) == expected


def test_lambda_v1_import_disclosure_reports_applied_rates_and_replay_scope():
    import json
    from gabes_ui.defaults_store import parse_default_with_disclosure

    scheme = schemes.get("lambda")
    # Representative 2026-11-07 v1 Lambda snapshot missing source selectors.
    legacy = {
        "format": "gabes-default",
        "version": 1,
        "scheme": "lambda",
        "name": "Lambda v1 2026-11-07",
        "params": {
            "view": "EIT",
            "lambda_compare": "Ground relaxation",
            "species": "Rb (natural)",
            "line": "D1",
            "coupling_detuning_mhz": 0.0,
            "coupling_power_mw": 1.0,
            "coupling_diameter_mm": 1.0,
            "beam_angle_mrad": 0.0,
            "coupling_rabi_mhz": 17.25,
            "buffer_ground_relax_khz": 57.5,
            "temp_c": 50.0,
            "cell_mm": 10.0,
            "line_strength": 1.0,
            "doppler": "off",
        },
    }
    raw_bytes = json.dumps(legacy).encode("utf-8")
    # parse_default contract unchanged (returns exact migrated record dict).
    parsed = parse_default(scheme, raw_bytes)
    assert parsed["params"]["lambda_compare"] == "Coupling power"
    assert parsed["params"]["coupling_rabi_source"] == "Beam power"
    assert parsed["params"]["ground_relax_source"] == "Beam transit"
    record, disclosure = parse_default_with_disclosure(scheme, raw_bytes)
    assert record == parsed
    assert disclosure is not None
    assert disclosure["replay_scope"] == "inputs_only"
    assert set(disclosure["legacy_missing_keys"]) == {"coupling_rabi_source", "ground_relax_source"}
    assert disclosure["migrated_compare"] is True
    assert "coupling_rabi_mhz" in disclosure["superseded"]
    assert "buffer_ground_relax_khz" in disclosure["superseded"]
    assert disclosure["superseded"]["coupling_rabi_mhz"]["saved"] == pytest.approx(17.25)
    assert disclosure["superseded"]["buffer_ground_relax_khz"]["saved"] == pytest.approx(57.5)
    assert "Ωc/2π" in disclosure["message"] and "γgg/2π" in disclosure["message"]
    assert "original engine revision and sampler" in disclosure["message"]
