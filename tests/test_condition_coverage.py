"""Coverage audit tests for Ne collision coefficients and PSR model retirement."""
from __future__ import annotations

import json

from gabes import collisions, schemes
from gabes_lab.tools import condition_coverage as cc


def test_neon_coverage_audit_checks_zero_pressure_temperatures_segmented_and_replay():
    neon = cc._neon()
    audit = neon["coverage_audit"]
    assert audit["zero_pressure_identical"] is True

    matrix = audit["temperature_pressure_matrix"]
    assert len(matrix) == 3 * 2 * 4 * 2

    def lookup(iso, line, temp_k, pressure):
        return next(
            row for row in matrix
            if (row["isotope"], row["line"], row["temperature_k"], row["pressure_torr"])
            == (iso, line, temp_k, pressure)
        )

    # Rb reference temperature is 393.15 K; Cs is 313.0 K.
    rb_room = lookup("Rb87", "D1", 297.15, 20.0)
    assert rb_room["temperature_matches_reference"] is False
    assert any("Temperature transfer" in w for w in rb_room["warnings"])
    rb_ref = lookup("Rb87", "D1", 393.15, 20.0)
    assert rb_ref["temperature_matches_reference"] is True
    assert not any("Temperature transfer" in w for w in rb_ref["warnings"])

    cs_ref = lookup("Cs133", "D1", 313.0, 20.0)
    assert cs_ref["temperature_matches_reference"] is True
    cs_room = lookup("Cs133", "D1", 297.15, 20.0)
    assert cs_room["temperature_matches_reference"] is False

    # Segmented-cell compatibility: legacy runs; measured Ne is explicitly rejected
    # (AxialInputError) even at p=0 because segmented propagation requires legacy.
    seg = audit["segmented_cell"]
    assert seg["zero_pressure_bit_identical"] is None
    assert seg["max_abs_alpha_diff_20_torr"] is None
    for pressure_key in ("0_torr", "20_torr"):
        leg = seg["modes"][pressure_key][collisions.LEGACY_COLLISIONS]
        assert leg["status"] == "supported"
        assert leg["applied"] == collisions.LEGACY_COLLISIONS
        assert leg["segmented_flag"] is True
        assert leg["all_finite"] is True
        ref = seg["modes"][pressure_key][collisions.REFERENCE_COLLISIONS]
        assert ref["status"] == "rejected"
        assert ref["error_type"] == "AxialInputError"
        assert "uniform-cell propagation" in ref["error_message"]

    # Saved-settings replay preserves explicit collision model without coercion.
    replay = audit["saved_settings_replay"]
    assert replay["od"]["legacy_preserved"] is True
    assert replay["od"]["reference_preserved"] is True
    assert replay["od"]["peak_alpha_diff"] > 0.0
    assert replay["od"]["reference_buffer_fwhm_mhz"] > replay["od"]["legacy_buffer_fwhm_mhz"]
    assert replay["sas"]["legacy_preserved"] is True
    assert replay["sas"]["reference_preserved"] is True
    assert replay["sas"]["max_abs_alpha_diff"] > 0.0


def test_psr_coverage_audit_tracks_all_modes_and_replacement_gaps():
    psr = cc._psr()
    audit = psr["coverage_audit"]
    modes = audit["modes"]
    scheme = schemes.get("psr")
    calc_spec = next(sp for sp in scheme.param_schema() if sp.name == "calculation")
    assert set(modes) == set(calc_spec.choices)

    cond = modes["Conditional squeezing"]
    assert cond["isotopes"] == ["Rb87", "Rb85"]
    assert cond["lines"] == ["D1", "D2"]
    assert cond["fixed_transition"] is False
    assert cond["supports_optical_detuning_scan"] is True
    assert cond["uses_assumed_excess_noise"] is True
    assert cond["velocity_modes"] == ["off", "on"]
    assert cond["propagation_mode"] == "local_effective"

    for rf_model in (
        "Rb87 D1 steady state",
        "Rb87 D1 RF squeezing",
        "Rb87 D1 thermal RF squeezing",
        "Rb87 D1 propagated RF squeezing",
    ):
        info = modes[rf_model]
        assert info["isotopes"] == ["Rb87"]
        assert info["lines"] == ["D1"]
        assert info["fixed_transition"] is True
        assert info["supports_optical_detuning_scan"] is False
        assert info["uses_assumed_excess_noise"] is False

    prop = modes["Rb87 D1 propagated RF squeezing"]
    assert prop["velocity_modes"] == ["single", "thermal"]
    assert prop["propagation_mode"] == "longitudinal_propagated"

    gaps = audit["replacement_gaps"]
    assert any("Rb85" in g for g in gaps)
    assert any("D2" in g for g in gaps)
    assert any("optical detuning" in g for g in gaps)
    assert any("excess_noise_per_od" in g for g in gaps)


def test_condition_coverage_cli_outputs_valid_json(capsys):
    cc.main([])
    payload = json.loads(capsys.readouterr().out)
    assert set(("absorption", "neon", "rydberg", "psr", "transitions")).issubset(payload)
    assert "coverage_audit" in payload["neon"]
    assert "coverage_audit" in payload["psr"]
