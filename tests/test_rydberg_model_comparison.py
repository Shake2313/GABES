"""Rydberg comparison preserves native spectra and separates fields from optical peaks."""
import json
import numpy as np
import pytest

from gabes.core import blas_single_thread
from gabes.schemes.rydberg import RydbergEITScheme


@pytest.fixture(scope="module")
def model():
    scheme = RydbergEITScheme()
    cache = {}
    actual = []

    def resolve(params):
        solve_params = {key:params[key] for key in scheme.recompute_keys()}
        key = tuple(sorted(solve_params.items()))
        if key not in cache:
            with blas_single_thread():
                cache[key] = scheme.compute(solve_params)
            actual.append(key)
        return cache[key]

    return scheme, resolve, actual


def test_eit_compensation_uses_one_solve_and_native_optical_readout(model):
    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["EIT"]
    params["eit_compare"] = "Residual width"
    raw = resolve(params)

    def unexpected(_params):
        pytest.fail("Both compensation curves already exist in the current solve.")

    result = scheme.model_comparison(params, resolve_raw=unexpected, current_raw=raw)
    assert result["mode"] == "EIT"
    assert [s["parameter"]["value"] for s in result["series"]] == [0., 1.5]
    for curve, chi_key, expected_width in zip(
            result["series"], ("chi_bar", "chi_bar_uncomp"), (1.750848065523, 1.938379087344)):
        x, y, _ = scheme._transmission(raw[chi_key], raw, params)
        np.testing.assert_array_equal(curve["x"], x)
        np.testing.assert_array_equal(curve["observables"]["transmission"], y)
        assert curve["readouts"][0]["value"] == pytest.approx(expected_width, rel=1e-9)
        assert curve["readouts"][0]["status"] == "resolved"
    json.loads(json.dumps(result, allow_nan=False))


def test_rf_off_unresolved_and_resolved_are_distinct_without_interpolation(model):
    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    current = resolve(params)
    calls = []

    def track(condition):
        calls.append(condition["lo_rabi_mhz"])
        return resolve(condition)

    with blas_single_thread():
        view = scheme.headless_observables(current, params)
        result = scheme.model_comparison(params, resolve_raw=track,
                                         current_raw=current, current_view=view)
    assert calls == [0., 1., 7.4]
    assert [s["parameter"]["value"] for s in result["series"]] == [0., 1., 3.7, 7.4]
    splits = [s["readouts"][0] for s in result["series"]]
    assert [s["status"] for s in splits] == ["not applicable", "unresolved", "resolved", "unresolved"]
    assert splits[0]["value"] is None and splits[1]["value"] is None
    assert splits[2]["value"] == pytest.approx(3.187007342574, abs=1e-9)
    assert splits[3]["value"] is None
    curves = result["series"]
    assert len(curves[0]["x"]) == len(curves[3]["x"]) == 801
    assert curves[0]["x"][-1] != curves[3]["x"][-1]
    np.testing.assert_array_equal(curves[2]["x"], current["scan"]/(2*np.pi*1e6))
    assert result["source"]["interpolation"] == "none"
    assert curves[2]["readouts"][1]["value"] != curves[2]["readouts"][2]["value"]
    assert result["summary"]["series"][1]["observables"]["value"][:2] == [None, None]
    json.loads(json.dumps(result, allow_nan=False))


def test_peak_rms_reuses_atomic_cache_and_changes_field_only(model):
    scheme, resolve, actual = model
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    with blas_single_thread():
        rms = scheme.model_comparison(params, resolve_raw=resolve, current_raw=resolve(params))
        before = len(actual)
        peak_params = {**params, "rf_field_convention": "Peak"}
        peak = scheme.model_comparison(peak_params, resolve_raw=resolve, current_raw=resolve(peak_params))
    assert len(actual) == before
    for a, b in zip(rms["series"], peak["series"]):
        assert a["x"] == b["x"]
        assert a["observables"]["transmission"] == b["observables"]["transmission"]
        for name in ("if_response","if_phase","total_sensitivity","psn_sensitivity"):
            np.testing.assert_allclose(a["observables"][name],b["observables"][name],rtol=1e-12,atol=1e-12)
        assert a["readouts"][0] == b["readouts"][0]
        for index in (1, 2):
            expected = a["readouts"][index]["value"]
            assert b["readouts"][index]["value"] == (
                None if expected is None else pytest.approx(np.sqrt(2)*expected))
            assert b["readouts"][index]["unit"] == "mV/m Peak"


def test_nonzero_optical_detuning_axis_and_custom_rf_are_preserved(model):
    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    params.update(scan_axis="Coupling detuning", probe_detuning_mhz=2., lo_rabi_mhz=5.25)
    with blas_single_thread():
        current = resolve(params)
        result = scheme.model_comparison(params, resolve_raw=resolve, current_raw=current)
    assert result["axis"]["label"] == "Coupling detuning"
    assert result["axis"]["reference"].endswith("-2 MHz")
    assert result["fixed"]["probe_detuning_mhz"] == 2.
    assert result["varied"]["values"] == [0., 1., 3.7, 5.25, 7.4]
    custom = next(s for s in result["series"] if s["parameter"]["value"] == 5.25)
    np.testing.assert_array_equal(custom["x"], current["scan"]/(2*np.pi*1e6))
    assert custom["readouts"][0]["status"] in ("unresolved", "resolved")


def test_shifted_maxwell_eit_export_keeps_peak_and_bare_resonance(model):
    from matplotlib import pyplot as plt

    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["EIT"]
    params.update(doppler="on", scan_axis="Coupling detuning", probe_detuning_mhz=40.0)
    with blas_single_thread():
        raw = resolve(params)
        view = scheme.headless_observables(raw, params)
        result = scheme.model_comparison(params, resolve_raw=resolve, current_raw=raw,
                                         current_view=view)
    selected = next(row for row in result["series"] if row["parameter"]["value"] == 6.0)
    markers = {marker["label"]: marker["x"] for marker in selected["markers"]}
    assert markers["Bare resonance"] == -40.0
    assert markers["EIT peak"] == pytest.approx(-64.885, abs=0.01)
    assert selected["readouts"][0]["status"] == "resolved"
    assert selected["readouts"][0]["value"] == pytest.approx(4.735, abs=0.02)
    left, right = result["display"]["window"]
    assert left < markers["EIT peak"] < markers["Bare resonance"] < right
    figure = scheme.observables(raw, params)["figure"]
    try:
        left, right = figure.axes[0].get_xlim()
        assert left < markers["EIT peak"] < markers["Bare resonance"] < right
        assert "EIT peak" in {line.get_label() for line in figure.axes[0].lines}
    finally:
        plt.close(figure)
    json.dumps(result, allow_nan=False)


def _comparison(scheme, resolve, params, refined):
    from contextlib import nullcontext
    from gabes.model_comparison import refined_maps
    raw = resolve(params)
    with blas_single_thread(), (refined_maps() if refined else nullcontext()):
        view = scheme.headless_observables(raw, params)
        return scheme.model_comparison(params, resolve_raw=resolve, current_raw=raw, current_view=view)


@pytest.mark.parametrize("choice,key,base,added", [("Coupling power", "coupling_power_mw", 5, 4),
                                                   ("Probe power", "probe_power_uw", 7, 6),
                                                   ("Temperature", "temp_c", 10, 5)])
def test_refined_eit_maps_add_native_rows_per_axis_only(model, choice, key, base, added):
    from gabes.model_comparison import numeric_series_id
    scheme, resolve, _ = model
    params = {**scheme.defaults(), "view": "EIT", "eit_compare": choice}
    assert params["doppler"] == "off" and params["temperature_model"] == "Linked"
    plain = _comparison(scheme, resolve, params, False)
    refined = _comparison(scheme, resolve, params, True)
    assert "map_series" not in plain
    extra = refined.pop("map_series")
    assert json.dumps(refined, sort_keys=True) == json.dumps(plain, sort_keys=True)
    original = refined["varied"]["values"]
    assert refined["varied"]["key"] == key and len(original) == base and len(extra) == added
    values = [row["parameter"]["value"] for row in extra]
    assert values == sorted(values) and not set(values) & set(original)
    assert all(original[0] < v < original[-1] for v in values)
    template = refined["series"][0]
    for row, value in zip(extra, values):
        assert row["id"] == numeric_series_id("map", value) and set(row) == set(template)
        condition = {**params, key: value}
        solve = {k: condition[k] for k in scheme.recompute_keys()}
        with blas_single_thread():
            native_raw = scheme.compute(solve)
            native = scheme.headless_observables(native_raw, condition)["rydberg_spectrum"]
        np.testing.assert_array_equal(row["x"], native["x"])
        np.testing.assert_array_equal(row["observables"]["transmission"], native["transmission"])
        assert row["rf_rabi_mhz"] == float(native_raw["lo_rabi_mhz"])
    ids = [r["id"] for r in refined["series"] + extra]
    assert len(set(ids)) == len(ids)
    json.dumps(extra, allow_nan=False)


@pytest.mark.parametrize("changes", [dict(eit_compare="Residual width"),
                                     dict(eit_compare="Residual width", residual_zeeman_mhz=0.),
                                     dict(view="AT electrometry"),
                                     dict(eit_compare="Coupling power", doppler="on")])
def test_refined_maps_skip_residual_at_and_doppler_on(model, changes):
    scheme, resolve, _ = model
    params = {**scheme.defaults(), "view": "EIT", **changes}
    plain = _comparison(scheme, resolve, params, False)
    refined = _comparison(scheme, resolve, params, True)
    assert "map_series" not in refined
    assert json.dumps(refined, sort_keys=True) == json.dumps(plain, sort_keys=True)
    if params.get("residual_zeeman_mhz") == 0. and params["view"] == "EIT":
        assert [s["parameter"]["value"] for s in refined["series"]] == [0.]


def test_explicit_rydberg_values_disable_map_rows(model):
    from gabes.model_comparison import comparison_values, refined_maps
    scheme, resolve, _ = model
    params = {**scheme.defaults(), "view": "EIT", "eit_compare": "Coupling power"}
    raw = resolve(params)
    with blas_single_thread(), refined_maps(), comparison_values("coupling_power_mw", [params["coupling_power_mw"]]):
        result = scheme.model_comparison(params, resolve_raw=resolve, current_raw=raw)
    assert "map_series" not in result and len(result["series"]) == 1


def test_comparison_forwards_reference_plane_validity_and_fallbacks_to_incremental_and_export(model):
    from gabes_ui.export import build_export_payload
    from gabes_ui.spectral_sweep import assemble_dataset, extract_row
    from gabes.schemes import rydberg_comparison as rc

    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    raw = resolve(params)
    with blas_single_thread():
        view = scheme.headless_observables(raw, params)
        result = scheme.model_comparison(params, resolve_raw=resolve, current_raw=raw, current_view=view)

    assert result["source"]["experimental_visibility"] == "NOT_ASSESSED"
    assert result["source"]["prediction_status"] == "PREDICTED"
    selected = next(row for row in result["series"] if row["parameter"]["value"] == 3.7)
    ref_plane = selected["reference_plane"]
    assert ref_plane["transmitted_probe_power_w"] is not None
    assert ref_plane["signal_detector_power_w"] is not None
    assert ref_plane["reference_detector_power_w"] is not None
    assert ref_plane["balance_weight"] is not None
    assert ref_plane["balance_detuning_mhz"] is not None
    obs_val = selected["observable_validity"]
    assert obs_val["at"]["status"] == "resolved"
    assert obs_val["finite_if"]["status_code"] == "PREDICTED"
    assert obs_val["finite_if"]["evaluated_samples"] > 0
    assert obs_val["finite_if"]["static_grid_samples"] == len(selected["x"])
    assert isinstance(obs_val["finite_if"]["optimum_interpolated"], bool)
    assert selected["fallback_reasons"]["experimental_visibility"] == "NOT_ASSESSED"
    assert selected["fallback_reasons"]["prediction_status"] == "PREDICTED"
    split_summary = next(s for s in result["summary"]["series"] if s["id"] == "split")
    assert "sample_status" in split_summary and "sample_reasons" in split_summary
    total_summary = next(s for s in result["summary"]["series"] if s["id"] == "total-nominal")
    assert "sample_status" in total_summary and "sample_reasons" in total_summary

    # Verify degraded AT validity and Doppler fallback rows are never masked as resolved/PREDICTED.
    import copy
    degraded_view = copy.deepcopy(view)
    degraded_view["rydberg_readout"]["at_validity"]["status"] = "scan-edge-limited"
    degraded_view["rydberg_readout"]["prediction_status"] = "UNAVAILABLE_DOPPLER_PARTIAL"
    degraded_view["rydberg_readout"]["doppler_fallback_rows"] = [
        {"row": 0, "status": "unconverged", "classes": 128, "total_classes": 128,
         "relative_change": 0.05, "refinements": 2}
    ]
    degraded_view["rydberg_readout"]["finite_if"]["validity"]["status"] = "provisional-sparse-sampling"
    degraded_view["rydberg_readout"]["finite_if"]["doppler_fallback_rows"] = [
        {"row": 4, "status": "unconverged", "classes": 64, "total_classes": 64,
         "relative_change": 0.1, "refinements": 1}
    ]
    degraded_row = rc._native_row(scheme, params, raw, degraded_view, "lo_rabi_mhz", 0)
    assert degraded_row["readouts"][0]["status"] == "scan-edge-limited"
    best_total = next(r for r in degraded_row["readouts"] if r["key"] == "best_total")
    assert best_total["status"] == "provisional · provisional-sparse-sampling"
    assert "provisional-sparse-sampling" in best_total["reason"]
    assert degraded_row["fallback_reasons"]["prediction_status"] == "UNAVAILABLE_DOPPLER_PARTIAL"
    assert len(degraded_row["fallback_reasons"]["static_doppler_fallback_rows"]) == 1
    assert len(degraded_row["fallback_reasons"]["finite_if_doppler_fallback_rows"]) == 1

    # Verify incremental dataset assembly and JSON export preserve the structured fields.
    template_row = extract_row(result, 2)
    assembled = assemble_dataset(result, {"rows": [(2, template_row)]})
    assembled_row = assembled["series"][0]
    assert assembled_row["reference_plane"] == ref_plane
    assert assembled_row["observable_validity"] == obs_val
    assert assembled_row["fallback_reasons"] == selected["fallback_reasons"]
    payload = build_export_payload(
        scheme=scheme,
        raw=raw,
        params=params,
        view=view,
        plot_payloads=[],
        comparison_payload=None,
        cache_version=scheme.cache_version,
        readout_cache_version="test",
        model_comparison=assembled,
    )
    roundtrip = json.loads(json.dumps(payload, allow_nan=False))
    exp_row = roundtrip["view"]["model_comparison"]["series"][0]
    assert exp_row["reference_plane"] == ref_plane
    assert exp_row["observable_validity"]["finite_if"]["status_code"] == "PREDICTED"
    assert exp_row["fallback_reasons"]["experimental_visibility"] == "NOT_ASSESSED"


def test_overall_prediction_uses_deterministic_row_order(model, monkeypatch):
    from gabes.schemes import rydberg_comparison as rc

    scheme, resolve, _ = model
    params = scheme.recommended_defaults(scheme.defaults())["EIT"]
    params["eit_compare"] = "Coupling power"
    raw = resolve(params)
    statuses = iter(["PREDICTED", "STATUS_FIRST", "STATUS_SECOND", "PREDICTED", "PREDICTED"])
    orig = rc._native_row

    def tagged(*args, **kwargs):
        row = orig(*args, **kwargs)
        row["fallback_reasons"] = dict(row["fallback_reasons"], prediction_status=next(statuses))
        return row

    monkeypatch.setattr(rc, "_native_row", tagged)
    with blas_single_thread():
        result = scheme.model_comparison(params, resolve_raw=resolve, current_raw=raw)
    assert result["source"]["prediction_status"] == "STATUS_FIRST"
