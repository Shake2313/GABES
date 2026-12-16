"""Lambda condition comparisons reuse native solves and existing numeric metrics."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gabes import schemes
from gabes.core import blas_single_thread
from gabes.schemes.lambda_comparison import _powers


def compare(mode, **changes):
    scheme = schemes.get("lambda")
    params = {**scheme.defaults(), **scheme.recommended_defaults({})[mode],
              "doppler": "off", **changes}
    resolved = []
    raws = {}
    with blas_single_thread():
        current_raw = scheme.compute(params)
        current_view = scheme.headless_observables(current_raw, params)

        def resolve(condition):
            power = condition["coupling_power_mw"]
            resolved.append(power)
            raws[power] = scheme.compute(condition)
            return raws[power]

        dataset = scheme.model_comparison(params, resolve_raw=resolve,
                                          current_raw=current_raw, current_view=current_view)
    raws[params["coupling_power_mw"]] = current_raw
    return scheme, params, dataset, resolved, raws


@pytest.mark.parametrize("mode", ["EIT", "AT", "CPT"])
def test_native_grids_and_existing_metric_values_are_preserved(mode, monkeypatch):
    monkeypatch.setattr(plt, "subplots", lambda *args, **kwargs: pytest.fail("Unexpected figure"))
    scheme, params, dataset, resolved, raws = compare(mode, cell_mm=1.0, temp_c=27., coupling_power_mw=1.0)
    assert len(resolved) == (2 if mode == "CPT" else 8)
    assert params["coupling_power_mw"] not in resolved
    assert dataset["varied"]["values"][0] == .25 and dataset["varied"]["values"][-1] == 4.
    assert dataset["fixed"]["cell_mm"] == 1.0
    assert dataset["fixed"]["coupling_diameter_mm"] == params["coupling_diameter_mm"]
    assert dataset["schema"] == "gabes-spectral-comparison-v1"
    for curve in dataset["series"]:
        power = curve["parameter"]["value"]
        view = scheme.headless_observables(raws[power], {**params, "coupling_power_mw": power})
        source = view["lambda_readout"]
        expected_x = source["x_mhz"]
        if mode == "CPT":
            expected_x = (expected_x - source["center_mhz"]) * 1000
        np.testing.assert_array_equal(curve["x"], expected_x)
        np.testing.assert_array_equal(curve["observables"]["transmission"], source["transmission"])
        np.testing.assert_array_equal(curve["observables"]["dispersion"], source["dispersion"])
        central = next(m["numeric_value"] for m in view["metrics"]
                       if m["label"] in ("Transmission at center", "Transmission at resonance"))
        assert next(m["value"] for m in curve["readouts"] if m["key"] == "central_transmission") == central
    assert not np.array_equal(dataset["series"][0]["x"], dataset["series"][-1]["x"])
    json.dumps(dataset, allow_nan=False)


def test_absorption_doublet_spacing_matches_existing_peak_extractor_and_input_reference():
    # 1 mW at 2.05 mm gives about 15 MHz from first principles.
    _, _, dataset, _, _ = compare("AT", coupling_power_mw=1.0, coupling_diameter_mm=2.05)
    extracted = dataset["summary"]["series"][0]["observables"]["value"]
    reference = dataset["summary"]["series"][1]["observables"]["value"]
    np.testing.assert_allclose(extracted, reference, rtol=.03, atol=.1)
    _, _, weak, _, _ = compare("AT", coupling_power_mw=1.0, coupling_rabi_source="Manual", coupling_rabi_mhz=.1)
    curve = next(c for c in weak["series"] if c["parameter"]["value"] == 1.)
    split = next(r for r in curve["readouts"] if r["key"] == "doublet_spacing")
    assert split["value"] is None and split["status"] == "unresolved"
    current_index = next(i for i,c in enumerate(weak["series"]) if c["parameter"]["value"] == 1.)
    assert weak["summary"]["series"][0]["observables"]["value"][current_index] is None


def test_cpt_two_photon_axis_subtracts_nonzero_coupling_detuning():
    _, _, data, _, _ = compare("CPT", coupling_detuning_mhz=2.7, coupling_rabi_mhz=.8)
    assert data["axis"]["unit"] == "kHz"
    assert "Δp − Δc" in data["axis"]["label"]
    for curve in data["series"]:
        assert abs(curve["x"][300]) < 1e-8
        width = next(r for r in curve["readouts"] if r["key"] == "window_width")
        assert width["unit"] == "kHz"
    assert data["summary"]["panels"][1]["unit"] == "kHz"


def test_zero_and_boundary_powers_preserve_current_and_finite_json():
    for power in (0., .01, 50.):
        specification = next(s for s in schemes.get("lambda").param_schema()
                             if s.name == "coupling_power_mw")
        levels = _powers(power, (specification.vmin, specification.vmax))
        assert power in levels and len(levels) == 3
        assert all(0 <= value <= 50 for value in levels)
    _, _, data, resolved, _ = compare("EIT", coupling_power_mw=0.)
    assert resolved == [.25, 1.]
    zero = next(c for c in data["series"] if c["parameter"]["value"] == 0)
    assert next(r["value"] for r in zero["readouts"] if r["key"] == "coupling_rabi") == 0
    json.dumps(data, allow_nan=False)


def test_primary_resolution_verdict_propagates_to_comparison_incremental_and_scalar_json():
    """End-to-end contract for EIT 1 mW (resolved) and CPT 4 mW (under_resolved)."""
    from gabes_ui import export
    from gabes_ui.spectral_sweep import resolve_row

    # 1. EIT 1 mW fixture: resolved (~112 spacings/FWHM), not demoted by full-scan median spacing.
    eit_scheme, eit_params, eit_data, _, eit_raws = compare(
        "EIT", temp_c=50., cell_mm=15., coupling_power_mw=1.,
        coupling_rabi_source="Manual", coupling_rabi_mhz=17.238,
        coupling_detuning_mhz=0., beam_angle_mrad=0., doppler="off")
    eit_raw = eit_raws[1.0]
    eit_view = eit_scheme.headless_observables(eit_raw, eit_params)
    eit_win = eit_view["lambda_readout"]["window"]
    assert eit_win["status"] == "resolved"
    assert eit_win["samples_per_fwhm"] > 100.0
    assert eit_win["edge_clearance_fwhm"] >= 1.0
    assert eit_win["max_spacing_mhz"] > 0.0
    assert eit_view["lambda_readout"]["experimental_visibility"] == "not assessed"

    eit_curve = next(c for c in eit_data["series"] if c["parameter"]["value"] == 1.0)
    eit_readouts = {r["key"]: r for r in eit_curve["readouts"]}
    assert eit_readouts["window_width"]["status"] == "resolved"
    assert eit_readouts["window_width"]["value"] == pytest.approx(eit_win["width_mhz"], rel=1e-12)
    assert eit_readouts["samples_per_fwhm"]["value"] == pytest.approx(eit_win["samples_per_fwhm"], rel=1e-12)
    assert eit_readouts["window_width"]["max_spacing_mhz"] == pytest.approx(eit_win["max_spacing_mhz"], rel=1e-12)
    assert eit_readouts["window_width"]["reason"] == eit_win["reason"]
    assert eit_curve["window"] == eit_win
    assert "sample-bracketed" not in eit_data["source"]["width_definition"]

    with blas_single_thread():
        eit_inc = resolve_row(eit_scheme, eit_params, "coupling_power_mw", 1.0, eit_scheme.compute)
    eit_inc_r = {r["key"]: r for r in eit_inc["series"]["readouts"]}
    assert eit_inc_r["window_width"]["status"] == "resolved"
    assert eit_inc_r["window_width"]["value"] == eit_readouts["window_width"]["value"]
    assert eit_inc_r["samples_per_fwhm"]["value"] == eit_readouts["samples_per_fwhm"]["value"]
    assert eit_inc_r["window_width"]["reason"] == eit_win["reason"]

    eit_bundle = export.build_export_payload(
        scheme=eit_scheme, raw=eit_raw, params=eit_params, view=eit_view,
        plot_payloads=[], comparison_payload=None,
        cache_version=eit_scheme.cache_version, readout_cache_version="contract-test",
        model_comparison=eit_data)
    eit_saved = json.loads(json.dumps(eit_bundle, allow_nan=False))
    assert eit_saved["view"]["lambda_readout"]["window"]["status"] == "resolved"
    assert eit_saved["view"]["lambda_readout"]["window"]["samples_per_fwhm"] == pytest.approx(
        eit_win["samples_per_fwhm"], rel=1e-12)
    assert eit_saved["view"]["lambda_readout"]["experimental_visibility"] == "not assessed"

    # 2. CPT 4 mW fixture: under_resolved, number withheld, exact reason preserved everywhere.
    cpt_scheme, cpt_params, cpt_data, _, cpt_raws = compare(
        "CPT", coupling_power_mw=4., doppler="off")
    cpt_raw = cpt_raws[4.0]
    cpt_view = cpt_scheme.headless_observables(cpt_raw, cpt_params)
    cpt_win = cpt_view["lambda_readout"]["window"]
    assert cpt_win["status"] == "under_resolved"
    assert cpt_win["samples_per_fwhm"] < 8.0
    assert cpt_win["reason"].startswith("Withheld:")
    assert cpt_view["lambda_readout"]["experimental_visibility"] == "not assessed"

    cpt_curve = next(c for c in cpt_data["series"] if c["parameter"]["value"] == 4.0)
    cpt_readouts = {r["key"]: r for r in cpt_curve["readouts"]}
    assert cpt_readouts["window_width"]["value"] is None
    assert cpt_readouts["window_width"]["status"] == "under_resolved"
    assert cpt_readouts["window_width"]["reason"] == cpt_win["reason"]
    assert cpt_readouts["samples_per_fwhm"]["value"] == pytest.approx(cpt_win["samples_per_fwhm"], rel=1e-12)
    assert cpt_readouts["contrast_per_width"]["value"] is None
    assert cpt_readouts["contrast_per_width"]["status"] == "under_resolved"
    idx4 = next(i for i, c in enumerate(cpt_data["series"]) if c["parameter"]["value"] == 4.0)
    width_summary = next(s for s in cpt_data["summary"]["series"] if s["id"] == "window_width")
    assert width_summary["observables"]["value"][idx4] is None
    assert width_summary["sample_status"][idx4] == "under_resolved"
    assert width_summary["sample_reasons"][idx4] == cpt_win["reason"]

    with blas_single_thread():
        cpt_inc = resolve_row(cpt_scheme, cpt_params, "coupling_power_mw", 4.0, cpt_scheme.compute)
    cpt_inc_r = {r["key"]: r for r in cpt_inc["series"]["readouts"]}
    assert cpt_inc_r["window_width"]["value"] is None
    assert cpt_inc_r["window_width"]["status"] == "under_resolved"
    assert cpt_inc_r["window_width"]["reason"] == cpt_win["reason"]
    inc_width_sum = next(s for s in cpt_inc["summary"]["series"] if s["id"] == "window_width")
    assert inc_width_sum["sample_status"] == ["under_resolved"]
    assert inc_width_sum["sample_reasons"] == [cpt_win["reason"]]

    cpt_bundle = export.build_export_payload(
        scheme=cpt_scheme, raw=cpt_raw, params=cpt_params, view=cpt_view,
        plot_payloads=[], comparison_payload=None,
        cache_version=cpt_scheme.cache_version, readout_cache_version="contract-test",
        model_comparison=cpt_data)
    cpt_saved = json.loads(json.dumps(cpt_bundle, allow_nan=False))
    assert cpt_saved["view"]["lambda_readout"]["window"]["status"] == "under_resolved"
    assert cpt_saved["view"]["lambda_readout"]["window"]["reason"] == cpt_win["reason"]
    assert cpt_saved["view"]["lambda_readout"]["experimental_visibility"] == "not assessed"


def _refined(mode, **changes):
    from gabes.model_comparison import refined_maps
    with refined_maps():
        return compare(mode, **changes)


def test_refined_eit_map_adds_four_native_coupling_rows_only():
    from gabes.model_comparison import numeric_series_id
    changes = dict(cell_mm=1.0, temp_c=27., coupling_power_mw=1.0)
    scheme, params, plain, _, _ = compare("EIT", **changes)
    _, _, refined, resolved, raws = _refined("EIT", **changes)
    assert "map_series" not in plain
    extra = refined.pop("map_series")
    # Every original series, panel, summary, display and varied value is bit-identical.
    assert json.dumps(refined, sort_keys=True) == json.dumps(plain, sort_keys=True)
    original = refined["varied"]["values"]
    assert len(original) == 9 and len(extra) == 4
    values = [row["parameter"]["value"] for row in extra]
    assert values == sorted(values) and not set(values) & set(original)
    assert all(original[0] < v < original[-1] for v in values)
    assert len(resolved) == 8 + 4
    template = refined["series"][0]
    for row, value in zip(extra, values):
        assert row["id"] == numeric_series_id("map", value)
        assert set(row) == set(template)
        assert row["parameter"]["key"] == "coupling_power_mw"
        condition = {**params, "coupling_power_mw": value}
        source = scheme.headless_observables(scheme.compute(condition), condition)["lambda_readout"]
        np.testing.assert_array_equal(row["x"], source["x_mhz"])
        np.testing.assert_array_equal(row["observables"]["transmission"], source["transmission"])
        np.testing.assert_array_equal(row["observables"]["dispersion"], source["dispersion"])
        assert row["readouts"][0]["value"] == source["coupling_rabi_mhz"]
    ids = [r["id"] for r in refined["series"] + extra]
    assert len(set(ids)) == len(ids)
    json.dumps(extra, allow_nan=False)


@pytest.mark.parametrize("mode", ["AT", "CPT"])
def test_refined_maps_leave_other_lambda_views_unchanged(mode):
    changes = dict(cell_mm=1.0, temp_c=27., coupling_power_mw=1.0)
    _, _, plain, _, _ = compare(mode, **changes)
    _, _, refined, _, _ = _refined(mode, **changes)
    assert "map_series" not in refined
    assert json.dumps(refined, sort_keys=True) == json.dumps(plain, sort_keys=True)


def test_explicit_comparison_values_disable_map_rows():
    from gabes.model_comparison import comparison_values, refined_maps
    changes = dict(cell_mm=1.0, temp_c=27., coupling_power_mw=1.0)
    with refined_maps(), comparison_values("coupling_power_mw", [.5, 1.0, 2.0]):
        _, _, dataset, _, _ = compare("EIT", **changes)
    assert "map_series" not in dataset
    assert dataset["varied"]["values"] == [.5, 1.0, 2.0]
