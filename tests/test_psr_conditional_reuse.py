"""The local PSR response is reusable only for the uniform conditional model."""
from concurrent.futures import CancelledError

import numpy as np
import pytest

from gabes import psr
from gabes.schemes import psr as scheme_module, psr_rf
from gabes_ui.export import build_export_payload
from gabes_ui.parameters import solve_items


def test_phase_preview_uses_one_detuning_and_matches_off_grid_readout(monkeypatch):
    scheme = scheme_module.PSRScheme()
    p = dict(scheme.defaults(), doppler=False, resolution="Quick",
             detuning_mhz=-925., cell_mm=12.5)
    assert p["view"] == scheme_module.PHASE_VIEW
    # Bracket the requested value so the normal readout runs its exact
    # selected-point solver even though the displayed optical grid misses it.
    raw = scheme._response(p, detunings=[-975., -900.])
    expected = scheme.headless_observables(raw, p)["psr_readout"]["phase_scan"]
    original = scheme_module.compute_psr_response
    requested = []

    def track(axis, **kwargs):
        requested.extend(axis)
        return original(axis, **kwargs)

    monkeypatch.setattr(scheme_module, "compute_psr_response", track)
    preview = scheme.preview(p)
    assert requested == [-925.]
    for c, k in zip(preview.curves, ("noise_a_db", "noise_b_db"), strict=True):
        np.testing.assert_array_equal(c.x, expected["phase_degrees"])
        np.testing.assert_allclose(c.y, expected[k], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="outside"):
        scheme.preview(dict(p, detuning_mhz=1800.))


def test_conditional_length_skips_the_solve_without_changing_other_modes():
    scheme = scheme_module.PSRScheme()
    p = scheme.defaults()
    assert solve_items(scheme, p) == solve_items(scheme, dict(p, cell_mm=200.))
    assert not solve_items(scheme, {"cell_mm": 75.})
    assert solve_items(scheme, {"temp_c": 80.}) == (("temp_c", 80.),)
    for mode in (scheme_module.FULL_OBE, *psr_rf.RF_MODELS):
        other = dict(p, calculation=mode)
        assert scheme.solve_param_keys(other) == scheme.recompute_keys()
        assert "cell_mm" in dict(solve_items(scheme, other))
        raw = {"kind": "psr_full_obe" if mode == scheme_module.FULL_OBE else "psr_rf"}
        assert scheme.materialize_raw(raw, other) is raw


def test_new_length_reuses_scan_and_offgrid_point_and_exports_current_raw(monkeypatch):
    scheme = scheme_module.PSRScheme()
    p = dict(scheme.defaults(), doppler=False, detuning_mhz=-925., view=scheme_module.DETUNING_VIEW)
    axis = [-1000., -950., -900.]
    original = psr.compute_psr_response(axis, doppler=False)
    expected = {mm: psr.compute_psr_response(axis, cell_length_m=mm*1e-3, doppler=False)
                for mm in (0., 200.)}
    scheme_module._cached_selected_response.cache_clear()
    try:
        scheme.headless_observables(original, p)
        def forbidden(*args, **kw):
            pytest.fail("changing cell length cannot require another atomic solve")
        monkeypatch.setattr(psr.magneto_multilevel, "multilevel_response", forbidden)
        for mm, direct in expected.items():
            params = dict(p, cell_mm=mm)
            projected = scheme.materialize_raw(original, params)
            for key in ("optical_depth", "transmission", "shear", "ellipticity_drift_length",
                        "numerical_valid", "approximation_valid", "conditional_model_applicable"):
                np.testing.assert_array_equal(projected[key], direct[key])
            for key in ("conditions", "approximation_reasons", "passive_noise_reasons", "approximation_status"):
                assert projected[key] == direct[key]
            view = scheme.headless_observables(original, params)
            assert view["metrics"] == scheme.headless_observables(direct, params)["metrics"]
            item = view["psr_readout"]["selected_point"]
            assert item["atomic_diagnostics"]["conditions"]["cell_length_m"] == mm * 1e-3
            comparison = scheme.model_comparison(params, resolve_raw=forbidden, current_raw=original)
            assert comparison["fixed"]["cell_mm"] == mm
            payload = build_export_payload(
                scheme=scheme, raw=original, view=view, params=params, plot_payloads=[],
                comparison_payload=None, cache_version="test", readout_cache_version="test")
            assert payload["raw"]["conditions"]["cell_length_m"] == mm * 1e-3
            assert payload["raw"]["optical_depth"] == direct["optical_depth"].tolist()
            assert original["conditions"]["cell_length_m"] == .075
    finally:
        scheme_module._cached_selected_response.cache_clear()


def test_cancel_before_second_optical_condition(monkeypatch):
    visits = []
    def check():
        if visits:
            raise CancelledError()
        visits.append(True)
    monkeypatch.setattr(psr, "checkpoint", check)
    with pytest.raises(CancelledError):
        psr.compute_psr_response([-950., -925.], doppler=False)
    assert len(visits) == 1
