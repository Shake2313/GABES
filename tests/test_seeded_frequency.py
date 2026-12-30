"""The same red-seed operating point in lab, legacy and display coordinates."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.schemes import fwm
from gabes.schemes.fwm.frequency import FREQUENCY, seeded_frequency
from gabes_ui import controls, defaults_store, liveplot, scrub
from gabes_ui.export import build_export_payload


@pytest.mark.parametrize("spacing, lab", [
    (2535.732439, -500), (3027.732439, -8), (3035.732439, 0),
    (3051.732439, 16), (3535.732439, 500),
])
def test_decimal_spacing_and_signed_entry_have_one_exact_legacy_value(spacing, lab):
    scheme = fwm.FWMScheme()
    old = dict(scheme.defaults(), tpd=-lab)
    assert scheme.with_frequency(scheme.defaults(), f_eom_mhz=spacing) == old
    assert scheme.with_frequency(scheme.defaults(), lab_tpd_mhz=lab) == old
    point = seeded_frequency(old)
    assert point["lab_tpd_mhz"] == lab and point["branch"] == -1
    assert point["f_eom_mhz"] == pytest.approx(spacing, abs=1e-12)
    assert "tpd" not in scheme.recompute_keys()


def test_presets_and_saved_controls_round_trip_once():
    scheme = fwm.FWMScheme()
    for preset in scheme.presets():
        params = preset.values
        lab = -8 if "Sim" in preset.name else 16 if "Kim" in preset.name else -1.732439
        point = seeded_frequency(params)
        assert point["lab_tpd_mhz"] == pytest.approx(lab, abs=1e-12)
        old = defaults_store.create_default(scheme, "old", params)
        raw = json.loads(defaults_store.dump_default(old))
        assert defaults_store.parse_default(scheme, raw)["params"]["tpd"] == params["tpd"]
        raw["params"].pop("tpd")
        raw["params"]["f_eom_mhz"] = point["f_eom_mhz"]
        assert defaults_store.parse_default(scheme, raw)["params"]["tpd"] == params["tpd"]
        assert defaults_store.create_default(scheme, "new", raw["params"])["params"]["tpd"] == params["tpd"]
    # A small signed input must survive even when the rounded GHz values coincide.
    assert scheme.normalize_params(dict(lab_tpd_mhz=1e-14))["tpd"] == -1e-14


@pytest.mark.parametrize("bad", [
    dict(f_eom_mhz=0), dict(f_eom_mhz=-3034), dict(f_eom_mhz=None),
    dict(f_eom_mhz=2535.732438), dict(f_eom_mhz=3535.732440),
    dict(lab_tpd_mhz=True), dict(lab_tpd_mhz="8"), dict(lab_tpd_mhz=501),
    dict(lab_tpd_mhz=8, tpd=8), dict(f_eom_mhz=3034, lab_tpd_mhz=1.732439),
    dict(f_eom_mhz=3034, mode=fwm.MODE_BIPHOTON),
])
def test_invalid_or_ambiguous_file_never_picks_a_different_point(bad):
    scheme = fwm.FWMScheme()
    base = defaults_store.create_default(scheme, "case", {})
    with pytest.raises(defaults_store.DefaultMigrationError):
        defaults_store.parse_default(scheme, dict(base, params=bad))


def test_frequency_map_array_support_and_branch():
    spacing = np.array([3022., 3034., 3044.])
    lab = FREQUENCY.lab_tpd_mhz_from_eom_mhz(spacing)
    np.testing.assert_allclose(lab, [-13.732439, -1.732439, 8.267561], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(FREQUENCY.eom_mhz_from_lab_tpd_mhz(lab), spacing)
    with pytest.raises(ValueError):
        FREQUENCY.lab_tpd_mhz_from_eom_mhz(spacing, branch=1)
    with pytest.raises(ValueError):
        FREQUENCY.eom_mhz_from_lab_tpd_mhz(lab, branch=1)
    for value in (np.inf, np.nan):
        with pytest.raises(ValueError):
            fwm.FWMScheme().normalize_params(dict(f_eom_mhz=value))


def test_typed_spacing_lab_reset_and_fallback(monkeypatch):
    scheme = fwm.FWMScheme()
    spec = next(s for s in scheme.param_schema() if s.name == "tpd")
    state, mounted = {}, {}
    monkeypatch.setattr(scrub.st, "session_state", state)
    monkeypatch.setattr(scrub, "available", lambda: True)
    monkeypatch.setattr(scrub, "_COMPONENT", lambda **kw: mounted.update(kw))
    assert controls.render_param(scrub.st, "fwm", spec, scheme) == 8
    assert mounted["data"]["value"] == mounted["data"]["default"] == -8
    for n, (payload, delta) in enumerate([
        (dict(t="f_EOM=3.034 GHz"), 1.732439), (dict(t="f_EOM=0 MHz"), 1.732439),
        (dict(t="f_EOM=4000"), 1.732439), (dict(t="16 MHz"), -16),
        (dict(v=-8.125), 8.125), (dict(r=True), 8),
    ], 1):
        state[mounted["key"]] = dict(value=dict(n=n, **payload))
        mounted["on_value_change"]()
        assert state["fwm__tpd"] == pytest.approx(delta, abs=1e-12)
    monkeypatch.setattr(scrub, "available", lambda: False)

    def slider(*args, key, on_change, **kwargs):
        assert state[key] == -8
        state[key] = 16.
        on_change()
        return 16.

    assert controls.render_param(SimpleNamespace(slider=slider), "fwm", spec, scheme) == -16
    assert state["fwm__tpd"] == -16


def test_full_readout_and_export_keep_same_physical_point():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), resolution=fwm.FIDELITY_FAST)
    raw = scheme.compute(params)
    old = scheme.headless_observables(raw, params)
    named = {k: v for k, v in params.items() if k != "tpd"}
    named["f_eom_mhz"] = 3027.732439
    view = scheme.observables(raw, named)
    assert view["gain_operating_point"] == old["gain_operating_point"]
    assert view["noise_operating_point"]["NF"] == old["noise_operating_point"]["NF"]
    cursor, _ = liveplot.preview_data(view["figure"], "fwm", canonical_noise=True)
    assert cursor["original"]["tpd"] == -8
    for ax in view["figure"].axes:
        assert np.all(np.diff(ax.lines[0].get_xdata()) > 0)
        assert ax.collections[0].get_offsets()[0, 0] == -8
    assert view["figure"].axes[-1].get_xlabel() == "Lab TPD [MHz]"
    payload = build_export_payload(scheme=scheme, raw=raw, params=params, view=view,
                                   plot_payloads={}, comparison_payload=None,
                                   cache_version="case", readout_cache_version="case")
    saved = json.loads(json.dumps(payload, allow_nan=False))
    assert saved["params"]["tpd"] == 8
    assert saved["view"]["seeded_frequency"] == seeded_frequency(params)
    assert "3027.732439 MHz" in view["tables"][0]["markdown"]
    phase = scheme.headless_observables(raw, dict(params, squeezing_view=fwm.SQUEEZING_QUADRATURE_PHASE))
    assert next(m["value"] for m in phase["metrics"] if m["label"] == "Operating detuning") == "-8.000 MHz"
