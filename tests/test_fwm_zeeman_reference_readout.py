"""Consistent gain selection for the seeded curves and effective noise."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from gabes import fwm_zeeman_gain
from gabes.schemes import fwm
from sabes import bridge


@pytest.fixture(scope="module")
def raw_case():
    scheme = fwm.FWMScheme()
    params = dict(scheme.defaults(), tpd=-8.125, seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24)
    raw = scheme.compute(params)
    return scheme, params, raw


def test_zeeman_is_the_default_and_saved_legacy_settings_skip_its_solve(monkeypatch):
    scheme = fwm.FWMScheme()
    control = next(spec for spec in scheme.param_schema() if spec.name == "seeded_gain_model")
    assert not control.advanced and control.visible_if == {"mode": fwm.MODE_SEEDED}
    assert control.choice_labels[fwm.SEEDED_GAIN_ZEEMAN24] == "Zeeman24 (B=0, crossed linear)"
    assert control.default == fwm.SEEDED_GAIN_ZEEMAN24
    assert {fwm.SEEDED_GAIN_LUMPED, fwm.SEEDED_GAIN_ZEEMAN24}.issubset(control.choices)
    zeeman = scheme.defaults()
    assert zeeman["seeded_gain_model"] == fwm.SEEDED_GAIN_ZEEMAN24
    assert all(p.values["seeded_gain_model"] == fwm.SEEDED_GAIN_ZEEMAN24 for p in scheme.presets())
    params = dict(zeeman, seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    assert bridge.solve_key(params, scheme) != bridge.solve_key(zeeman, scheme)
    assert scheme.migrate_default_params(zeeman)["seeded_gain_model"] == fwm.SEEDED_GAIN_ZEEMAN24

    source = {"G_s": np.array([2.0, 3.0]), "G_c": np.array([1.0, 2.0]),
              "propagation_snapshot": {}}

    def reject_zeeman(*args, **kwargs):
        pytest.fail("legacy gain must not compute Zeeman24")

    monkeypatch.setattr(fwm, "compute_spectrum", lambda *args, **kwargs: source.copy())
    monkeypatch.setattr(fwm_zeeman_gain, "build_response", reject_zeeman)
    old_params = dict(params)
    old_params.pop("seeded_gain_model")
    assert scheme.migrate_default_params(old_params)["seeded_gain_model"] == fwm.SEEDED_GAIN_LUMPED
    for settings in (params, old_params):
        raw = scheme.compute(settings)
        assert "seeded_gain_reference" not in raw
        for arm in ("G_s", "G_c"):
            np.testing.assert_array_equal(raw[arm], source[arm])


def test_the_default_point_at_the_sim_2025_condition():
    scheme = fwm.FWMScheme()
    params = scheme.defaults()
    view = fwm.seeded_operating_readout(scheme.compute(params), params)
    point = view["gain_operating_point"]
    assert (point["G_s"], point["G_c"]) == pytest.approx((18.162757540945684, 17.427467185351123), rel=1e-8)
    assert view["noise_operating_point"]["NF_dB"] == pytest.approx(-8.204890514761125, abs=1e-7)


def test_explicit_zeeman_selection_uses_exact_seeded_and_sabes_gain(raw_case):
    _, params, raw = raw_case
    center = raw["raman_center_minus_GHz"]
    reference = raw["seeded_gain_reference"]
    expected = fwm_zeeman_gain.build_response(raw, [params["tpd"]])
    view = fwm.seeded_operating_readout(raw, params)
    assert "zeeman" in view["gain_reference_model"].lower()
    assert "B=0" in view["gain_reference_model"]
    peak_row = int(np.nanargmax(reference["G_s"]))
    assert view["gain_peak"]["G_s"] == reference["G_s"][peak_row]
    assert view["gain_peak"]["two_photon_detuning_mhz"] == reference["internal_delta_mhz"][peak_row]
    assert not view["experimental_gain_calibration"]["applied"]
    np.testing.assert_allclose(reference["probe_axis_GHz"], raw["probe_axis_GHz"], rtol=0, atol=1e-14)
    assert not np.any(np.isclose(raw["probe_axis_GHz"], center + params["tpd"] * 1e-3, rtol=0, atol=1e-13))
    sabes_view = bridge.noise_observables(raw, params)
    for arm in ("G_s", "G_c"):
        curve = view["gain_curve"]
        np.testing.assert_allclose(
            np.interp(raw["probe_axis_GHz"], curve["probe_axis_GHz"], curve[arm]),
            reference[arm], rtol=1e-10, atol=1e-12,
        )
        selected = view["gain_operating_point"][arm]
        assert selected == pytest.approx(expected[arm][0], rel=1e-10, abs=1e-12)
        assert sabes_view["gain_operating_point"][arm] == selected
        assert not np.allclose(reference[arm], raw[arm])


def test_zeeman_selection_drives_jasperse_noise_at_curve_and_cursor(raw_case, monkeypatch):
    from gabes.schemes.fwm import readout
    # User decision 2026-12-11: with Zeeman24 selected, the effective Jasperse
    # noise uses the Zeeman24 gains instead of the legacy lumped gains.
    _, params, raw = raw_case
    legacy = dict(raw)
    legacy.pop("seeded_gain_reference")
    old_params = dict(params)
    old_params.pop("seeded_gain_model")
    previous = fwm.seeded_operating_readout(legacy, old_params)
    point_calls = []
    reference_point = readout._zeeman_reference_point

    def tracked_point(raw_spectrum, gain_reference, detuning):
        point_calls.append(detuning)
        return reference_point(raw_spectrum, gain_reference, detuning)

    monkeypatch.setattr(readout, "_zeeman_reference_point", tracked_point)
    promoted = fwm.seeded_operating_readout(raw, params)
    assert point_calls == [params["tpd"]]
    reference = raw["seeded_gain_reference"]
    expected = fwm.experimental_jasperse_readout(raw, params, gains=reference)
    for key in ("NF", "NF_dB"):
        np.testing.assert_array_equal(promoted["jasperse_readout"][key], expected[key])
    for arm in ("G_s", "G_c"):
        np.testing.assert_array_equal(promoted["jasperse_readout"][f"input_{arm}"], reference[arm])
    np.testing.assert_array_equal(promoted["jasperse_readout"]["internal_delta_mhz"],
                                  reference["internal_delta_mhz"])
    point = promoted["gain_operating_point"]
    probe_ghz = raw["raman_center_minus_GHz"] + params["tpd"] * 1e-3
    point_source = dict(raw)
    for key in ("omega_probe_rad_s", "omega_conjugate_rad_s"):
        if key in raw and np.ndim(raw[key]):
            point_source[key] = np.interp(probe_ghz, raw["probe_axis_GHz"], raw[key])
    cursor = fwm.experimental_jasperse_readout(
        point_source, params, gains={"G_s": point["G_s"], "G_c": point["G_c"]})
    assert promoted["noise_operating_point"]["NF_dB"] == pytest.approx(float(cursor["NF_dB"]), abs=1e-9)
    assert promoted["noise_operating_point"]["NF_dB"] != previous["noise_operating_point"]["NF_dB"]


def test_explicit_empirical_lab_correction_stays_on_original_gain_source(raw_case):
    _, params, raw = raw_case
    calibrated_params = dict(params, experimental_gain_calibration=True)
    legacy = dict(raw)
    legacy.pop("seeded_gain_reference")
    previous = fwm.seeded_operating_readout(legacy, calibrated_params)
    view = fwm.seeded_operating_readout(raw, calibrated_params)
    assert view["experimental_gain_calibration"]["applied"]
    assert "lumped" in view["gain_reference_model"].lower()
    assert view["experimental_gain_calibration"]["selected_point"] == previous["experimental_gain_calibration"]["selected_point"]
    for arm in ("G_s", "G_c"):
        np.testing.assert_array_equal(view["gain_curve"][arm], previous["gain_curve"][arm])
        assert view["gain_operating_point"][arm] == previous["gain_operating_point"][arm]


def test_zeeman_reference_withholds_overbudget_and_clipped_rows(monkeypatch):
    from gabes.schemes.fwm.readout import _with_seeded_gain_reference

    raw = {
        "branch": -1,
        "raman_center_minus_GHz": -2.0,
        "probe_axis_GHz": np.array([-2.01, -2.0, -1.99]),
        "input_pump_power_W": 99e-6,
        "input_seed_power_W": 1e-6,
        "propagation_snapshot": {},
        "G_s": np.ones(3),
        "G_c": np.zeros(3),
    }

    def response(_raw, delta_mhz):
        assert len(delta_mhz) == 3
        return {
            "G_s": np.array([1.3, 80.0, 2.0]),
            "G_c": np.array([0.3, 30.0, 1.2]),
            "stability_clipped": np.array([False, False, True]),
            "zeeman_response_provenance": {},
        }

    monkeypatch.setattr(fwm_zeeman_gain, "build_response", response)
    selected = _with_seeded_gain_reference(raw)
    np.testing.assert_array_equal(selected["seeded_gain_reference"]["available"], [True, False, False])
    for arm in ("G_s", "G_c"):
        assert np.isfinite(selected["seeded_gain_reference"][arm][0])
        assert np.isnan(selected["seeded_gain_reference"][arm][1:]).all()
        np.testing.assert_array_equal(selected[arm], raw[arm])


@pytest.mark.parametrize("selection", ["zeeman", "calibrated", "lumped"])
def test_wide_scan_uses_displayed_gain_pair_for_noise(selection, monkeypatch):
    import matplotlib.pyplot as plt
    from gabes.schemes.fwm import scheme

    full = {"D_GHz": 0.9}
    params = dict(fwm.FWMScheme().defaults(),
                  experimental_gain_calibration=selection == "calibrated")
    calibrated = dict(G_s=np.array([7., 8., 9.]), G_c=np.array([6., 7., 8.]))
    monkeypatch.setattr(scheme, "calibrate_experimental_gain", lambda *a, **kw: calibrated)
    for i, branch in enumerate(("minus", "plus")):
        raw = dict(probe_axis_GHz=np.arange(3.) + i * 5,
                   G_s=np.array([1.1, 1.2, 1.3]), G_c=np.array([0.1, 0.2, 0.3]))
        if selection != "lumped":
            raw["seeded_gain_reference"] = dict(
                G_s=np.array([2., np.nan, 4.]) + i,
                G_c=np.array([1., np.nan, 3.]) + i)
        full[branch] = raw
    fig = fwm.FWMScheme().extra_views()[0].render(full, params)
    try:
        for i, branch in enumerate(("minus", "plus")):
            raw = full[branch]
            expected = (calibrated if selection == "calibrated" else
                        raw.get("seeded_gain_reference", raw))
            noise = fig._gabes_experimental_jasperse_readout[branch]
            for arm in ("G_s", "G_c"):
                np.testing.assert_array_equal(noise[f"input_{arm}"], expected[arm])
            np.testing.assert_array_equal(fig.axes[0].lines[i].get_ydata(), expected["G_s"])
            np.testing.assert_array_equal(fig.axes[1].lines[i].get_ydata(), noise["NF_dB"])
            valid = np.isfinite(expected["G_s"])
            selected = {arm: expected[arm][valid] for arm in ("G_s", "G_c")}
            direct = fwm.experimental_jasperse_readout(raw, params, gains=selected)
            for key in ("NF", "NF_dB", "squeezing_degree_dB"):
                np.testing.assert_array_equal(noise[key][valid], direct[key])
                assert np.isnan(noise[key][~valid]).all()
    finally:
        plt.close(fig)
