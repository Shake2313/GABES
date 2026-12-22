"""The public magneto scheme has one atomic model for every axis and preset."""
import json
from unittest.mock import patch

import numpy as np
import pytest

from gabes.schemes.magneto_unified import (
    UnifiedMagnetoScheme, FIELD_SCAN, OPTICAL_SCAN, TRANSMISSION, ROTATION,
    PARAFFIN, BUFFER,
)
from gabes.schemes import magneto_unified as unified
from gabes_ui.export import collect_view_plot_payloads


def fake_response(delta, *, b_ut, **conditions):
    delta, b = np.asarray(delta, float), np.asarray(b_ut, float)
    slope = 1e7*(1+np.exp(-((delta-300)/200)**2))
    shape = (b.size, delta.size)
    T = .9 + b[:, None]*1e-6*1000 + np.zeros(shape)
    linear = conditions["qwp_deg"] == 0
    theta = b[:, None]*1e-6*slope if linear else np.full(shape, np.nan)
    return dict(
        transmission=T, rotation_rad=theta, optical_depth=-np.log(T),
        rotation_slope_rad_per_t=np.broadcast_to(slope, shape) if linear else np.full(shape, np.nan),
        transmission_slope_per_t=np.full(shape, 1000.), slope_valid=np.ones(shape, bool),
        slope_relative_residual=np.full(shape, 1e-14),
        frequency_hz=377e12, reference_centroid_mhz=-1000.,
        detuning_reference="line-strength centroid of selected ground-F optical component",
        isotope=conditions["isotope"], line=conditions["line"], ground_f=conditions["ground_f"],
        density_m3=conditions["density_m3"] or 2e15,
        model_scope="synthetic multihyperfine test model", rotation_status=(
            "linear-input circular-birefringence approximation" if linear else "unsupported polarization"),
        diagnostics=dict(solver_status="physical steady state", optical_excitation_status="weak excitation",
                         magnetic_response_status="analytic DC response"),
        velocity_quadrature=dict(convergence_status="not assessed; compare interval orders"),
    )


@pytest.fixture
def backend(monkeypatch):
    calls = []

    def capture(delta, **conditions):
        calls.append((np.array(delta), conditions))
        return fake_response(delta, **conditions)

    monkeypatch.setattr(unified.magneto_multilevel, "multilevel_response", capture)
    return calls


def test_unified_schema_has_no_model_switch_and_only_physical_condition_presets():
    sc = UnifiedMagnetoScheme()
    specs = {s.name: s for s in sc.param_schema()}
    assert "calculation" not in specs and not any(name.startswith("budker_") for name in specs)
    assert sc.defaults()["scan_axis"] == FIELD_SCAN
    assert sc.defaults()["isotope"] == "Rb85"
    assert specs["scan_axis"].choices == (FIELD_SCAN, OPTICAL_SCAN)
    assert {"signal_type", "detection_efficiency", "beam_diameter_mm", "noise_bandwidth_hz", "show_shot_noise"}.isdisjoint(sc.recompute_keys())
    assert {"cell_mm", "density_mode", "density_cm3"}.isdisjoint(sc.recompute_keys())
    assert {"isotope", "line", "qwp_deg", "b_offset_ut", "laser_detuning_mhz"}.issubset(sc.recompute_keys())
    for preset in sc.presets():
        assert not {"calculation", "model"}.intersection(preset.values)
        assert preset.values.get("scan_axis", FIELD_SCAN) == FIELD_SCAN


def test_regime_defaults_are_sidebar_snapshots_without_topbar_choices(monkeypatch):
    from gabes_ui import defaults
    sc = UnifiedMagnetoScheme()
    records = defaults.builtin_defaults(sc)
    by_name = {record["name"]: record for record in records.values()}
    expected = {"Hanle", "NMOR"}
    assert set(by_name) == expected
    assert [record["name"] for record in records.values()] == ["Hanle", "NMOR"]
    assert sc.recommended_defaults(sc.defaults()) is None
    assert not any(spec.applies_defaults for spec in sc.param_schema())
    state = {}
    monkeypatch.setattr(defaults.st, "session_state", state)
    for name in expected:
        # A prior optical/circular/buffer selection must not leak into the
        # complete snapshot loaded by the sidebar dropdown.
        state.update(magneto__scan_axis=OPTICAL_SCAN, magneto__qwp_deg=17.,
                     magneto__cell_type=BUFFER, magneto__laser_detuning_mhz=123.)
        defaults._apply(sc, by_name[name])
        loaded = defaults._params(sc)
        assert loaded == by_name[name]["params"]
        assert loaded["scan_axis"] == FIELD_SCAN
        assert loaded["signal_type"] == ROTATION
        assert loaded["cell_type"] == (BUFFER if name == "Hanle" else PARAFFIN)
        assert loaded["qwp_deg"] == 0.


def test_both_readout_defaults_use_the_unified_backend(backend):
    sc = UnifiedMagnetoScheme()
    names = {"Hanle", "NMOR"}
    for preset in sc.presets():
        if preset.name not in names:
            continue
        p = dict(sc.defaults(), **preset.values)
        raw = sc.compute(p)
        assert raw["model"] == "Budker multihyperfine"
        assert backend[-1][1]["magnetic_derivative"] is True
    assert len(backend) == 2


@pytest.mark.parametrize("mode,signal", [(None, ROTATION), ("hanle", ROTATION),
                                        ("eia", ROTATION), ("nmor", ROTATION)])
def test_every_public_alias_uses_the_same_backend(mode, signal, backend):
    sc = UnifiedMagnetoScheme(mode)
    params = dict(sc.defaults(), doppler="off", scan_points=11)
    raw = sc.compute(params)
    assert raw["model"] == "Budker multihyperfine"
    assert params["signal_type"] == signal
    assert backend[-1][1]["magnetic_derivative"] is True
    assert sc.name == (mode or "magneto")


def test_both_axes_share_conditions_and_identical_operating_point(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_points=11, laser_detuning_mhz=600., b_offset_ut=.0002,
             residual_transverse_b_ut=.001, transverse_field_angle_deg=90.,
             gamma_out_hz=4321., gamma_in_hz=8., pure_dephasing_hz=13.)
    braw = sc.compute(p)
    bview = sc.headless_observables(braw, p)["magneto_readout"]
    op = bview["operating_index"]
    optical = dict(p, scan_axis=OPTICAL_SCAN, detuning_points=5)
    oraw = sc.compute(optical)
    oview = sc.headless_observables(oraw, optical)["magneto_readout"]
    for key in braw["conditions"]:
        assert braw["conditions"][key] == oraw["conditions"][key]
    selected = list(oview["x"]).index(600.)
    assert bview["transmission"][op] == oview["transmission"][selected]
    assert bview["rotation_slope_rad_per_t"][op] == oview["rotation_slope_rad_per_t"][selected]
    for budget in ("rotation_sensitivity", "transmission_sensitivity"):
        assert bview[budget]["field_asd_t_per_sqrt_hz"][op] == oview[budget]["field_asd_t_per_sqrt_hz"][selected]
    assert backend[-1][1]["b_x_ut"] == pytest.approx(0., abs=1e-18)
    assert backend[-1][1]["b_y_ut"] == pytest.approx(.001)


def test_ne_buffer_switch_keeps_manual_rates_until_opt_in(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), cell_type=BUFFER, ne_pressure_torr=20., ground_relaxation_hz=4000.)
    raw = sc.compute(p)
    assert raw["conditions"]["gamma_out_hz"] == raw["conditions"]["gamma_in_hz"] == 0
    assert raw["conditions"]["ground_relaxation_hz"] == 4000.
    assert not sc.defaults()["use_ne_optical_reference"]
    assert "elastic_hwhm" not in raw["conditions"]
    scope = sc.headless_observables(raw, p)["magneto_readout"]["cell_scope"]
    assert "pressure broadening" in scope and "omitted" in scope


def test_single_region_uses_gaussian_beam_transit_at_zero_ne_pressure(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), cell_type=BUFFER, beam_diameter_mm=2.)
    raw = sc.compute(p)
    assert raw["single_region_transit"]
    rate = raw["conditions"]["ground_relaxation_hz"]
    assert rate == sc.compute(dict(p, cell_type=PARAFFIN))["conditions"]["gamma_out_hz"]
    assert sc.compute(dict(p, beam_diameter_mm=4.))["conditions"]["ground_relaxation_hz"] == rate / 2
    assert "beam_diameter_mm" in sc.solve_param_keys(p)
    assert "ground_relaxation_hz" not in sc.solve_param_keys(p)
    legacy = sc.compute(dict(p, ground_relaxation_hz=4000., legacy_buffer_transit_fixture=True))
    assert legacy["conditions"]["ground_relaxation_hz"] == 4000.


def test_optical_axis_uses_analytic_slopes_without_finite_difference_gaps(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_axis=OPTICAL_SCAN, detuning_points=25, show_shot_noise=False)
    raw = sc.compute(p)
    view = sc.observables(raw, p)
    data = view["magneto_readout"]
    assert all(data["slope_valid"])
    assert all(value is not None for value in data["rotation_slope_rad_per_t"])
    assert all(value is not None for value in data["sensitivity"]["field_asd_t_per_sqrt_hz"])
    assert np.asarray(backend[0][1]["b_ut"]).size == 3
    assert "analytic" in data["slope_method"]
    for ax in view["figure"].axes:
        assert np.isfinite(ax.lines[0].get_ydata()).all()
    view["figure"].canvas.draw()
    payload = collect_view_plot_payloads(view, view["figure"])
    assert len(view["figure"].axes) == 2
    assert len(payload[0]["traces"]) >= 2
    json.dumps(data, allow_nan=False)
    import matplotlib.pyplot as plt
    plt.close(view["figure"])


def test_true_zero_response_remains_explicitly_unavailable(monkeypatch):
    def zero(delta, **conditions):
        result = fake_response(delta, **conditions)
        result["transmission_slope_per_t"] = np.zeros_like(result["transmission_slope_per_t"])
        return result
    monkeypatch.setattr(unified.magneto_multilevel, "multilevel_response", zero)
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_axis=OPTICAL_SCAN)
    data = sc.headless_observables(sc.compute(p), p)["magneto_readout"]
    assert data["optimum_index"] is None
    assert all(v is None for v in data["sensitivity"]["field_asd_t_per_sqrt_hz"])
    assert all("zero magnetic slope" in value for value in data["sensitivity"]["status"])
    assert all(value == 0 for value in data["transmission_slope_per_t"])


def test_circular_input_retains_transmission_response_and_suppresses_rotation(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), qwp_deg=45., signal_type=TRANSMISSION, scan_points=11)
    raw = sc.compute(p)
    data = sc.headless_observables(raw, p)["magneto_readout"]
    assert data["signal_type"] == ROTATION
    assert not any(data["sensitivity"]["valid"])
    assert all(data["transmission_sensitivity"]["valid"])
    assert not any(data["rotation_sensitivity"]["valid"])
    assert all(value is not None for value in data["transmission_slope_per_t"])
    assert len(backend) == 1


def test_detector_changes_reuse_the_atomic_state(backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_axis=OPTICAL_SCAN)
    raw = sc.compute(p)
    before = sc.headless_observables(raw, p)["magneto_readout"]
    with patch.object(unified.magneto_multilevel, "multilevel_response", side_effect=AssertionError("readout solved")):
        after = sc.headless_observables(raw, dict(p, detection_efficiency=.2, noise_bandwidth_hz=4.))["magneto_readout"]
    assert after["optimum_field_asd_t_per_sqrt_hz"] == pytest.approx(2*before["optimum_field_asd_t_per_sqrt_hz"])
    assert after["optimum_snr"] == pytest.approx(before["optimum_snr"]/4)


def test_large_signal_and_local_nonlinearity_never_mask_analytic_asd(backend, monkeypatch):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_axis=OPTICAL_SCAN)
    raw = sc.compute(p)
    ordinary = sc.headless_observables(raw, p)["magneto_readout"]
    large = sc.headless_observables(raw, dict(p, magnetic_signal_ft=1e6))["magneto_readout"]
    assert large["optimum_field_asd_t_per_sqrt_hz"] == ordinary["optimum_field_asd_t_per_sqrt_hz"]
    assert large["optimum_snr"] is None
    assert not any(large["sensitivity"]["snr_valid"])
    assert "exceeds tested" in large["sensitivity"]["signal_linearity_status"]

    def curved(delta, *, b_ut, **conditions):
        result = fake_response(delta, b_ut=b_ut, **conditions)
        # Keep this deliberately outside the 5% boundary under readout scaling.
        result["transmission"] += 1.1e27*(np.asarray(b_ut)[:, None]*1e-6)**3
        result["optical_depth"] = -np.log(result["transmission"])
        return result
    monkeypatch.setattr(unified.magneto_multilevel, "multilevel_response", curved)
    curved_raw = sc.compute(p)
    curved_view = sc.headless_observables(curved_raw, p)["magneto_readout"]
    assert all(curved_view["slope_valid"])
    assert all(v is not None for v in curved_view["sensitivity"]["field_asd_t_per_sqrt_hz"])
    assert curved_view["optimum_snr"] is None


@pytest.mark.parametrize("axis", [FIELD_SCAN, OPTICAL_SCAN])
def test_real_small_multilevel_pipeline_for_both_axes(axis):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), isotope="Rb87", scan_axis=axis, doppler="off", scan_points=11,
             detuning_points=5, intensity_mw_cm2=.01, show_shot_noise=False)
    raw = sc.compute(p)
    view = sc.headless_observables(raw, p)
    assert raw["backend"]["diagnostics"]["solver_status"] == "physical steady state"
    assert raw["model"] == "Budker multihyperfine"
    assert np.isfinite(view["magneto_readout"]["transmission"]).all()
    assert all(view["magneto_readout"]["slope_valid"])


@pytest.mark.parametrize("axis, expected", [(FIELD_SCAN, ROTATION), (OPTICAL_SCAN, TRANSMISSION)])
def test_scan_axis_overrides_legacy_signal_in_every_readout(axis, expected, backend):
    sc = UnifiedMagnetoScheme()
    legacy = TRANSMISSION if expected == ROTATION else ROTATION
    p = dict(sc.defaults(), scan_axis=axis, signal_type=legacy, scan_points=11, detuning_points=3)
    raw = sc.compute(p)
    # The committed raw axis also wins over stale readout-only parameters.
    view = sc.observables(raw, dict(p, scan_axis=OPTICAL_SCAN if axis == FIELD_SCAN else FIELD_SCAN))
    data = view["magneto_readout"]
    assert data["signal_type"] == expected
    budget = data["rotation_sensitivity" if expected == ROTATION else "transmission_sensitivity"]
    assert data["sensitivity"] == budget
    assert sc.normalize_params(p)["signal_type"] == expected
    assert view["figure"].axes[0].get_ylabel().startswith("Polarization rotation" if expected == ROTATION else "Transmission")
    import matplotlib.pyplot as plt
    plt.close(view["figure"])


def test_controls_live_in_advanced_or_workspace_and_signal_is_hidden():
    sc = UnifiedMagnetoScheme()
    specs = {spec.name: spec for spec in sc.param_schema()}
    assert specs["signal_type"].hidden
    assert all(specs[key].advanced for key in
               ("show_shot_noise", "scan_points", "detuning_points", "density_mode", "density_cm3"))
    assert "qwp_deg" in sc.workspace_inputs
    assert sc.model_comparison_controls == ("comparison_mode",)
    assert not specs["comparison_mode"].recompute
    assert sc.atom_conditions(sc.defaults())["fields"] == ("isotope", "line", "temp_c", "cell_mm", "cell_type")


@pytest.mark.parametrize("axis", [FIELD_SCAN, OPTICAL_SCAN])
def test_shot_noise_toggle_changes_visible_figure_and_metrics_without_solving(axis, backend):
    sc = UnifiedMagnetoScheme()
    p = dict(sc.defaults(), scan_axis=axis, scan_points=11, detuning_points=3)
    raw = sc.compute(p)
    on = sc.observables(raw, p)
    with patch.object(unified.magneto_multilevel, "multilevel_response", side_effect=AssertionError("readout solved")):
        off = sc.observables(raw, dict(p, show_shot_noise=False))
    assert on["magneto_readout"]["shot_noise"]["enabled"]
    assert not off["magneto_readout"]["shot_noise"]["enabled"]
    assert any("sensitivity" in item["label"].lower() for item in on["metrics"])
    assert not any("sensitivity" in item["label"].lower() or "SNR" in item["label"] for item in off["metrics"])
    assert "| Optimum |" not in off["tables"][0]["markdown"]
    assert all(line.get_label() != "Sampled optimum" for ax in off["figure"].axes for line in ax.lines)
    if axis == OPTICAL_SCAN:
        assert len(on["figure"].axes) == 3
        assert len(off["figure"].axes) == 2
        assert "ASD" in on["figure"].axes[-1].get_ylabel()
    else:
        labels = lambda view: [line.get_label() for line in view["figure"].axes[0].lines]
        assert "Shot noise (simulated)" in labels(on)
        assert "Shot noise (simulated)" not in labels(off)
    import matplotlib.pyplot as plt
    plt.close(on["figure"])
    plt.close(off["figure"])


def test_optical_detection_channel_labels_rotation_summary_and_export(backend):
    import matplotlib.pyplot as plt
    from gabes_ui.export import _curve_csv_bytes

    sc = UnifiedMagnetoScheme()
    # Linear optical scan with finite transmission AND finite rotation sensitivity.
    p = dict(sc.defaults(), scan_axis=OPTICAL_SCAN, qwp_deg=0.0, b_offset_ut=0.0002,
             detuning_points=5, detuning_max_mhz=20.0, doppler="off", show_shot_noise=True)
    raw = sc.compute(p)
    view = sc.observables(raw, p, include_figures=True)
    try:
        ro = view["magneto_readout"]
        # D18: transmission stays primary on optical scan.
        assert ro["sensitivity_channel"] == "transmission"
        assert any("transmission ∂T/∂B" in m["label"] for m in view["metrics"])
        assert "| Sensitivity detection channel | transmission ∂T/∂B |" in view["tables"][0]["markdown"]
        rot = ro["rotation_channel_sampled_minimum"]
        assert rot is not None and rot["status"] == "available" and rot["channel"] == "rotation"
        assert np.isfinite(rot["field_asd_t_per_sqrt_hz"])
        assert any(m["label"] == "rotation ∂θ/∂B sampled minimum" and "fT/√Hz" in m["value"]
                   for m in view["metrics"])
        payloads = collect_view_plot_payloads(view, view["figure"])
        sens_trace = next(tr for tr in payloads[0]["traces"]
                          if "Photon-limited field ASD" in tr["figure_curve_label"])
        assert "transmission dT/dB" in sens_trace["figure_curve_label"]
        assert sens_trace["quantity_metadata"]["sensitivity_channel"] == "transmission"
        csv_hdr = _curve_csv_bytes(sens_trace).decode("utf-8").splitlines()[0]
        assert "transmission dT/dB" in csv_hdr
    finally:
        plt.close(view["figure"])

    # Rotation-supported (linear) scan where rotation slope is zero -> explicit unavailable reason.
    def zero_rot(delta, **conditions):
        out = fake_response(delta, **conditions)
        out["rotation_slope_rad_per_t"] = np.zeros_like(out["rotation_slope_rad_per_t"])
        out["rotation_rad"] = np.zeros_like(out["rotation_rad"])
        return out

    with patch.object(unified.magneto_multilevel, "multilevel_response", side_effect=zero_rot):
        raw_z = sc.compute(p)
    view_z = sc.observables(raw_z, p, include_figures=False)
    rot_z = view_z["magneto_readout"]["rotation_channel_sampled_minimum"]
    assert rot_z is not None and rot_z["status"] == "unavailable"
    assert rot_z["channel"] == "rotation" and rot_z["reason"]
    assert any(m["label"] == "rotation ∂θ/∂B sampled minimum" and m["value"].startswith("unavailable · ")
               for m in view_z["metrics"])
