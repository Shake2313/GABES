"""Consolidated OD solver and measurement workspace contracts."""
from dataclasses import replace
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from gabes import linear_hyperfine, observables, od_model as od, od_models, species
from gabes.lineshape import MIN_SUBDOPPLER_SAMPLES_PER_FWHM
from gabes.schemes import sas
from gabes.schemes.sas_comparison import comparison_controls
from gabes_ui import od_measurement as workspace


def test_registry_drives_solver_and_replay_choices():
    assert od.MODELS is od_models.MODELS
    assert len(od.MODELS) == 23
    assert set(sas._EXPLICIT_OD_MODELS) == set(od.MODELS)
    assert sas.OD_MODEL_CHOICES == (*sas.OD_MODEL_SETS, *sas._EXPLICIT_OD_MODELS)
    assert set(sas.RATE_MODELS) == {key for key in od.MODELS if od.is_rate_model(key)}
    assert set(sas.BALLISTIC_FIDELITIES) == {k for k, m in od.MODELS.items() if m.engine == "ballistic"}
    for key, model in od.MODELS.items():
        replay = sas._EXPLICIT_OD_MODELS[key]
        assert model.total_rb_perturbers == (replay == sas.OD_MODELS_NTOTAL)
        if replay != sas.OD_MODELS_NTOTAL:
            assert model.per_line_self_broadening == (replay == sas.OD_MODELS_D2SB)
        assert (model.status == "scheme_only") == (key in sas.TWO_LEVEL_MODELS)


def test_rate_display_accumulates_both_voigt_components_once_per_isotope():
    c = od.ODConditions("Rb (natural)", "D1", 60., 75., sas.RATE_MODEL_V3)
    x = od.rate_model_axis(c, 301)
    optics, temperature, _ = od._rate_model_optics(c)
    voigt = linear_hyperfine.species_complex_voigt
    expected = [voigt(x, m, n, temperature, 2 * width, offset=shift)
                for m, n, shift, _, width, _ in optics]
    with patch.object(linear_hyperfine, "species_complex_voigt", wraps=voigt) as called:
        alpha, chi, grid, table = od.rate_model_display_tables(c, x)
    assert called.call_count == len(expected) == 2
    assert grid is None and table is None
    assert alpha.tobytes() == sum(a for a, _ in expected).tobytes()
    assert chi.tobytes() == sum(r for _, r in expected).tobytes()


@pytest.mark.parametrize("options", [
    {},
    dict(od_model=sas.EXACT_MODEL, od_transit_model="fixed"),
    dict(od_model=sas.OD_MODELS_D20, od_transit_model="fixed"),
    dict(od_model=sas.LEGACY_MODEL, od_transit_model="fixed"),
    dict(od_model=sas.RATE_MODEL_V3, od_transit_model="fixed", probe_power_uw=5.,
         species=species.RB87.label, line="D2"),
    dict(od_model=sas.GAUSSIAN_TRANSIT_D20_MODEL, probe_power_uw=5.),
    dict(od_model=sas.BALLISTIC_REFERENCE, species=species.RB85.label),
])
def test_workspace_reuses_pickled_solve_with_exact_reference(monkeypatch, options):
    scheme = sas.SASScheme()
    params = dict(scheme.defaults(), pump_power_mw=0., scan_points=401, **options)
    keys = scheme.solve_param_keys(params)
    raw = scheme.compute({key: params[key] for key in keys})
    # Streamlit caches the recompute inputs only and serializes its result.
    cached = pickle.loads(pickle.dumps(raw))
    c = od.ODConditions.from_params(params)
    cold = od.evaluate_od_display(c, raw["scan"])
    monkeypatch.setattr(workspace, "_spectrum", lambda *_: pytest.fail("redundant OD solve"))
    warm = workspace.evaluate_workspace(params, cached)
    for field in ("offsets_hz", "transmission", "od0", "optical_depth"):
        values = getattr(warm, field)
        assert values.tobytes() == getattr(cold, field).tobytes()
        assert not values.flags.writeable
    assert warm.conditions == cold.conditions
    assert warm.frequency_reference == cold.frequency_reference
    assert warm.weak_probe_profile == cold.weak_probe_profile
    if c.species == species.RB87.label:
        assert od.display_reference_offset_hz(c) != 0.
    if c.model_id == sas.BALLISTIC_REFERENCE:
        cached["ballistic_diagnostics"]["fidelity_used"] = "modified"
        assert od.reuse_od_display(c, cached) is None
    if cached["probe_alpha_table_unit"] is not None:
        cached["probe_alpha_table_unit"][0, 0] += 1.
        assert od.reuse_od_display(c, cached) is None


def test_reuse_guard_rejects_stale_provenance_and_changed_samples(monkeypatch):
    s = sas.SASScheme()
    params = dict(s.defaults(), pump_power_mw=0., scan_points=401)
    raw = s.compute(params)
    c = od.ODConditions.from_params(params)
    assert od.reuse_od_display(c, raw) is not None
    assert od.reuse_od_display(c, dict(raw)) is None
    for changed in (replace(c, temp_c=41.), replace(c, model_id=sas.EXACT_MODEL),
                    od.with_extra_width(c, 1.), replace(c, line="D2"), replace(c, cell_mm=50.)):
        assert od.reuse_od_display(changed, raw) is None
    for key, alternate in (("scan", raw["scan"][::-1]), ("frequency_reference", "other"),
                           ("alpha_unit", raw["alpha_unit"][::2]), ("probe_model", sas.EXACT_MODEL)):
        saved = raw[key]
        raw[key] = alternate
        assert od.reuse_od_display(c, raw) is None
        raw[key] = saved
    for key in ("scan", "alpha_unit", "probe_intensity_log_grid", "probe_alpha_table_unit"):
        saved = raw.pop(key)
        assert od.reuse_od_display(c, raw) is None
        raw[key] = saved
    raw["alpha_unit"][0] += 1.
    assert od.reuse_od_display(c, raw) is None
    monkeypatch.setattr(workspace, "_spectrum", lambda c, x: ("fallback", c, x.shape))
    assert workspace.evaluate_workspace(params, raw) == ("fallback", c, (401,))
    # Fit coordinates have no display provenance and retain order and repeats.
    repeated = od.evaluate_od(c, [2., -1., 2.])
    assert repeated.offsets_hz.tolist() == [2., -1., 2.]


def test_opaque_model_and_measured_transmission_have_distinct_depth_contracts():
    t = np.array([0., -1., np.inf, np.nan, .2, 1., 1.1])
    depths = observables.optical_depth_from_transmission(t)
    assert np.isnan(depths[:4]).all()
    np.testing.assert_array_equal(depths[4:], -np.log(t[4:]))
    assert depths[-1] < 0
    assert observables.transmission(1000., 1.) == 0.
    assert observables.decadic_absorbance_from_depth(1000.) == observables.decadic_absorbance(1000., 1.)


@pytest.mark.parametrize("power", [0., 5e-324, 1e-20, .5])
def test_comparison_uses_sas_drive_threshold_and_resolution(power):
    controls = comparison_controls(power)
    assert controls["driven"] == sas._pump_is_driven(power)
    assert ("crossover_candidate" in controls["reference_kinds"]) == controls["driven"]
    assert controls["minimum_samples_per_fwhm"] == MIN_SUBDOPPLER_SAMPLES_PER_FWHM


def test_measurement_inspectors_and_export_use_same_native_depth(monkeypatch):
    from gabes_ui import od_measurement_plot as inspector
    from gabes_ui.model_compare_section import _measurement_samples, comparison_plot_payloads

    calls = []
    monkeypatch.setattr(inspector, "_COMPONENT", lambda **kw: calls.append(kw["data"]))
    comparison = {
        "theory_trace": {"detuning": [0., 1.], "transmission": [0., 1.], "optical_depth": [1000., 0.]},
        "comparison_trace": {"detuning": [1., .75, .5, .25, 0.], "transmission": [1.1, None, 0., -.5, .2]},
        "coverage_ghz": [[0., .25], [.5, 1.]], "source_fingerprint_sha256": "test",
        "calibration_mode": "absolute_gain_offset",
    }
    assert inspector.render_measurement_plot(comparison)
    samples = _measurement_samples(comparison)
    assert calls[0]["depth"] == [1000., 0.]
    assert samples["optical_depth"] == calls[0]["measuredDepth"] == [
        pytest.approx(-np.log(.2)), None, None, None, pytest.approx(-np.log(1.1))]
    dataset = dict(axis=dict(label="Frequency", reference="test"), series=[])
    exported = comparison_plot_payloads(dataset, samples)[1]["traces"][0]
    assert exported["y_data"] is samples["optical_depth"]
    assert exported["x_data"] == [0., 250., 500., 750., 1000.]
    comparison["calibration_mode"] = "relative_extrema"
    assert _measurement_samples(comparison)["optical_depth"] is None
