"""Field-history OD at the boundaries between SAS, a saved scan and a fit."""
from concurrent.futures import CancelledError
from dataclasses import replace
import pickle

import numpy as np
import pytest

from gabes import field_spectrum, od_model as od, od_spectrum_fit as fit, species
from gabes.od_measurement import export_comparison_csv, load_measurement, prepare_measurement_upload
from gabes.od_profile_fit import profile_fit_parameters
from gabes.schemes import sas
from gabes_ui import od_measurement as workspace
from gabes_ui.od_field_job import needs_field_job
from gabes_ui.parameters import solve_items


def _params(**changes):
    params = dict(sas.SASScheme().defaults(), species=species.RB87.label, line="D1",
                  temp_c=49., cell_mm=12.5, scan_points=401, pump_power_mw=0.,
                  probe_power_uw=0., probe_waist_mm=.73, od_transit_model=sas.FIELD_HISTORY_TRANSIT,
                  od_field_x_ut=5., od_field_y_ut=-8., od_field_z_ut=23.,
                  od_probe_azimuth_deg=32., od_probe_ellipticity_deg=-19.)
    return dict(params, **changes)


@pytest.mark.parametrize("legacy", [False, True])
def test_workspace_checks_field_samples_after_serialization(legacy):
    scheme, params = sas.SASScheme(), _params()
    items = solve_items(scheme, params)
    assert scheme.preview_profile(params) is None
    assert solve_items(scheme, dict(params, transit_khz=555.)) == items
    for key in (*sas.FIELD_HISTORY_KEYS, "line_strength", "cell_mm", "probe_waist_mm"):
        assert solve_items(scheme, dict(params, **{key: params[key]+.01})) != items
    raw = scheme.compute(dict(items))
    data = pickle.dumps(dict(raw) if legacy else raw)
    c = od.ODConditions.from_params(params)
    cold = od.evaluate_od_display(c, raw["scan"])
    cached = pickle.loads(data)
    warm = workspace.evaluate_workspace(dict(params, transit_khz=555.), cached)
    assert warm.conditions == replace(c, transit_khz=555.)
    assert warm.diagnostics == cold.diagnostics
    for name in ("offsets_hz", "transmission", "optical_depth", "od0"):
        samples = getattr(warm, name)
        np.testing.assert_array_equal(samples, getattr(cold, name))
        assert not samples.flags.writeable
    warm.diagnostics["isotopes"].clear()
    assert cached["ballistic_diagnostics"] == cold.diagnostics

    def reject(key, value, *, nested=False):
        stale = pickle.loads(data)
        table = stale["field_history"] if nested else stale
        if value is None:
            del table[key]
        else:
            table[key] = value
        assert od.reuse_od_display(c, stale) is None

    reject("transmission", np.array([7.]), nested=True)
    reject("transmission", np.roll(cold.transmission, 1), nested=True)
    reject("od0", None, nested=True)
    reject("offsets_hz", None, nested=True)
    reject("ballistic_depth", np.zeros_like(raw["scan"]))
    reject("ballistic_diagnostics", dict(raw["ballistic_diagnostics"], fidelity_used="other"))
    reject("frequency_reference", "Rb85")
    reject("line", "D2")
    if not legacy:
        # Even a self-consistent replacement of all three arrays is a different solve.
        stale = pickle.loads(data)
        stale["field_history"]["transmission"] = np.ones_like(raw["scan"])
        stale["field_history"]["od0"] = stale["ballistic_depth"] = np.zeros_like(raw["scan"])
        stale["alpha_unit"] = np.zeros_like(raw["scan"])
        assert od.reuse_od_display(c, stale) is None


def test_finite_field_job_does_not_change_model_on_cancellation_or_failure(monkeypatch):
    scheme, params = sas.SASScheme(), _params(probe_power_uw=7.3)
    assert needs_field_job(scheme.name, params)
    assert not needs_field_job(scheme.name, dict(params, cell_mm=0.))
    assert not needs_field_job(scheme.name, dict(params, pump_power_mw=.1))
    with pytest.raises(od.ODUnsupportedError, match="current conditions"):
        workspace.evaluate_workspace(params, {"scan": np.array([0.])})

    reports = []
    with field_spectrum.field_progress(lambda event: reports.append(event) or False):
        with pytest.raises(CancelledError):
            scheme.compute(params)
    assert reports[0][:2] == ("Rb87", 0) and reports[0][2] > 0

    def fail(*args):
        raise ArithmeticError("unresolved quadrature")

    monkeypatch.setattr(field_spectrum, "_field_panels", fail)
    with pytest.raises(sas.ODModelSettingError, match="did not converge: unresolved quadrature"):
        scheme.compute(params)


def test_reopened_field_csv_pins_model_over_the_whole_temperature_fit(monkeypatch):
    params = _params(constrain_doppler_temp=False, doppler_temp_c=55.)
    c = od.ODConditions.from_params(params)
    acquisition = np.linspace(0., 1., 121)
    markers = fit.ODFrequencyCalibration((0., 1.), (5000., -5000.))
    mhz = markers.detuning_mhz(acquisition)
    measured = od.evaluate_od_display(replace(c, temp_c=51.), mhz*(2*np.pi*1e6))
    content = "native,transmission\n"+"\n".join(f"{x:.17g},{y:.17g}" for x, y in
                                               zip(acquisition, measured.transmission, strict=True))
    upload = prepare_measurement_upload(content.encode("utf-8"))
    trace = load_measurement(upload, mode="fraction", x_unit="arbitrary", denoise=False)
    raw = sas.SASScheme().compute(params)
    scan = raw["scan"]
    theory = workspace.evaluate_workspace(params, raw)
    saved = export_comparison_csv(upload, trace, scan/(2*np.pi*1e9), theory.transmission,
                                  metadata=workspace.plot_metadata(params, c.model_id),
                                  mode="fraction", x_unit="arbitrary")
    record = prepare_measurement_upload(saved)
    controls = workspace.geometry_replay_params(record)
    replay = workspace.workspace_params(dict(sas.SASScheme().defaults(), **controls), {}, record)
    assert od.ODConditions.from_params(replay) == c
    restored = load_measurement(record, mode="fraction", x_unit="arbitrary", denoise=False)
    data = fit.prepare_od_fit(restored, frequency_calibration=markers)
    data = replace(data, sigma=np.full_like(data.frequency_mhz, .001))
    np.testing.assert_array_equal(data.frequency_mhz, mhz[::-1])
    assert set(profile_fit_parameters(replay, native_grid=True)) == {"temp_c", "cell_mm"}
    for key in ("probe_power_uw", "probe_waist_mm", "rb85_fraction"):
        with pytest.raises(ValueError, match="beam-crossing fit"):
            fit.fit_od_spectrum(data, replay, free=(key,))

    calls = []

    def evaluate(conditions, axis):
        calls.append(conditions)
        return od.evaluate_od_display(conditions, axis)

    monkeypatch.setattr(fit, "evaluate_od_display", evaluate)
    result = fit.fit_od_spectrum(data, replay, free=("temp_c",), bounds={"temp_c": (45., 60.)})
    assert result["status"] == "converged" and result["identifiable"]
    assert result["probe_model"] == c.model_id == sas.FIELD_HISTORY_REFERENCE
    assert result["transit"] == c.transit_metadata()
    fitted, = result["parameters"]
    assert fitted["bounds"] == [45., 55.]
    assert fitted["value"] == pytest.approx(51., abs=1e-7)
    assert calls and all(45. <= trial.temp_c <= 55. and replace(trial, temp_c=c.temp_c) == c
                         for trial in calls)
