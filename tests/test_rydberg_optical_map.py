"""Two optical detunings are physical scan coordinates of one EIT transmission."""
import json

import numpy as np
import pytest

from gabes.core import blas_single_thread
from gabes.schemes.rydberg import MHZ, RydbergEITScheme
from gabes.schemes.rydberg_comparison import _values
from gabes_ui.conditions import condition_layout
from gabes_ui.spectral_compare import comparison_plots, selected_parameter_change, workspace_selection
from gabes_ui.spectral_sweep import assemble_dataset, resolve_row

OPTICAL = "Optical detuning"
COUPLING = "coupling_detuning_mhz"
PROBE = "probe_detuning_mhz"


@pytest.mark.parametrize("axis, key", [("Probe detuning", COUPLING), ("Coupling detuning", PROBE)])
@pytest.mark.parametrize("doppler", ["off", "on"])
def test_optical_comparison_tracks_each_physical_grid(axis, key, doppler):
    scheme = RydbergEITScheme()
    assert scheme.defaults()["eit_compare"] == "Probe power"
    p = dict(scheme.defaults(), eit_compare=OPTICAL, scan_axis=axis, doppler=doppler, **{key: 1.23})
    assert scheme.inline_condition_names(p) == (key,)
    main, _, _ = condition_layout(scheme, scheme.param_schema(), p, scheme.atom_conditions(p)["fields"])
    assert [s.name for g, fields, _ in main if g["title"] == "Scan" for s in fields] == ["scan_axis"]
    assert scheme.map_quantities(p, key) == ("transmission",)
    solved = {}

    def resolve(q):
        solved[q[key]] = scheme.compute(q)
        return solved[q[key]]

    with blas_single_thread():
        data = scheme.model_comparison(p, resolve_raw=resolve)
        json.dumps(data, allow_nan=False)
        assert data["axis"]["label"] == axis
        assert data["map_guides"][0]["x_per_y"] == -1.
        assert "map_batch" not in data["display"]
        assert key not in data["fixed"] and data["varied"]["key"] == key
        values = data["varied"]["values"]
        assert len(values) == (3 if doppler == "on" else 7)
        assert values[len(values)//2] == p[key]
        np.testing.assert_allclose(np.array(values)+values[::-1], 2*p[key])
        rows = data["series"]
        traces = comparison_plots(data)[0]["traces"]
        for row, value, trace in zip(rows, values, traces, strict=True):
            raw = solved[value]
            assert raw["fixed_"+key] == value
            assert raw["two_photon_resonance_scan_mhz"] == -value
            assert row["parameter"]["value"] == value
            assert any(m["label"] == "Bare resonance" and m["x"] == -value for m in row["markers"])
            assert data["display"]["window"][0] <= -value <= data["display"]["window"][1]
            np.testing.assert_array_equal(row["x"], raw["scan"]/MHZ)
            assert row["x"] == trace["x_data"]
            assert row["observables"]["transmission"] == trace["y_data"]
            # Check native pixels of this row and unsupported points on either side.
            x = np.asarray(row["x"])
            y = [value, value + .01]
            z = scheme.map_plane(p, varied_key=key, observable="transmission",
                                 x=np.r_[x[0]-1, x[::80], x[-1]+1], y=y)
            assert np.isnan(z[0, [0, -1]]).all()
            np.testing.assert_allclose(z[0, 1:-1], trace["y_data"][::80], rtol=1e-12, atol=1e-12)
    assert rows[0]["x"] != rows[-1]["x"]
    for summary in data["summary"]["series"]:
        assert summary["x"] == values and summary["condition_ids"] == [r["id"] for r in rows]
    assert workspace_selection(data, {}, "ctx", p)["condition"]["value"] == p[key]
    click = {"series_id": rows[-1]["id"]}
    assert selected_parameter_change(scheme, data, click, p) == {key: values[-1]}


def test_manual_scan_uses_a_shared_reference_and_individual_raw_grids():
    scheme = RydbergEITScheme()
    p = dict(scheme.defaults(), eit_compare=OPTICAL)
    with blas_single_thread():
        template = scheme.model_comparison(p, resolve_raw=scheme.compute)
        values = [-7.7, 0., 2.45]
        rows = [(v, resolve_row(scheme, p, COUPLING, v, scheme.compute)) for v in values]
        data = assemble_dataset(template, {"rows": rows})
    assert data["axis"]["reference"] == "Bare two-photon resonance at Δp + Δc = 0"
    assert data["summary"]["series"][0]["x"] == values
    assert data["varied"]["values"] == values
    for row, (v, payload) in zip(data["series"], rows, strict=True):
        assert payload["_native_raw"]["fixed_coupling_detuning_mhz"] == v
        assert row["parameter"]["value"] == v
        np.testing.assert_array_equal(row["x"], payload["_native_raw"]["scan"]/MHZ)


@pytest.mark.parametrize("v", [-100., -99.9, 99.9, 100.])
def test_optical_axis_stays_inside_supported_detunings(v):
    scheme = RydbergEITScheme()
    p = dict(scheme.defaults(), eit_compare=OPTICAL, coupling_detuning_mhz=v)
    spec = next(s for s in scheme.param_schema() if s.name == COUPLING)
    for doppler in ("off", "on"):
        values = _values(dict(p, doppler=doppler), COUPLING, spec)
        assert spec.vmin <= values[0] < values[-1] <= spec.vmax and v in values


def test_residual_taps_are_shared_and_bounded(monkeypatch):
    scheme = RydbergEITScheme()
    p = dict(scheme.defaults(), eit_compare="Residual width")
    original = scheme._solve
    batches = []

    def record(params, scan=None):
        if scan is not None:
            batches.append(len(scan))
        return original(params, scan=scan)

    monkeypatch.setattr(scheme, "_solve", record)
    with blas_single_thread():
        data = scheme.model_comparison(p, resolve_raw=scheme.compute)
        assert data["display"]["map_batch"] == "all_rows"
        x = np.linspace(-2., 2., 101) + .00012345
        opts = dict(varied_key="residual_zeeman_mhz", observable="transmission")
        z = scheme.map_plane(p, x=x, y=[0., .5, 3.], **opts)
        assert len(batches) > 1 and max(batches) == 4096
        first = list(batches)
        batches.clear()
        check = scheme.map_plane(p, x=x, y=[0., 3.], **opts)
        assert first == batches
        np.testing.assert_array_equal(z[[0, 2]], check)
