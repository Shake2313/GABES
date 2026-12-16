"""PSR map pixels are direct conditional-channel or RF homodyne readouts."""
from copy import deepcopy
import json

import numpy as np
import pytest

from gabes import schemes
from gabes.core import blas_single_thread
from gabes.psr_noise import psr_gaussian_readout
from gabes.schemes import psr, psr_rf


EXCESS = "excess_noise_per_od"
PHASE = "phase_degrees"
OBSERVABLES = ("noise_a_db", "noise_b_db")


@pytest.fixture(scope="module")
def optical():
    scheme = schemes.get("psr")
    params = dict(scheme.defaults(), doppler=False, resolution="Quick", qe_pct=74.)
    with blas_single_thread():
        raw = scheme._response(params, detunings=[-900., -412.5, 0., 412.5, 900.])
    return scheme, params, raw


@pytest.mark.parametrize("view", [psr.PHASE_VIEW, psr.DETUNING_VIEW])
def test_conditional_map_matches_each_native_readout_and_respects_gaps(optical, view):
    scheme, params, raw = optical
    params = dict(params, view=view)
    raw = deepcopy(raw)
    raw["passive_noise_valid"][2] = False
    raw["numerical_valid"][4] = False
    raw["approximation_valid"][1] = False
    assert scheme.map_quantities(params, EXCESS) == OBSERVABLES
    y = np.array([0., .37, 1., 2., 20.])
    phase = view == psr.PHASE_VIEW
    x = np.linspace(0., 180., 361) if phase else raw["detunings_mhz"]
    views = [scheme.headless_observables(raw, dict(params, excess_noise_per_od=e))["psr_readout"]
             for e in y]
    for obs, extreme in zip(OBSERVABLES, ("minimum_db", "maximum_db")):
        options = dict(varied_key=EXCESS, observable=obs, current_raw=raw)
        native = scheme.map_native_x(params, **options)
        if phase:
            assert native is None
            expected = [r["phase_scan"][obs] for r in views]
        else:
            np.testing.assert_array_equal(native, x)
            expected = [r["spectrum"][extreme] for r in views]
        z = scheme.map_plane(params, x=x, y=y, **options)
        np.testing.assert_allclose(z, expected, rtol=1e-12, atol=1e-12)
        if not phase:
            assert np.isnan(z[:, [2, 4]]).all() and np.isfinite(z[:, 1]).all()
        np.testing.assert_array_equal(scheme.map_plane(params, x=x[::2], y=y[2:], **options), z[2:, ::2])
        for change in (dict(qe_pct=0.), dict(after_cell_eff_pct=0.)):
            assert np.isnan(scheme.map_plane(dict(params, **change), x=x, y=y, **options)).all()


def test_offgrid_phase_uses_the_selected_atom_and_current_cell_length(optical, monkeypatch):
    scheme, params, raw = optical
    params = dict(params, detuning_mhz=-871.23, cell_mm=19.)
    readout = scheme.headless_observables(raw, params)["psr_readout"]
    point = readout["selected_point"]
    assert point["available"] and len(point["bracket_indices"]) == 2
    monkeypatch.setattr(psr, "compute_psr_response", lambda *a, **kw: pytest.fail("re-solved atom"))
    options = dict(varied_key=EXCESS, observable=OBSERVABLES[0], current_raw=raw)
    x, y = np.array([.18, 68.73, 129.774, 179.92]), np.array([0., .18, 1.7])
    expected = psr_gaussian_readout(point["shear"], point["optical_depth"],
                                    detection_efficiency=readout["detection_efficiency"],
                                    phase_degrees=x, excess_noise_per_od=y)
    z = scheme.map_plane(params, x=x, y=y, **options)
    np.testing.assert_allclose(z, expected["noise_a_db"], rtol=1e-12, atol=1e-12)
    assert np.isnan(scheme.map_plane(dict(params, detuning_mhz=901.), x=x, y=y, **options)).all()
    assert raw["conditions"]["cell_length_m"] != params["cell_mm"] * 1e-3


def test_map_rejects_unknown_views_non_native_frequencies_and_bad_axes(optical):
    scheme, params, raw = optical
    assert scheme.map_quantities(dict(params, calculation=psr.FULL_OBE), EXCESS) == ()
    assert scheme.map_quantities(params, PHASE) == ()
    options = dict(varied_key=EXCESS, observable=OBSERVABLES[0], current_raw=raw)
    with pytest.raises(ValueError, match="native samples"):
        scheme.map_plane(dict(params, view=psr.DETUNING_VIEW), x=[-900., 1.], y=[0., 1.], **options)
    for y in ([0., 0.], [0.], [np.nan, 1.], [-1., 1.], [0., 21.]):
        with pytest.raises(ValueError):
            scheme.map_plane(params, x=[0., 180.], y=y, **options)
    with pytest.raises(ValueError, match="Unsupported"):
        scheme.map_plane(params, x=[0., 180.], y=[0., 1.],
                         varied_key=EXCESS, observable="min_angle_deg", current_raw=raw)


@pytest.fixture(scope="module")
def rf():
    scheme = schemes.get("psr")
    assert scheme.defaults()["rf_view"] == psr_rf.RF_VIEW
    params = dict(scheme.defaults(), calculation=psr_rf.RF_MODEL, rf_view=psr_rf.MAP_VIEW,
                  rf_frequency_mhz=1.234, qe_pct=88.)
    with blas_single_thread():
        raw = scheme.compute(params)
    assert raw["unavailable_reason"] is None
    return scheme, params, raw


def test_rf_phase_comparison_uses_native_columns_and_original_covariance(rf):
    scheme, params, raw = rf
    assert scheme.map_quantities(params, PHASE) == OBSERVABLES
    assert PHASE not in scheme.defaults()
    for mode in (psr_rf.PHASE_VIEW, psr_rf.RF_VIEW):
        assert scheme.map_quantities(dict(params, rf_view=mode), PHASE) == ()
    view = scheme.headless_observables(raw, params)
    data = scheme.model_comparison(params, resolve_raw=None, current_raw=raw, current_view=view)
    json.dumps(data, allow_nan=False)
    assert data["axis"]["scale"] == "log" and data["display"]["default_mode"] == "map"
    assert data["varied"]["key"] == PHASE
    readout = view["psr_readout"]
    x = readout["spectrum"]["frequencies_hz"]/1e6
    assert len(x) == 25 and len(data["series"]) == 13
    angles = np.array([0., 13.75, 87.123, 90., 180.])
    for obs, panel in zip(OBSERVABLES, data["panels"]):
        assert panel["curves"][0]["observable"] == obs
        opts = dict(varied_key=PHASE, observable=obs, current_raw=raw)
        np.testing.assert_array_equal(scheme.map_native_x(params, **opts), x)
        z = scheme.map_plane(params, x=x, y=angles, **opts)
        theta = np.deg2rad(angles + (90 if obs == "noise_b_db" else 0))
        rows = np.column_stack((np.cos(theta), np.sin(theta)))
        projected = np.einsum("pi,fij,pj->pf", rows, readout["spectrum"]["covariance"], rows)
        np.testing.assert_allclose(z, 10*np.log10(projected), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(z[0], z[-1], atol=1e-12)
        cuts = scheme.map_plane(params, x=x, y=data["varied"]["values"], **opts)
        np.testing.assert_array_equal(cuts, [r["observables"][obs] for r in data["series"]])
        np.testing.assert_array_equal(readout["rf_phase_map"][obs][:, len(x)//2],
                                      readout["phase_scan"][obs])
        with pytest.raises(ValueError, match="native samples"):
            scheme.map_plane(params, x=[x[0], (x[0]+x[1])/2], y=angles, **opts)


def test_rf_phase_figure_and_unavailable_data(rf):
    import matplotlib.pyplot as plt

    scheme, params, raw = rf
    for qe in (params["qe_pct"], 0.):
        p = dict(params, qe_pct=qe)
        view = scheme.observables(raw, p)
        figure = view["figure"]
        try:
            if qe:
                for ax, obs in zip(figure.axes[:2], OBSERVABLES):
                    assert ax.get_xscale() == "log"
                    mesh = ax.collections[0].get_array().reshape(361, 25)
                    np.testing.assert_array_equal(mesh, view["psr_readout"]["rf_phase_map"][obs])
            else:
                reason = view["psr_readout"]["selected_point"]["reason"]
                assert reason and figure.axes[0].texts[0].get_text() == reason
                data = scheme.model_comparison(p, resolve_raw=None, current_raw=raw, current_view=view)
                assert all(v is None for r in data["series"] for v in r["observables"]["noise_a_db"])
                z = scheme.map_plane(p, x=data["series"][0]["x"], y=[0., 90.],
                                     varied_key=PHASE, observable="noise_a_db", current_raw=raw)
                assert np.isnan(z).all()
            figure.canvas.draw()
        finally:
            plt.close(figure)


def test_propagated_map_respects_output_carrier_chart():
    scheme = schemes.get("psr")
    params = dict(scheme.defaults(), calculation=psr_rf.PROPAGATED_RF_MODEL, rf_view=psr_rf.MAP_VIEW,
                  prop_velocity_model="single", obe_azimuth_deg=18., obe_ellipticity_deg=10.,
                  propagation_accuracy="Quick", cell_mm=1.)
    with blas_single_thread():
        raw = scheme.compute(params)
    assert raw["unavailable_reason"] is None
    readout = scheme.headless_observables(raw, params)["psr_readout"]
    assert readout["output_polarization"] is not None
    x = readout["spectrum"]["frequencies_hz"]/1e6
    for obs in OBSERVABLES:
        z = scheme.map_plane(params, x=x[1::2], y=[5., 47., 82.],
                             varied_key=PHASE, observable=obs, current_raw=raw)
        np.testing.assert_array_equal(z, readout["rf_phase_map"][obs][[10, 94, 164], 1::2])


def test_failed_thermal_solve_retains_reason_and_empty_map(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("sample convergence failure")

    monkeypatch.setattr(psr_rf, "_thermal", fail)
    scheme = schemes.get("psr")
    params = dict(scheme.defaults(), calculation=psr_rf.THERMAL_RF_MODEL, rf_view=psr_rf.MAP_VIEW)
    raw = scheme.compute(params)
    data = scheme.model_comparison(params, resolve_raw=None, current_raw=raw)
    assert not data["source"]["thermal_convergence"]["passed"]
    assert "sample convergence failure" in data["source"]["unavailable_reason"]
    z = scheme.map_plane(params, x=data["series"][0]["x"], y=[0., 180.], varied_key=PHASE,
                         observable="noise_b_db", current_raw=raw)
    assert np.isnan(z).all()
