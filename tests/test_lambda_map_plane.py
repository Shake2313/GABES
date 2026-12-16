"""Direct Λ map planes: native solves at display pixel centres (direct_maps GATE)."""
import numpy as np
import pytest

from gabes import schemes
from gabes.core import blas_single_thread

OBSERVABLES = ("transmission", "optical_depth", "dispersion")


def _params(mode, compare, **changes):
    scheme = schemes.get("lambda")
    return scheme, {**scheme.defaults(), **scheme.recommended_defaults({})[mode],
                    "lambda_compare": compare, **changes}


def _neighbour(value, spec):
    up = np.nextafter(value, np.inf)
    return (np.array([value, up]), 0) if up <= spec.vmax else (np.array([np.nextafter(value, -np.inf), value]), 1)


@pytest.mark.parametrize("mode,compare,key", [
    ("EIT", "Coupling power", "coupling_power_mw"), ("EIT", "Detuning map", "coupling_detuning_mhz"),
    ("AT", "Coupling power", "coupling_power_mw"), ("AT", "Detuning map", "coupling_detuning_mhz"),
    ("CPT", "Coupling power", "coupling_power_mw"), ("CPT", "Detuning map", "coupling_detuning_mhz")])
def test_native_rows_reproduce_bit_for_bit(mode, compare, key):
    scheme, params = _params(mode, compare, doppler="off" if mode != "EIT" else "on")
    assert scheme.map_quantities(params, key) == OBSERVABLES
    spec = next(sp for sp in scheme.param_schema() if sp.name == key)
    with blas_single_thread():
        data = scheme.model_comparison(params, resolve_raw=scheme.compute)
        for series in data["series"][::2]:
            y, row = _neighbour(series["parameter"]["value"], spec)
            for observable in OBSERVABLES:
                plane = scheme.map_plane(params, varied_key=key, observable=observable,
                                         x=np.asarray(series["x"]), y=y)
                assert plane.shape == (2, len(series["x"]))
                np.testing.assert_array_equal(plane[row], series["observables"][observable])


def test_pixel_centres_are_independent_native_solves_and_outside_scan_is_blank():
    scheme, params = _params("AT", "Coupling power")
    y = np.array([0.6, 2.26, 9.0])
    x = np.linspace(-80.0, 80.0, 41)
    with blas_single_thread():
        plane = scheme.map_plane(params, varied_key="coupling_power_mw", observable="transmission", x=x, y=y)
        for row, power in enumerate(y):
            condition = {**params, "coupling_power_mw": float(power)}
            native = scheme._scan(condition) / (2 * np.pi) / 1e6
            inside = (x >= native[0]) & (x <= native[-1])
            assert np.isnan(plane[row, ~inside]).all() and np.isfinite(plane[row, inside]).all()
            for column in np.flatnonzero(inside)[::7]:
                # One-point solve: a different batch and grid than the plane.
                single = scheme._solve(condition, scan=np.array([x[column] * 2 * np.pi * 1e6]))
                view = scheme.observables({**single, "scan": single["scan"]}, condition, include_figures=False)
                assert plane[row, column] == pytest.approx(view["lambda_readout"]["transmission"][0], rel=1e-12, abs=1e-15)


def test_cpt_power_map_uses_kilohertz_two_photon_axis():
    scheme, params = _params("CPT", "Coupling power", coupling_detuning_mhz=2.0)
    with blas_single_thread():
        data = scheme.model_comparison(params, resolve_raw=scheme.compute)
        series = data["series"][1]
        assert data["axis"]["unit"] == "kHz"
        x = np.asarray(series["x"])
        plane = scheme.map_plane(params, varied_key="coupling_power_mw", observable="optical_depth",
                                 x=x[::50], y=np.array([series["parameter"]["value"], 0.2]))
    np.testing.assert_array_equal(plane[0], np.asarray(series["observables"]["optical_depth"])[::50])


def test_joint_maxwell_and_bad_requests_stay_on_original_path():
    scheme, params = _params("EIT", "Coupling power", doppler="on", beam_angle_mrad=5.0)
    assert scheme.map_quantities(params, "coupling_power_mw") == ()
    assert scheme.map_quantities(params, "beam_angle_mrad") == ()
    with pytest.raises(ValueError):
        scheme.map_plane(params, varied_key="coupling_power_mw", observable="transmission",
                         x=np.array([0., 1.]), y=np.array([.1, .2]))
    with pytest.raises(ValueError):
        scheme._solve(params, scan=np.array([0.0]))
    scheme, params = _params("AT", "Coupling power")
    assert scheme.map_quantities(params, "temp_c") == ()
    assert scheme.map_quantities(params, "beam_angle_mrad") == OBSERVABLES   # Doppler off
    for bad in (dict(x=np.array([1., 0.]), y=np.array([1., 2.])),
                dict(x=np.array([0., 1.]), y=np.array([1.])),
                dict(x=np.array([0., np.nan]), y=np.array([1., 2.])),
                dict(x=np.array([0., 1.]), y=np.array([1., 1e9]))):
        with pytest.raises(ValueError):
            scheme.map_plane(params, varied_key="coupling_power_mw", observable="transmission", **bad)
    with pytest.raises(ValueError):
        scheme.map_plane(params, varied_key="coupling_power_mw", observable="phase",
                         x=np.array([0., 1.]), y=np.array([1., 2.]))


def test_compute_is_unchanged_by_solve_refactor():
    scheme, params = _params("EIT", "Coupling power")
    with blas_single_thread():
        a, b = scheme.compute(params), scheme._solve(params)
    np.testing.assert_array_equal(a["chi_bar"], b["chi_bar"])
    np.testing.assert_array_equal(a["scan"], b["scan"])
