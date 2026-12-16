"""Direct Rydberg map planes: native solves at display pixel centres (direct_maps GATE)."""
import numpy as np
import pytest

from gabes.core import blas_single_thread
from gabes.schemes.rydberg import MHZ, RydbergEITScheme

IF = ("if_response", "if_phase", "total_sensitivity", "psn_sensitivity")


@pytest.fixture(scope="module")
def scheme():
    return RydbergEITScheme()


def _params(scheme, view, selector, choice, **changes):
    return {**scheme.defaults(), **scheme.recommended_defaults(scheme.defaults())[view],
            selector: choice, **changes}


def _native_check(scheme, params):
    with blas_single_thread():
        data = scheme.model_comparison(params, resolve_raw=scheme.compute)
        key = data["varied"]["key"]
        spec = next(sp for sp in scheme.param_schema() if sp.name == key)
        quantities = scheme.map_quantities(params, key)
        for series in data["series"]:
            value = series["parameter"]["value"]
            up = np.nextafter(value, np.inf)
            y, row = (np.array([value, up]), 0) if up <= spec.vmax else (np.array([np.nextafter(value, -np.inf), value]), 1)
            for observable in quantities:
                x = np.asarray(series.get("observable_x", {}).get(observable, series["x"]) or [], float)
                if x.size < 2:
                    continue
                plane = scheme.map_plane(params, varied_key=key, observable=observable, x=x, y=y)
                expected = np.asarray([np.nan if v is None else v for v in series["observables"][observable]], float)
                np.testing.assert_array_equal(plane[row], expected)
    return quantities


@pytest.mark.parametrize("choice,changes", [("Probe power", {}), ("Coupling power", {}), ("Temperature", {}),
                                            ("Residual width", {}), ("Coupling power", {"doppler": "on"}),
                                            ("Probe power", {"scan_axis": "Coupling detuning",
                                                             "probe_detuning_mhz": 3.0})])
def test_eit_native_rows_reproduce_bit_for_bit(scheme, choice, changes):
    assert _native_check(scheme, _params(scheme, "EIT", "eit_compare", choice, **changes)) == ("transmission",)


@pytest.mark.parametrize("choice", ["RF Rabi", "IF frequency"])
def test_at_static_and_doppler_off_if_rows_reproduce_bit_for_bit(scheme, choice):
    params = _params(scheme, "AT electrometry", "at_compare", choice)
    assert _native_check(scheme, params) == ("transmission", *IF)


def test_doppler_on_at_offers_static_transmission_only(scheme):
    params = _params(scheme, "AT electrometry", "at_compare", "RF Rabi", doppler="on")
    assert scheme.map_quantities(params, "lo_rabi_mhz") == ("transmission",)
    with pytest.raises(ValueError):
        scheme.map_plane(params, varied_key="lo_rabi_mhz", observable="total_sensitivity",
                         x=np.array([0., 1.]), y=np.array([1., 2.]))


def test_rf_off_row_is_unavailable_not_zero(scheme):
    params = _params(scheme, "AT electrometry", "at_compare", "RF Rabi")
    with blas_single_thread():
        plane = scheme.map_plane(params, varied_key="lo_rabi_mhz", observable="if_response",
                                 x=np.linspace(-5, 5, 11), y=np.array([0., 3.7]))
    assert np.isnan(plane[0]).all() and np.isfinite(plane[1]).all()


def test_residual_width_off_grid_matches_explicit_taps(scheme):
    params = _params(scheme, "EIT", "eit_compare", "Residual width")
    with blas_single_thread():
        raw = scheme.compute(params)
        native = raw["scan"] / MHZ
        step = native[1] - native[0]
        x = np.array([native[0] + .37 * step, -0.3 * step, 0.1234, native[-1] - .5 * step])
        width = np.array([0., .8, 1.5])
        plane = scheme.map_plane(params, varied_key="residual_zeeman_mhz", observable="transmission", x=x, y=width)
        # Width 0 equals the plain transmission plane at the same points.
        plain = scheme.map_plane(params, varied_key="probe_power_uw", observable="transmission",
                                 x=x, y=np.array([params["probe_power_uw"], 10.0]))
        np.testing.assert_allclose(plane[0], plain[0], rtol=1e-13)
        for row, fwhm in enumerate(width[1:], start=1):
            sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
            half = int(np.ceil(4 * sigma / step))
            g = np.exp(-0.5 * (np.arange(-half, half + 1) * step / sigma) ** 2)
            g /= g.sum()
            for column, point in enumerate(x):
                taps = [(j, point + j * step) for j in range(-half, half + 1)
                        if 0 <= (point - native[0]) / step + j <= native.size - 1]
                chi = np.array([scheme._solve(params, scan=np.array([p * MHZ]))["chi_bar"][0] for _, p in taps])
                mixed = (chi * g[[j + half for j, _ in taps]]).sum()
                _, t, _ = scheme._transmission(np.array([mixed]), {**raw, "scan": np.array([point * MHZ])}, params)
                assert plane[row, column] == pytest.approx(t[0], rel=1e-12)


def test_invalid_separated_temperatures_stay_blank(scheme):
    params = _params(scheme, "EIT", "eit_compare", "Temperature", temperature_model="Separated",
                     effective_temp_c=40.0, cold_spot_temp_c=30.0, temperature_compare="Cold-spot temperature")
    with blas_single_thread():
        plane = scheme.map_plane(params, varied_key="cold_spot_temp_c", observable="transmission",
                                 x=np.linspace(-3, 3, 7), y=np.array([25., 39., 45.]))
    assert np.isfinite(plane[:2]).all() and np.isnan(plane[2]).all()


def test_unsupported_axes_and_compute_refactor(scheme):
    params = _params(scheme, "AT electrometry", "at_compare", "RF Rabi")
    assert scheme.map_quantities(params, "residual_zeeman_mhz") == ()
    assert scheme.map_quantities(params, "cell_mm") == ()
    params = _params(scheme, "EIT", "eit_compare", "Probe power")
    with blas_single_thread():
        a = scheme.compute(params)
        b = scheme._solve(params)
        c = scheme._solve(params, scan=a["scan"].copy())
    np.testing.assert_array_equal(a["chi_bar"], b["chi_bar"])
    np.testing.assert_array_equal(a["chi_bar_uncomp"], b["chi_bar_uncomp"])
    np.testing.assert_array_equal(a["chi_bar"], c["chi_bar"])
    assert c["chi_bar_uncomp"] is None


@pytest.mark.parametrize("doppler,rtol", [("off", 1e-12), ("on", 1e-7)])
def test_dual_detuning_plane_agrees_between_scan_directions(scheme, doppler, rtol):
    """R3 engine check: the same physical (Δp, Δc) from either optical scan axis."""
    base = _params(scheme, "EIT", "eit_compare", "Probe power", doppler=doppler)
    probe_axis = {**base, "scan_axis": "Probe detuning"}
    coupling_axis = {**base, "scan_axis": "Coupling detuning"}
    assert scheme.map_quantities(probe_axis, "coupling_detuning_mhz") == ("transmission",)
    assert scheme.map_quantities(coupling_axis, "probe_detuning_mhz") == ("transmission",)
    assert scheme.map_quantities(probe_axis, "probe_detuning_mhz") == ()
    dp = np.array([-1.3, -0.2, 0.45, 2.0])
    dc = np.array([-0.9, 0.0, 0.7])
    with blas_single_thread():
        rows_dc = scheme.map_plane(probe_axis, varied_key="coupling_detuning_mhz", observable="transmission", x=dp, y=dc)
        rows_dp = scheme.map_plane(coupling_axis, varied_key="probe_detuning_mhz", observable="transmission", x=dc, y=dp)
    assert np.isfinite(rows_dc).all()
    np.testing.assert_allclose(rows_dc, rows_dp.T, rtol=rtol)
