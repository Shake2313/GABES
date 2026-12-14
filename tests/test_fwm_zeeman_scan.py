"""Physics boundaries shared by the Zeeman24 reference map and visual scan."""
from concurrent.futures import CancelledError
import json

import numpy as np
import pytest

from gabes import fwm_zeeman_gain as gain, fwm_zeeman_scan as scan, preview
from gabes.schemes import fwm


@pytest.fixture
def params():
    return dict(fwm.FWMScheme().defaults(), seeded_gain_model="zeeman24_b0")


@pytest.fixture
def atomic(monkeypatch):
    calls = []
    def evaluate(encoded, delta, branch, method, *, short_sweeps=False):
        calls.append((json.loads(encoded), delta, branch, method, short_sweeps))
        sample = np.array([[1e-12-3e-11j, 2e-10+1e-11j], [2e-10-1e-11j, -1e-12-3e-11j]])
        chi = np.broadcast_to(sample, (len(delta), 2, 2)).copy()
        # Smooth, weak response away from the depletion boundary. Masked
        # intervals are covered separately by the forced-row test.
        chi *= .01 * (1 + np.asarray(delta)[:, None, None]*1e-4)
        state = np.diag([.5/5]*5+[.5/7]*7+[0.]*12).astype(complex)
        return (chi, state, dict(finite=True, max_pump_normalized_residual=1e-15,
                                 max_response_normalized_residual=2e-15), {})
    monkeypatch.setattr(gain, "_atomic_response", evaluate)
    return calls


def test_adaptive_scan_preserves_exact_display_axis_and_masks(params, atomic, monkeypatch):
    monkeypatch.setattr(fwm, "compute_spectrum", lambda *a, **k: pytest.fail("unneeded lumped solve"))
    actual = scan.preview_scan(params)
    n = actual["provenance"]["solved_nodes"]
    assert n == sum(len(chunk) for _, chunk, *_ in atomic) < 401
    assert all(row[-1] for row in atomic)
    assert actual["converged"] and actual["provenance"]["pending_intervals"] == ()
    exact = scan.map_scan(params, opd_ghz=[params["opd"]], delta_mhz=actual["delta_mhz"], exact=True)
    assert not atomic[-1][-1]
    assert actual["delta_mhz"].shape == (401,)
    np.testing.assert_array_equal(exact["available"][0], actual["available"])
    for key in ("G_s", "G_c", "NF_dB"):
        np.testing.assert_allclose(actual[key], exact[key][0], rtol=1e-11, atol=1e-12)
    capped = scan.preview_scan(params, max_rounds=1)
    assert not capped["converged"] and capped["provenance"]["pending_intervals"]


def test_unresolved_power_boundary_gets_exact_rows(params, atomic, monkeypatch):
    def low_signal_with_mask(raw, p, delta, response):
        valid = abs(delta) > 1.
        return dict(G_s=np.ones(delta.size), G_c=np.zeros(delta.size),
                    NF_dB=np.zeros(delta.size), available=valid)
    monkeypatch.setattr(scan, "_row", low_signal_with_mask)
    result = scan.preview_scan(params)
    assert result["provenance"]["mask_guard_nodes"] > 0
    forced = np.array(atomic[-1][1])
    assert np.min(abs(forced)) < 1e-9
    assert np.max(abs(forced)) < 100.
    assert not result["available"][200]


def test_preview_cancellation_at_next_batch(monkeypatch, params, atomic):
    def stop_after_first_batch():
        if atomic:
            raise CancelledError()
    monkeypatch.setattr(preview, "checkpoint", stop_after_first_batch)
    with pytest.raises(CancelledError):
        scan.preview_scan(params)
    assert len(atomic) == 1


def test_light_context_and_exact_selected_point_preserve_inputs(params, atomic):
    p = dict(params, transit_rate_khz=1.7, temp_c=107., opd=0.9, qe_pct=0.)
    row = scan.map_scan(p, opd_ghz=[p["opd"]], delta_mhz=[8.], exact=True)
    inputs, delta, branch, method, short = atomic[0]
    assert delta == (8.,) and branch == -1 and not short
    assert method == gain.DEFAULT_RESPONSE_METHOD
    assert inputs["transit_rate"] == fwm.FWMScheme()._seeded_compute_inputs(p)["transit_rate"]
    assert inputs["velocity_step"] == 2. and inputs["velocity_cutoff"] == 6.
    assert row["provenance"]["exact"] and np.isnan(row["NF_dB"][0, 0])


def test_union_has_the_reference_phase_and_average_on_identical_ladders(monkeypatch, params):
    # Equal OPDs align the two velocity grids exactly. Small test-only cutoff
    # makes a real optical solve affordable with and without optional Numba.
    monkeypatch.setattr(scan, "_CUTOFF", .03)
    axis = [0.9, 0.9]
    candidate = scan.map_scan(params, opd_ghz=axis, delta_mhz=[8., 30.])
    reference = scan.map_scan(params, opd_ghz=axis, delta_mhz=[8., 30.], exact=True)
    assert not candidate["provenance"]["exact"]
    assert candidate["provenance"]["central_opd_ghz"] == .9
    assert candidate["available"].any()
    np.testing.assert_array_equal(candidate["available"], reference["available"])
    for key in ("G_s", "G_c", "NF_dB"):
        np.testing.assert_allclose(candidate[key], reference[key], rtol=1e-9, atol=1e-12)


def test_unsupported_inputs_and_invalid_axes_fail_before_any_solve(params, atomic):
    for flags in (dict(experimental_gain_calibration=True), dict(measured_gain_calibration=True),
                  dict(mode="Biphoton"), dict(squeezing_view="Quadrature phase")):
        with pytest.raises(ValueError):
            scan.map_scan(dict(params, **flags))
    with pytest.raises(ValueError):
        scan.preview_scan(dict(params, seeded_gain_model="lumped_legacy"))
    for axis in ([], [[0.]], [np.nan]):
        with pytest.raises(ValueError):
            scan.map_scan(params, delta_mhz=axis)
    assert not atomic
