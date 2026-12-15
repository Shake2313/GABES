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


def test_zero_pump_map_matches_row_propagation_for_distinct_opds(monkeypatch, params):
    monkeypatch.setattr(scan, "_CUTOFF", .03)
    p = dict(params, pump_mw=0.)
    opd, delta = np.array([.8, .9]), np.array([-8., 0.])
    actual = scan.map_scan(p, opd_ghz=opd, delta_mhz=delta)
    # Compare identical union samples so the test isolates propagation.
    contexts = [scan._context(dict(p, opd=d)) for d in opd]
    responses, _ = scan._union(contexts[0], opd, delta)
    rows = [scan._row(raw, p, delta, response) for raw, response in zip(contexts, responses)]
    assert actual["available"].any()
    np.testing.assert_array_equal(actual["available"], [row["available"] for row in rows])
    for key in ("G_s", "G_c", "NF_dB"):
        np.testing.assert_allclose(actual[key], [row[key] for row in rows], rtol=1e-12, atol=1e-12)


def test_unsupported_inputs_and_invalid_axes_fail_before_any_solve(params, atomic):
    for flags in (dict(experimental_gain_calibration=True), dict(measured_gain_calibration=True),
                  dict(gain_closure_enabled=True), dict(legacy_gain_calibration_fixture=True),
                  dict(mode="Biphoton"), dict(branch=1), dict(squeezing_view="Quadrature phase"),
                  dict(legacy_coupling_fixture=True)):
        with pytest.raises(ValueError):
            scan.map_scan(dict(params, **flags))
    with pytest.raises(ValueError):
        scan.preview_scan(dict(params, seeded_gain_model="lumped_legacy"))
    for axis in ([], [[0.]], [np.nan]):
        with pytest.raises(ValueError):
            scan.map_scan(params, delta_mhz=axis)
    assert not atomic


def test_cold_warm_and_changed_params_and_disable_numba_parity():
    import os
    import subprocess
    import sys

    code = r'''
import json, sys, numpy as np
from gabes import fwm_zeeman_scan as scan
from gabes.schemes import fwm
from gabes.schemes.fwm import detuning_map as dmap

defaults = fwm.FWMScheme().defaults()
cold_map = scan.map_scan(defaults)
warm_map = scan.map_scan(defaults)
assert cold_map["G_s"].shape == (37, 61)
np.testing.assert_array_equal(cold_map["available"], warm_map["available"])
for k in ("G_s", "G_c", "NF_dB"):
    np.testing.assert_allclose(cold_map[k], warm_map[k], rtol=1e-13, atol=1e-13, equal_nan=True)

p_cold = dmap._inspect_point(defaults, -8.137, 0.923)
p_warm = dmap._inspect_point(defaults, -8.137, 0.923)
for k in ("G_s", "G_c", "NF_dB"):
    assert p_cold[k] == pytest_approx(p_warm[k]) if False else abs(p_cold[k] - p_warm[k]) <= 1e-13

changed = dict(defaults, temp_c=150.0, cell_mm=25.0, pump_mw=300.0, qe_pct=85.0)
ch_map = scan.map_scan(changed)
assert not np.allclose(ch_map["G_s"], cold_map["G_s"], rtol=1e-6, equal_nan=True)
ch_pt = dmap._inspect_point(changed, -8.137, 0.923)
assert abs(ch_pt["NF_dB"] - p_cold["NF_dB"]) > 1e-3

scan._CUTOFF = 0.03
small_numba = scan.map_scan(defaults, opd_ghz=[0.8, 0.9], delta_mhz=[-8.0, 0.0])
print(json.dumps({
    "gs0": small_numba["G_s"].tolist(),
    "gc0": small_numba["G_c"].tolist(),
    "nf0": small_numba["NF_dB"].tolist(),
    "av0": small_numba["available"].tolist(),
}))
'''
    p1 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert p1.returncode == 0, p1.stdout + p1.stderr
    ref = json.loads(p1.stdout.strip().splitlines()[-1])

    no_nb_code = r'''
import json, sys
from gabes import fwm_zeeman_scan as scan, kernels
from gabes.schemes import fwm

assert "numba" not in sys.modules
assert not kernels.available()
scan._CUTOFF = 0.03
defaults = fwm.FWMScheme().defaults()
small_np = scan.map_scan(defaults, opd_ghz=[0.8, 0.9], delta_mhz=[-8.0, 0.0])
assert "numba" not in sys.modules
print(json.dumps({
    "gs0": small_np["G_s"].tolist(),
    "gc0": small_np["G_c"].tolist(),
    "nf0": small_np["NF_dB"].tolist(),
    "av0": small_np["available"].tolist(),
}))
'''
    env = dict(os.environ, GABES_DISABLE_NUMBA="1")
    p2 = subprocess.run([sys.executable, "-c", no_nb_code], capture_output=True, text=True, encoding="utf-8", env=env, timeout=60)
    assert p2.returncode == 0, p2.stdout + p2.stderr
    got = json.loads(p2.stdout.strip().splitlines()[-1])
    np.testing.assert_array_equal(got["av0"], ref["av0"])
    for key in ("gs0", "gc0", "nf0"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-12, atol=1e-10, equal_nan=True)
