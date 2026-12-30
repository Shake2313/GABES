"""The Gaussian reduction must preserve flux, retries and the weak limit."""
from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
import pytest

from gabes import field_spectrum as fs
from gabes.ballistic_pumping import _quadrature
from gabes_lab.tools import od_adaptive_grid as model


def test_full_chord_work_matches_direct_k_on_the_identical_nodes():
    c, part, nodes, _, grid, _ = model.central_inputs()
    grid = replace(grid, nb=5, nv=2)
    frequency = nodes[np.argmin(abs(nodes/2/np.pi + 3.07e9))]
    intensities = np.array([0., .07, 3., 95.])
    b, weights = _quadrature(grid.nb, grid.bcut)
    factor = np.exp(-2*b*b)
    targets = intensities[:, None]*factor
    central, accepted = model._central_row((c, part, frequency, grid, targets.ravel()))
    atom = fs._atom(part.isotope, part.line, part.temperature, part.width, c.field_ut, c.probe_jones)
    direct = atom.cross_sections([frequency], intensities, part.waist,
                                 grid=replace(grid, nx=accepted))[:, 0]
    transformed = central.reshape(targets.shape) @ (weights*factor)
    np.testing.assert_allclose(transformed, direct, atol=0., rtol=1.e-12)
    weak = model.discrete_weak(c, part, np.array([frequency]), grid, np.array([accepted]))
    np.testing.assert_allclose(central[:len(b)], np.full(len(b), weak[0]), atol=0., rtol=1.e-10)


def test_local_refinement_and_withheld_knots():
    powers = model.central_inputs()[-1]
    z = np.log1p(powers/model._SCALE)
    values = 1./(1.+np.exp(z-5.))
    calls = []

    def observe(indices, nx):
        calls.extend(indices)
        return values[indices], nx

    result = model.adapt(powers, observe, 192)
    assert len(calls) == len(set(calls)) == len(result.sampled)
    assert 17 < len(calls) < len(powers)
    np.testing.assert_array_equal(result.values[calls], values[calls])
    assert np.max(np.abs(result.values/values-1.)) < 1.e-4

    # A polynomial in the coordinate uses the first batch only.
    result = model.adapt(powers, lambda i, nx: (1.+z[i]**2, nx), 192)
    np.testing.assert_allclose(result.values, 1.+z**2, rtol=1.e-12)
    assert result.batches == ((17, 192),) and not result.unresolved


def test_retry_invalidates_all_samples_and_budget_exhaustion_is_visible():
    powers = model.central_inputs()[-1]
    attempts = []

    def retry(indices, nx):
        attempts.append((nx, indices))
        if len(attempts) == 1:
            return np.exp(-indices/16.), nx
        return np.full(len(indices), 2.), 2*nx if nx == 96 else nx

    result = model.adapt(powers, retry, 96)
    assert result.nx == 192 and len(attempts) == 3
    np.testing.assert_array_equal(attempts[0][1], attempts[2][1])
    np.testing.assert_array_equal(result.values, np.full(len(powers), 2.))
    limited = model.adapt(powers[::8], lambda i, nx: (1.+i%2, nx), 96)
    assert len(limited.unresolved) == 8
    with pytest.raises(ArithmeticError):
        model.adapt(powers, lambda i, nx: (np.ones(len(i)), 2*nx), 96)
    with pytest.raises(ArithmeticError):
        model.adapt(powers, lambda i, nx: (np.full(len(i), np.nan), nx), 96)

    def cancel(indices, nx):
        raise CancelledError()

    with pytest.raises(CancelledError):
        model.adapt(powers, cancel, 192)


def test_chord_integration_preserves_constant_and_forbids_extrapolation():
    _, part, _, _, grid, powers = model.central_inputs()
    kernel = model.chord_operator(powers, powers[:5], 64, grid.bcut)
    b, w = _quadrature(64, grid.bcut)
    expected = w @ np.exp(-2.*b*b)
    np.testing.assert_allclose(kernel.sum(axis=1), expected, atol=0., rtol=1.e-12)
    with pytest.raises(ValueError):
        model.chord_operator(powers, [np.nextafter(powers[-1], np.inf)], 64, grid.bcut)
    weak = np.array([1., 2.])
    response = weak, np.zeros((len(powers), len(weak)))
    for p, column in ((0., 2.), (100., 0.), (7.3, 2.)):
        curve = model.propagate(part, powers, response, p, column, axial=64)
        np.testing.assert_allclose(curve["optical_depth"], weak*column, atol=0., rtol=1.e-12)
        np.testing.assert_array_equal(curve["od0"], weak*column)


def test_two_consecutive_screen_passes_and_exhaustion():
    def compare(new, old):
        return {"within_readout_limits": new != 4}

    selected, _, log, ok = model._refine((1, 2, 4, 8), int, compare)
    assert selected == 8 and not ok
    assert not log["2_to_4"]["within_readout_limits"]
    selected, _, log, ok = model._refine((1, 2, 4, 8, 16, 32), int, compare)
    assert ok and selected == 16 and len(log) == 4


def test_silent_midpoint_miss_fails_withheld_check():
    powers = model.central_inputs()[-1]
    values = np.ones((len(powers), 1))
    values[4] = 1.02
    predicted, report = model._replay(powers, values, np.array([192]), 1.e-5)
    assert predicted[4, 0] == 1. and report["samples"] == 17
    assert not report["unresolved"] and report["missed"] == 1
    with pytest.raises(ValueError):
        model.adapt(powers[1:], None, 192)


def test_live_check_requires_same_mesh_and_same_direct_values():
    powers = model.central_inputs()[-1]
    steps = np.array([192])
    dense = np.ones((len(powers)//2+1, 1))
    reference = (None, None, None, None, None, powers[::2], dense, steps)
    sampled = np.zeros((len(powers), 1), dtype=bool)
    sampled[::8] = True
    data = dict(center=np.ones_like(sampled, dtype=float), sampled=sampled,
                nx=steps, powers=powers, batches=np.array([1]), requested=np.array([17]))
    data["center"][4] = 1.01
    check = model._live_check(data, reference)
    assert check["missed"] == 1 and check["direct_count"] == 17
    with pytest.raises(ArithmeticError, match="matching accepted grids"):
        model._live_check(dict(data, nx=steps*2), reference)
    data["center"][0] = 1.001
    with pytest.raises(ArithmeticError, match="Inconsistent direct"):
        model._live_check(data, reference)


def test_capture_identity_and_pipeline_guard(tmp_path, monkeypatch):
    c, part, nodes, weights, grid, powers = model.central_inputs()
    identity = model._key(c, part, nodes, weights, grid, powers)
    assert identity != model._key(c, part, nodes, weights, replace(grid, vcut=8.), powers)
    fake = dict(nodes=nodes, weights=weights, powers=powers,
                center=np.ones((len(powers), len(nodes))), nx=np.full(len(nodes), grid.nx))
    monkeypatch.setattr(model, "capture", lambda *args, **kwargs: fake)
    model._capture_run(tmp_path, 192, 12, 128, 1)
    assert model._load(tmp_path)[0][4] == grid
    with pytest.raises(ValueError, match="Expected"):
        model._load(tmp_path, live=True)
    monkeypatch.setattr(model, "_key", lambda *args: "different")
    with pytest.raises(ValueError, match="Different grid"):
        model._load(tmp_path)
