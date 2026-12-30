"""Opt-in readout of current tables. The default and replays stay on NumPy."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from gabes import _ballistic_fast as fast, _ballistic_reference_table as tables
from gabes import ballistic_spectrum as bs, kernels, species
from gabes.od_model import ODConditions
from gabes.od_models import BALLISTIC_FAST


def _conditions():
    return ODConditions(species.RB85.label, "D1", 99.25, 12.5, BALLISTIC_FAST,
                        probe_waist_mm=.53, probe_power_uw=100.)


def _same(old, new):
    assert old.diagnostics == new.diagnostics
    for key in ("transmission", "od0", "optical_depth"):
        expected = getattr(old, key)
        actual = getattr(new, key)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        assert not actual.flags.writeable


@pytest.mark.parametrize("size", [511, 512, 513, 2001])
def test_nested_opt_in_only_on_current_tables(size):
    scan = np.linspace(-6.9e9, 6.9e9, size)*2*np.pi
    pure = _conditions()
    for params in (pure, replace(pure, probe_waist_mm=.6),
                   replace(pure, species="Rb (natural)", probe_waist_mm=1., temp_c=90., line="D2")):
        def solve():
            return bs.evaluate_rb_ballistic_spectrum(params, scan, fidelity="fast")

        old = solve()
        assert not fast.requested()
        with bs.compiled_readout():
            with bs.compiled_readout():
                _same(old, solve())
            assert fast.requested()
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert not pool.submit(fast.requested).result()
            with kernels.numpy_only():
                _same(old, solve())
        assert not fast.requested()
    if kernels.available():
        from numba import config
        if not config.DISABLE_JIT:
            assert fast._gaussian.signatures and fast._axial.signatures


def test_replays_and_missing_table_do_not_enter_compiled_readout(monkeypatch):
    def fail(*args):
        pytest.fail("Unexpected compilation on a legacy, reference or replay path")

    monkeypatch.setattr(fast, "_run", fail)
    params = _conditions()
    scan = np.array([-1.4e9, 0., 1.4e9])*2*np.pi
    with bs.compiled_readout():
        bs.evaluate_ballistic_spectrum(params, scan, fidelity="fast_v2")
        for key in ("cell_mm", "probe_power_uw"):
            bs.evaluate_ballistic_spectrum(replace(params, **{key: 0.}), scan, fidelity="fast")
        # Stand in only for the expensive trajectory solve. Keep the actual
        # interpolation, propagation, table miss and fallback diagnostics.
        def rest(temp, width, waist, power, grid, *args):
            nodes, _ = bs._panels(width, grid.panel_order, grid.wing_widths)
            return np.zeros_like(nodes), 0, grid.path_nodes

        monkeypatch.setattr(bs, "_rest_excess", rest)
        monkeypatch.setattr(tables, "lookup", lambda *a: (None, {"rest_table_fallback_reason": "missing"}))
        for route in ("fast_v1", "reference", "fast"):
            result = bs.evaluate_ballistic_spectrum(params, scan, fidelity=route)
        assert result.diagnostics["rest_table_fallback_reason"] == "missing"
        assert result.diagnostics["fidelity_used"] == "reference"


@pytest.mark.parametrize("first", [False, True])
def test_normalization_order_and_nonuniform_scan(first):
    scan = np.array([3., -1., -1., .5, 2.]*103)
    nodes = np.array([-1., 0., 4.])
    weights = np.array([.1, .5, 3.])
    excess = np.array([[1., -.1, -1.], [-2., .1, .3]])
    for axis in (scan, scan[:0], scan[::2], scan.astype("f")):
        args = (axis, np.ones_like(axis), nodes, weights, excess, 1.2)
        old = bs._maxwell_excess(*args, scale_weights_first=first)
        with bs.compiled_readout():
            new = bs._maxwell_excess(*args, scale_weights_first=first, compiled=True)
        np.testing.assert_allclose(new, old, rtol=1e-12, atol=0)


@pytest.mark.parametrize("peak", [0., .25, 1., 2., 2.5, 3.])
def test_knots_flat_limits_and_optically_thick_tail(peak):
    nodes = np.arange(1., 4.)
    weak = np.array([1e-6, 1., 1000.])
    table = weak * np.array([[1., .8, .9], [1., .65, .8], [1., .4, .7]])
    args = (weak, nodes, table, peak, 2.)
    old = bs._deplete(*args)
    with bs.compiled_readout():
        new = fast.deplete(*args, bs._at_peak)
    if new is not None:
        np.testing.assert_allclose(new, old, rtol=1e-12, atol=0)
    else:
        if kernels.available():
            from numba import config
            assert config.DISABLE_JIT


@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf], [[1.]]])
def test_invalid_scan_retains_error_and_restores_context(bad):
    with pytest.raises(ValueError, match="finite one-dimensional"), bs.compiled_readout():
        bs.evaluate_ballistic_spectrum(_conditions(), bad, fidelity="fast")
    assert not fast.requested()


def test_unsupported_inputs_replay_without_native_indexing(monkeypatch):
    monkeypatch.setattr(fast, "_run", lambda *a: pytest.fail("unsafe native call"))
    arr = np.ones(2)
    nodes = np.array([1., 2.])
    with bs.compiled_readout():
        for bad in (arr[:0], arr.astype("f"), arr.astype(complex), arr[::-1],
                    np.array([1., np.nan]), np.array([np.inf, 1.])):
            assert fast.gaussian(bad, nodes, arr, 1., 1., False) is None
            assert fast.deplete(bad, nodes, np.ones((2, 2)), 1., 1., bs._at_peak) is None
        assert fast.gaussian(arr, nodes, arr[:1], 1., 1., True) is None
        for bad in (np.ones((1, 2)), np.zeros((2, 2)), np.full((2, 2), np.nan)):
            assert fast.deplete(arr, nodes, bad, 1., 1., bs._at_peak) is None


def test_read_only_cache_errors_fall_back_without_hiding_solver_bugs(monkeypatch):
    if not kernels.available():
        pytest.skip("No Numba")
    from numba import config
    if config.DISABLE_JIT:
        pytest.skip("JIT disabled")
    params = _conditions()
    scan = np.array([0., 1.e8, -2.e9])
    old = bs.evaluate_ballistic_spectrum(params, scan, fidelity="fast")

    def denied(*args):
        raise PermissionError("read-only cache")

    def no_locator(*args):
        raise RuntimeError("cannot cache function 'test': no locator available")

    monkeypatch.setattr(fast, "_gaussian", denied)
    monkeypatch.setattr(fast, "_axial", no_locator)
    with bs.compiled_readout():
        _same(old, bs.evaluate_ballistic_spectrum(params, scan, fidelity="fast"))
        assert not fast.requested()
    with bs.compiled_readout():
        assert fast._run(no_locator) is None
        assert not fast.requested()
    with bs.compiled_readout(), pytest.raises(RuntimeError, match="unrelated"):
        fast._run(lambda: (_ for _ in ()).throw(RuntimeError("unrelated")))


def test_far_wing_honors_numpy_underflow_errors():
    from gabes.od_model import evaluate_od_display
    from gabes.od_models import RB_HISTORY_FAST

    params = ODConditions(species.RB87.label, "D1", 101.3, 12.5, RB_HISTORY_FAST,
                          probe_waist_mm=.53, probe_power_uw=10.)
    axis = np.array([18.e9])*2*np.pi
    with np.errstate(under="raise"):
        with pytest.raises(FloatingPointError) as old:
            evaluate_od_display(params, axis)
        with bs.compiled_readout(), pytest.raises(FloatingPointError) as new:
            evaluate_od_display(params, axis)
        assert str(new.value) == str(old.value)


@pytest.mark.parametrize("setting", ["GABES_DISABLE_NUMBA", "NUMBA_DISABLE_JIT", "missing"])
def test_no_numba_in_fresh_process(setting):
    env = dict(os.environ)
    if setting != "missing":
        env[setting] = "1"
    subprocess.run([sys.executable, "-c", """
import sys
import numpy as np
if sys.argv[1] == 'missing':
    sys.modules['numba'] = None
from gabes import _ballistic_fast as fast, ballistic_spectrum as bs, kernels, species
from gabes.od_model import ODConditions
from gabes.od_models import BALLISTIC_FAST

p = ODConditions(species.RB85.label, 'D1', 99., 12.5, BALLISTIC_FAST,
                 probe_waist_mm=.53, probe_power_uw=100.)
def solve():
    return bs.evaluate_ballistic_spectrum(p, np.linspace(-2.e9, 3.e9, 513), fidelity='fast')
old = solve()
assert sys.modules.get('numba') is None
with bs.compiled_readout():
    with kernels.numpy_only():
        solve()
        assert sys.modules.get('numba') is None
    new = solve()
assert old.diagnostics == new.diagnostics
for name in ('optical_depth', 'transmission', 'od0'):
    np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
assert not fast._axial.signatures and not fast._gaussian.signatures
""", setting], cwd=Path(__file__).resolve().parents[1], env=env, check=True, timeout=180)
