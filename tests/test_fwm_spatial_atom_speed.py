"""Radau chord kernel contracts and the K1 single-chord convergence matrix."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from gabes import constants, core, fwm_spatial_atom as atom, fwm_spatial_atom_fast as fast
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup


compiled = pytest.mark.skipif(not fast.NUMBA_AVAILABLE, reason="Radau requires Numba")
T, D, BEAT = 362.15, -2*np.pi*1.04858e9, -constants.OMEGA_HF - 2*np.pi*55e6


def _relative(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def _assert_same(a, b):
    for name in ("density", "pump_polarization", "stage_pump_polarization",
                 "weak_polarization", "stage_weak_polarization"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.diagnostics == b.diagnostics


@compiled
@pytest.mark.parametrize("columns", [0, 2, 16, 50, 124])
def test_pump_replay_across_beats_and_column_counts(columns):
    t = np.linspace(0., 1.e-6, 19)**1.05
    p = 2.e9*np.exp(2j*t/t[-1])
    pump = fast.evolve_atom(T, D, BEAT, t, p, return_pump_path=True)
    path = pump.pump_path
    assert path.nbytes == 1128*(len(t)-1)+24
    assert path.states.shape == (len(t)-1, 44, 3)
    for a in (path.time_s, path.pump_rabi_rad_s, path.stage_rabi_rad_s, path.states):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    rng = np.random.default_rng(953)
    shape = (len(t), 2, columns)
    weak = rng.normal(size=shape)+1j*rng.normal(size=shape) if columns else None
    args = (T, D, BEAT+2.e7, t, p, weak)
    fresh = fast.evolve_atom(*args)
    assert fresh.pump_path is None
    replay = fast.evolve_atom(*args, pump_path=path, return_pump_path=True)
    assert replay.pump_path is path
    _assert_same(replay, fresh)
    if columns > 2:
        # A SIMD batch must preserve the order, phase and scale of each input.
        pick = [columns-1, columns//2]
        pair = fast.evolve_atom(*args[:-1], weak[..., pick])
        np.testing.assert_allclose(replay.stage_weak_polarization[..., pick],
                                   pair.stage_weak_polarization, rtol=1.e-12, atol=1.e-24)


@compiled
def test_pump_key_rejects_changed_inputs_and_swapped_paths():
    t = np.linspace(0., 1.e-6, 9)
    p = np.full_like(t, 5.e8)
    samples = np.full((8, 3), p[0])
    args = (T, D, BEAT, t, p)
    path = fast.evolve_atom(*args, return_pump_path=True).pump_path
    samples[2, 0] += 1.
    for changed, kwargs in [
            ((T+1., *args[1:]), {}), ((T, D+1., *args[2:]), {}),
            ((*args[:3], t*.8, p), {}), ((*args[:4], p+1.), {}),
            (args, {"stage_samples": (samples, None)}),
            (args, {"entry_f3_fraction": 1.}), (args, {"wing_threshold_rad_s": 0.})]:
        with pytest.raises(ValueError, match="pump path"):
            fast.evolve_atom(*changed, pump_path=path, **kwargs)
    batch = (T, [D, -D], BEAT, [t, t], [p, p])
    a, b = fast.evolve_batch(*batch, return_pump_path=True)
    for wrong in [(b.pump_path, a.pump_path), (a.pump_path,)]:
        with pytest.raises(ValueError, match="pump path"):
            fast.evolve_batch(*batch, pump_paths=wrong)
    replay = fast.evolve_batch(*batch, pump_paths=[a.pump_path, b.pump_path])
    for old, new in zip((a, b), replay):
        _assert_same(old, new)


@compiled
def test_invalid_trajectory_is_not_repaired_or_hidden_by_reuse():
    rng = np.random.default_rng(0)
    t = np.linspace(0., 32.e-6, 36)
    p = 2.e10*(rng.normal(size=len(t))+1j*rng.normal(size=len(t)))
    args = (T, D, BEAT, t, p)
    h = fast.evolve_atom(*args, entry_f3_fraction=1., return_pump_path=True)
    assert not h.diagnostics["state_valid"]
    assert h.diagnostics["minimum_pump_eigenvalue"] < LIMITS.min_eigenvalue
    np.testing.assert_allclose(h.diagnostics["minimum_pump_eigenvalue"],
                               np.linalg.eigvalsh(h.density).min(), atol=1.e-15)
    _assert_same(h, fast.evolve_atom(*args, entry_f3_fraction=1., pump_path=h.pump_path))


@compiled
def test_free_exponential_including_transported_coherences_and_decay():
    # Arbitrary nonstationary inputs exercise every sparse exponential entry.
    with core.blas_single_thread():
        b, _, p, ps, ws, *_ = fast._plans(T)
        w = fast._order(b.weak)
        pg, wg = atom._generators(b, D, BEAT)
        h = 1.35e-9
        rng = np.random.default_rng(8)
        for system, gen, order, ncol in [(ps, pg, p, 0), (ws, wg, w, 3)]:
            base = system.base-D*system.doppler
            if ncol:
                base += 1j*BEAT*system.diagonal
            initial = rng.normal(size=(len(order), 2*ncol or 1))
            out = np.empty((3*len(order), initial.shape[1]))
            fast._free_step(system.free, system.free_turning, base, h, initial, out, ncol)
            if ncol:
                initial = initial[:, :ncol]+1j*initial[:, ncol:]
                out = out[:, :ncol]+1j*out[:, ncol:]
            for i, c in enumerate(fast.RADAU_NODES):
                expected = expm(c*h*gen[np.ix_(order, order)]) @ initial
                assert _relative(out[i::3], expected) < 1.e-12


@compiled
def test_driven_wing_uses_weak_solve_and_does_not_discard_carry():
    t = np.linspace(0., 5.e-9, 6)
    weak = np.zeros((len(t), 2, 2))
    weak[:2] = np.eye(2)
    sw = np.broadcast_to(weak[1:, None], (len(t)-1, 3, 2, 2))
    p = np.zeros_like(t)
    sp = np.zeros(sw.shape[:2])
    args = (T, D, BEAT, t, p, weak)
    kw = dict(stage_samples=(sp, sw))
    direct = fast.evolve_atom(*args, **kw)
    h = fast.evolve_atom(*args, **kw, wing_threshold_rad_s=0., return_pump_path=True)
    assert h.diagnostics["field_free_steps"] == 5
    assert h.diagnostics["driven_wing_steps"] == 2
    assert np.linalg.norm(h.weak_polarization[3:]) > 0.
    np.testing.assert_allclose(h.stage_weak_polarization[:2], direct.stage_weak_polarization[:2],
                               rtol=1.e-12, atol=1.e-24)
    _assert_same(h, fast.evolve_atom(*args, **kw, wing_threshold_rad_s=0., pump_path=h.pump_path))
    sp[2, 0] = 1.
    bounded = fast.evolve_atom(*args, **kw, wing_threshold_rad_s=.5)
    assert bounded.diagnostics["field_free_steps"] == 4
    with pytest.raises(ValueError, match="threshold"):
        fast.evolve_atom(*args, **kw, wing_threshold_rad_s=-1.)


def test_adaptive_validation_and_disabled_jit():
    t = np.linspace(0., 1.e-6, 20)
    args = (T, D, BEAT, t, lambda t: (np.zeros_like(t), None))
    with pytest.raises(ValueError, match="tolerance"):
        fast.evolve_adaptive(*args, tolerance=0.)
    with pytest.raises(ValueError, match="max_merge"):
        fast.evolve_adaptive(*args, tolerance=1.e-4, max_merge=0)
    from gabes import kernels
    with kernels.numpy_only(), pytest.raises(RuntimeError, match="Numba"):
        fast.evolve_adaptive(*args, tolerance=1.e-4)


@compiled
def test_adaptive_preserves_ticks_and_obeys_requested_limit_on_merges():
    grid = np.r_[0., np.geomspace(1.e-9, 1.e-6, 64)]

    def pump(t):
        return 2.e8*np.exp(-((t/1.e-6-.5)/.2)**2), None

    args = (T, D, BEAT, grid, pump)
    loose, a = fast.evolve_adaptive(*args, tolerance=1.e-2, max_merge=4)
    tight, b = fast.evolve_adaptive(*args, tolerance=1.e-8, max_merge=4)
    assert len(loose) < len(tight)
    for ticks, h in [(loose, a), (tight, b)]:
        assert ticks[0] == 0. and ticks[-1] == grid[-1] and np.isin(ticks, grid).all()
        assert h.diagnostics["max_merged_error"] <= h.diagnostics["adaptive_tolerance"]
        assert h.diagnostics["evaluated_steps"] >= h.diagnostics["steps"] == len(ticks)-1
        assert h.stage_weak_polarization is None
    unmerged, h = fast.evolve_adaptive(*args, tolerance=1.e-4, max_merge=1)
    np.testing.assert_array_equal(unmerged, grid)
    exact = fast.evolve_atom(T, D, BEAT, grid, *pump(grid), stage_samples=pump(fast.stage_times(grid)))
    np.testing.assert_array_equal(h.density, exact.density)


def _crossing(label, entry, speed, impact):
    # Kim geometry. P and Y use the d55/d70 settings of the pump check.
    setup = comparison_setup("D" if label == "+0.85" else "P", radius_m=.004)
    if label == "+0.85":
        setup = replace(setup, detuning_rad_s=2*np.pi*.85e9)
    else:
        delta = -70.e6 if label == "P" and entry is None else -55.e6
        setup = replace(setup, detuning_rad_s=-2*np.pi*(2.4e9 if label == "Y" else 1.04858e9),
                        delta_rad_s=2*np.pi*delta)
    wp = setup.pump.waist_m
    omega = constants.rabi_freq(setup.pump_power_w, wp)
    vz = 40. if speed == 250. else -120.
    flight = 2*np.sqrt(setup.cell.radius_m**2-(impact*wp)**2)/speed
    detuning = setup.detuning_rad_s - setup.wavevectors_rad_m[0, 2]*vz

    def phases(t):
        age = t-flight/2
        xyz = np.stack((speed*age, np.full_like(t, impact*wp), vz*age), axis=-1)
        return setup.grating_phases(xyz)

    def fields(t):
        x = (t-flight/2)*speed/wp
        r2 = x*x + impact**2
        pump = omega*np.exp(-r2+.2j*x)
        weak = np.exp(-r2*(wp/setup.probe.waist_m)**2)
        return pump, weak[..., None, None]*phases(t)[..., None]*np.eye(2)

    def sources(t, h):
        # Unweighted and Gaussian-projected complex source integrals.
        # The SI conversion is common to both results and cancels.
        ts = fast.stage_times(t)
        p, w = fields(ts)
        rule = np.diff(t)[:, None]*fast.RADAU_WEIGHTS
        weak = h.stage_weak_polarization*phases(ts).conj()[..., None]
        pump = h.stage_pump_polarization
        mode = abs(w[..., 0, 0])
        return (np.sum(rule*pump), np.sum(rule*p.conj()*pump),
                np.einsum("ks,ksab->ab", rule, weak),
                np.einsum("ks,ksab->ab", rule*mode, weak))

    args = (setup.temperature_k, detuning, setup.beat_rad_s, np.linspace(0., flight, 801))
    return args, fields, sources


@compiled
@pytest.mark.parametrize("label,entry,speed", product(
    ["P", "Y", "+0.85"], [None, 1.], [250., 700.]))
def test_sources_against_800_uniform_intervals(label, entry, speed):
    """48 chords including near-axis and grazing paths. No ensemble cancellation."""
    with core.blas_single_thread():
        for impact in (0., .35, .95, 1.8):
            args, fields, sources = _crossing(label, entry, speed, impact)
            grid = args[-1]
            kw = dict(stage_samples=fields(fast.stage_times(grid)), entry_f3_fraction=entry)
            ref = fast.evolve_atom(*args, *fields(grid), **kw)
            assert ref.diagnostics["state_valid"]
            expected = sources(grid, ref)
            wing = fast.evolve_atom(*args, *fields(grid), **kw, wing_threshold_rad_s=500.)
            assert wing.diagnostics["driven_wing_steps"] > 0
            t, adaptive = fast.evolve_adaptive(*args, fields, tolerance=1.e-4,
                                               entry_f3_fraction=entry)
            assert len(t) < len(grid)
            assert adaptive.diagnostics["max_merged_error"] <= 1.e-4
            for ticks, h in [(grid, wing), (t, adaptive)]:
                assert h.diagnostics["minimum_pump_eigenvalue"] >= LIMITS.min_eigenvalue
                assert h.diagnostics["state_valid"]
                for a, b in zip(sources(ticks, h), expected):
                    assert _relative(a, b) <= 1.e-4, impact
                pick = np.searchsorted(grid, ticks)
                for name in ("pump_polarization", "weak_polarization"):
                    assert _relative(getattr(h, name), getattr(ref, name)[pick]) <= 1.e-4, impact
