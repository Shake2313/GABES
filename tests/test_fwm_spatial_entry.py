"""Optional hyperfine populations at the start of every spatial FWM chord."""

from dataclasses import replace

import numpy as np
import pytest

from gabes import fwm_spatial_atom as reference, fwm_spatial_atom_fast as fast, kernels
from gabes.fwm_spatial_beams import transverse_crossing_paths
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_history import path_response
from gabes.fwm_spatial_local import Controls, solve_local
from gabes.fwm_spatial_reference import Resolution, run_reference
from gabes.paraxial import ParaxialGrid


SIM = comparison_setup("Sim", radius_m=.004)
T, D, BETA = SIM.temperature_k, SIM.detuning_rad_s, SIM.beat_rad_s
OMEGA = 2*np.pi*300e6
NAMES = ("density", "pump_polarization", "weak_polarization")
compiled = pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="optional Radau JIT not enabled")
SOLVERS = [reference, pytest.param(fast, marks=compiled)]


def _rel(actual, expected):
    return np.linalg.norm(actual-expected)/np.linalg.norm(expected)


def _fields(t):
    x = t/t[-1]
    pump = OMEGA*(1.+.2j*x)
    weak = np.exp(.12j*x[:, None, None])*np.array([[1., -.13j], [.68j, 1.+.4j]])
    return pump, weak


def _run(solver, duration=20e-12, steps=32, **entry):
    t = np.linspace(0., duration, steps+1)
    return solver.evolve_atom(T, D, BETA, t, *_fields(t), **entry)


def _bytes(history):
    return [getattr(history, name).tobytes() for name in NAMES]


@pytest.mark.parametrize("bad", [True, False, np.nan, np.inf, -.01, 1.01, "1", 1j])
def test_invalid_fractions(bad):
    with pytest.raises(ValueError, match="entry"):
        replace(SIM, entry_f3_fraction=bad)
    with pytest.raises(ValueError, match="entry"):
        _run(reference, entry_f3_fraction=bad)


def test_default_is_the_unmodified_thermal_vector():
    assert SIM.entry_f3_fraction is None
    b = reference._blocks(T)
    m = b.model
    dual = reference.zeeman._model_pump_cache(m)["dual"]
    thermal = (dual @ m.thermal.ravel()[m.sectors[0]]).real
    assert reference._entry_state(b, None).tobytes() == thermal.tobytes()


@pytest.mark.parametrize("solver", SOLVERS)
def test_statistical_fraction_is_thermal(solver):
    a, b = _run(solver), _run(solver, entry_f3_fraction=7/12)
    for name in NAMES:
        assert _rel(getattr(b, name), getattr(a, name)) < 1e-13


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("fraction,level", [(0., 2), (1., 3)])
def test_pure_entry_state_survives_in_the_dark(solver, fraction, level):
    # Ground populations have no relaxation, so nothing may restore 1/12.
    t = np.linspace(0., 8e-6, 33)
    h = solver.evolve_atom(T, D, BETA, t, np.zeros_like(t), entry_f3_fraction=fraction)
    labels = reference._blocks(T).model.atom.labels
    inside = np.array([label.startswith(f"gF{level}m") for label in labels])
    assert inside.sum() == 2*level+1
    assert np.max(abs(h.density-np.diag(inside/inside.sum()))) < 1e-14
    assert np.max(abs(h.density.trace(axis1=1, axis2=2)-1.)) < 1e-14
    np.testing.assert_array_equal(h.density, h.density.conj().swapaxes(1, 2))
    assert h.diagnostics["state_valid"] and not h.pump_polarization.any()


@compiled
@pytest.mark.parametrize("fraction", [0., 1.])
@pytest.mark.parametrize("duration,steps,refine", [(20e-12, 32, 16), (1e-9, 128, 64)])
def test_fast_and_reference_atoms_agree(fraction, duration, steps, refine):
    a = _run(fast, duration, steps, entry_f3_fraction=fraction)
    b = _run(reference, duration, steps*refine, entry_f3_fraction=fraction)
    assert a.diagnostics["state_valid"] and b.diagnostics["state_valid"]
    for name in NAMES:
        assert _rel(getattr(a, name), getattr(b, name)[::refine]) < LIMITS.relative_time_step


@pytest.mark.parametrize("solver", SOLVERS)
def test_response_is_linear_in_the_entry_state(solver):
    # 1 µs is long enough for optical pumping to move the populations.
    zero, one, mixed = (_run(solver, 1e-6, 200, entry_f3_fraction=f) for f in (0., 1., .3))
    for name in NAMES:
        a, b, c = (getattr(h, name) for h in (zero, one, mixed))
        assert _rel(a, b) > .1
        assert _rel(c, .7*a+.3*b) < 1e-10


@pytest.mark.parametrize("solver", SOLVERS)
def test_entries_do_not_mix_in_one_process(solver):
    def clear():
        reference._blocks.cache_clear()
        fast._plans.cache_clear()

    order = (0., None, 1.)
    fresh = []
    for f in order:
        clear()
        fresh.append(_bytes(_run(solver, entry_f3_fraction=f)))
    clear()
    shared = [_bytes(_run(solver, entry_f3_fraction=f)) for f in order]
    assert shared == fresh
    assert len({row[0] for row in fresh}) == 3


@pytest.mark.parametrize("radau", [False, pytest.param(True, marks=compiled)])
def test_path_response_takes_the_entry_from_setup(radau):
    path = Path((-1e-4, 0., .006), (200., 0., 30.), 1e-6, 1.)
    t = np.linspace(0., path.duration_s, 201)
    pump, weak = np.full(201, 1e3+0j), np.broadcast_to(np.eye(2), (201, 2, 2))
    stages = (np.full((200, 3), 1e3+0j), np.broadcast_to(np.eye(2), (200, 3, 2, 2)))

    def weak_source(f):
        s = replace(SIM, entry_f3_fraction=f)
        return path_response(s, path, t, pump, weak,
                             stage_samples=stages if radau else None).weak_source

    zero, one, thermal = (weak_source(f) for f in (0., 1., None))
    assert _rel(zero, one) > .1
    assert _rel(thermal, (5*zero+7*one)/12) < 1e-10


@pytest.mark.parametrize("options", [
    {}, pytest.param(dict(integrator="radau5", mode_order=1, cache_operator=True), marks=compiled)])
def test_entry_reaches_the_workers(options):
    s = replace(SIM, temperature_k=300., pump_power_w=.001)
    grid = ParaxialGrid.square(.0027, 64)
    z = [0., s.cell.length_m]
    paths = transverse_crossing_paths(s.pump, s.temperature_k, z_m=z[-1]/2,
                                      n_impact=1, n_speed=1, n_axial=2, n_azimuth=2)
    c = Controls(48, max_calls=40, **options)
    transfer = []
    for f in (0., 1.):
        case = replace(s, entry_f3_fraction=f)
        a = solve_local(case, grid, z, [paths], c)
        b = solve_local(case, grid, z, [paths], replace(c, workers=2))
        assert a.fixed_point_converged and b.diagnostics["workers"] == 2
        np.testing.assert_array_equal(a.pump.field, b.pump.field)
        np.testing.assert_array_equal(a.weak.field, b.weak.field)
        transfer.append(b.receiver.transfer)
    # The thin gas is nearly transparent, so compare the material part.
    zero, one = (value-np.eye(2) for value in transfer)
    assert np.linalg.norm(zero-one) > 100*LIMITS.residual
    assert _rel(zero, one) > .1


def test_entry_reaches_the_full_chord_run():
    s = replace(SIM, temperature_k=300., pump_power_w=.001)
    plan = Resolution(.0027, 64, 2, .00106, (1, 1, 2, 2), (1, 2, 1, 2), (2, 1, 2), 3.,
                      Controls(48, max_calls=40), start="vacuum")
    zero, one = (run_reference(replace(s, entry_f3_fraction=f), plan).solution for f in (0., 1.))
    assert zero.fixed_point_converged and one.fixed_point_converged
    assert np.max(abs(zero.receiver.transfer-one.receiver.transfer)) > 1e-3
