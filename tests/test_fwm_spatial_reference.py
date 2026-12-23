"""Reference workflow, manufactured stability controls and refusal to certify a pilot."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.fwm_spatial_contracts import comparison_setup
from gabes.fwm_spatial_local import Controls, Conversion, LocalBudget
from gabes.fwm_spatial_modes import Receiver
from gabes.fwm_spatial_reference import (
    Resolution, Run, assess_refinements, compare_receivers, refinements, run_reference,
)


SETUP = comparison_setup("Sim", radius_m=.004)
R = Resolution(.0027, 64, 2, .00106, (1, 1, 2, 2), (1, 2, 1, 2), (2, 1, 2),
               3., Controls(steps=3, max_calls=1))
T = np.array([[1., .1j], [-.2j, 1.]], complex)


def _receive(t):
    return Receiver(t, abs(t)**2, abs(t)**2)


def _control(r, t=T, ratio=.001, net=0., dark=0., status="REFINEMENT_REQUIRED"):
    def conversion(value):
        return Conversion(value, value, value, dark)
    fields = SimpleNamespace(setup=SETUP, status=status, receiver=_receive(t),
                             budget=LocalBudget(conversion(ratio), conversion(net)),
                             diagnostics={"resolution": r}, pump_residual=0.,
                             transmission_residual=0., weak_residual=0., occupancy_error=0.)
    return Run(SETUP, r, None, fields, 0., 0.)


def test_optical_columns_dark_channel_and_phase():
    t = T.copy()
    t[0, 1] *= np.exp(.25j)
    a = compare_receivers(_receive(T), _receive(t))
    assert a.log_gain < 1e-12 and not a.stable
    t[0, 1] = .1011
    assert compare_receivers(_receive(T), _receive(t)).log_gain > .02
    t[0, 1] = 0.
    b = _receive(t)
    t = t.copy()
    t[0, 1] = 1e-10
    assert compare_receivers(_receive(t), b).stable
    t[0, 1] = .03
    assert not compare_receivers(_receive(t), b).stable
    t[0, 1] = np.nan
    with pytest.raises(ValueError):
        compare_receivers(_receive(t), b)


def test_independent_axis_guards_and_seed_validity():
    expected = refinements(SETUP, R)
    assert set(expected) == {"entry", "speed", "angle", "time", "transverse", "window",
                             "longitudinal", "radius", "start", "relaxation"}
    base = _control(R)
    variants = {k: _control(r) for k, r in expected.items()}
    assert assess_refinements(base, {}).status == "REFINEMENT_REQUIRED"
    assert assess_refinements(base, variants).usable
    for bad in [base, replace(base, resolution=expected["angle"]),
                replace(variants["angle"], setup=replace(SETUP, temperature_k=300.))]:
        with pytest.raises(ValueError):
            assess_refinements(base, dict(variants, angle=bad))
    for name, kw, status in [
        ("time", dict(status="UNCONVERGED"), "UNCONVERGED"),
        ("radius", dict(status="UNRESOLVED"), "UNRESOLVED"),
        ("longitudinal", dict(t=T*1.011), "UNRESOLVED"),
        ("window", dict(ratio=.00111), "UNRESOLVED"),
        ("speed", dict(dark=.002), "UNRESOLVED"),
        ("entry", dict(ratio=.01), "OUTSIDE_WEAK_LIMIT"),
        ("start", dict(ratio=1.1, net=1.), "OUTSIDE_WEAK_LIMIT"),
    ]:
        sample = _control(expected[name], **kw)
        result = assess_refinements(base, {**variants, name: sample})
        assert not result.usable and result.status == status
        assert result.budget_exceeded == (name == "start")
    variants["entry"].solution.weak_residual = np.nan
    assert not assess_refinements(base, variants).usable


def test_real_reference_never_promotes_an_incomplete_grid():
    s = replace(SETUP, pump_power_w=0., temperature_k=275.)
    assert R.path_counts == (8, 24)
    local_failed = run_reference(s, R)
    assert local_failed.solution is None
    assert local_failed.path_evaluations == (16, 0)
    assert local_failed.status == "UNCONVERGED"
    r = replace(R, start="vacuum")
    run = run_reference(s, r)
    assert run.status == "UNCONVERGED"
    assert run.path_evaluations == (0, 48)
    assert run.solution.receiver is not None
    assert run.solution.diagnostics["path_count"] == 24
    assert not assess_refinements(run, {}).usable
    assert "radius" not in refinements(s, replace(r, radius_m=s.cell.radius_m))


def test_no_implicit_grid_or_disabled_edge_check():
    with pytest.raises(ValueError):
        replace(R, pixels=65)
    with pytest.raises(ValueError):
        replace(R, controls=Controls(3, boundary_tolerance=None))
    with pytest.raises(ValueError):
        replace(R, velocity=(2, 3))
    with pytest.raises(ValueError):
        run_reference(SETUP, replace(R, radius_m=.01))


def test_joint_quadrature_uses_both_nested_and_new_scrambles():
    from gabes.fwm_spatial_reference import Importance, _ensembles
    r = replace(R, importance=Importance(32))
    plans = refinements(SETUP, r)
    assert r.path_counts == (8, 32)
    assert plans["paths"].path_counts == (8, 64)
    assert "angle" not in plans
    a = _ensembles(SETUP, r)
    b = _ensembles(SETUP, plans["scramble_1"])
    assert len(a) == len(b) == 32 and a[0] != b[0]
    assert not assess_refinements(_control(r), {}).usable
    with pytest.raises(ValueError):
        Importance(31, antithetic=True)


def test_velocity_mixture_and_split_axis_are_applied_before_propagation():
    from gabes.fwm_spatial_chords import AxialVelocityMixture
    from gabes.fwm_spatial_reference import Importance, _ensembles, check_density

    q = Importance(64, antithetic=True)
    r = replace(R, importance=q, controls=replace(R.controls, mode_order=2))
    mix = AxialVelocityMixture((120., -80.), (3., 5.), vx_slopes=(-.004, -.004))
    proposal = replace(r, importance=replace(q, axial_velocity_mixture=mix))
    rays = _ensembles(SETUP, proposal)
    assert rays[0].velocity_m_s != _ensembles(SETUP, r)[0].velocity_m_s
    plans = refinements(SETUP, proposal)
    for i, key in enumerate(("impact", "axial_speed", "radial_speed", "direction", "entry_z")):
        variant = plans[key]
        assert variant.importance.split_axis == i and variant.importance.paths == 64
        assert variant.path_counts[1] == len(_ensembles(SETUP, variant)) == 128
        assert variant.importance.axial_velocity_mixture == mix
    assert plans["modes"].controls.mode_order == 4
    assert not check_density(SETUP, proposal).resolved
    for pair in ((SETUP, None), (None, proposal)):
        with pytest.raises(TypeError):
            check_density(*pair)
    with pytest.raises(ValueError):
        refinements(SETUP, plans["impact"])
    with pytest.raises(TypeError):
        replace(q, axial_velocity_mixture=(1., 2.))


def test_powered_velocity_proposal_changes_only_sampling():
    from gabes import constants
    from gabes.fwm_spatial_reference import Importance, resonance_proposal
    with pytest.raises(ValueError):
        resonance_proposal(SETUP, extra_width_hz=0.)
    mix = resonance_proposal(SETUP, extra_width_hz=80e6)
    cold = resonance_proposal(replace(SETUP, pump_power_w=0.), extra_width_hz=0.)
    assert len(mix.centers_m_s) == 4
    assert mix.centers_m_s[2:] == cold.centers_m_s
    pump, probe, _ = SETUP.wavevectors_rad_m
    for j, k in enumerate((pump, probe)):
        det = SETUP.detuning_rad_s + j*(SETUP.beat_rad_s+constants.OMEGA_HF)
        assert mix.centers_m_s[2*j]*k[2] == pytest.approx(det)
        assert mix.centers_m_s[2*j+1]*k[2] == pytest.approx(det+constants.OMEGA_EXCITED_HF)
        assert mix.vx_slopes[2*j]*k[2] == pytest.approx(-k[0])
    assert (mix.widths_m_s[2]-cold.widths_m_s[0])*probe[2] == pytest.approx(2*np.pi*80e6)
    r = replace(R, importance=Importance(128, axial_velocity_mixture=mix))
    assert refinements(SETUP, r)["maxwell"].importance == Importance(128)


def test_cached_path_counts_exclude_optical_iterations():
    setup = replace(SETUP, pump_power_w=0., temperature_k=275.)
    controls = Controls(steps=10, integrator="radau5", mode_order=0, cache_operator=True)
    run = run_reference(setup, replace(R, controls=controls))
    for sol, n, count in zip((run.local, run.solution), R.path_counts, run.path_evaluations):
        assert sol.weak_calls > 1 and sol.diagnostics["operator_paths"] == n
        assert count == n*(sol.pump_calls+1)
