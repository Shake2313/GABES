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
