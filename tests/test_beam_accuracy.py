"""Estimates, refinement and records of the beam module (RT04; C12, C15, C16, C18, C20, C28)."""
import inspect
import math
import time

import numpy as np
import pytest

from gabes import beam_accuracy as ba
from gabes import beam_transport as bt
from gabes import paraxial
from gabes.nonlinear_response import ComplexSusceptibilityTable

LAM = 794.979e-9
W = .53e-3
LENGTH = .0125
PEAK = 1e5


def ring_medium(intensity):
    """Saturable index with an absorption line at 0.4 of the peak intensity."""
    f = np.asarray(intensity)/PEAK
    return (3e-5/(1+3*f)-3e-5)*-1.+1j*4e-6/(1+((f-.4)/.12)**2)


def table(knots, medium=ring_medium):
    axis = np.linspace(0., 1.3*PEAK, 113)[::112//(knots-1)]
    return ComplexSusceptibilityTable(axis, medium(axis))


def cell_run(strength, medium=ring_medium):
    def run(steps, samples, knots):
        grid = paraxial.ParaxialGrid.square(4*W, samples)
        start = paraxial.gaussian_field(grid, PEAK*np.pi*W**2/2, W, LAM)
        chi = table(knots, medium)
        return paraxial.propagate(start, grid, wavelength_m=LAM, length_m=LENGTH, steps=steps,
                                  susceptibility=lambda i: strength*chi(np.minimum(i, 1.3*PEAK)),
                                  boundary_tolerance=None).final_field
    return run


def levels(samples=128, steps=32, knots=57):
    return (ba.Level.doubling("steps", 2, steps), ba.Level.doubling("samples", 64, samples),
            ba.Level.nested_knots("knots", 29, knots))


def solve(strength, tolerance, medium=ring_medium, **ceilings):
    return ba.controlled(cell_run(strength, medium), lambda a, b: dict(beam=ba.field_difference(a, b)),
                         levels(**ceilings), tolerance=tolerance, factor=2.)


def as_beam(values):
    return bt.Beam.from_sampled(values, paraxial.ParaxialGrid.square(4*W, len(values)), LAM)


@pytest.mark.parametrize("ratio,factor", [(4., 1/3), (2., 1.), (1.5, 2.), (3., .5), (1.05, math.inf),
                                          (.5, math.inf)])
def test_the_weight_follows_the_measured_ratio(ratio, factor):
    got, measured = ba.weight(ratio*.01, .01)
    assert got == pytest.approx(factor) and measured == pytest.approx(ratio)
    assert ba.weight(.01, 0.) == (0., math.inf)
    assert ba.weight(.08, .001, floor=1/3)[0] == 1/3


@pytest.mark.parametrize("tolerance", [.05, .01])
def test_the_bound_covers_the_error_against_a_finer_reference(tolerance):
    met = 0
    for strength in (.01, .3, 2.):
        ceiling = 256 if tolerance < .02 else 128
        result, facts = solve(strength, tolerance, samples=ceiling)
        reference = cell_run(strength)(steps=64, samples=512, knots=113)
        error = ba.field_difference(result, reference)
        assert 2*error <= facts["bound"]+1e-12, (strength, facts)
        far = as_beam(result).through(bt.free_space(.3)), as_beam(reference).through(bt.free_space(.3))
        # Same plane, own frames: compare the pictures through their moments and peak.
        a, b = (beam.moments() for beam in far)
        assert a["radius_x_m"] == pytest.approx(b["radius_x_m"], rel=max(facts["bound"], 1e-9))
        met += facts["status"] == ba.MET
        assert (facts["bound"] <= tolerance) == (facts["status"] == ba.MET)
        assert facts["levels"]["samples"] >= 128 and facts["levels"]["steps"] >= 4
    assert met == 3


def test_steps_are_second_order_and_the_grid_ratio_is_not_fixed():
    run = cell_run(1.)
    fields = [run(steps=s, samples=128, knots=57) for s in (4, 8, 16, 32)]
    steps = [ba.field_difference(a, b) for a, b in zip(fields, fields[1:])]
    assert all(3.3 < a/b < 4.7 for a, b in zip(steps, steps[1:]))
    fields = [run(steps=8, samples=n, knots=57) for n in (32, 64, 128, 256, 512)]
    grid = [ba.field_difference(a, b) for a, b in zip(fields, fields[1:])]
    ratios = [a/b for a, b in zip(grid, grid[1:])]
    assert max(ratios)/min(ratios) > 1.5
    # The steps alone say nothing about the grid.
    assert ba.field_difference(fields[1], fields[-1]) > 3*steps[1]


def test_a_medium_that_no_grid_resolves_is_not_met():
    def jump(intensity):
        f = np.asarray(intensity)/PEAK
        return np.where(f > .4, 6e-4, 0.)+0j

    def run(steps, samples, knots):
        grid = paraxial.ParaxialGrid.square(4*W, samples)
        start = paraxial.gaussian_field(grid, PEAK*np.pi*W**2/2, W, LAM)
        return paraxial.propagate(start, grid, wavelength_m=LAM, length_m=LENGTH, steps=steps,
                                  susceptibility=jump, boundary_tolerance=None).final_field

    _, facts = ba.controlled(run, lambda a, b: dict(beam=ba.field_difference(a, b)), levels(),
                             tolerance=.01, factor=2.)
    assert facts["status"] == ba.NOT_MET and facts["bound"] > .01
    with pytest.raises(ValueError, match="not 'met'"):
        ba.Record("field", "x", .01, facts["bound"], ba.MET)


def test_a_knob_at_its_ceiling_stops_only_when_it_is_the_problem():
    def model(errors):
        def run(a, b):
            return errors["a"]/a**2+1j*errors["b"]/b**2
        return run
    knobs = (ba.Level.doubling("a", 2, 4), ba.Level.doubling("b", 2, 64))
    diff = lambda x, y: dict(v=abs(x-y))
    _, facts = ba.controlled(model(dict(a=.05, b=2.)), diff, knobs, tolerance=.02)
    assert facts["status"] == ba.MET and facts["levels"]["b"] > 8
    _, facts = ba.controlled(model(dict(a=5., b=2.)), diff, knobs, tolerance=.02)
    assert facts["status"] == ba.NOT_MET
    # An error the finest level cannot see is bounded by the series, not by the difference.
    result, facts = ba.controlled(model(dict(a=.05, b=.05)), diff, knobs, tolerance=.05)
    assert abs(result) <= facts["bound"]*(1+1e-9)


def test_differences_that_stall_count_ten_times_only_far_below_the_tolerance():
    """Kinks of an interpolated table leave a floor under one knob."""
    def run_with(floor):
        def run(steps, knots):
            return (1e-3/steps**2, floor*((knots-1)//4 % 3))
        return ba.controlled(run, lambda a, b: dict(beam=abs(a[0]-b[0])+abs(a[1]-b[1])),
                             [ba.Level.doubling("steps", 2, 32), ba.Level.nested_knots("knots", 29, 57)],
                             tolerance=.05, factor=2.)[1]
    small, large = run_with(1e-6), run_with(.02)
    assert small["status"] == ba.MET and math.isfinite(small["bound"])
    assert small["parts"]["knots"][0] >= 10*1e-6
    assert large["status"] == ba.NOT_MET


def phase_plate(phase, samples=256):
    grid = paraxial.ParaxialGrid.square(4.8*W, samples)
    field = paraxial.gaussian_field(grid, 1., W, LAM)*np.exp(
        1j*phase*np.exp(-2*grid.radius_squared_m2/W**2))
    return bt.Beam.from_sampled(field, grid, LAM)


@pytest.mark.parametrize("phase,delta", [(.03, .0044), (.3, .0431), (1., .142)])
def test_dropping_the_field_is_bounded_at_every_plane(phase, delta):
    beam = phase_plate(phase)
    gaussian, missing = ba.project_on_gaussian(beam)
    assert missing == pytest.approx(delta, abs=.002)
    assert gaussian.power_w == beam.power_w and gaussian.field is None
    worst = 0.
    for matrix in (bt.free_space(.05), bt.free_space(.3), bt.free_space(.6),
                   bt.train(bt.free_space(.2), bt.thin_lens(.15), bt.free_space(.17)),
                   bt.train(bt.free_space(.3), bt.thin_lens(.3), bt.free_space(.6), bt.thin_lens(.3),
                            bt.free_space(.31))):
        x, y, picture = beam.through(matrix).intensity()
        worst = max(worst, ba.picture_difference(gaussian.through(matrix).intensity(x, y)[2], picture))
    assert .5*missing < worst <= 2*missing
    # Behind an aperture both pictures are normalized to their own power.
    inside = lambda x, y: x**2+y**2 < (.2e-3)**2
    cut = beam.masked(inside)
    x, y = beam.axes_m
    whole = gaussian.intensity(x, y)[2]*inside(x[None], y[:, None])
    picture = cut.intensity()[2]
    passed = cut.power_w/beam.power_w
    error = abs(whole/whole.sum()-picture/picture.sum()).sum()
    assert error <= 2*missing/math.sqrt(passed)


def test_the_gaussian_is_taken_only_when_the_request_allows_it():
    beam = phase_plate(.03)
    screen = ba.Request(ba.PICTURE, .05)
    assert ba.simplest(beam, screen)[0].field is None
    assert ba.simplest(beam, screen, transmission=1e-3)[0] is beam
    assert ba.simplest(beam, screen, spent=.045)[0] is beam
    assert ba.simplest(beam, ba.Request(ba.PICTURE, .005))[0] is beam
    assert ba.simplest(beam, ba.Request(ba.LEAKAGE, .5)) == (beam, 0.)
    exact = bt.Beam(bt.Frame.from_radius(W, LAM), 1.).sampled()
    kept, share = ba.simplest(exact, ba.Request(ba.PICTURE, 1e-5))
    assert kept.field is None and share < 1e-5
    record = ba.Record("field", "none", .05, .04, ba.MET)
    assert ba.with_projection(record, screen, .005).status == ba.MET
    assert ba.with_projection(record, screen, .02).status == ba.NOT_MET


def test_light_far_outside_has_its_own_relative_error():
    # A share of 1e-6 cannot be judged by the picture error of the whole beam.
    beam = phase_plate(5., 512)
    gaussian, delta = ba.project_on_gaussian(beam)
    far = bt.free_space(.3048)
    place = (1.778e-3, 0., .5e-3)
    field, fitted = (b.through(far).power_in_circle(*place) for b in (beam, gaussian))
    assert field > 1e-7 > 1e3*fitted
    # The whole picture is off by half at most, this share by many orders.
    assert delta < .6


def test_equal_inputs_give_equal_bits_at_any_speed(monkeypatch):
    first, facts = solve(1., .05)
    run = cell_run(1.)

    def slow(**values):
        time.sleep(.01)
        return run(**values)

    monkeypatch.setattr(time, "perf_counter", lambda: 0.)
    second, again = ba.controlled(slow, lambda a, b: dict(beam=ba.field_difference(a, b)), levels(),
                                  tolerance=.05, factor=2.)
    assert np.array_equal(first, second) and facts == again


def test_no_function_takes_a_method_and_no_result_lacks_a_record():
    for module in (ba, bt):
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if function.__module__ != module.__name__:
                continue
            assert not {"method", "mode", "solver", "backend", "propagator"} & set(
                inspect.signature(function).parameters), name
    with pytest.raises(TypeError, match="Record"):
        ba.Checked(1., None)
    with pytest.raises(ValueError, match="observable"):
        ba.Request("spatial")
    with pytest.raises(ValueError, match="tolerance"):
        ba.Request(ba.PICTURE, 0.)
    record = ba.Record("field", "none", .05, math.inf, ba.NOT_MET, parts=dict(steps=(math.inf, 1.)))
    data = record.as_dict()
    assert data["bound"] is None and data["model_error"] == ba.MODEL_NOT_ASSESSED
