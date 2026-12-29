"""Light core of the beam module against closed forms (RT02; C02, C03, C05-C07, C09-C11, C27)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from gabes import beam_transport as bt
from gabes import paraxial

LAM = 794.979e-9
K = 2*np.pi/LAM
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT/"references/beam_transport/reference_values.json").read_text(encoding="utf-8"))
ELEMENT = {"free": bt.free_space, "lens": bt.thin_lens}


def phase_plate(phase, waist=.53e-3, samples=256, half=4.5):
    """Gaussian of 1 W behind a thin medium whose phase follows its intensity."""
    grid = paraxial.ParaxialGrid.square(half*waist, samples)
    field = paraxial.gaussian_field(grid, 1., waist, LAM)
    return grid, field*np.exp(1j*phase*np.exp(-2*grid.radius_squared_m2/waist**2))


def lopsided(samples=256, waist=.5e-3, phase=3.):
    grid, field = phase_plate(phase, waist, samples)
    return grid, field*(1+.3*grid.x_m[None]/waist)*np.exp(1j*K*2e-4*grid.y_m[:, None])


@pytest.mark.parametrize("case", REFERENCE["lens_train"])
def test_q_follows_the_ray_matrix_of_a_lens_train(case):
    matrix = bt.train(*(ELEMENT[name](value) for name, value in case["train"]))
    start = bt.Frame.from_radius(case["waist_m"], case["wavelength_m"])
    frame, _ = start.through(matrix)
    assert frame.q_x.real == pytest.approx(case["q_real_m"], rel=1e-12)
    assert frame.q_x.imag == pytest.approx(case["q_imag_m"], rel=1e-11)
    assert frame.radius_m == pytest.approx(case["radius_m"], rel=1e-12)
    # The same numbers element by element, and no element gains more than its share.
    step, total = start, 0.
    for name, value in case["train"]:
        step, (angle, _) = step.through(ELEMENT[name](value))
        total += angle
        assert (angle == 0.) if name == "lens" else (0. < angle < np.pi)
    assert step.q_x == pytest.approx(frame.q_x, rel=1e-11)
    _, (direct, _) = start.through(matrix)
    assert math.remainder(total-direct, 2*np.pi) == pytest.approx(0., abs=1e-9)


@pytest.mark.parametrize("case", REFERENCE["focus"])
def test_focus_is_minus_re_q_and_tends_to_the_geometric_focus(case):
    start = bt.Frame.from_radius(case["waist_at_lens_m"], LAM)
    focused, _ = start.through(bt.thin_lens(case["focal_m"]))
    assert focused.distance_to_waist_m == pytest.approx(case["gaussian_m"], rel=1e-12)
    assert focused.waist_radius_m == pytest.approx(case["focus_radius_m"], rel=1e-12)
    ratio = case["focal_m"]/start.rayleigh_m[0]
    assert focused.distance_to_waist_m[0] == pytest.approx(case["focal_m"]/(1+ratio**2), rel=1e-12)
    wide, _ = bt.Frame.from_radius(.03, LAM).through(bt.thin_lens(case["focal_m"]))
    assert wide.distance_to_waist_m == pytest.approx(case["geometric_m"], rel=1e-6)


def test_a_gaussian_carried_as_a_field_agrees_with_q():
    rng = np.random.default_rng(1)
    beam = bt.Beam(bt.Frame.from_radius(.53e-3, LAM, .8), .25)
    field = beam.sampled()
    for _ in range(4):
        matrix = bt.train(bt.free_space(rng.uniform(.05, .6)), bt.thin_lens(rng.uniform(.15, .5)))
        beam, field = beam.through(matrix), field.through(matrix)
        got, want = field.moments(), beam.moments()
        assert got["radius_x_m"] == pytest.approx(want["radius_x_m"], rel=1e-12)
        assert bt._total(field.field, field.extent) == pytest.approx(.25, rel=1e-13)
        x, y, picture = field.intensity()
        assert np.allclose(picture, beam.intensity(x, y)[2], rtol=0, atol=1e-10*picture.max())
    assert beam.representation == "Gaussian" and field.representation == "field"


def test_two_axes_are_two_independent_one_axis_beams():
    grid = paraxial.ParaxialGrid(*(np.linspace(-h, h, n, endpoint=False)
                                   for h, n in ((2e-3, 256), (3e-3, 128))))
    x, y = grid.x_m, grid.y_m
    parts = (np.exp(-(x/.4e-3)**2+2j*np.exp(-2*(x/.4e-3)**2)-.5j*K*x**2/.7),
             np.exp(-(y/.7e-3)**2+1j*np.exp(-2*(y/.7e-3)**2)+.5j*K*y**2/1.9))
    beam = bt.Beam.from_sampled(parts[1][:, None]*parts[0][None], grid, LAM)
    assert beam.frame.radius_m[0] != pytest.approx(beam.frame.radius_m[1], rel=.1)
    mx = bt.train(bt.free_space(.1), bt.thin_lens(.25), bt.free_space(.2))
    my = bt.train(bt.free_space(.1), bt.thin_lens(.5), bt.free_space(.2))
    out = beam.through(mx, my, edge_limit=None)
    for axis, matrix in (("x", mx), ("y", my)):
        keep, drop = (0, 1) if axis == "x" else (1, 0)
        one = np.sum(abs(out.field)**2, axis=keep)
        # The same axis with a different partner must give the same marginal.
        other = [parts[0], parts[1]]
        other[drop] = np.exp(-((y if drop else x)/.5e-3)**2)
        lone = bt.Beam.from_sampled(other[1][:, None]*other[0][None], grid, LAM).through(
            matrix, matrix, edge_limit=None)
        two = np.sum(abs(lone.field)**2, axis=keep)
        assert np.allclose(one/one.sum(), two/two.sum(), rtol=0, atol=1e-12*(two/two.sum()).max())
    fx, _ = beam.frame.through(mx)
    fy, _ = beam.frame.through(my)
    assert out.frame.q_x == pytest.approx(fx.q_x, rel=1e-12)
    assert out.frame.q_y == pytest.approx(fy.q_y, rel=1e-12)


def test_image_and_near_image_planes_are_regular_and_turn_the_picture_over():
    grid, field = lopsided()
    beam = bt.Beam.from_sampled(field, grid, LAM)
    start = beam.moments()
    assert abs(start["x_m"]) > 1e-5
    f = .3
    turned = bt._reflect(bt._reflect(abs(beam.field)**2, 0), 1)
    for miss in (0., 1e-6, 1e-4, 1e-2):
        image = beam.through(bt.train(bt.free_space(f), bt.thin_lens(f), bt.free_space(2*f),
                                      bt.thin_lens(f), bt.free_space(f+miss)))
        direct = beam.through(bt.free_space(miss))
        want = bt._reflect(bt._reflect(abs(direct.field)**2, 0), 1)
        assert abs(abs(image.field)**2-want).sum()/want.sum() < 1e-12
        assert image.moments()["x_m"] == pytest.approx(-direct.moments()["x_m"], rel=1e-9)
        if miss == 0.:
            assert np.allclose(abs(image.field)**2, turned, rtol=0, atol=1e-13*turned.max())
    # Magnification -2 and the exact focal plane (A = 0) pass through the same step.
    enlarged = beam.through(bt.train(bt.free_space(.3), bt.thin_lens(.2), bt.free_space(.6)))
    assert enlarged.moments()["x_m"] == pytest.approx(-2*start["x_m"], rel=1e-9)
    assert enlarged.moments()["radius_x_m"] == pytest.approx(2*start["radius_x_m"], rel=1e-9)
    focus = beam.through(bt.train(bt.thin_lens(f), bt.free_space(f)))
    assert focus.moments()["y_m"] == pytest.approx(f*2e-4, rel=1e-6)


def test_the_centre_follows_the_ray_law_and_the_ray_carries_an_offset():
    grid, field = lopsided()
    beam = bt.Beam.from_sampled(field, grid, LAM, ray=(1e-3, -3e-3, 0., 1e-3))
    slope = np.fft.ifft2(1j*2*np.pi*np.fft.fftfreq(256, grid.x_m[1]-grid.x_m[0])*np.fft.fft2(field))
    share = abs(field)**2
    x0 = (share@grid.x_m).sum()/share.sum()
    t0 = (field.conj()*slope).imag.sum()/share.sum()/K
    for z in (.25, .2747, .3, .35, .6):
        matrix = bt.train(bt.thin_lens(.3), bt.free_space(z))
        (a, b), _ = matrix
        out = beam.through(matrix)
        assert out.moments()["x_m"] == pytest.approx(a*(1e-3+x0)+b*(-3e-3+t0), abs=1e-9)
        assert out.moments()["y_m"] == pytest.approx(b*(1e-3+2e-4), abs=1e-9)


@pytest.mark.parametrize("distance", [.05, .3048, .9])
def test_one_step_equals_a_wide_fixed_grid(distance):
    grid, field = phase_plate(5., samples=128, half=4.)
    wide = paraxial.ParaxialGrid.square(8*4*.53e-3, 1024)
    big = np.zeros(wide.shape, complex)
    big[448:576, 448:576] = field
    path = paraxial.propagate(big, wide, wavelength_m=LAM, length_m=distance, steps=1,
                              boundary_tolerance=None)
    beam = bt.Beam.from_sampled(field, grid, LAM).through(bt.free_space(distance))
    assert beam.moments()["radius_x_m"] == pytest.approx(path.radius_m[-1], rel=1e-5)
    x, y, picture = beam.intensity()
    row = np.interp(x, wide.x_m, abs(path.final_field[512])**2)
    middle = np.argmin(abs(y))
    keep = abs(x) < .4e-3
    assert np.allclose(picture[middle][keep], row[keep], rtol=0, atol=.01*row.max())


def test_exact_sum_of_gaussians_behind_a_phase_plate():
    # Expansion of exp(i phi exp(-2 r^2/w^2)) in Gaussians, each propagated by q alone.
    waist, phase, z = .53e-3, 3., .3048
    grid, field = phase_plate(phase, waist, half=5.)
    beam = bt.Beam.from_sampled(field, grid, LAM).through(bt.free_space(z))
    x, y, picture = beam.intensity()
    r2 = x[None]**2+y[:, None]**2
    total = 0.
    for m in range(40):
        q = 1/(1j*LAM*(1+2*m)/(np.pi*waist**2))
        total = total+(1j*phase)**m/math.factorial(m)*q/(q+z)*np.exp(.5j*K*r2/(q+z))
    exact = 2/(np.pi*waist**2)*abs(total)**2
    assert abs(picture-exact).sum()/exact.sum() < 1e-9


@pytest.mark.parametrize("case", REFERENCE["phase_m2"])
def test_beam_quality_and_lens_of_a_self_made_phase(case):
    phase, waist = case["phase_rad"], .53e-3
    grid, field = phase_plate(phase, waist, samples=512)
    m2, q = bt.quality_and_q(field, grid, LAM)
    assert m2 == pytest.approx(case["m2"], rel=1e-9)
    assert m2**4 == pytest.approx((1+7/36*phase**2)**2, rel=1e-9)
    # The lens of the whole beam is a quarter of the lens on the axis (C11).
    whole, axis = -(1/q).real, 4*phase/(K*waist**2)
    assert whole/axis == pytest.approx(case["moment_lens_over_axis_lens"], rel=1e-9)


def test_the_window_grows_until_the_light_stays_inside(monkeypatch):
    grid, field = lopsided(phase=3.)
    small = bt.Beam.from_sampled(field, grid, LAM)
    keep = slice(64, 192)
    tight = bt.Beam(small.frame, 1., field=small.field[keep, keep],
                    extent=tuple(half/2 for half in small.extent))
    matrix = bt.train(bt.thin_lens(.3), bt.free_space(.3))
    loose = tight.through(matrix, edge_limit=None)
    assert bt._edge_share(loose.field, loose.extent) > bt.EDGE_LIMIT
    grown = tight.through(matrix)
    assert grown.field.shape[0] > tight.field.shape[0]
    assert bt._edge_share(grown.field, grown.extent) <= bt.EDGE_LIMIT
    monkeypatch.setattr(bt, "_MAX_SAMPLES", 128)
    with pytest.raises(ValueError, match="largest size"):
        tight.through(matrix)


def test_power_and_masks():
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM), 2., ray=(1e-3, 0., 0., 0.))
    radius = .4e-3
    share = 1-math.exp(-2*(radius/.5e-3)**2)
    assert beam.power_in_circle(1e-3, 0., radius) == pytest.approx(2*share, rel=3e-3)
    cut = beam.sampled(512).masked(lambda x, y: (x-1e-3)**2+y**2 < radius**2)
    assert cut.power_w == pytest.approx(2*share, rel=5e-3)
    assert beam.masked(lambda x, y: 1.).power_w == pytest.approx(2., rel=1e-12)
    grid, field = phase_plate(1.)
    kept = bt.Beam.from_sampled(field, grid, LAM)
    assert kept.power_w == pytest.approx(1., rel=1e-12)
    assert np.allclose(kept.intensity()[2], abs(field)**2, rtol=1e-12)


def test_invalid_beams_are_refused():
    frame = bt.Frame.from_radius(.5e-3, LAM)
    with pytest.raises(ValueError, match="no phase is invented"):
        bt.Beam(bt.Frame.from_radius(.5e-3, LAM, m2=1.6), 1.).sampled()
    with pytest.raises(ValueError, match="Rayleigh"):
        bt.Frame(1.+0j, 1.+1j, LAM)
    with pytest.raises(ValueError, match="nonzero"):
        bt.thin_lens(0.)
    with pytest.raises(ValueError, match="determinant"):
        frame.through(((2., 0.), (0., 1.)))
    with pytest.raises(ValueError, match="own samples"):
        bt.Beam(frame, 1.).sampled().intensity(np.linspace(0, 1, 9))
    with pytest.raises(ValueError, match="even"):
        bt.Beam(frame, 1., field=np.ones((9, 9)), extent=4.)


def test_number_of_threads_changes_no_bit():
    _, field = lopsided(samples=128)
    phase = np.exp(1j*np.random.default_rng(2).normal(size=field.shape))
    plain = paraxial._diffract(field, phase)
    one, *more = [paraxial._diffract(field, phase, workers=n) for n in (1, 3, 4)]
    assert all(np.array_equal(one, other) for other in more)
    # NumPy and SciPy are two builds of one library and round differently on Windows.
    assert abs(one-plain).max() < 1e-14*abs(plain).max()
