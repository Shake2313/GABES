"""Rung 2: pump, probe and conjugate with the local 24-level response (RT06).

Constraints C13, C15, C17 to C20, C22, C23, C25 and C29 of docs/sabes_beam/design.md,
and the limits that gabes/fwm_pump_propagation.py was tested against.

``sim_113_knots.json`` is the atomic table of the public Sim settings (the defaults of
the seeded FWM scheme) with twice the knots of the program, so its odd knots are a
reference that the program never sees. One test solves atoms again and compares.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from gabes import beam_accuracy as ba
from gabes import beam_medium as bm
from gabes import beam_transport as bt
from gabes import fwm_chi_gain
from gabes import fwm_local_response as lr
from gabes import fwm_zeeman_gain as engine
from gabes import fwm_zeeman_noise, fwm_zeeman_response
from gabes.beam import peak_intensity
from gabes.nonlinear_response import ComplexSusceptibilityTable
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.schemes import fwm

STORED = json.loads((Path(__file__).parent/"fixtures/fwm_local_response/sim_113_knots.json").read_text())
LENGTH, ANGLE = .0125, math.radians(.32)
POWER, SEED = .6, 8e-6
W_PUMP, W_SEED = 530e-6, 330e-6
CAMERA = .3048
FLAT = np.inf
LAM_OLD, W0 = 795e-9, 500e-6


def table(density=1., finest=113):
    full = lr.AtomTable.from_dict(STORED)
    step = (full.finest-1)//(finest-1)
    values = {i//step: density*row for i, row in full.values.items() if i % step == 0}

    def solve(_):
        pytest.fail("an atomic solve that is not needed")
    return lr.AtomTable(full.key, full.top_w_m2, full.wavenumbers, solve, values, finest=finest)


def medium(density=1., finest=57):
    return lr.LocalResponse(table(density, finest))


def beams(response, *, seed=SEED, bend=FLAT, pump=POWER, angle=ANGLE):
    return lr.crossed_beams(response.table, (pump, W_PUMP, bend), (seed, W_SEED, FLAT), angle, LENGTH)


def gains(raw, seed=SEED):
    return np.array([(abs(raw.fields[name])**2).sum()*raw.grid.pixel_area_m2/seed
                     for name in ("probe", "conjugate")])


def difference(a, b):
    return max(ba.field_difference(a.fields[name], b.fields[name]) for name in b.fields)


@pytest.fixture(scope="module")
def raw_sim():
    return engine.context_from_params(fwm.FWMScheme().defaults())


@pytest.fixture(scope="module")
def screen():
    response = medium()
    return bm.through_cell(beams(response), response, LENGTH)


# ---- atoms ----
def test_the_stored_table_is_the_engine_of_today(raw_sim):
    delta = fwm.FWMScheme().defaults()["tpd"]
    fresh = lr.atom_table(raw_sim, delta, finest=113)
    stored = table()
    assert fresh.key == stored.key and fresh.top_w_m2 == pytest.approx(stored.top_w_m2, rel=1e-12)
    assert fresh.wavenumbers == pytest.approx(stored.wavenumbers, rel=1e-13)
    for index in (0, 57, 96, 101, 112):
        chi, drift = fresh.solve(float(fresh.axis_w_m2[index]))
        assert np.r_[chi, drift.ravel()] == pytest.approx(stored.values[index], rel=1e-8)


def test_knots_are_nested_and_solved_once():
    asked = []

    def solve(intensity):
        asked.append(intensity)
        return 1e-5+0j, np.zeros((2, 2))
    source = lr.AtomTable("{}", 1e6, (1., 1., 1.), solve)
    axis, rows = source.level(29)
    assert len(axis) == len(asked) == 29 and rows.shape == (29, 5)
    fine, _ = source.level(57)
    assert len(asked) == source.solves == 57 and np.isin(axis, fine).all()
    source.level(15)
    assert len(asked) == 57


def test_table_error_is_seen_by_the_nested_knots():
    """C17: the ring needs knots, and the estimate covers knots that were never used."""
    truth, response = medium(finest=113), medium()
    setting = dict(steps=4, samples=128, half_width_m=4*W_PUMP)
    reference = truth.propagate(beams(truth), LENGTH, knots=113, **setting)
    runs = [response.propagate(beams(response), LENGTH, knots=n, **setting) for n in (15, 29, 57)]
    first, second = difference(runs[0], runs[1]), difference(runs[1], runs[2])
    assert second < first/2                     # more knots help
    assert 0. < difference(runs[2], reference) < second


def test_the_key_holds_the_atoms_and_nothing_else(raw_sim):
    """C29: pump radius makes a new table; angle, power, seed and lenses do not."""
    params = fwm.FWMScheme().defaults()

    def key(**change):
        return lr.atoms_key(engine.context_from_params(dict(params, **change)), dict(params, **change)["tpd"])
    same = key()
    assert key(seeded_angle_deg=.40) == same
    assert key(pump_mw=300.) == same
    assert key(probe_waist_um=200.) == same
    assert key(cell_mm=20.) == same
    for change in (dict(pump_waist_um=1060.), dict(temp_c=100.), dict(opd=1.), dict(tpd=4.)):
        assert key(**change) != same, change
    # The angle acts through one number outside the table.
    response = medium()
    turned = response.mismatch_per_m(math.radians(.40))-response.mismatch_per_m(ANGLE)
    assert turned == pytest.approx(138.7, abs=.1)


# ---- plane wave ----
def absorbed_plane_wave(raw, slices=4):
    """Engine gains with the pump that is left at each depth. No table, no beam code."""
    delta, product = [fwm.FWMScheme().defaults()["tpd"]], np.eye(2)
    share, dz = 1., LENGTH/slices
    for _ in range(slices):
        def at(power):
            answer = engine.build_response(dict(raw, input_pump_power_W=power), delta)
            loss = lr.LocalResponse(table()).table.wavenumbers[0]*(
                answer["zeeman_response_provenance"]["pump_phase"]["pump_chi_imag"])
            return answer["propagation_snapshot"]["drift_per_m"][0], loss
        _, loss = at(POWER*share)
        drift, loss = at(POWER*share*math.exp(-loss*dz/2))
        product, share = expm(drift*dz)@product, share*math.exp(-loss*dz)
    return abs(product[0, 0])**2, abs(product[1, 0])**2


class IndexTimes(lr.LocalResponse):
    """Negative control: the pump index acts ``factor`` times on the twins."""
    factor = 1.

    def at(self, intensity, knots):
        rows = super().at(intensity, knots).copy()
        extra = (self.factor-1.)*.5j*self.table.wavenumbers[0]*rows[..., 0].real
        rows[..., 1] -= extra
        rows[..., 4] += extra
        return rows


def wide(response, ratio):
    """Forty times wider beams at the same intensity and the same reset rate."""
    radius = 40*W_PUMP
    pair = lr.crossed_beams(response.table, (1600*POWER, radius, FLAT), (SEED, ratio*radius, FLAT),
                            ANGLE, LENGTH)
    return gains(response.propagate(pair, LENGTH, steps=8, samples=512, knots=57,
                                    half_width_m=4*radius))


def test_wide_beams_reach_the_plane_wave_of_the_engine(raw_sim):
    """C13, with the pump index exactly once."""
    want = np.array(absorbed_plane_wave(raw_sim))
    assert want == pytest.approx((18.163, 17.427), abs=.02)
    assert medium().plane_wave_gains(beams(medium()), LENGTH) == pytest.approx(want, rel=1e-3)
    gap = [abs(wide(medium(), ratio)/want-1.) for ratio in (.1, .05)]
    assert (gap[1] < 2e-3).all()
    assert (gap[1] < gap[0]/3).all()
    for factor in (2., 0., -1.):
        wrong = IndexTimes(table(finest=57))
        wrong.factor = factor
        assert (wide(wrong, .1) < want/10).all(), factor


def test_a_uniform_response_is_the_undepleted_transfer():
    """Limit of the former pump skeleton: any drift, no pump effect."""
    rng = np.random.default_rng(3)
    drift = (rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))*60.
    k = 2*math.pi/795e-9
    flat = lr.AtomTable("{}", 1e9, (k, k, k), lambda _: (0j, drift))
    response = lr.LocalResponse(flat)
    pair = lr.crossed_beams(flat, (1., 200., FLAT), (1e-9, 100., FLAT), 0., LENGTH)
    raw = response.propagate(pair, LENGTH, steps=3, samples=64, knots=29, half_width_m=500.)
    transfer, _ = fwm_chi_gain.undepleted_transfer(drift[None], LENGTH, np.ones(4))
    want = abs(transfer[0, 0, 0])**2, abs(transfer[0, 1, 0])**2
    assert gains(raw, 1e-9) == pytest.approx(want, rel=1e-10)


# ---- light ----
def test_second_order_in_the_step():
    """C15."""
    response = medium()
    runs = [response.propagate(beams(response), LENGTH, steps=n, samples=128, knots=57,
                               half_width_m=4*W_PUMP) for n in (4, 8, 16, 32)]
    moves = [difference(a, b) for a, b in zip(runs, runs[1:])]
    assert 2.8 < moves[0]/moves[1] < 4.5 and 3.3 < moves[1]/moves[2] < 4.3


@pytest.mark.parametrize("density, tolerance", [(.03, .05), (.35, .05), (1., .05), (.03, .01)])
def test_the_bound_holds_against_a_finer_independent_run(density, tolerance):
    """C18. The reference has twice the points, more steps and the unused knots."""
    response, truth = medium(density), medium(density, finest=113)
    record = bm.through_cell(beams(response), response, LENGTH, ba.Request(ba.PICTURE, tolerance)).record
    assert record.status == ba.MET and record.levels["samples"] <= 256
    mine = response.propagate(beams(response), LENGTH, half_width_m=4*W_PUMP, **record.levels)
    reference = truth.propagate(beams(truth), LENGTH, steps=32, samples=512, knots=113,
                                half_width_m=4*W_PUMP)
    assert 2*difference(mine, reference) <= record.bound <= tolerance


def test_dropping_the_field_costs_less_than_the_record_says():
    """C19 for the pump in a thin vapour."""
    response = medium(.002)
    result = bm.through_cell(beams(response), response, LENGTH)
    assert result.record.representation == "Gaussian for pump"
    simple = result.value.beams["pump"]
    assert simple.field is None and result.value.beams["probe"].field is not None
    raw = response.propagate(beams(response), LENGTH, steps=16, samples=256, knots=57,
                             half_width_m=4*W_PUMP)
    exact = bt.Beam.from_sampled(raw.fields["pump"], raw.grid, simple.frame.wavelength_m)
    far = exact.through(bt.free_space(CAMERA))
    x, y, picture = far.intensity()
    here = bm.ParaxialGrid(x, y)
    other = abs(simple.through(bt.free_space(CAMERA)).on_grid(here))**2
    moved = ba.picture_difference(other/other.sum(), picture/picture.sum())
    assert 0. < moved <= result.record.bound


def test_sim_picture_on_the_screen_and_at_the_camera(screen):
    """Regression at the public Sim settings, and what the record must say."""
    out, record = screen.value.beams, screen.record
    assert record.status == ba.MET and record.bound <= .05
    assert "24-level" in record.medium and "rung 2" in record.medium
    assert record.model_error == ba.MODEL_NOT_ASSESSED
    assert any("weak seed" in note for note in record.notes)
    assert out["probe"].power_w/SEED == pytest.approx(13.877, rel=.01)
    assert out["conjugate"].power_w/SEED == pytest.approx(13.149, rel=.01)
    seen = {name: beam.through(bt.free_space(CAMERA)).moments() for name, beam in out.items()}
    assert seen["pump"]["radius_x_m"] == pytest.approx(.2698e-3, rel=5e-3)
    # The twins leave from the middle of the cell, not from its entrance.
    straight = ANGLE*(LENGTH/2+CAMERA)
    assert seen["probe"]["x_m"] == pytest.approx(straight, rel=5e-3)
    assert seen["conjugate"]["x_m"] == pytest.approx(-straight, rel=1e-2)
    assert abs(seen["pump"]["x_m"]) < 1e-9
    assert screen.value.facts["largest_twin_share"] == pytest.approx(.0012, abs=1e-4)


def test_a_camera_or_a_plane_in_the_cell_solves_no_atoms(screen):
    """C29: the table refuses every solve, so these would fail."""
    for plane in (0., .4*LENGTH, LENGTH):
        inside = screen.value.inside(plane)
        assert set(inside) >= {"pump", "probe"}
    assert "conjugate" not in screen.value.inside(0.)
    first = screen.value.inside(LENGTH)["probe"].power_w
    assert first == pytest.approx(screen.value.beams["probe"].power_w, rel=1e-9)
    for distance in (.1, .5):
        screen.value.beams["probe"].through(bt.thin_lens(.2)).through(bt.free_space(distance))


def test_same_inputs_same_bits():
    """C20."""
    results = []
    for _ in range(2):
        response = medium()
        results.append(bm.through_cell(beams(response), response, LENGTH))
    assert results[0].record == results[1].record
    for name, beam in results[0].value.beams.items():
        other = results[1].value.beams[name]
        assert beam.power_w == other.power_w
        assert beam.field is None and other.field is None or np.array_equal(beam.field, other.field)


@pytest.mark.parametrize("bend, gain, radius", [(-.5, 14.29, .219e-3), (.5, 13.60, .571e-3)])
def test_curvature_of_the_pump_is_an_input(bend, gain, radius):
    """C23."""
    response = medium()
    raw = response.propagate(beams(response, bend=bend), LENGTH, steps=16, samples=256, knots=57,
                             half_width_m=4*W_PUMP)
    assert gains(raw)[0] == pytest.approx(gain, rel=3e-3)
    pump = bt.Beam.from_sampled(raw.fields["pump"], raw.grid, 2*math.pi/response.table.wavenumbers[0])
    assert pump.through(bt.free_space(CAMERA)).moments()["radius_x_m"] == pytest.approx(radius, rel=5e-3)


# ---- limits ----
def test_a_strong_seed_is_refused_with_the_share_and_the_place():
    """C22: the share is local; it grows with the seed until the result is refused."""
    response = medium()
    setting = dict(steps=4, samples=128, knots=57, half_width_m=4*W_PUMP)
    weak = [response.propagate(beams(response, seed=power), LENGTH, **setting).facts for power in (4e-6, 8e-6)]
    assert weak[1]["largest_twin_share"] == pytest.approx(2*weak[0]["largest_twin_share"], rel=1e-9)
    with pytest.raises(lr.StrongTwins) as refused:
        response.propagate(beams(response, seed=1e-3), LENGTH, **setting)
    assert refused.value.share > lr.TWIN_LIMIT and refused.value.radius_m < 4*W_PUMP
    assert "limit 5 %" in str(refused.value)
    with pytest.raises(lr.StrongTwins):
        bm.through_cell(beams(response, seed=1e-3), response, LENGTH)


def test_the_share_is_judged_where_the_pump_is_weak():
    """C22, off-axis ring: the twins may win in the wing while the whole beam looks safe."""
    grid = bm.ParaxialGrid.square(2e-3, 128)
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    r = np.hypot(x, y)
    pump = np.exp(-(r/.5e-3)**2)
    ring = .02*np.exp(-((r-1e-3)/.1e-3)**2)
    assert 2*(ring**2).sum() < 2e-3*(pump**2).sum()
    with pytest.raises(lr.StrongTwins) as refused:
        lr.LocalResponse._twin_share({"pump": pump, "conjugate": ring}, grid)
    assert refused.value.radius_m > .9e-3


def test_red_detuned_condition_of_kim_2018():
    """C22 at the published settings of Kim 2018, Fig. 3(a): 10 mW seed is refused, 8 uW is not."""
    kim = dict(opd=-1.05, tpd=-16., temp_c=89., seeded_angle_deg=.45, pump_mw=1000.,
               pump_waist_um=950., probe_waist_um=300., cell_mm=12.)
    response = lr.LocalResponse.from_params(dict(fwm.FWMScheme().defaults(), **kim))

    def run(seed):
        pair = lr.crossed_beams(response.table, (1., 950e-6, FLAT), (seed, 300e-6, FLAT),
                                math.radians(.45), .012)
        return response.propagate(pair, .012, steps=4, samples=128, knots=29, half_width_m=3.8e-3)
    assert run(8e-6).facts["largest_twin_share"] < 1e-4
    with pytest.raises(lr.StrongTwins):
        run(10e-3)


def test_the_medium_refuses_what_it_was_not_made_for():
    response = medium()
    with pytest.raises(ValueError, match="higher end"):
        bm.through_cell(beams(response, pump=3*POWER), response, LENGTH)
    with pytest.raises(ValueError, match="wavelength"):
        other = lr.crossed_beams(lr.AtomTable("{}", 1., (8.1e6,)*3, None), (POWER, W_PUMP, FLAT),
                                 (SEED, W_SEED, FLAT), ANGLE, LENGTH)
        bm.through_cell(other, response, LENGTH)
    with pytest.raises(ValueError, match="'pump' and 'seed'"):
        bm.through_cell(dict(probe=beams(response)["seed"]), response, LENGTH)


def test_a_blocked_beam_falls_to_the_lower_rung():
    """One module: the light decides the rung, not the caller."""
    response = medium()
    pair = beams(response)
    alone = bm.through_cell(dict(pump=pair["pump"], seed=None), response, LENGTH)
    both = bm.through_cell(pair, response, LENGTH)
    assert "rung 1" in alone.record.medium and set(alone.value.beams) == {"pump"}
    seen = [result.value.beams["pump"].through(bt.free_space(CAMERA)).moments() for result in (alone, both)]
    limit = alone.record.bound+both.record.bound
    assert seen[0]["radius_x_m"] == pytest.approx(seen[1]["radius_x_m"], rel=limit)
    seed = bm.through_cell(dict(seed=pair["seed"]), response, LENGTH)
    assert "rung 1" in seed.record.medium and set(seed.value.beams) == {"seed"}
    assert seed.value.beams["seed"].power_w <= SEED*(1+1e-9)


def test_size_of_the_crossing_angle_in_the_atoms(raw_sim):
    """C25(c): the model leaves this out; its size at the Sim settings is measured, not assumed."""
    delta = fwm.FWMScheme().defaults()["tpd"]
    prepared = fwm_zeeman_response.prepare_response(**engine.atomic_inputs(raw_sim, 5., 4.), mirror_pump=True)

    def gain(order):
        ports = fwm_zeeman_noise.atomic_port_kernels(
            prepared, 2*math.pi*delta*1e6, AnalysisFrequencyAxis(np.array([0.])),
            temperature_K=raw_sim["temperature_K"], branch=-1, probe_angle_rad=ANGLE, transverse_order=order)
        answer = engine.propagate_response(raw_sim, np.array([delta]), engine.atomic_inputs(raw_sim, 5., 4.),
                                           (ports.chi, ports.mean_pump_state, {}, {}))
        product = expm(answer["propagation_snapshot"]["drift_per_m"][0]*LENGTH)
        return abs(product[0, 0])**2
    assert 0. < abs(gain(8)/gain(1)-1.) < 2e-3


# ---- limits of the former pump skeleton ----
@pytest.mark.parametrize("chi, length, on_axis, power", [
    (lambda f: 0j*f, math.pi*W0**2/LAM_OLD, .5, 1.),
    (lambda f: -2e-5/(1+f)+0j, .05, 1.10622, 1.),
    (lambda f: 2e-5/(1+f)+0j, .05, .90547, 1.),
    (lambda f: 1e-6j+0*f, .0125, .905786, math.exp(-2*math.pi/LAM_OLD*1e-6*.0125)),
], ids=["vacuum", "focuses", "defocuses", "absorbs"])
def test_pump_alone_against_the_retired_radial_solver(chi, length, on_axis, power):
    """The numbers come from the radial Crank-Nicolson solver of the former
    gabes/fwm_pump_propagation.py (1024 rings, 400 steps, window 8 radii)."""
    scale = np.r_[0., np.geomspace(1e-3, 2., 57)]
    peak = peak_intensity(.3, W0)
    index = bm.OneBeamIndex(ComplexSusceptibilityTable(scale*peak, chi(scale)), "test medium")
    pump = bt.Beam(bt.Frame.from_radius(W0, LAM_OLD), .3)
    raw = index.propagate(dict(pump=pump), length, steps=64, samples=256, knots=index.knots[1],
                          half_width_m=8*W0)
    light = abs(raw.fields["pump"])**2
    assert light.max() == pytest.approx(on_axis*peak, rel=1e-4)
    assert light.sum()*raw.grid.pixel_area_m2 == pytest.approx(power*.3, rel=1e-9)
