"""Rungs 0 and 1 of the medium ladder and the way behind the cell (RT05; C08, C14, C21).

Acceptance criteria of sabes-profiler-field-route-transport (BP3),
sabes-profiler-in-cell-planes (BP4), single-beam-camera-plane-refinement (BP5) and
sabes-spm-self-lensing-derivation-and-integration are named at their tests.
"""
import math

import numpy as np
import pytest

from gabes import beam_accuracy as ba
from gabes import beam_medium as bm
from gabes import beam_transport as bt
from gabes import paraxial
from gabes import single_beam_profile as profile
from gabes.beam import peak_intensity
from gabes.nonlinear_response import ComplexSusceptibilityTable
from gabes.optical_frequency import RbOpticalFrequency
from sabes import beam_route
from sabes.beamline import build_source_chain
from sabes.detection import DetectionSettings
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT as TABLE

POWER, RADIUS, LENGTH = 5.02654824574367e-3, .4e-3, .05
LAM = 794.979e-9


@pytest.fixture(scope="module")
def blue():
    """The registered Rb87 D1 blue benchmark (docs/beam_self_action.md)."""
    settings = profile.AtomicSettings(
        RbOpticalFrequency.from_detuning("Rb87", "D1", 1500e6, reference="upper_ground_centroid"),
        rb85_fraction=0., temp_c=100., ground_relaxation_hz=5e5)
    return profile.build_response_table(settings, 4*peak_intensity(POWER, RADIUS),
                                        cell_length_m=LENGTH)


@pytest.fixture(scope="module")
def pump(blue):
    return bt.Beam(bt.Frame.from_radius(RADIUS, blue["settings"].frequency.wavelength_m), POWER)


def saturable(scale=2e-5, absorb=2e-6, ceiling=1e6):
    axis = np.r_[0., np.geomspace(1e-4, 1., 56)]*ceiling
    f = axis/1e5
    return bm.OneBeamIndex(ComplexSusceptibilityTable(
        axis, scale*(1-1/(1+4*f))+1j*absorb/(1+4*f)), "test medium")


def test_benchmark_radius_through_the_ladder_and_the_old_route(blue, pump):
    """BP5: a bound for the camera plane itself. BP3: the field is not reduced to a radius."""
    old = profile.propagate_cell(blue, power_w=POWER, radius_m=RADIUS, cell_length_m=LENGTH,
                                 half_width_m=2.4e-3, refine=False)
    camera = profile.profile_at_distance(old, .5)["paths"]["full"]
    assert camera.radius_m[-1] == pytest.approx(.431914404e-3, rel=1e-5)
    carried = bt.Beam.from_sampled(old["paths"]["full"].final_field, old["grid"],
                                   old["wavelength_m"]).through(bt.free_space(.5))
    assert carried.moments()["radius_x_m"] == pytest.approx(camera.radius_m[-1], rel=1e-7)
    x, y, picture = carried.intensity()
    middle = np.argmin(abs(y))
    cut = np.interp(x, camera.x_m, camera.centerline_intensity_w_m2[-1])
    assert abs(picture[middle]-cut).max() < 2e-3*cut.max()

    result = bm.through_cell(dict(pump=pump), bm.OneBeamIndex.from_response(blue), LENGTH,
                             ba.Request(ba.PICTURE, .01, "camera 500 mm"))
    seen = result.value.beams["pump"].through(bt.free_space(.5))
    assert result.record.status == ba.MET and result.record.representation == "field"
    assert result.record.model_error == ba.MODEL_NOT_ASSESSED
    assert seen.moments()["radius_x_m"] == pytest.approx(camera.radius_m[-1], rel=result.record.bound)
    assert seen.power_w == pytest.approx(camera.power_w[-1], rel=result.record.bound)
    assert math.isfinite(result.record.bound) and "rung 1" in result.record.medium


def test_the_pump_alone_equals_the_paraxial_core(blue, pump):
    medium = bm.OneBeamIndex.from_response(blue)
    grid = paraxial.ParaxialGrid.square(1.6e-3, 128)
    start = paraxial.gaussian_field(grid, POWER, RADIUS, pump.frame.wavelength_m)
    core = paraxial.propagate(start, grid, wavelength_m=pump.frame.wavelength_m, length_m=LENGTH,
                              steps=16, susceptibility=blue["refined_table"])
    raw = medium.propagate(dict(pump=pump), LENGTH, steps=16, samples=128,
                           knots=medium.knots[1], half_width_m=1.6e-3)
    assert ba.field_difference(raw.fields["pump"], core.final_field) < 1e-13


def test_planes_inside_the_cell_agree_with_a_full_run(blue, pump, monkeypatch):
    """BP4: any plane from stored fields, light only, and never backwards."""
    medium = bm.OneBeamIndex.from_response(blue)
    result = bm.through_cell(dict(pump=pump), medium, LENGTH)
    from gabes import nonlinear_response

    monkeypatch.setattr(nonlinear_response, "solve_rb_mean",
                        lambda *a, **k: pytest.fail("an atomic solve for a plane in the cell"))
    bound = result.record.bound
    for z in np.linspace(0., LENGTH, 11)[1:]-LENGTH/300:
        seen = result.value.inside(z)["pump"]
        grid = paraxial.ParaxialGrid.square(4*RADIUS, 256)
        full = paraxial.propagate(pump.on_grid(grid), grid, wavelength_m=pump.frame.wavelength_m,
                                  length_m=z, steps=64, susceptibility=blue["refined_table"])
        assert seen.moments()["radius_x_m"] == pytest.approx(full.radius_m[-1], rel=max(bound, 1e-3))
        assert seen.power_w == pytest.approx(full.power_w[-1], rel=max(bound, 1e-3))
    ends = result.value.inside(0.)["pump"].moments(), result.value.inside(LENGTH)["pump"].moments()
    assert ends[0]["radius_x_m"] == pytest.approx(RADIUS, rel=1e-6)
    assert ends[1] == pytest.approx(result.value.beams["pump"].moments(), rel=1e-9, abs=1e-12)
    with pytest.raises(ValueError, match="outside the cell"):
        result.value.inside(LENGTH*1.01)


def test_no_atoms_returns_the_frame_alone():
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM, -.7), .6)
    seed = bt.Beam(bt.Frame.from_radius(.3e-3, LAM), 8e-6)
    result = bm.through_cell(dict(pump=beam, seed=seed), None, .0125)
    for name, source in (("pump", beam), ("seed", seed)):
        out = result.value.beams[name]
        assert out.field is None
        assert out.frame.q_x == source.frame.through(bt.free_space(.0125))[0].q_x
    assert result.record.status == ba.MET and result.record.bound == 0.
    assert result.value.inside(.005)["pump"].frame.q_x == beam.through(bt.free_space(.005)).frame.q_x
    # Atoms that do nothing give the same beam, and the field is dropped again.
    empty = bm.OneBeamIndex(ComplexSusceptibilityTable(np.linspace(0., 1e9, 9), np.zeros(9)), "empty")
    result = bm.through_cell(dict(pump=beam), empty, .0125)
    out = result.value.beams["pump"]
    assert result.record.representation == "Gaussian" and out.field is None
    want = beam.through(bt.free_space(.0125))
    assert out.frame.radius_m == pytest.approx(want.frame.radius_m, rel=1e-6)
    assert out.frame.inverse_curvature_per_m == pytest.approx(want.frame.inverse_curvature_per_m, rel=1e-4)


def test_lens_of_a_thin_medium_has_the_derived_size_and_sign():
    """sabes-spm-self-lensing: phase, sign and lens against the closed form."""
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM), 1e-2)
    top = beam.intensity()[2].max()
    k, length = 2*np.pi/LAM, 1e-4
    for sign in (1., -1.):
        n2 = sign*.2/(.5*k*length*top)          # a phase of 0.2 rad on the axis
        table = ComplexSusceptibilityTable(np.linspace(0., 1.1*top, 5), n2*np.linspace(0., 1.1*top, 5)+0j)
        raw = bm.OneBeamIndex(table, "kerr").propagate(dict(b=beam), length, steps=1, samples=256,
                                                       knots=5, half_width_m=2.4e-3)
        m2, q = bt.quality_and_q(raw.fields["b"], raw.grid, LAM)
        assert -(1/q).real == pytest.approx(sign*.2/(k*.5e-3**2), rel=2e-3)
        assert m2**2 == pytest.approx(1+7/36*.2**2, rel=1e-4)
        far = bt.Beam.from_sampled(raw.fields["b"], raw.grid, LAM).through(bt.free_space(.5))
        plain = beam.through(bt.free_space(.5)).moments()["radius_x_m"]
        assert (far.moments()["radius_x_m"] < plain) is (sign > 0)


def test_nothing_acts_twice():
    """BP3 and sabes-spm: a phase in the field or a counted loss cannot be applied again."""
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM), .1)
    out = bm.through_cell(dict(pump=beam), saturable(), .0125).value.beams["pump"]
    assert out.applied == ("cell: test medium",)
    with pytest.raises(ValueError, match="already acted"):
        out.behind("cell: test medium", bt.thin_lens(.4))
    once = out.behind("lens", bt.thin_lens(.4), transmission=.9)
    assert once.power_w == pytest.approx(.9*out.power_w, rel=1e-14)
    assert bt._total(once.field, once.extent) == pytest.approx(once.power_w, rel=1e-12)
    with pytest.raises(ValueError, match="already acted"):
        once.behind("lens", bt.thin_lens(.4))
    with pytest.raises(ValueError, match="transmission"):
        out.behind("gain", transmission=1.1)


def test_the_way_behind_the_cell_uses_every_optic_once():
    """BP3: distances, lens and losses of the drawn route, for a field and for a Gaussian."""
    chain, detection = build_source_chain(), DetectionSettings()
    nominal, half = TABLE.legacy_probe_layout, .0125/2
    seed = bt.Beam(bt.Frame.from_mode(chain.seed.mode.propagated(half)), 1e-4)
    stations = beam_route.stations_behind_cell(nominal, "seed", chain, detection)
    assert [s.optic for s in stations] == ["pbs_out", "dm_probe", "iris_probe", "lens_probe", "bpd"]
    lost = math.prod(s.transmission for s in stations[:-1])
    assert lost < 1.
    for beam in (seed, seed.sampled()):
        end = beam_route.carry(beam, stations, "lens_probe", "bpd")
        focus = next(f for f in beam_route.twin_route(nominal, "probe", chain).foci())
        assert end.moments()["radius_x_m"] == pytest.approx(focus.radius_m, rel=1e-9)
        assert end.power_w == pytest.approx(1e-4*lost, rel=1e-12)
        assert len(set(end.applied)) == len(end.applied) == 2*len(stations)-1
        early = beam_route.carry(beam, stations, "pbs_out", "dm_probe", .5)
        assert early.power_w == pytest.approx(1e-4*stations[0].transmission)
    assert len(beam_route.stations_behind_cell(nominal, "pump", chain)) == 1
    with pytest.raises(KeyError):
        beam_route.carry(seed, stations, "pbs_out", "dm_conj")


def test_the_shown_drawing_sets_the_distance_of_a_plane():
    """The folded table has its own lengths up to the D-mirrors; behind them the nominal ones."""
    chain = build_source_chain()
    for beam, mirror in (("probe", "dm_probe"), ("conjugate", "dm_conj")):
        stations = beam_route.stations_behind_cell(TABLE, beam, chain)
        for station in stations[:2]:
            drawn = next(link for link in TABLE.links if link.beam == beam
                         and (link.a, link.b) == (station.link.a, station.link.b))
            assert station.link is drawn and station.length_m == drawn.path_m
        assert stations[0].link.a == "cell_exit" and stations[1].optic == mirror
        assert "nominal" in stations[-1].scope


def test_a_light_outside_the_beam_has_its_own_estimate():
    """C28: the share in a far circle, with the window as a further knob."""
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM), .1)
    medium = saturable(scale=2e-4)

    def spill(beams):
        far = beams["pump"].through(bt.free_space(.3))
        return dict(pump=far.power_in_circle(1.6e-3, 0., .4e-3)/far.power_w)

    with pytest.raises(ValueError, match="C28"):
        bm.through_cell(dict(pump=beam), medium, .0125, ba.Request(ba.LEAKAGE, .2))
    result = bm.through_cell(dict(pump=beam), medium, .0125, ba.Request(ba.LEAKAGE, .2), measure=spill)
    assert result.record.representation == "field" and "window" in result.record.levels
    fine = medium.propagate(dict(pump=beam), .0125, steps=64, samples=768, knots=57, half_width_m=6e-3)
    truth = spill(dict(pump=bt.Beam.from_sampled(fine.fields["pump"], fine.grid, LAM)))["pump"]
    assert 1e-9 < truth < 1e-2
    assert abs(spill(result.value.beams)["pump"]/truth-1) <= result.record.bound


def test_inputs_that_the_ladder_refuses():
    beam = bt.Beam(bt.Frame.from_radius(.5e-3, LAM), 1e3)
    with pytest.raises(ValueError, match="larger bound"):
        bm.through_cell(dict(pump=beam), saturable(), .0125)
    weak = bt.Beam(beam.frame, .1)
    with pytest.raises(ValueError, match="three-field"):
        bm.through_cell(dict(pump=weak, seed=weak), saturable(), .0125)
    with pytest.raises(ValueError, match="no light"):
        bm.through_cell(dict(pump=bt.Beam(beam.frame, 0.)), None, .0125)
    quick = bm.through_cell(dict(pump=weak), saturable(), .0125, provisional=True)
    assert quick.record.status == ba.PROVISIONAL and quick.record.bound == math.inf
    assert bm.nested_axis(43, 11)[-1] == 42 and len(bm.nested_axis(57, 15)) == 15
