"""B7 R18b: the shared q transport driven by the current incident beam and elements."""
import math

import numpy as np
import pytest

from sabes import sim_gold_gaussian as G
from sabes.beamline import (SetupSettings, build_source_chain, incident_collimator_beam,
                            telescope_focals_m)
from sabes.beamstate import GaussianMode


def _abcd(launch_q, trace, f1, f2):
    """Independent ray-matrix solution from the launch to the cell centre."""
    launch, l1b, l1a, l2b, l2a, entrance, centre = trace.planes

    def free(d):
        return np.array(((1.0, d), (0.0, 1.0)))

    def lens(f):
        return np.array(((1.0, 0.0), (-1.0/f, 1.0)))

    m = (free(centre.z_m-l2a.z_m) @ lens(f2) @ free(l2b.z_m-l1a.z_m) @ lens(f1)
         @ free(l1b.z_m-launch.z_m))
    (a, b), (c, d) = m
    return (a*launch_q+b)/(c*launch_q+d)


@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_forward_transport_of_the_fixed_launch_reproduces_the_fixed_trace(arm):
    fixed = G.trace_sim_gold_gaussian(arm)
    live = G.propagate_sim_gold_gaussian(arm, fixed.launch.mode)
    assert [p.plane.plane_id for p in live.planes] == [p.plane.plane_id for p in fixed.planes]
    for a, b in zip(live.planes, fixed.planes):
        assert a.z_m == b.z_m
        assert a.mode.q == pytest.approx(b.mode.q, rel=1e-12, abs=1e-15)
    assert live.waist_provenance == G.LIVE_WAIST_PROVENANCE


@pytest.mark.parametrize("arm,f1_nominal", [("pump", .3), ("seed", .4)])
def test_focal_distance_and_input_changes_move_the_cell_mode_like_abcd(arm, f1_nominal):
    launch = G.trace_sim_gold_gaussian(arm).launch.mode
    base = G.propagate_sim_gold_gaussian(arm, launch)
    lens = G.propagate_sim_gold_gaussian(arm, launch, focal_lengths_m={"l1": .2})
    gap = G.propagate_sim_gold_gaussian(arm, launch, telescope_gap_m=base.telescope_gap_m+.02)
    wider = GaussianMode(waist_m=launch.waist_m*1.1, wavelength_m=launch.wavelength_m,
                         z_m=launch.z_m, m2=launch.m2)
    other = G.propagate_sim_gold_gaussian(arm, wider)
    for trace, f1 in ((base, f1_nominal), (lens, .2), (gap, f1_nominal), (other, f1_nominal)):
        assert trace.cell_centre.mode.q == pytest.approx(
            _abcd(trace.launch.mode.q, trace, f1, .15), rel=1e-10)
    for changed in (lens, gap, other):
        assert not math.isclose(changed.cell_centre.radius_m, base.cell_centre.radius_m,
                                rel_tol=1e-6)


def test_pump_and_seed_are_independent():
    pump = G.trace_sim_gold_gaussian("pump").launch.mode
    seed = G.trace_sim_gold_gaussian("seed").launch.mode
    seed_before = G.propagate_sim_gold_gaussian("seed", seed)
    G.propagate_sim_gold_gaussian("pump", pump, focal_lengths_m={"l1": .2})
    seed_after = G.propagate_sim_gold_gaussian("seed", seed)
    assert [p.mode.q for p in seed_after.planes] == [p.mode.q for p in seed_before.planes]


@pytest.mark.parametrize("arm", ["pump", "seed"])
def test_lens_sides_entrance_and_centre_are_continuous(arm):
    trace = G.propagate_sim_gold_gaussian(arm, G.trace_sim_gold_gaussian(arm).launch.mode,
                                          focal_lengths_m={"l1": .25, "l2": .1})
    launch, l1b, l1a, l2b, l2a, entrance, centre = trace.planes
    for before, after, focal in ((l1b, l1a, .25), (l2b, l2a, .1)):
        assert before.z_m == after.z_m
        assert before.radius_m == pytest.approx(after.radius_m, rel=1e-12)
        assert after.inverse_curvature_per_m-before.inverse_curvature_per_m == \
            pytest.approx(-1/focal, rel=1e-9)
    assert entrance.mode.propagated(centre.z_m-entrance.z_m).q == pytest.approx(centre.mode.q)
    assert trace.entrance_q_error_m < 1e-12
    samples = trace.samples(6)
    assert all(b.z_m >= a.z_m for a, b in zip(samples, samples[1:]))


def test_live_trace_uses_the_chain_collimator_and_the_set_lenses():
    settings = SetupSettings()
    chain = build_source_chain(settings)
    for arm in ("pump", "seed"):
        live = G.live_sim_gold_gaussian(arm, chain, settings)
        assert live.launch.mode.q == incident_collimator_beam(chain, arm).mode.q
        assert telescope_focals_m(settings, arm) == ((.3, .15) if arm == "pump" else (.4, .15))
        assert "collimator" in live.launch_provenance
    changed = SetupSettings(pump_telescope_f1_mm=200.0)
    moved = G.live_sim_gold_gaussian("pump", build_source_chain(changed), changed)
    assert moved.cell_centre.radius_m != pytest.approx(
        G.live_sim_gold_gaussian("pump", chain, settings).cell_centre.radius_m)
    with pytest.raises(ValueError):
        telescope_focals_m(settings, "probe")
    with pytest.raises(TypeError):
        G.propagate_sim_gold_gaussian("pump", object())
    with pytest.raises(ValueError, match="nonzero"):
        G.propagate_sim_gold_gaussian("pump", chain.pump.mode, focal_lengths_m={"l1": 0.0})
