from dataclasses import replace
import math

import numpy as np
import pytest

from gabes.schemes.fwm.common import W_PROBE, W_PUMP
from sabes.beamline import WAVELENGTH_M, build_source_chain
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT
from sabes.layout.planes import (
    SIDE_AFTER, SIDE_BEFORE, SIDE_CELL_ENTRANCE, SIDE_CELL_EXIT,
    resolve_element_plane, resolve_segment_plane,
)
from sabes.sim_gold_gaussian import trace_sim_gold_gaussian


def _free_space(distance_m):
    return np.array(((1.0, distance_m), (0.0, 1.0)))


def _lens(focal_m):
    return np.array(((1.0, 0.0), (-1.0 / focal_m, 1.0)))


def _transform(q, matrix):
    (a, b), (c, d) = matrix
    return (a * q + b) / (c * q + d)


@pytest.mark.parametrize(
    "arm, waist, f1, d12, entrance_z",
    (("pump", W_PUMP, 0.3, 0.4541, 0.9713), ("probe", W_PROBE, 0.4, 0.5442, 1.2519)),
)
def test_folded_trace_closes_and_matches_independent_abcd(arm, waist, f1, d12, entrance_z):
    trace = trace_sim_gold_gaussian(arm)
    launch, l1_before, l1_after, l2_before, l2_after, entrance, centre = trace.planes
    f2 = 0.15
    assert trace.waist_m == waist
    assert trace.wavelength_m == WAVELENGTH_M
    assert trace.m2 == 1.0
    assert l1_before.z_m == pytest.approx(0.1524)
    assert l2_before.z_m - l1_before.z_m == pytest.approx(d12, abs=1e-4)
    assert entrance.z_m == pytest.approx(entrance_z, abs=1e-4)

    q_centre = 1j * math.pi * waist**2 / WAVELENGTH_M
    q_entrance = q_centre - (centre.z_m - entrance.z_m)
    transfer = (
        _free_space(entrance.z_m - l2_after.z_m) @ _lens(f2)
        @ _free_space(trace.telescope_gap_m) @ _lens(f1) @ _free_space(l1_before.z_m)
    )
    assert launch.mode.q == pytest.approx(_transform(q_entrance, np.linalg.inv(transfer)))
    assert entrance.mode.q == pytest.approx(_transform(launch.mode.q, transfer))
    assert entrance.mode.q == pytest.approx(q_entrance)
    assert trace.entrance_q_error_m < 1e-12
    assert centre.mode.q == pytest.approx(q_centre)
    assert entrance.inverse_curvature_per_m < 0
    assert (centre.z_m - entrance.z_m) == pytest.approx(0.00625, abs=1e-6)

    for before, after, focal in ((l1_before, l1_after, f1), (l2_before, l2_after, f2)):
        assert before.z_m == after.z_m
        assert before.radius_m == pytest.approx(after.radius_m)
        assert before.plane.side == SIDE_BEFORE
        assert after.plane.side == SIDE_AFTER
        assert before.plane.plane_id != after.plane.plane_id
        assert after.inverse_curvature_per_m - before.inverse_curvature_per_m == pytest.approx(
            -1 / focal)


def test_afocal_gap_and_parameter_scenarios_keep_cell_and_modify_launch():
    trace = trace_sim_gold_gaussian(
        "seed", telescope_gap_m=0.55, telescope_gap_uncertainty_m=0.002,
        waist_uncertainty_m=10e-6, m2=1.3,
    )
    assert trace.arm == "probe"
    assert trace.effective_wavelength_m == pytest.approx(1.3 * WAVELENGTH_M)
    nominal = trace_sim_gold_gaussian("probe", m2=1.3)
    assert trace.entrance.z_m == pytest.approx(nominal.entrance.z_m)
    assert trace.entrance.mode.q == pytest.approx(nominal.entrance.mode.q)
    assert trace.launch.mode.q != pytest.approx(nominal.launch.mode.q)

    _, first_before, _, _, second_after, _, _ = trace.planes
    f1, f2 = 0.4, 0.15
    expected_q_after = (f2 / f1)**2 * first_before.mode.q - (f2 / f1) * (f1 + f2)
    assert second_after.mode.q == pytest.approx(expected_q_after)

    cases = dict(trace.sensitivity_cases())
    assert len(cases) == 4
    assert cases["telescope_gap_m −"].telescope_gap_m == pytest.approx(0.548)
    assert cases["telescope_gap_m +"].entrance.mode.q == pytest.approx(trace.entrance.mode.q)
    assert cases["waist_m +"].cell_centre.radius_m == pytest.approx(340e-6)
    assert nominal.waist_uncertainty_m is None
    assert nominal.telescope_gap_uncertainty_m > 0


def test_bp1_selects_plane_side_and_rejects_out_of_route():
    trace = trace_sim_gold_gaussian("probe")
    _, before, after, _, _, entrance, centre = trace.planes
    assert trace.at_plane(before.plane).mode.q == pytest.approx(before.mode.q)
    assert trace.at_plane(after.plane).mode.q == pytest.approx(after.mode.q)
    assert trace.at_plane(entrance.plane) == entrance
    assert trace.at_plane(centre.plane) == centre
    midway = replace(before.plane, s_m=before.plane.s_m / 2, side="interior", element_id=None)
    sample = trace.at_plane(midway)
    assert sample.z_m == pytest.approx(before.z_m - before.plane.s_m / 2)
    assert sample.mode.q == pytest.approx(before.mode.q - before.plane.s_m / 2)
    assert trace.at_plane(replace(before.plane, s_m=before.plane.s_m + 0.001)) is None
    assert trace.at_plane(replace(before.plane, side=SIDE_AFTER)) is None
    assert trace.at_plane(replace(before.plane, branch_id="conjugate")) is None
    assert trace.at_plane(replace(centre.plane, side=SIDE_CELL_EXIT)) is None
    assert trace.at_plane(replace(centre.plane, s_m=0.0125)) is None
    samples = trace.samples(samples_per_segment=3)
    assert samples[0].mode.q == trace.launch.mode.q
    assert samples[-1].mode.q == trace.cell_centre.mode.q
    assert [sample.z_m for sample in samples] == sorted(sample.z_m for sample in samples)


def test_active_canvas_plane_ids_match_diagnostic_physics():
    layout = SIM_GOLD_PHYSICAL_LAYOUT
    chain = build_source_chain()
    trace = trace_sim_gold_gaussian("probe")
    gap = next(link for link in layout.links if (link.a, link.b) == ("seed_l1", "seed_l2"))
    clicked = resolve_segment_plane(layout, gap, chain, fraction=0.5)
    at_lens = resolve_segment_plane(layout, gap, chain, fraction=1.0)
    entrance = resolve_element_plane(
        layout, "cell", chain, side=SIDE_CELL_ENTRANCE, branch="seed")
    assert trace.at_plane(clicked.plane).z_m == pytest.approx(
        trace.planes[2].z_m + 0.5 * trace.telescope_gap_m)
    assert at_lens.plane.plane_id == trace.planes[3].plane.plane_id
    assert trace.at_plane(at_lens.plane).mode.q == pytest.approx(trace.planes[3].mode.q)
    assert entrance.plane.plane_id == trace.entrance.plane.plane_id
    assert trace.at_plane(entrance.plane) == trace.entrance


@pytest.mark.parametrize(
    "params", [{"m2": 0.9}, {"waist_m": float("inf")}, {"telescope_gap_m": 0.0},
               {"waist_uncertainty_m": 0.001}, {"telescope_gap_uncertainty_m": -0.01}],
)
def test_invalid_scenarios(params):
    with pytest.raises(ValueError):
        trace_sim_gold_gaussian("pump", **params)
