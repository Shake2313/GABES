"""Whole-detector adjoints, randomized positive quadrature and independent units."""
from dataclasses import replace
from itertools import groupby
import math

import numpy as np
import pytest

from gabes import constants
from gabes.fwm_spatial_chords import AxialVelocityMixture, core_velocity_moments, cylinder_lattice_paths
from gabes.fwm_spatial_contracts import comparison_setup
from gabes.fwm_spatial_gain import gain_influence
from gabes.fwm_spatial_gain_sampling import (
    GainProposal, _thin, batch_standard_error, gain_lattice_paths,
)
from gabes.fwm_spatial_global_solve import _cell_group, solve_global
from gabes.fwm_spatial_local import Controls, _Material
from gabes.fwm_spatial_modal_operator import _weak_operator
from gabes.fwm_spatial_modes import propagate_weak, readout
from gabes.paraxial import ParaxialGrid


S = replace(comparison_setup("P", radius_m=.004), entry_f3_fraction=1.)
PROPOSAL = GainProposal(AxialVelocityMixture((-340.,), (90.,), .7), .000215)


def _sample(**changes):
    args = dict(radius_m=.00285, core_radius_m=.0004, slabs=3, n_base=128,
                rotations=8, seed=7, proposal=PROPOSAL, batches=4, candidate_power=11)
    return gain_lattice_paths(S, **dict(args, **changes))


def test_positive_recombination_preserves_the_raw_integrals():
    rng = np.random.default_rng(128)
    x = np.column_stack((np.ones(257), rng.normal(size=(257, 10))))
    ids, mass = _thin(x, 32, rng)
    assert np.all(mass > 0.) and len(np.unique(ids)) == 32
    np.testing.assert_allclose(mass @ x[ids], x.mean(axis=0), atol=1.e-13)


def test_recombination_is_unbiased_off_the_preserved_span():
    # The null direction is (2, -3, 1). Check the expected weight of
    # every point, including the direction outside the two constraints.
    x = np.column_stack((np.ones(3), [-1., 0., 2.]))
    rng = np.random.default_rng(5)
    weights = np.zeros(3)
    for _ in range(1000):
        ids, mass = _thin(x, 2, rng)
        weights[ids] += mass
    np.testing.assert_allclose(weights/1000, 1./3., atol=.04)


def test_sampler_preserves_positive_measure_core_and_axial_ladder():
    rays = _sample()
    assert rays == _sample() and rays != _sample(seed=9)
    assert all(p.weight > 0. for p in rays.paths.bases)
    _cell_group(S, rays)
    def flights(sample):
        return [v for v, _ in groupby(sample.paths.bases, key=lambda p: p.velocity_m_s)]
    assert len(flights(rays)) == 128
    finer = _sample(slabs=7)
    assert flights(rays) == flights(finer)
    assert rays.total_weight == pytest.approx(1., abs=.002)
    sigma = constants.thermal_speed(S.temperature_k, constants.MASS_85RB)
    expected = [1., sigma**2, 2.*sigma**2, math.erf(50./(math.sqrt(2)*sigma)),
                -math.expm1(-5000./sigma**2)]
    moments = core_velocity_moments(rays, .0004)
    np.testing.assert_allclose(list(moments.values()), expected, rtol=.02)
    assert core_velocity_moments(finer, .0004) == pytest.approx(moments, rel=1.e-12)


@pytest.mark.parametrize("kwargs", [
    dict(seed=-1), dict(core_radius_m=.003), dict(n_base=62), dict(n_base=16),
    dict(batches=1), dict(candidate_power=3), dict(rotations=0), dict(proposal=None),
])
def test_invalid_design(kwargs):
    with pytest.raises((ValueError, TypeError)):
        _sample(**kwargs)


def test_floor_required_and_batch_error_uses_weighted_sums():
    with pytest.raises(ValueError):
        replace(PROPOSAL, background=0.)
    with pytest.raises(ValueError):
        replace(PROPOSAL.axial, maxwell_fraction=0.)
    x = np.array([[1., 2.], [2., 3.], [-1., -2.], [3., 4.]])
    # Two equally weighted independent estimates (6,10) and (4,4).
    np.testing.assert_allclose(batch_standard_error(x, 2), [1., 3.])
    for bad in (1, 3, 0, True):
        with pytest.raises(ValueError):
            batch_standard_error(x, bad)


@pytest.mark.parametrize("copies,refinement", [(1, None), (4, None), (1, 1)])
def test_derivative_against_reweighted_chords_on_frozen_pump_and_basis(copies, refinement):
    pytest.importorskip("numba")
    s = replace(S, temperature_k=337.)
    z = np.linspace(0., s.cell.length_m, 3)
    grid = ParaxialGrid.square(.0045, 96)
    rays = cylinder_lattice_paths(s.cell.sampled(.00285), s.temperature_k, slabs=2,
                                  n_base=4, core_radius_m=.0004, rotations=copies, seed=2)
    c = Controls(14, mode_order=2, pump_map="radial", weak_map="radial",
                 weak_radial_order=4, azimuthal_order=0, integrator="radau5",
                 drive="slab_mean", cache_operator=True, anderson_pump=True,
                 chord_refinement=refinement)
    sol = solve_global(s, grid, z, rays, c, initial=None)
    influence = gain_influence(sol, c)
    assert influence.chord.shape == (len(rays)//copies, copies, 2)
    assert len(influence.flight) == 4
    assert np.all(influence.vperp_m_s > 0.)
    np.testing.assert_allclose(influence.flight.sum(0), influence.chord.sum((0, 1)))
    with pytest.raises(ValueError, match="controls"):
        gain_influence(sol, replace(c, steps=15))

    # Independent forward check. Reassemble one orbit with altered path
    # weights. Iterate on physical FFT planes without using the adjoint.
    record = sol._pump_record
    group, = record.groups
    basis = sol.assembled_weak.basis
    j = np.argmax(np.linalg.norm(influence.flight, axis=1))
    chosen = tuple(influence.velocity_m_s[j])
    selected = tuple(p for p in group.paths if p.velocity_m_s == chosen)
    material = _Material.from_controls(s, grid, z, (replace(group, paths=selected),), c,
                                       record.response)
    piece = _weak_operator(material, sol.pump.field, c, prepared=basis)
    op = sol.assembled_weak
    def forward(matrix, h):
        perturbed = replace(op, matrix=op.matrix+np.expm1(h)*matrix)
        field = sol.weak.field
        for _ in range(60):
            new = propagate_weak(s, grid, z, field[0], source_per_m=perturbed(field),
                                 boundary_tolerance=None).field
            if np.linalg.norm(new-field) < 1.e-12*np.linalg.norm(field):
                return np.log(readout(s, grid, new[-1]).whole_gain[:, 0])
            field = new
        raise AssertionError("forward iteration did not converge")

    h = 1.e-4
    for matrix, total in ((op.matrix, influence.flight.sum(0)), (piece.matrix, influence.flight[j])):
        fd = (forward(matrix, h)-forward(matrix, -h))/(2*h)
        np.testing.assert_allclose(total, fd, rtol=1.e-5, atol=1.e-8)


def test_peak_controls_preserve_candidate_measure_and_velocity_moments():
    proposal = replace(PROPOSAL, balance_peak=True)
    # Identical scrambles. The full candidate run has no reduction.
    cfg = dict(candidate_power=8, batches=2, slabs=2, proposal=proposal)
    full = _sample(n_base=512, **cfg)
    small = _sample(n_base=64, **cfg)
    assert full.total_weight == pytest.approx(small.total_weight, rel=1.e-12)
    assert core_velocity_moments(full, .0004) == pytest.approx(
        core_velocity_moments(small, .0004), rel=1.e-12)
    with pytest.raises(ValueError):
        _sample(n_base=48, **cfg)


@pytest.mark.parametrize("drive, polar", [("slab_mean", False), ("slab_linear", True)])
def test_single_solution_reports_independent_batch_error(drive, polar):
    pytest.importorskip("numba")
    c = Controls(10, mode_order=2, pump_map="radial", weak_map="radial",
                 weak_radial_order=4, azimuthal_order=0, integrator="radau5",
                 drive=drive, polar_pump=polar, cache_operator=True, anderson_pump=True)
    s = replace(S, temperature_k=337.)
    r = gain_lattice_paths(s, radius_m=.00285, core_radius_m=.0004, slabs=1, n_base=32,
                           rotations=2, seed=21, proposal=PROPOSAL, batches=2, candidate_power=7)
    sol = solve_global(s, ParaxialGrid.square(.0045, 96), [0., s.cell.length_m], r, c, initial=None)
    data = gain_influence(sol, c, batches=2)
    expected = abs(data.flight[:16].sum(0)-data.flight[16:].sum(0))
    np.testing.assert_allclose(data.standard_error, expected)
    assert len(data.starts) == 32 and data.chord.shape == (len(r)//2, 2, 2)
