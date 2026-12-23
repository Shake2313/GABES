"""Checker's tests of the modal coupling and the importance-sampled chords."""
import math

import numpy as np
import pytest
from scipy.special import eval_hermite

import test_fwm_spatial_local_independent as analytic
from gabes.fwm_spatial_basis import HermiteBasis
from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_chords import (AxialVelocityMixture, cylinder_importance_paths,
                                      intersect_cell)
from gabes.fwm_spatial_contracts import LIMITS, Cell, Path, comparison_setup
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modes import incident_modes
from gabes.paraxial import ParaxialGrid

SIM = comparison_setup("Sim", radius_m=.01)
KB, MASS = 1.380649e-23, 84.911789738*1.66053906660e-27


def _hg(n, x, w):
    return (2/np.pi)**.25/math.sqrt(2.**n*math.factorial(n)*w)*eval_hermite(
        n, math.sqrt(2)*x/w)*np.exp(-(x/w)**2)


def test_modes_are_the_textbook_hermite_gaussians():
    grid = ParaxialGrid.square(.0027, 96)
    basis = HermiteBasis(SIM, grid, [0., SIM.cell.length_m], 5)
    rng = np.random.default_rng(2)
    r = np.column_stack((rng.uniform(-6e-4, 6e-4, (40, 2)), np.full(40, .004)))
    coeff = rng.normal(size=(2, basis.count, 2, 2)) + 1j*rng.normal(size=(2, basis.count, 2, 2))
    got = basis.sample(coeff, r)
    u = .004/SIM.cell.length_m
    want = np.zeros((40, 2, 2), complex)
    for k, (nx, ny) in enumerate(basis.modes):
        shape = _hg(nx, r[:, 0], 330e-6)*_hg(ny, r[:, 1], 330e-6)
        want += shape[:, None, None]*((1-u)*coeff[0, k] + u*coeff[1, k])
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-9*np.max(abs(want)))


def _modal_run(order, n=48, nz=10, rows=24, steps=240):
    """The same analytic medium, atoms on Gauss lines in y, modal gather and deposit."""
    grid = ParaxialGrid.square(.0024, n)
    z = np.linspace(0., analytic.L, nz + 1)
    width = n*(grid.x_m[1] - grid.x_m[0])
    left = grid.x_m[0] - (grid.x_m[1] - grid.x_m[0])/2
    node, weight = np.polynomial.legendre.leggauss(rows)
    lines = left + width*(node + 1)/2
    groups = []
    for j, mid in enumerate(.5*(z[1:] + z[:-1])):
        paths = [Path((left if s > 0 else left + width, y, mid), (s*analytic.SPEED, 0., 0.),
                      width/analytic.SPEED, .25*w) for y, w in zip(lines, weight) for s in (1, -1)]
        groups.append(_Group(tuple(paths), width/2, (0., 0.), width**2, j))
    pump = beam_field(SIM.pump, grid, 0., SIM.wavelengths_m[0], SIM.pump_power_w)
    solution = _solve(SIM, grid, z, groups, Controls(steps, mode_order=order),
                      response=analytic._response, entrance=(pump, incident_modes(SIM, grid)))
    exact = analytic._analytic(grid)
    whole = np.sum(abs(exact)**2, axis=(0, 1))*grid.pixel_area_m2
    return (np.linalg.norm(solution.weak.field[-1] - exact)/np.linalg.norm(exact),
            np.log(solution.receiver.whole_gain/whole), solution)


def test_modal_solver_reaches_the_analytic_gain_on_a_coarse_mesh():
    """At dx/w = 0.30 the pixel version misses ln G by about 0.1."""
    error, log_gain, solution = _modal_run(3, nz=10, rows=44, steps=1200)
    assert solution.fixed_point_converged
    assert solution.occupancy_error < LIMITS.relative_occupancy
    assert np.max(abs(log_gain)) < LIMITS.log_gain_change
    assert error < .02


def test_too_few_path_rows_are_reported_not_hidden():
    _, log_gain, solution = _modal_run(4, nz=2, rows=24, steps=120)
    assert np.max(abs(log_gain)) > LIMITS.log_gain_change
    assert solution.occupancy_error > LIMITS.relative_occupancy
    assert solution.status == "UNRESOLVED"


@pytest.mark.parametrize("label,radius", [("Sim", 1.59e-3), ("P", 2.85e-3)])
def test_importance_chords_are_an_unbiased_uniform_gas(label, radius):
    setup = comparison_setup(label, radius_m=.01)
    cell, t = setup.cell.sampled(radius), setup.temperature_k
    sigma2, length = KB*t/MASS, cell.length_m
    names = ("weight", "z", "z2", "r2", "vx2", "vy2", "vz2", "vz", "r.v", "core")
    exact = np.array([1., length/2, length**2/3, radius**2/2, sigma2, sigma2, sigma2, 0., 0.,
                      setup.probe.waist_m**2/(2*radius**2)
                      * (1 - math.exp(-2*(radius/setup.probe.waist_m)**2))])
    scale = np.where(exact == 0., [1, 1, 1, 1, 1, 1, 1, math.sqrt(sigma2),
                                   radius*math.sqrt(sigma2), 1], exact)
    node, weight = np.polynomial.legendre.leggauss(96)
    runs = []
    for seed in range(8):
        paths = cylinder_importance_paths(cell, t, n_paths=1024, seed=seed)
        w = np.array([p.weight for p in paths])
        r0 = np.array([p.position_m for p in paths])
        v = np.array([p.velocity_m_s for p in paths])
        d = np.array([p.duration_s for p in paths])
        if seed == 0:
            for p in paths.paths[::37]:
                a, b = intersect_cell(cell, p.position_m, p.velocity_m_s)
                assert abs(a) < 1e-9*p.duration_s and b == pytest.approx(p.duration_s, rel=1e-9)
        r = r0[:, None] + .5*(node + 1)[None, :, None]*(d[:, None]*v)[:, None]
        q = np.sum(r[..., :2]**2, axis=-1)
        mean = .5*weight
        columns = [np.ones(len(w)), r[..., 2] @ mean, r[..., 2]**2 @ mean, q @ mean,
                   *(v**2).T, v[:, 2],
                   np.sum((r - [0, 0, length/2])*v[:, None], axis=-1) @ mean,
                   np.exp(-2*q/setup.probe.waist_m**2) @ mean]
        runs.append([w @ c for c in columns])
    runs = np.array(runs)/scale
    error = abs(runs.mean(axis=0) - exact/scale)
    spread = runs.std(axis=0, ddof=1)/math.sqrt(len(runs))
    for name, e, s in zip(names, error, spread):
        assert e < 5*s + 1e-4, (name, e, s)
        assert e < .02, (name, e)


def test_mode_space_density_gate_flags_a_missing_ring():
    grid = ParaxialGrid.square(.0027, 64)
    basis = HermiteBasis(SIM, grid, [0., SIM.cell.length_m], 2)
    x, wx = np.polynomial.legendre.leggauss(80)
    x, wx = .002*x, .002*wx
    xx, yy = np.meshgrid(x, x)
    area = np.outer(wx, wx)
    points = np.stack((xx, yy, np.full_like(xx, .005)), axis=-1)
    for hole, limit in ((0., None), (2e-4, LIMITS.relative_occupancy)):
        overlap = basis.empty_overlap()
        weights = np.where(np.hypot(xx, yy) < hole, 0., area)
        basis.add_overlap(overlap, points, np.zeros(xx.shape, int), weights)
        error = basis.overlap_error(overlap)
        assert error < 1e-6 if limit is None else error > limit


@pytest.mark.parametrize("centre", [250., -40., 715.])
def test_velocity_mixture_resolves_a_narrow_line_without_bias(centre):
    """Mean Lorentzian of width 6 m/s in v_z - s v_x against direct quadrature."""
    cell, t = Cell(.0125, .00159), 380.15
    sigma, width, slope = math.sqrt(KB*t/MASS), 6., -.02
    spread = sigma*math.sqrt(1 + slope**2)       # v_z - slope*v_x is Gaussian too
    u = np.linspace(-8*sigma, 8*sigma, 400001)
    pdf = np.exp(-.5*(u/spread)**2)/(math.sqrt(2*np.pi)*spread)
    exact = np.sum(pdf/(1 + ((u - centre)/width)**2))*(u[1] - u[0])

    def estimate(mixture, seed, **options):
        paths = cylinder_importance_paths(cell, t, n_paths=1024, seed=seed,
                                          axial_velocity_mixture=mixture, **options)
        w = np.array([p.weight for p in paths])
        v = np.array([p.velocity_m_s for p in paths])
        assert np.all(w > 0) and w.max() <= 1/(.25*.5*len(w))*(1 + 1e-12)
        line = 1/(1 + ((v[:, 2] - slope*v[:, 0] - centre)/width)**2)
        return w @ line, w.sum(), w @ v[:, 2]**2/sigma**2, w @ v[:, 2]/sigma

    mixture = AxialVelocityMixture(centers_m_s=(centre,), widths_m_s=(width,), vx_slopes=(slope,))
    runs = np.array([estimate(mixture, seed) for seed in range(8)])
    target = np.array([exact, 1., 1., 0.])
    error = abs(runs.mean(axis=0) - target)
    noise = runs.std(axis=0, ddof=1)/math.sqrt(8)
    assert np.all(error < 5*noise + 1e-4*np.maximum(target, 1e-2)), (error, noise)
    assert error[0] < .01*exact
    # Doubling only the axial-speed coordinate stays unbiased as well.
    split = np.mean([estimate(mixture, seed, split_axis=1)[0] for seed in range(8)])
    assert split == pytest.approx(exact, rel=.01)
