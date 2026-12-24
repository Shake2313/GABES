"""Spatial strata, azimuthal groups and the free-gas gate. No atomic solves."""

from dataclasses import replace
from math import prod

import numpy as np
import pytest
from scipy.special import erf, ndtr
from scipy.stats import t as student_t

from gabes import constants
from gabes.fwm_spatial_basis import HermiteBasis
from gabes.fwm_spatial_chords import cylinder_importance_paths
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_local import Controls, density_preflight
from gabes.fwm_spatial_reference import (
    Importance, Resolution, _ensembles, check_density, refinements, resonance_proposal,
)
from gabes.paraxial import ParaxialGrid


def _case(label="P", **options):
    setup = comparison_setup(label, radius_m=.004)
    q = Importance(background_fraction=.08, core_radii_m=(.4e-3,), **options)
    r = Resolution(.0038, 64, 8, 3*setup.pump.waist_m, (1,)*4, (1,)*4, (1,)*3, 6.,
                   Controls(200, integrator="radau5", mode_order=2, pump_map="radial"),
                   start="vacuum", importance=q)
    return setup, r


def _arrays(paths):
    return np.array([(*p.position_m, *p.velocity_m_s, p.duration_s, p.weight)
                     for p in paths]).T


@pytest.mark.parametrize("counts", [(3, 5, 7), (32, 32, 32), (64, 32, 32), (1, 2, 1)])
def test_joint_coverage_from_physical_chords(counts):
    s, r = _case(strata=counts, seed=9)
    rays = _ensembles(s, r)
    x, y, z, vx, vy, vz, _, weight = _arrays(rays)
    speed = np.hypot(vx, vy)
    b = (vx*y-vy*x)/speed
    z_star = z-vz*(x*vx+y*vy)/speed**2
    radius, length = r.radius_m, s.cell.length_m
    sigma = constants.thermal_speed(s.temperature_k, constants.MASS_85RB)
    a = r.importance.core_radii_m[0]
    bg = r.importance.background_fraction
    u = b/radius
    cdf_b = (.5 + bg*(np.arcsin(u)+u*np.sqrt(1-u*u))/np.pi
             + .5*(1-bg)*erf(b/(np.sqrt(2)*a))/erf(radius/(np.sqrt(2)*a)))
    # z_* is the convolution of uniforms of widths L and 2h.
    h = np.sqrt(radius**2-b**2)*abs(vz)/speed
    lo, hi = np.minimum(2*h, length), np.maximum(2*h, length)
    d = h + np.minimum(z_star, length-z_star)
    tail = np.where(d < lo, d**2/(2*lo*hi), (d-lo/2)/hi)
    cdf_z = np.where(z_star < length/2, tail, 1-tail)
    bins = (np.column_stack((cdf_b, cdf_z, ndtr(vz/sigma)))*counts).astype(int)
    ids = np.ravel_multi_index(bins.T, counts)
    np.testing.assert_array_equal(np.sort(ids), np.arange(prod(counts)))
    assert np.all((weight > 0) & (weight <= 1/(bg*prod(counts))))


def test_no_options_preserves_plain_samples_and_counts():
    s, r = _case(paths=64)
    cell = s.cell.sampled(r.radius_m)
    plain = cylinder_importance_paths(cell, s.temperature_k)
    explicit = cylinder_importance_paths(cell, s.temperature_k, n_paths=1024,
                                         rotations=1, strata=None)
    assert len(plain) == 1024 and plain == explicit
    assert isinstance(plain.paths, tuple)
    assert _arrays(plain).tobytes() == _arrays(explicit).tobytes()
    assert all(g.base is p and g[0] is p for g, p in zip(plain.groups, plain, strict=True))
    assert _ensembles(s, r) == cylinder_importance_paths(
        cell, s.temperature_k, n_paths=64, background_fraction=.08, core_radii_m=(.4e-3,))


def test_group_geometry_weight_and_refinements():
    s, r = _case(strata=(3, 4, 5), rotations=8)
    proposal = resonance_proposal(s, extra_width_hz=60e6)
    q = replace(r.importance, axial_velocity_mixture=proposal)
    r = replace(r, importance=q)
    rays = _ensembles(s, r)
    base = _ensembles(s, replace(r, importance=replace(q, rotations=1)))
    assert len(rays) == r.path_counts[1] == 480
    assert rays.flux_per_density_m3_s == base.flux_per_density_m3_s
    assert rays.total_weight == base.total_weight != 1.
    for i, (group, original) in enumerate(zip(rays.groups, base, strict=True)):
        assert group.rotations == 8 and group.base == original
        assert rays[8*i:8*i+8] == tuple(group)
        for j, path in enumerate(group):
            assert path.weight == original.weight/8
            assert path.duration_s == original.duration_s
            for name in ("position_m", "velocity_m_s"):
                x, y, z = getattr(original, name)
                a, b, c = getattr(path, name)
                assert c == z
                assert complex(a, b) == pytest.approx(complex(x, y)*np.exp(2j*np.pi*j/8))
    assert rays[-1] == tuple(rays.groups)[-1][-1]
    plans = refinements(s, r)
    for i, key in enumerate(("impact", "entry_z", "axial_speed")):
        counts = list(q.strata)
        counts[i] *= 2
        assert plans[key].importance == replace(q, strata=tuple(counts), paths=120)
    assert plans["rotations"].importance == replace(q, rotations=16)
    assert "direction" not in plans  # a half-turn is already present
    for key in ("impact", "entry_z", "axial_speed", "rotations", "radial_speed"):
        assert len(_ensembles(s, plans[key])) == plans[key].path_counts[1] == 960
    assert plans["maxwell"].importance == replace(q, axial_velocity_mixture=None)
    for seed in (1, 2, 3):
        assert plans[f"scramble_{seed}"].importance == replace(q, seed=seed)


@pytest.mark.parametrize("kw", [
    dict(strata=(2, 2)), dict(strata=(2, 0, 3)), dict(strata=(2, True, 2)),
    dict(strata=(1, 1, 3.), paths=3), dict(strata=(2, 2, 2), paths=4),
    dict(strata=(2, 2, 2), antithetic=True), dict(strata=(2, 2, 2), split_axis=4),
    dict(paths=4, rotations=0), dict(paths=4, rotations=True), dict(paths=4, rotations=1.5),
])
def test_invalid_counts_and_incompatible_pairing(kw):
    with pytest.raises(ValueError):
        Importance(**kw)


@pytest.mark.parametrize("k,order,offset", [
    (4, 3, 0.), (8, 2, 0.), (3, 1, 0.), (4, None, 0.), (8, 2, 80e-6),
])
def test_density_matches_all_copies_without_atoms(k, order, offset):
    s, r = _case(strata=(3, 2, 4), rotations=k)
    s = replace(s, probe=replace(s.probe, offset_xy_m=(offset, 0.)))
    r = replace(r, controls=replace(r.controls, mode_order=order, steps=24))
    rays = _ensembles(s, r)
    grid = ParaxialGrid.square(r.half_width_m, r.pixels)
    z = np.linspace(0., s.cell.length_m, r.layers+1)
    full = density_preflight(s, grid, z, replace(rays, paths=tuple(rays)), r.controls)
    result = check_density(s, r)
    np.testing.assert_allclose(result.occupancy, full.occupancy, atol=2e-11, rtol=2e-12)
    assert result.grid_occupancy_error == pytest.approx(full.grid_occupancy_error, rel=1e-12)
    assert result.occupancy_error == pytest.approx(full.occupancy_error, rel=1e-12)
    assert not result.resolved


def _order_two_error(s, r, rays):
    """Independent continuous chord integral for the six HG modes.

    Eight rotations integrate all angular harmonics through degree four.
    For u=2*r^2/w^2 the normalized radial factors are 1, u-1 (m=0),
    sqrt(u) (m=+/-1) and u/sqrt(2) (m=+/-2). Integrate each clipped
    chord analytically. This also checks the effect of time quadrature.
    """
    assert rays.rotations == 8 and r.controls.mode_order == 2
    grid = ParaxialGrid.square(r.half_width_m, r.pixels)
    z = np.linspace(0., s.cell.length_m, r.layers+1)
    error = HermiteBasis(s, grid, z, 2).grid_error
    x, y, z0, vx, vy, vz, duration, weight = _arrays(g.base for g in rays.groups)
    speed = np.hypot(vx, vy)
    b = (vx*y-vy*x)/speed
    t = np.clip((z[None, :]-z0[:, None])/vz[:, None], 0., duration[:, None])
    along = ((x*vx+y*vy)/speed)[:, None] + t*speed[:, None]
    factor = weight*rays.volume_m3/np.diff(z)[0]*np.sign(vz)/(duration*speed)
    for waist in {s.pump.waist_m, s.probe.waist_m, s.conjugate.waist_m}:
        a = 2*(b[:, None]/waist)**2
        v = np.sqrt(2)*along/waist
        e = v*np.exp(-v*v)
        i0 = np.sqrt(np.pi)/2*erf(v)
        i2 = (i0-e)/2
        i4 = (3*i2-v*v*e)/2
        prefactor = factor[:, None]*np.sqrt(2)*np.exp(-a)/(np.pi*waist)
        g0, g1, g2 = [(prefactor*np.diff(f, axis=1)).sum(0)
                      for f in (i0, a*i0+i2, a*a*i0+2*a*i2+i4)]
        radial = np.stack((g0, g1-g0, g1-g0, g2-2*g1+g0), axis=1).reshape(-1, 2, 2)
        error = max(error, abs(np.linalg.eigvalsh(radial)-1).max(),
                    abs(g1-1).max(), abs(g2/2-1).max())
    return error


@pytest.mark.parametrize("label,seeds", [("P", 5), ("Sim", 3)])
def test_eight_layers_and_all_arms(label, seeds):
    weights = []
    for seed in range(seeds):
        s, r = _case(label, strata=(32, 32, 32), rotations=8, seed=seed)
        rays = _ensembles(s, r)
        weights.append(rays.total_weight)
        assert _order_two_error(s, r, rays) < LIMITS.relative_occupancy
    assert abs(np.mean(weights)-1) < 3*np.std(weights, ddof=1)/np.sqrt(seeds)


def test_thousand_chord_functions_against_plain_scrambles():
    rng = np.random.default_rng(20261224)
    frequencies = rng.normal(size=(7, 1000))
    phases = rng.uniform(0., 2*np.pi, 1000)
    s, r = _case(strata=(8, 8, 8), rotations=4)
    cell = s.cell.sampled(r.radius_m)
    sigma = constants.thermal_speed(s.temperature_k, constants.MASS_85RB)
    scale = np.array([cell.radius_m, cell.radius_m, cell.length_m, sigma, sigma, sigma,
                      cell.radius_m/sigma])

    def means(rays):
        *coordinates, weights = _arrays(rays)
        return weights @ np.cos((np.array(coordinates).T/scale) @ frequencies + phases)

    differences = []
    for seed in range(32):
        plain = cylinder_importance_paths(cell, s.temperature_k, n_paths=2048, seed=seed+100)
        stratified = _ensembles(s, replace(r, importance=replace(r.importance, seed=seed)))
        differences.append(means(stratified)-means(plain))
    # Independent scrambles, not copies within an orbit, determine uncertainty.
    # Simultaneous two-sided 95% intervals with a Bonferroni correction.
    se = np.std(differences, axis=0, ddof=1)/np.sqrt(len(differences))
    critical = student_t.ppf(1-.025/len(phases), len(differences)-1)
    assert np.all(abs(np.mean(differences, axis=0)) < critical*se)
