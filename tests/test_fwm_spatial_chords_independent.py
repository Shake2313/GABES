"""Checker's tests for finite-cylinder chords and the thermal inflow measure."""
import math

import numpy as np
import pytest

from gabes.fwm_spatial_chords import cylinder_inflow_paths, intersect_cell
from gabes.fwm_spatial_contracts import Cell

KB, MASS = 1.380649e-23, 84.911789738*1.66053906660e-27
T = 380.15
CELL = Cell(.0125, .003)


def _inside(p, tol=0.):
    return (np.hypot(p[..., 0], p[..., 1]) <= CELL.radius_m + tol) & (
        p[..., 2] >= -tol) & (p[..., 2] <= CELL.length_m + tol)


def test_chords_against_a_dense_membership_scan():
    rng = np.random.default_rng(11)
    hits = 0
    for _ in range(400):
        r = rng.uniform((-.005, -.005, -.004), (.005, .005, .0165))
        v = rng.normal(0., 193., 3)
        s = np.linspace(-2e-4, 2e-4, 40001)
        mask = _inside(r + s[:, None]*v)
        found = intersect_cell(CELL, r, v)
        if found is None:
            assert not mask.any()
            continue
        hits += 1
        a, b = found
        step = s[1] - s[0]
        if mask.any() and mask[0] == mask[-1] == False:  # noqa: E712
            assert abs(s[mask][0] - a) <= step and abs(s[mask][-1] - b) <= step
        # Boundary points lie on the surface; the middle is inside.
        ends = r + np.array([[a], [b]])*v
        gap = np.minimum(abs(np.hypot(ends[:, 0], ends[:, 1]) - CELL.radius_m),
                         np.minimum(abs(ends[:, 2]), abs(ends[:, 2] - CELL.length_m)))
        assert np.max(gap) < 1e-10*CELL.length_m
        assert _inside(r + .5*(a + b)*v, 1e-15)
    assert hits > 100


@pytest.mark.parametrize("position,velocity,expected", [
    ((0., 0., .004), (0., 0., -200.), (-.0085/200, .004/200)),
    ((.003, 0., .001), (0., 0., 50.), (-.001/50, .0115/50)),
    ((.003, -.01, .001), (0., 100., 0.), None),
    ((.0031, 0., .001), (0., 0., 50.), None),
    ((-.01, 0., .0125), (100., 0., 0.), (.007/100, .013/100)),
])
def test_axial_edge_and_tangent_cases(position, velocity, expected):
    found = intersect_cell(CELL, position, velocity)
    assert found is None if expected is None else found == pytest.approx(expected, rel=1e-12)


@pytest.fixture(scope="module")
def gas():
    paths = cylinder_inflow_paths(CELL, T, n_window_radius=5, n_wall_z=6, n_normal_speed=14,
                                  n_tangent_speed=14, n_velocity_azimuth=12)
    w = np.array([p.weight for p in paths])
    r0 = np.array([p.position_m for p in paths])
    v = np.array([p.velocity_m_s for p in paths])
    d = v*np.array([p.duration_s for p in paths])[:, None]
    return paths, w, r0, v, d


def test_inflow_gives_a_uniform_maxwell_gas(gas):
    _, w, r0, v, d = gas
    sigma2 = KB*T/MASS
    assert w.sum() == pytest.approx(1., abs=.01)
    np.testing.assert_allclose((w[:, None]*v).T @ v/sigma2, np.eye(3), atol=.01)
    np.testing.assert_allclose(w @ v/math.sqrt(sigma2), 0., atol=1e-9)
    # Exact time means of low moments along each straight chord.
    z = r0[:, 2] + d[:, 2]/2
    z2 = r0[:, 2]**2 + r0[:, 2]*d[:, 2] + d[:, 2]**2/3
    q = np.sum(r0[:, :2]**2 + r0[:, :2]*d[:, :2] + d[:, :2]**2/3, axis=1)
    assert w @ z == pytest.approx(CELL.length_m/2, rel=.01)
    assert w @ z2 == pytest.approx(CELL.length_m**2/3, rel=.01)
    assert w @ q == pytest.approx(CELL.radius_m**2/2, rel=.01)
    # Entering atoms correlate position and velocity; the filled gas must not.
    drift = (z - CELL.length_m/2)*v[:, 2]
    assert abs(w @ drift) < .01*CELL.length_m*math.sqrt(sigma2)


def test_axial_directions_and_effusive_flux(gas):
    paths, w, r0, v, d = gas
    assert w[v[:, 2] > 0].sum() == pytest.approx(w[v[:, 2] < 0].sum(), rel=1e-9)
    ends = r0 + d
    assert np.all(_inside(r0, 1e-12)) and np.all(_inside(ends, 1e-12))
    speed = math.sqrt(8*KB*T/(math.pi*MASS))
    r, length = CELL.radius_m, CELL.length_m
    assert paths.window_flux_per_density_m3_s == pytest.approx(2*math.pi*r*r*speed/4, rel=1e-5)
    assert paths.wall_flux_per_density_m3_s == pytest.approx(2*math.pi*r*length*speed/4, rel=1e-5)
