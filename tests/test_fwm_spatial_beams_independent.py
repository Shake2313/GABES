"""Checker's tests for the Gaussian envelopes and the transverse thermal paths."""
import math

import numpy as np
import pytest

from gabes.fwm_spatial_beams import beam_field, sample_beam_envelope, transverse_crossing_paths
from gabes.fwm_spatial_contracts import Beam
from gabes.paraxial import ParaxialGrid

KB, MASS = 1.380649e-23, 84.911789738*1.66053906660e-27
WAVELENGTH, T = 794.98e-9, 380.15
BEAM = Beam(330e-6, .02, .006, offset_xy_m=(40e-6, -30e-6), angle_rad=math.radians(.45))


def test_envelope_solves_the_tilted_paraxial_equation():
    """dA/dz + tan(theta) dA/dx = (i/2k)(d2/dx2 + d2/dy2) A, by finite differences."""
    k = 2*np.pi/WAVELENGTH
    rng = np.random.default_rng(3)
    r = np.column_stack((rng.uniform(-3e-4, 3e-4, 60), rng.uniform(-3e-4, 3e-4, 60),
                         rng.uniform(-.3, .4, 60)))
    r[:, 0] += 40e-6 + (r[:, 2] - .006)*math.tan(BEAM.angle_rad)

    def a(dx=0., dy=0., dz=0.):
        return sample_beam_envelope(BEAM, r + [dx, dy, dz], WAVELENGTH, .7)

    h, s = 4e-6, 2e-5
    laplace = (a(h) + a(-h) + a(0, h) + a(0, -h) - 4*a())/h**2
    advect = (a(0, 0, s) - a(0, 0, -s))/(2*s) + math.tan(BEAM.angle_rad)*(a(h) - a(-h))/(2*h)
    assert np.max(abs(advect - .5j/k*laplace)) < 2e-3*np.max(abs(.5j/k*laplace))


def test_grid_field_equals_point_samples_and_carries_the_power():
    grid = ParaxialGrid.square(3e-3, 160)
    field = beam_field(BEAM, grid, .0125, WAVELENGTH, .7)
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    points = np.stack((x, y, np.full_like(x, .0125)), axis=-1)
    np.testing.assert_allclose(field, sample_beam_envelope(BEAM, points, WAVELENGTH, .7),
                               atol=1e-12*np.max(abs(field)))
    cell = (grid.x_m[1] - grid.x_m[0])*(grid.y_m[1] - grid.y_m[0])
    assert np.sum(abs(field)**2)*cell == pytest.approx(.7, rel=1e-10)
    peak = np.unravel_index(np.argmax(abs(field)), field.shape)
    centre = 40e-6 + .0065*math.tan(BEAM.angle_rad)
    assert abs(grid.x_m[peak[1]] - centre) < 2e-5 and abs(grid.y_m[peak[0]] + 30e-6) < 2e-5


@pytest.fixture(scope="module")
def ensemble():
    paths = transverse_crossing_paths(BEAM, T, z_m=.0125, n_impact=24, n_speed=20, n_axial=24,
                                      n_azimuth=8, axial_cut=6.)
    w = np.array([p.weight for p in paths])
    v = np.array([p.velocity_m_s for p in paths])
    # Time means along each chord with this test's own Gauss rule.
    node, weight = np.polynomial.legendre.leggauss(24)
    s = .5*(node + 1)
    start = np.array([p.position_m for p in paths])
    span = np.array([p.duration_s for p in paths])[:, None]*v
    r = start[:, None, :2] + s[None, :, None]*span[:, None, :2] - np.array(paths.center_xy_m)
    return paths, w, v, r, .5*weight


def test_occupancy_and_maxwell_moments(ensemble):
    _, w, v, r, _ = ensemble
    sigma2 = KB*T/MASS
    assert w.sum() == pytest.approx(1., abs=1e-6)
    np.testing.assert_allclose(w @ v, 0., atol=1e-9*math.sqrt(sigma2))
    np.testing.assert_allclose((w[:, None]*v).T @ v, sigma2*np.eye(3), atol=1e-4*sigma2)
    assert w @ np.sum(v[:, :2]**2, axis=1)**2 == pytest.approx(8*sigma2**2, rel=1e-4)


def test_deposited_density_is_uniform_on_the_disk(ensemble):
    paths, w, v, r, node = ensemble
    radius = paths.support_radius_m
    q = np.sum(r**2, axis=-1)
    assert np.max(q) <= radius**2*(1 + 1e-12)
    # Uniform disk: <r^2> = R^2/2, <r^4> = R^4/3; no x-y or r-v correlation.
    assert w @ (q @ node) == pytest.approx(radius**2/2, rel=1e-6)
    assert w @ (q**2 @ node) == pytest.approx(radius**4/3, rel=1e-6)
    assert abs(w @ ((r[..., 0]*r[..., 1]) @ node)) < 1e-9*radius**2
    drift = w @ (np.sum(r*v[:, None, :2], axis=-1) @ node)
    assert abs(drift) < 1e-9*radius*math.sqrt(KB*T/MASS)
    # The quantity F and G need: the overlap of a Gaussian with the gas.
    waist = BEAM.waist_m
    gaussian = np.exp(-2*q/waist**2)
    exact = waist**2/(2*radius**2)*(1 - math.exp(-2*radius**2/waist**2))
    assert w @ (gaussian @ node) == pytest.approx(exact, rel=2e-3)


def test_support_follows_the_beam_and_flux_matches_effusion(ensemble):
    paths = ensemble[0]
    assert paths.center_xy_m == pytest.approx((40e-6 + .0065*math.tan(BEAM.angle_rad), -30e-6))
    assert paths.support_area_m2 == pytest.approx(math.pi*(4*330e-6)**2)
    mean_speed = math.sqrt(8*KB*T/(math.pi*MASS))
    assert paths.flux_per_density_length_m2_s == pytest.approx(
        2*math.pi*paths.support_radius_m*mean_speed/4, rel=1e-6)
