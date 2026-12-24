"""Thermal measures, not just the number of paths, on an equal-slab lattice."""
from dataclasses import replace
import math

import numpy as np
import pytest

from gabes import constants
from gabes.fwm_spatial_chords import (
    _lattice_paths, core_velocity_moments, cylinder_lattice_paths, intersect_cell,
)
from gabes.fwm_spatial_contracts import Cell, Path, comparison_setup
from gabes.fwm_spatial_global_solve import _cell_group
from gabes.fwm_spatial_history import chord_times

CELL = Cell(.012, .00285)
T = 362.15
CORE = .0004


def _sample(**options):
    args = dict(cell=CELL, temperature_k=T, slabs=8, n_base=32,
                core_radius_m=CORE, rotations=1, seed=1)
    return cylinder_lattice_paths(**dict(args, **options))


def _residence(rays, slabs):
    faces = np.linspace(0., rays.cell.length_m, slabs + 1)
    edges = [-rays.cell.radius_m, rays.cell.radius_m]
    mass = np.zeros(slabs)
    for p in rays:
        times, ids = chord_times(p, edges, edges, faces)
        assert (ids >= 0).all()
        np.add.at(mass, ids[:, 0], np.diff(times) * p.weight / p.duration_s)
    return mass


@pytest.mark.parametrize("slabs", [1, 8, 16])
@pytest.mark.parametrize("vz", [0., 1.e-14, -1.e-14, 61., -61., 1200., -1200.])
def test_translates_partition_every_slab_and_end_on_faces(slabs, vz):
    # A diameter crossing with up to several window-to-window flights.
    duration = 2*CELL.radius_m/100.
    crossing = ((-CELL.radius_m, 0.), (100., 0., vz), duration, .7, .375)
    r = _lattice_paths(CELL, T, constants.MASS_85RB, 1, slabs, [crossing])
    assert r.total_weight == pytest.approx(.7, abs=1.e-14)
    np.testing.assert_allclose(_residence(r, slabs), .7/slabs, rtol=2.e-13)
    window = wall = 0.
    both = False
    for p in r:
        a, b = intersect_cell(CELL, p.position_m, p.velocity_m_s)
        assert a == pytest.approx(0., abs=1.e-17)
        assert b == pytest.approx(p.duration_s, rel=2.e-13)
        assert p.weight > 0. and p.duration_s > 0.
        flux = CELL.volume_m3 * p.weight / p.duration_s
        if p.position_m[2] in (0., CELL.length_m):
            window += flux
            assert p.position_m[2] == (0. if vz > 0 else CELL.length_m)
            both |= np.isclose(abs(vz)*p.duration_s, CELL.length_m)
        else:
            wall += flux
            assert p.position_m[0] == -CELL.radius_m
    assert both == (abs(vz) == 1200.)
    assert wall == pytest.approx(.7*CELL.volume_m3/duration)
    assert r.wall_flux_per_density_m3_s == pytest.approx(wall)
    assert r.window_flux_per_density_m3_s == pytest.approx(window)
    assert r.flux_per_density_m3_s == pytest.approx(wall + window)


@pytest.mark.parametrize("slow", [None, 1., .75])
def test_maxwell_mass_flux_and_core(slow):
    rays = _sample(n_base=4096, slabs=4, slow_fraction=slow)
    assert all(p.weight > 0 for p in rays)
    assert abs(rays.total_weight - 1.) < .005
    assert rays.total_weight != 1.
    # Isotropic incoming flux per unit area and number density.
    sigma = math.sqrt(1.380649e-23*T/constants.MASS_85RB)
    surface = sigma / math.sqrt(2*math.pi)
    wall = 2*math.pi*CELL.radius_m*CELL.length_m*surface
    windows = 2*math.pi*CELL.radius_m**2*surface
    assert rays.wall_flux_per_density_m3_s == pytest.approx(wall, rel=.015)
    assert rays.window_flux_per_density_m3_s == pytest.approx(windows, rel=.02)
    for radius in (CORE, CELL.radius_m):
        m = core_velocity_moments(rays, radius)
        expected = [1., sigma**2, 2*sigma**2,
                    math.erf(50./(math.sqrt(2)*sigma)), -math.expm1(-5000./sigma**2)]
        np.testing.assert_allclose(list(m.values()), expected, rtol=.02)


def test_ladder_keeps_transverse_crossings_and_core_moments():
    s = comparison_setup("P", radius_m=.004)
    r = _sample(n_base=37, slabs=1, rotations=8, slow_fraction=.75)
    assert _sample(n_base=37, slabs=1, rotations=8, slow_fraction=.75) == r
    assert _sample(n_base=37, slabs=1, rotations=8, slow_fraction=.75, seed=2) != r

    def bases(rays):
        # One or more wall entries per transverse crossing.
        return {(p.position_m[:2], p.velocity_m_s) for p in rays.paths.bases
                if 0. < p.position_m[2] < CELL.length_m}

    assert len(bases(r)) == 37
    assert len(r) == 8*len(r.paths.bases)
    m = core_velocity_moments(r, CORE)
    for slabs in (8, 16):
        other = _sample(n_base=37, slabs=slabs, rotations=8, slow_fraction=.75)
        _cell_group(s, other)  # full K, actual global-solver boundary checks
        assert bases(other) == bases(r)
        assert core_velocity_moments(other, CORE) == pytest.approx(m, rel=1.e-12)
        assert other.total_weight == pytest.approx(r.total_weight, rel=1.e-12)
        np.testing.assert_allclose(_residence(replace(other, paths=other.paths.bases), slabs),
                                   r.total_weight / slabs, rtol=1.e-12)
        assert core_velocity_moments(replace(other, paths=tuple(other)), CORE) == pytest.approx(m)


def test_core_uses_clipped_time_for_windows_and_handles_axial_flights():
    # Half a transverse flight in the core, plus a purely axial full flight.
    r = _sample()
    x = Path((0., 0., 0.), (80., 0., 1200.), 1.e-5, .4)
    z = Path((.0001, 0., .012), (0., 0., -40.), .0003, .3)
    hit = replace(r, paths=(x, z))
    m = core_velocity_moments(hit, CORE)
    assert m == pytest.approx(dict(relative_mass=.5*(CELL.radius_m/CORE)**2,
                                   vz2_m2_s2=.4*1200**2 + .6*40**2, vperp2_m2_s2=.4*80**2,
                                   p_abs_vz_lt_50=.6, p_vperp_lt_100=1.))
    with pytest.raises(ValueError, match="no residence"):
        core_velocity_moments(replace(r, paths=(z,)), .00005)
    for radius in [0., np.inf, CELL.radius_m*2]:
        with pytest.raises(ValueError):
            core_velocity_moments(hit, radius)


@pytest.mark.parametrize("bad", [
    dict(n_base=1), dict(n_base=True), dict(slabs=False), dict(slabs=0), dict(slabs=2.5),
    dict(seed=-1), dict(seed=True), dict(rotations=0), dict(temperature_k=np.nan),
    dict(mass_kg=0.), dict(core_radius_m=0.), dict(core_radius_m=CELL.radius_m),
    dict(slow_fraction=0.), dict(slow_fraction=True), dict(slow_fraction=1.1),
])
def test_invalid_arguments(bad):
    with pytest.raises(ValueError):
        _sample(**bad)


def test_lattice_in_global_solve_and_both_noise_sidebands():
    pytest.importorskip("numba")
    from gabes.fwm_spatial_global_solve import solve_global
    from gabes.fwm_spatial_local import Controls
    from gabes.fwm_spatial_noise_solve import COMMUTATOR_TOLERANCE, noise_spectrum
    from gabes.paraxial import ParaxialGrid

    # A coarse integration check. All modal drives fit in the time basis.
    s = comparison_setup("P", radius_m=.004)
    rays = _sample(n_base=2, slabs=4, rotations=4, slow_fraction=1.)
    c = Controls(14, mode_order=2, pump_map="radial", weak_map="radial",
                 integrator="radau5", drive="slab_mean", cache_operator=True,
                 time_order=120, weak_radial_order=4, azimuthal_order=1, anderson_pump=True)
    z = np.linspace(0., s.cell.length_m, 5)
    sol = solve_global(s, ParaxialGrid.square(.0045, 96), z, rays, c, initial=None)
    assert sol.fixed_point_converged
    result = noise_spectrum(sol, 2*np.pi*1.e6, c)
    assert result.chords_used == len(rays.paths.bases)
    assert result.commutator_error.shape == (1, 2)
    assert np.max(abs(result.commutator_error)) < COMMUTATOR_TOLERANCE
