"""Physical chord mesh, exact face cuts and independent time refinements."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import kernels
from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_chords import cylinder_lattice_paths
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_history import ChordMesh, chord_times, path_response
from gabes.fwm_spatial_local import Controls, _Group, _Material
from gabes.fwm_spatial_noise_solve import noise_spectrum
from gabes.fwm_spatial_reference import Resolution, refinements
from gabes.fwm_spatial_temporal import _families
from gabes.paraxial import ParaxialGrid


Y = replace(comparison_setup("P", radius_m=.004), detuning_rad_s=-2*np.pi*2.4e9,
            delta_rad_s=-2*np.pi*55e6, entry_f3_fraction=1.)
Z = np.linspace(0., Y.cell.length_m, 9)
XY = (-.004, .004)
COMPILED = pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="Radau requires Numba")


def _controls(**kw):
    return replace(Controls(100, integrator="radau5", mode_order=2, pump_map="radial",
                            chord_refinement=1), **kw)


def _material(paths, controls):
    grid = ParaxialGrid.square(.0045, 96)
    group = _Group(paths, .00285, (0., 0.), Y.cell.volume_m3, None)
    return _Material.from_controls(Y, grid, Z, (group,), controls)


def test_opt_in_and_reference_refines_after_all_cuts():
    assert Controls(100).chord_refinement is None
    for value in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="chord_refinement"):
            _controls(chord_refinement=value)
    with pytest.raises(ValueError, match="radau5"):
        _controls(integrator="sdirk2")
    c = _controls(chord_refinement=3, centre_step_s=40e-9)
    r = Resolution(.0045, 96, 8, .00285, (1,)*4, (1,)*4, (1,)*3, 3., c)
    assert refinements(Y, r)["time"].controls == replace(c, chord_refinement=6)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_window_to_window_has_exact_nested_faces_and_residence(sign):
    v = 580.*sign
    p = Path((-.001, .0003, .012 if sign < 0. else 0.), (88., -12., v), .012/abs(v), 1.)
    a, b = (_material([p], _controls(chord_refinement=n, centre_step_s=41e-9))
            for n in (1, 2))
    (_, t, ids, _, weights, _), = a._segments()
    (_, u, refined, _, w, _), = b._segments()
    np.testing.assert_array_equal(u[::2], t)
    np.testing.assert_allclose(u[1::2], (t[1:]+t[:-1])/2, rtol=2e-15)
    np.testing.assert_array_equal(refined[0], np.repeat(ids[0], 2))
    for layers, mass in ((ids[0], weights), (refined[0], w)):
        np.testing.assert_allclose(np.bincount(layers, weights=mass), Y.cell.volume_m3/.012,
                                   rtol=1e-13)
    assert t[0] == 0. and t[-1] == p.duration_s and np.all(np.diff(t) > 0.)
    # When a panel ends on a face, the merger retains the earlier of
    # the two roundoff-equivalent times, in either direction.
    hits = (Z[1:-1]-p.position_m[2])/v
    np.testing.assert_allclose(t[1:-1][np.diff(ids[0]) != 0], np.sort(hits),
                               rtol=0., atol=64*np.finfo(float).eps*p.duration_s)


def test_alignment_retained_for_whole_slab_translations():
    paths = [Path((-.00285, 0., z), (300., 0., 135.), .0057/300., .25)
             for z in (0., .0002, .0017, .0032)]
    for n in (1, 2):
        families = list(_families(_material(paths, _controls(chord_refinement=n)), 2))
        assert list(map(len, families)) == [1, 3]


@COMPILED
def test_free_axial_flight_without_an_optical_drive():
    s = replace(Y, pump_power_w=0.)
    p = Path((.0028, 0., .012), (0., 0., -200.), .012/200., 1.)
    t, ids = chord_times(p, XY, XY, Z, mesh=ChordMesh(s, 100, 2))
    assert set(ids[:, 0]) == set(range(8))
    h = path_response(s, p, t, np.zeros_like(t), stage_samples=(np.zeros((len(t)-1, 3)), None))
    assert h.diagnostics["state_valid"]
    assert not np.any(h.pump_stages)


@COMPILED
def test_y_window_entry_and_short_wall_clip():
    # Seed 1, 256 lattice draws. Same Doppler class, different entry.
    rays = cylinder_lattice_paths(Y.cell.sampled(.00285), Y.temperature_k, slabs=8,
                                  n_base=256, core_radius_m=.0004, rotations=8,
                                  seed=1, slow_fraction=1.)
    paths = tuple(rays.paths.bases[i] for i in (132, 143, 122))
    assert paths[0].velocity_m_s[2] == pytest.approx(501.487, abs=.001)

    def minima(c):
        m = _material(paths, c)
        e = beam_field(Y.pump, m.grid, 0., Y.wavelengths_m[0], Y.pump_power_w)
        pump = np.broadcast_to(e, (len(Z), *e.shape))
        out = []
        for p, t, _, xyz, _, _ in m._segments():
            a, b = m._pump_on_path(pump, xyz)
            d = path_response(Y, p, t, a, stage_samples=(b, None)).diagnostics
            out.append(d["minimum_pump_eigenvalue"])
        return out

    old = _controls(chord_refinement=None, centre_step_s=40e-9)
    assert minima(old)[0] < -1e-3
    assert minima(replace(old, steps=200))[1] < LIMITS.min_eigenvalue
    for n in (1, 2):
        c = _controls(chord_refinement=n)
        assert min(minima(c)) >= LIMITS.min_eigenvalue
        # In weak light a single coarse first step can conceal the
        # short negative transient. Check that the mesh resolves it.
        times = [seg[1] for seg in _material(paths, c)._segments()]
        assert times[0][1] < 120e-9/n
        for t in times[1:]:
            assert t[1] < .25e-9/n


@COMPILED
def test_fifth_order_for_smooth_pump_and_weak_means():
    # Short transient resolves the optical period. No smooth-order claim
    # for a slab jump, an interpolated pixel kink or an unresolved carrier.
    p = Path((0., 0., .001), (20., 0., 0.), 80.e-12, 1.)
    means = []
    for n in (4, 8, 16, 32):
        t, _ = chord_times(p, XY, XY, Z, mesh=ChordMesh(Y, 100, n))
        a = np.full(t.shape, 700.)
        b = np.broadcast_to(np.eye(2), (len(t), 2, 2))
        stage = np.full((len(t)-1, 3), 700.)
        h = path_response(Y, p, t, a, b, stage_samples=(
            stage, np.broadcast_to(np.eye(2), (*stage.shape, 2, 2))))
        means.append([h.pump_interval_mean.mean(), h.weak_interval_mean.mean(axis=0)])
    for arm in zip(*means):
        diff = [np.linalg.norm(a-b) for a, b in zip(arm, arm[1:])]
        order = np.log2(np.divide(diff[:-1], diff[1:]))
        assert np.all((order > 4.7) & (order < 5.3)), order


@COMPILED
def test_beat_invalidates_the_predicted_mesh_and_sidebands_share_carrier_cuts():
    s = replace(Y, temperature_k=330.)
    g = ParaxialGrid.square(.0045, 96)
    z = Z[::4]
    rays = cylinder_lattice_paths(s.cell.sampled(.00285), s.temperature_k, slabs=2,
                                  n_base=2, core_radius_m=.0004, rotations=2, seed=1)
    c = _controls(steps=25, weak_map="radial", drive="slab_mean", cache_operator=True,
                  weak_radial_order=4, azimuthal_order=1, time_order=32, axial_nodes=1)
    a = solve_global(s, g, z, rays, c, initial=None)
    assert a.fixed_point_converged
    other = replace(s, delta_rad_s=-2*np.pi*16e6)
    b = solve_global(other, g, z, rays, c, initial=a)
    assert b.pump_calls > 0 and b.fixed_point_converged
    repeat = solve_global(other, g, z, rays, c, initial=b)
    assert repeat.pump_calls == 0 and repeat.weak_calls == 0
    with pytest.raises(ValueError, match="controls differ"):
        noise_spectrum(b, 2*np.pi*1e6, controls=replace(c, chord_refinement=2))
    # Use direct assembly so a compression residual cannot mask a mesh discrepancy.
    direct = replace(c, time_order=None, axial_nodes=0)
    d = solve_global(other, g, z, rays, direct, initial=b)
    noise = noise_spectrum(d, 2*np.pi*5e6, controls=direct)
    assert np.max(abs(noise.commutator_error)) < 1e-6
