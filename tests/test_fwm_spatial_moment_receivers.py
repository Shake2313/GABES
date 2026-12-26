"""Both axial moments in whole-arm log gain and weak-seed noise."""
from dataclasses import replace

import numpy as np
import pytest

from gabes.fwm_spatial_basis import WeakRadialBasis
from gabes.fwm_spatial_chords import cylinder_lattice_paths
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_gain import gain_influence
from gabes.fwm_spatial_global_solve import solve_global
from gabes.fwm_spatial_local import Controls, _Material
from gabes.fwm_spatial_modal_operator import _weak_operator
from gabes.fwm_spatial_modes import propagate_weak, readout
from gabes.fwm_spatial_noise import WeakPlanes
from gabes.fwm_spatial_noise_solve import noise_spectrum
from gabes.fwm_spatial_temporal import solve_temporal
from gabes.paraxial import ParaxialGrid


def _moment_cell():
    pytest.importorskip("numba")
    s = replace(comparison_setup("P", radius_m=.004), entry_f3_fraction=1., temperature_k=337.)
    z = np.linspace(0., s.cell.length_m, 3)
    grid = ParaxialGrid.square(.0045, 96)
    rays = cylinder_lattice_paths(s.cell.sampled(.00285), s.temperature_k, slabs=2,
                                  n_base=4, core_radius_m=.0004, rotations=3, seed=2)
    c = Controls(14, mode_order=2, pump_map="radial", weak_map="radial",
                 weak_radial_order=3, azimuthal_order=1, integrator="radau5",
                 drive="slab_linear", polar_pump=True, cache_operator=True, anderson_pump=True)
    sol = solve_global(s, grid, z, rays, c, initial=None)
    assert sol.fixed_point_converged
    return sol, c, rays


@pytest.fixture(scope="module")
def cell():
    return _moment_cell()


def test_plane_slope_feedback_is_adjoint():
    rng = np.random.default_rng(5)
    def sample(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    shape = (6, 6, 2)
    planes = WeakPlanes(np.exp(1j*rng.normal(size=shape)), 3, edge=rng.random(shape[:2]),
                        modes=sample((36, 4, 2)), linear_moment=True)
    x, u = sample(shape), sample(shape)
    d, q = sample((3, 2, 4, 2)), sample((3, 2, 4, 2))
    moments, out = planes.forward(x, d)
    kicks, entrance, _ = planes.backward(u, q)
    np.testing.assert_allclose(np.vdot(u, out)+np.vdot(q, moments),
                               np.vdot(entrance, x)+np.vdot(kicks, d), rtol=1e-13)


def test_flight_weight_derivative_with_both_moments(cell):
    sol, c, rays = cell
    op, s, grid, z = sol.assembled_weak, sol.setup, sol.grid, sol.pump.z_m
    share = gain_influence(sol, c)
    j = np.argmax(np.linalg.norm(share.flight, axis=1))
    chosen = tuple(share.velocity_m_s[j])
    group, = sol._pump_record.groups
    vacuum = propagate_weak(s, grid, z, sol.weak.field[0], boundary_tolerance=None)

    # Perturb all translations and rotations of one flight together.
    # Reassemble the weak response with the original pump and whitening.
    def forward(h):
        paths = tuple(replace(p, weight=p.weight*np.exp(h)) if p.velocity_m_s == chosen else p
                      for p in group.paths)
        material = _Material.from_controls(s, grid, z, (replace(group, paths=paths),), c)
        perturbed = _weak_operator(material, sol.pump.field, c, prepared=op.basis)
        fields, residual, _ = solve_temporal(material, sol.pump.field, c, perturbed, vacuum)
        assert residual <= LIMITS.residual
        return np.log(readout(s, grid, fields.field[-1]).whole_gain[:, 0])

    h = 1.e-4
    fd = (forward(h)-forward(-h))/(2*h)
    print("flight", j, "adjoint", share.flight[j], "FD", fd, "difference", share.flight[j]-fd)
    np.testing.assert_allclose(share.flight[j], fd, rtol=1.e-5, atol=1.e-8)
    with pytest.raises(ValueError, match="controls"):
        gain_influence(sol, replace(c, polar_pump=False))
    # A full temporal span should reproduce every direct flight.
    temporal = replace(c, time_order=60)
    full = solve_global(s, grid, z, rays, temporal, initial=sol)
    np.testing.assert_allclose(gain_influence(full, temporal).flight, share.flight,
                               rtol=1.e-9, atol=1.e-12)


def test_zero_slope_matches_every_mean_flight(cell, monkeypatch):
    sol, c, rays = cell
    full = gain_influence(sol, c)
    original = WeakRadialBasis.path_values
    def without_slope(basis, pos, layers):
        values = original(basis, pos, layers)
        values[:, sol.assembled_weak.basis.count:] = 0.
        return values

    monkeypatch.setattr(WeakRadialBasis, "path_values", without_slope)
    def solve(controls):
        s = solve_global(sol.setup, sol.grid, sol.pump.z_m, rays, controls, initial=None)
        return gain_influence(s, controls)

    # Use the same dense solve for each, with the entire temporal span.
    # Direct slab_mean otherwise iterates only to the field residual gate.
    c = replace(c, time_order=60)
    mean, flat = solve(replace(c, drive="slab_mean")), solve(c)
    print("zero slope max difference", np.max(abs(flat.flight-mean.flight)))
    np.testing.assert_allclose(flat.chord, mean.chord, rtol=1.e-7, atol=1.e-10)
    np.testing.assert_allclose(flat.flight, mean.flight, rtol=1.e-7, atol=1.e-10)
    assert not np.allclose(full.flight, mean.flight)


def test_weak_noise_commutator_with_both_moments(cell):
    sol, c, _ = cell
    weak = noise_spectrum(sol, 2*np.pi*1.e6, c)
    print("commutator", weak.commutator_error)
    assert np.max(abs(weak.commutator_error)) < 1.e-6
    assert weak.atomic[0] > 0.
