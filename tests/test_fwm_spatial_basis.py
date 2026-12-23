"""Independent checks of the optional spatial Galerkin coupling."""

from dataclasses import replace
import pickle

import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss

from gabes.fwm_spatial_atom_fast import RADAU_WEIGHTS, stage_times
from gabes.fwm_spatial_basis import HermiteBasis
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup
from gabes.paraxial import ParaxialGrid


S = comparison_setup("Sim", radius_m=.008)
Z = np.linspace(0., S.cell.length_m, 3)
GRID = ParaxialGrid.square(.0027, 64)


def _complex(rng, shape):
    return rng.normal(size=shape)+1j*rng.normal(size=shape)


@pytest.mark.parametrize("weak", [False, True])
def test_roundtrip_distinct_beams_and_reciprocity(weak):
    setup = replace(S, conjugate=replace(S.conjugate, waist_m=.00038,
                                         offset_xy_m=(25.e-6, -11.e-6)))
    b = HermiteBasis(setup, GRID, Z, 4)
    assert b.count == 15 and b.grid_error < 1e-12
    rng = np.random.default_rng(909)
    c = _complex(rng, (3, b.count)+((2, 2) if weak else ()))
    field = b.synthesize(c)
    np.testing.assert_allclose(b.project(field), c, atol=2e-13)
    # Samples off pixel centres and in both layers, including a shared face.
    xyz = np.array([[12.e-6, 65.e-6, .25*Z[-1]], [0., 0., Z[1]],
                    [0., 0., Z[1]], [-90.e-6, -21.e-6, .8*Z[-1]]])
    values = b.sample(c, xyz)
    source = _complex(rng, values.shape)
    weights = np.arange(1., 5.)*1.e-7
    out = b.zeros(weak)
    b.deposit(out, source, xyz, [0, 0, 1, 1], weights)
    # For z-constant coefficients the deposit must be the weighted adjoint.
    const = np.broadcast_to(c[0], c.shape)
    test_field = b.synthesize(const[:2])
    w = weights.reshape((-1,) + (1,)*(source.ndim-1))
    np.testing.assert_allclose(
        np.vdot(test_field, b.synthesize(out))*GRID.pixel_area_m2,
        np.vdot(b.sample(const, xyz), w*source), rtol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(b)).sample(c, xyz), values)


def test_real_profiles_at_radau_stages_and_both_nambu_columns():
    s = replace(S, conjugate=replace(S.conjugate, waist_m=.00037,
                                     offset_xy_m=(23.e-6, 70.e-6)))
    b = HermiteBasis(s, GRID, Z, 2)
    c = np.zeros((3, b.count, 2, 2), complex)
    c[:, b.modes.index((1, 0)), 0, 1] = 1+1j*Z/Z[-1]
    c[:, b.modes.index((0, 2)), 1, 0] = .75j
    path = Path((-.0004, -.0001, Z[-1]), (6., 2., -100.), Z[-1]/100., 1.)
    xyz = path.at(stage_times(Z/100.))
    x, y, z = np.moveaxis(xyz, -1, 0)
    ws, wc = s.probe.waist_m, s.conjugate.waist_m
    u = np.sqrt(2/np.pi)/ws*np.exp(-(x*x+y*y)/ws**2)
    v = np.sqrt(2/np.pi)/wc*np.exp(-((x-23.e-6)**2+(y-70.e-6)**2)/wc**2)
    expected = np.zeros((2, 3, 2, 2), complex)
    expected[..., 0, 1] = (1.+1j*z/Z[-1])*2*x/ws*u
    expected[..., 1, 0] = .75j*(4*((y-70.e-6)/wc)**2-1.)/np.sqrt(2)*v
    np.testing.assert_allclose(b.sample(c, xyz), expected, rtol=1e-12)
    dest = b.zeros(True)
    weights = RADAU_WEIGHTS*1.e-6
    b.deposit(dest, expected, xyz, [[1], [0]], weights)
    actual = dest[::-1, b.modes.index((0, 0))]
    np.testing.assert_allclose(actual[:, 0, 1], (expected[..., 0, 1]*u)@weights, atol=1e-13)
    np.testing.assert_allclose(actual[:, 1, 0], (expected[..., 1, 0]*v)@weights, atol=1e-13)
    assert np.all(actual[:, [0, 1], [0, 1]] == 0.)


def test_exact_projected_free_gas_and_coherent_spectral_defect():
    s = replace(S, probe=S.pump, conjugate=S.pump)
    b = HermiteBasis(s, GRID, Z, 5)
    nodes, w = hermgauss(6)
    x, y = np.meshgrid(nodes, nodes)
    weights = np.outer(w, w)*np.exp(x**2+y**2)*s.pump.waist_m**2/2
    scale = s.pump.waist_m/np.sqrt(2.)
    g = b.empty_overlap()
    for j, mid in enumerate(.5*(Z[:-1]+Z[1:])):
        xyz = np.stack((scale*x, scale*y, np.full_like(x, mid)), axis=-1)
        b.add_overlap(g, xyz, j, weights)
    assert b.overlap_error(g) < 1e-12
    # Each individual entry differs by less than 2%, but a superposition fails.
    g[1, 2] += .003
    assert abs(g-np.eye(b.count)).max() < LIMITS.relative_occupancy
    assert b.overlap_error(g) == pytest.approx(.003*b.count, abs=1e-13)


def test_detects_both_thermal_and_fft_truncation_without_renormalizing():
    b = HermiteBasis(S, GRID, Z, 1)
    g = b.empty_overlap()
    # Centre-only samples miss the odd modes even at exact fundamental density.
    for j, z in enumerate(.5*(Z[:-1]+Z[1:])):
        b.add_overlap(g, [0., 0., z], j, np.pi*S.pump.waist_m**2/2)
    assert g[0, 0, 0, 0] == pytest.approx(1.)
    assert b.overlap_error(g) >= 1.
    clipped = HermiteBasis(S, ParaxialGrid.square(.00025, 32), Z, 1)
    assert clipped.overlap_error(np.broadcast_to(np.eye(3), g.shape)) > .5


def test_rejects_malformed_quadrature_and_inconsistent_shapes():
    with pytest.raises(ValueError):
        HermiteBasis(S, GRID, Z, -1)
    with pytest.raises(ValueError):
        HermiteBasis(S, GRID, Z[::-1], 0)
    b = HermiteBasis(S, GRID, Z, 0)
    with pytest.raises(ValueError):
        b.sample(np.zeros((3, 1)), [0., 0., -.01])
    with pytest.raises(ValueError):
        b.project(np.zeros((2,)+GRID.shape))
    with pytest.raises(ValueError):
        b.deposit(b.zeros(True), np.zeros(3), [0., 0., 0.], 0, 1.)
    for layer, weights in [(-1, 1.), (1, 1.), (0, -1.), (0, np.nan)]:
        with pytest.raises(ValueError):
            b.add_overlap(b.empty_overlap(), [0., 0., 0.], layer, weights)
    with pytest.raises(ValueError):
        b.overlap_error(np.full_like(b.empty_overlap(), np.nan))
