"""Independent stage equations and finite Maxwell quadrature for the OD pilot."""

import numpy as np
import pytest

from gabes._sdirk import coupled_stages, stage_work
from gabes.ballistic_spectrum import _maxwell_excess, _optical_depths


@pytest.mark.parametrize("columns", [1, 2])
def test_coupled_stages_match_full_derivative_equations(columns):
    # Different generators and drives at the stages exercise a moving
    # background. Multiple columns share one implicit matrix.
    x = np.array([[1., 2.j], [0.5j, -1.]], complex)[:, :columns]
    a = np.array([[-4., 0.], [1.j, -2.j]])
    b = np.array([[-3., 0.], [2., -1.+1.j]])
    f = np.array([[1.j], [2.]])
    g = np.array([[-1.], [1.-1.j]])
    dt = 0.37
    d = 1. - 1. / np.sqrt(2.)
    eye = np.eye(2)

    def solve(left, right, op, source):
        rhs = np.vstack((left, right)) + dt*d*source
        return np.linalg.solve(eye - dt*d*op, rhs)

    u, v, y, z = coupled_stages(solve, x[0], x[1], (a, f), (b, g))
    system = np.block([[eye - dt*d*a, np.zeros_like(a)],
                       [-dt*(1.-d)*b, eye - dt*d*b]])
    k1, k2 = np.split(np.linalg.solve(system, np.vstack((a @ x + f, b @ x + g))), 2)
    np.testing.assert_allclose([u, v], x + dt*d*k1, rtol=2e-15, atol=2e-15)
    np.testing.assert_allclose([y, z], x + dt*((1.-d)*k1 + d*k2), rtol=2e-15, atol=2e-15)


def test_pump_only_and_signed_work():
    def solve(rhs, auxiliary, shift):
        assert auxiliary is None
        return rhs / (1. - shift), None

    d = 1. - 1. / np.sqrt(2.)
    h = -0.2
    first, other, final, out = coupled_stages(solve, 1., None, (h*d,), (h*d,))
    assert other is None and out is None
    assert first == pytest.approx(1. / (1. - h*d), rel=2e-15, abs=1e-15)
    assert final == pytest.approx((1. + h*(1. - 2*d)) / (1. - h*d)**2, rel=2e-15, abs=1e-15)
    # Linearly varying drive 1+t on [0, 1], constant response of either sign.
    response = np.array([-2., 0., 3.])
    np.testing.assert_allclose(stage_work(1., 1.+d, response, 2., response), 1.5*response, rtol=2e-15)


@pytest.mark.parametrize("scale_weights_first", [True, False])
def test_maxwell_average_carries_only_excess_across_chunk_boundary(scale_weights_first):
    scan = np.resize([0., -5., 1., -2., 1., 11.], 1027)
    weak = 1. + 0.01*scan
    nodes = np.array([-2., -0.75, 0.125])
    weights = np.array([0.25, 0.5, 0.125])
    sigma = 2.75
    excess = np.array([[0., 0., 0.], [-0.75, 0.5, -0.25], [0., -1., -0.2]])
    result = _maxwell_excess(scan, weak, nodes, weights, excess, sigma,
                             scale_weights_first=scale_weights_first)
    expected = np.broadcast_to(weak, result.shape).copy()
    for i, node in enumerate(nodes):
        density = np.exp(-(scan - node)**2 / (2.*sigma**2)) / (np.sqrt(2.*np.pi) * sigma)
        expected += np.outer(excess[:, i], weights[i]*density)
    np.testing.assert_array_equal(result[0], weak)
    np.testing.assert_allclose(result, expected, rtol=1e-15)
    np.testing.assert_array_equal(result[:, 2], result[:, 4])


@pytest.mark.parametrize("power,column", [(0., 3.), (2., 0.)])
def test_empty_history_has_independent_zero_power_depth(power, column):
    weak = np.array([1., 2., 0.75])
    od0, od = _optical_depths(weak, (), None, power, column)
    np.testing.assert_array_equal(od0, column*weak)
    np.testing.assert_array_equal(od, od0)
    assert not np.shares_memory(od, od0)


def test_retried_weak_row_uses_accepted_mesh_and_exact_inputs(monkeypatch):
    from dataclasses import replace

    from gabes import field_spectrum as field, species
    from gabes.ballistic_pumping import TrajectoryGrid

    mesh = TrajectoryGrid(192, 10, 12, 4., 4., 7.)
    optical = (species.RB85, "D1", 3.2e7, (0., 0., 0.), (1., 0.))
    geometry = dict(temperature_k=372.15, waist_m=0.53e-3)
    calls = []

    def coefficient(*args, grid, **kwargs):
        calls.append((args, grid, kwargs))
        return np.array([float(len(calls))])

    monkeypatch.setattr(field, "weak_cross_sections", coefficient)
    field._refined_weak.cache_clear()
    try:
        query = field._refined_weak
        assert query(optical, 1., mesh, **geometry) == 1.
        assert query(optical, 1., mesh, **geometry) == 1.
        assert query(optical, 1., replace(mesh, nx=384), **geometry) == 2.
        assert query(optical, np.nextafter(1., 2.), mesh, **geometry) == 3.
        assert query(optical, 1., mesh, **dict(geometry, waist_m=0.6e-3)) == 4.
        assert query(optical, 1., mesh, **dict(geometry, temperature_k=373.15)) == 5.
        for i, value in enumerate((species.RB87, "D2", 3.3e7, (0., 0., 27.), (0., 1.))):
            changed = optical[:i] + (value,) + optical[i+1:]
            assert query(changed, 1., mesh, **geometry) == 6.+i
        assert calls[0] == ((*optical, [1.]), mesh, geometry)
    finally:
        field._refined_weak.cache_clear()


def test_retry_subtracts_matching_discrete_weak_before_thermal_average(monkeypatch):
    from dataclasses import replace

    from gabes import field_spectrum as field
    from gabes.ballistic_spectrum import _Optics, _REFERENCE

    part = _Optics(372.15, 1.e18, 3.2e7, .53e-3)
    scan = np.array([0., part.sigma])
    nodes = np.array([0., part.sigma])
    weights = np.full(2, np.sqrt(2.*np.pi)*part.sigma)
    calls = []

    def weak(*args, thermal=False, grid=None, **kwargs):
        if thermal:
            return np.array([10., 20.])
        if grid.nx == 96:
            return np.array([1., 2.])
        assert grid.nx == 192
        calls.append(args[-1])
        return np.array([7.])

    def solve(*args):
        frequency, powers, mesh = args[-3:]
        if frequency == 0.:
            return 1. + np.asarray(powers), mesh
        return 7. + 2.*np.asarray(powers), replace(mesh, nx=192)

    monkeypatch.setattr(field, "weak_cross_sections", weak)
    monkeypatch.setattr(field, "_rest_row", solve)
    monkeypatch.setattr(field, "_field_panels", lambda *args: (nodes, weights))
    field._refined_weak.cache_clear()
    try:
        for powers in ([1., 3.], [2.]):
            linear, table, count, refined = field._isotope_table(
                part, scan, powers, (0., 0., 0.), (1., 0.), _REFERENCE)
            assert (count, refined) == (2, 1)
            tail = np.exp(-0.5)
            target = linear + np.outer(powers, [1. + 2.*tail, tail + 2.])
            np.testing.assert_allclose(table, target, rtol=1e-15)
        assert calls == [[part.sigma]]
    finally:
        field._refined_weak.cache_clear()
