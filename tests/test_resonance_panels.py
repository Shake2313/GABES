"""Geometric and quadrature checks for the two OD flight models."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import ballistic_spectrum as rate, field_spectrum as field, species


@pytest.mark.parametrize("centers,width,wings,edges", [
    ([-1.], .25, 2, [-1.5, -1.25, -1., -.75, -.5]),
    # The first two cores overlap, and the next midpoint is exactly two HWHM
    # from either side. No extra panel is allowed at that shared boundary.
    ([0., .5, 4.5], 1., 3, [-3., -2., -1., 0., .25, .5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]),
])
def test_each_interval_integrates_its_own_polynomials(centers, width, wings, edges):
    x, w = rate._resonance_panels(np.array(centers), width, 3, wings)
    assert x.shape == w.shape == (3 * (len(edges) - 1),)
    assert (np.diff(x) > 0).all() and (w > 0).all()
    left, right = np.array(edges[:-1]), np.array(edges[1:])
    # Independent moments in interval coordinates, through degree 2*order-1.
    u = (x.reshape(-1, 3) - left[:, None]) / (right - left)[:, None]
    assert ((0 < u) & (u < 1)).all()
    for degree in range(6):
        observed = (w.reshape(-1, 3) * u**degree).sum(axis=1)
        np.testing.assert_allclose(observed, (right - left)/(degree + 1), rtol=2e-14)


def test_keep_left_endpoint_arithmetic_and_node_order():
    edges = np.array([.8, .9, 1., 1.1, 1.2])
    nodes, weights = np.polynomial.legendre.leggauss(4)
    half = np.diff(edges)[:, None] / 2
    expected = edges[:-1, None] + half * (1 + nodes)
    midpoint = (edges[:-1, None] + edges[1:, None]) / 2 + half * nodes
    assert np.any(expected != midpoint)
    x, w = rate._resonance_panels(np.array([1.]), .1, 4, 2)
    assert x.tobytes() == expected.tobytes()
    assert w.tobytes() == (half * weights).tobytes()


def test_no_field_keeps_the_cached_isotope_grid():
    part = rate._Optics(330., 1.e17, 2.e7, .5e-3, species.RB87, "D2")
    res = rate._REFERENCE
    cached = rate._panels(part.width, res.panel_order, res.wing_widths, part.isotope, part.line)
    assert field._field_panels(part, (0., 0., 0.), (1., 0.), res) is cached


def test_zeeman_anchors_include_the_quarter_width_boundary(monkeypatch):
    part = rate._Optics(330., 1.e17, 4., .5e-3)
    res = replace(rate._REFERENCE, panel_order=3, wing_widths=2)
    centers = np.array([0., .25, 1., 2., 3., 4., 9., 10.125])
    anchors = np.array([.5, 2.5, 4., 9., 10.125])
    assert np.max(abs(centers[:, None] - anchors).min(axis=1)) == part.width / 8
    monkeypatch.setattr(field, "transition_centers", lambda *args: centers)
    actual = field._field_panels(part, (0., 0., 10.), (1., 0.), res)
    expected = rate._resonance_panels(anchors, part.width, res.panel_order, res.wing_widths)
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)


def test_all_fast_tables_reject_an_unverified_panel_implementation(monkeypatch):
    from gabes import _ballistic_reference_table as single
    from gabes import _rb_mixture_fast_table as mixture

    loaders = [(single._load_table, ()), (single._load_multiwaist_table, ())]
    loaders += [(mixture._load_mixture_table, key) for key in mixture._MIXTURE_TABLES]
    for loader, key in loaders:
        data, reason = loader.__wrapped__(*key)
        assert reason is None and data is not None

    original = rate._resonance_panels

    # The same numerical inputs alone cannot authenticate a change of source.
    def replacement(*args):
        return original(*args)

    monkeypatch.setattr(rate, "_resonance_panels", replacement)
    for module in (single, mixture):
        monkeypatch.setattr(module, "source_signature", module.source_signature.__wrapped__)
    for loader, key in loaders:
        data, reason = loader.__wrapped__(*key)
        assert data is None and "direct trajectory model differs" in reason
