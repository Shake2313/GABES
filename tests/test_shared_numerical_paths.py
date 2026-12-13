"""Contracts for shared numerical paths and caller-specific boundary policies."""
import numpy as np
import pytest

from gabes import _ballistic_reference_table as reference
from gabes import _rb_mixture_fast_table as mixture
from gabes import doppler, pole_doppler, species
from gabes.ballistic_atom import BallisticProbe
from gabes.ballistic_pumping import BallisticProbe85D1
from gabes_lab.pipelines.squeezing import scan_squeezing_v6_tolerance as v6
from gabes_lab.pipelines.squeezing._selection import near_edge, select_detuning


def test_flight_structure_and_table_authentication(monkeypatch):
    specific = BallisticProbe85D1(372.15)
    generic = BallisticProbe(species.RB85, "D1", 372.15)
    assert specific._probe is generic._probe
    assert specific.width == generic.width
    assert not generic.thermal.flags.writeable
    loaders = [(reference._load_table, ()), (reference._load_multiwaist_table, ())]
    loaders += [(mixture._load_mixture_table, key) for key in mixture._MIXTURE_TABLES]
    for load, args in loaders:
        data, reason = load.__wrapped__(*args)
        assert reason is None and data is not None
    for module in (reference, mixture):
        monkeypatch.setattr(module, "source_signature", lambda *args: "unverified")
    for load, args in loaders:
        data, reason = load.__wrapped__(*args)
        assert data is None and "differs" in reason


@pytest.mark.parametrize("system", [pole_doppler.AffineShiftSystem, pole_doppler.ShiftInvertSystem])
def test_shift_system_inputs(system):
    eye = np.eye(2)
    with pytest.raises(TypeError, match="A01 must be real"):
        system(eye, eye.astype(complex), eye, [1, 2], [1j, 2])
    with pytest.raises(ValueError, match="square"):
        system(eye, eye, eye[:1], [1, 2], [1j, 2])
    with pytest.raises(ValueError, match="rhs/readout"):
        system(eye, eye, eye, [1, 2], [1j])


def test_resolvent_sign_width_and_optical_tail():
    from scipy.special import wofz

    poles = np.array([-5400. + 3j, 2100. + 3j])
    center, sigma = 30., 220.
    expected = (-1j * np.sqrt(np.pi / 2.) / sigma) * wofz(
        (poles - center) / (np.sqrt(2.) * sigma))
    mean = doppler.maxwell_resolvent_mean
    np.testing.assert_array_equal(mean(poles, center, sigma, backend="scipy"), expected)
    for backend in ("scipy", "weideman"):
        result = mean(poles, center, sigma, backend=backend)
        np.testing.assert_array_equal(mean(poles.conj(), center, sigma, backend=backend), result.conj())
    np.testing.assert_array_equal(mean(poles, center, 0., backend="scipy"), 1. / (poles - center))


def test_detuning_endpoints_gate_and_rejections():
    noise = np.arange(7, dtype=float)
    gap = np.array([0.5, 1.5, np.nan, 1., 1.51, 0.49, 1.])
    zero = np.zeros_like(noise)
    assert select_detuning(noise, gap, zero).minimum() == 0
    assert select_detuning(noise, gap, zero, exclude_edges=1).minimum() == 1
    selection = select_detuning(noise, gap, zero, exclude_edges=2)
    assert selection.minimum() == 3
    assert not near_edge(3, 7) and near_edge(5, 7)
    rejected = np.arange(7) == 3
    assert select_detuning(noise, gap, zero, exclude_edges=2, rejected=rejected).minimum() is None
    angle = select_detuning(noise[None, :], gap[None, :], zero[None, :],
                             exclude_edges=1, allow_nan_gap=True)
    assert angle.valid.tolist() == [[False, True, True, True, False, False, False]]
    _, best = v6._readouts(dict(tpd_mhz=noise, xi=noise, Gs=zero, Gc=zero))
    assert best["idx"] == 0 and not best["trusted"]


def test_tolerance_crossing_keeps_plateaus_and_skips_gaps():
    axis = np.arange(-4., 5.)
    noise = np.array([2., 0., np.nan, 0., 0., 1., 1., 2., 3.])
    assert v6._crossings(axis, noise, 0., 0., 1.) == (-3.5, 2.)
    assert np.isnan(v6._crossings(axis, noise, 0., 0., 3.)).all()
