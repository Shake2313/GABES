"""Independent detector projections and the limits of a diagonal phase scan."""

import numpy as np
import pytest

from gabes import _phase_projection as projection
from gabes.fwm_quadrature import experimental_quadrature_phase_scan
from gabes.jasperse import jasperse_distributed_noise
from gabes.psr_homodyne import psr_homodyne_readout
from gabes.psr_noise import psr_gaussian_readout
from gabes.psr_spectrum import PSR_NAMBU_MODES, PSR_RF_FRAME
from gabes.quantum.contracts import GeneratorFrequencyAxis
from gabes.quantum.traveling import NambuTransfer


def test_rotated_ellipses_keep_cross_terms_batch_axes_and_phase_order():
    # Deliberately use unequal batch dimensions, negative angles and duplicates.
    angles = np.array([[-23., 0., 120.], [15., 90., 179.]])
    minimum = np.array([[.4], [.6]])
    maximum = 1 / minimum
    t = np.deg2rad(angles)
    axis = np.stack((np.cos(t), np.sin(t)), axis=-1)
    covariance = (maximum[..., None, None]*np.eye(2)
                  + (minimum-maximum)[..., None, None]*axis[..., :, None]*axis[..., None, :])
    phase = np.array([0., 77., -10., 90., 167., 80., 180., 257., 170., 0.])
    a, b = projection.phase_variances(covariance, phase)
    assert a.shape == b.shape == (2, 3, len(phase))
    offset = np.deg2rad(phase-angles[..., None])
    expected = minimum[..., None]*np.cos(offset)**2 + maximum[..., None]*np.sin(offset)**2
    np.testing.assert_allclose(a, expected, rtol=4e-15)
    np.testing.assert_allclose(a+b, np.broadcast_to(np.trace(covariance, axis1=-2, axis2=-1)[..., None],
                                                    a.shape), rtol=2e-15)
    np.testing.assert_allclose(a[..., :3], b[..., 3:6], rtol=3e-15)
    np.testing.assert_allclose(a[..., :3], a[..., 6:9], rtol=3e-15)
    for second, expected in enumerate((a, b)):
        panel = projection.phase_variances(covariance, phase, orthogonal=bool(second))
        np.testing.assert_array_equal(panel, expected)
    values, vectors = projection.principal_axes(covariance, invalid="bad ellipse")
    np.testing.assert_allclose(values[..., 0], np.broadcast_to(minimum, angles.shape), rtol=3e-15)
    np.testing.assert_allclose(projection.minimum_angle_deg(vectors), angles % 180, atol=2e-13)


def _squeezed_pair(r, orientation=0.):
    # Two vacuum sidebands transformed by a lossless Bogoliubov pair.
    u, v = np.cosh(r), np.exp(2j*orientation)*np.sinh(r)
    transfer = np.eye(4, dtype=complex)
    transfer[np.ix_([1, 3], [1, 3])] = [[u, v], [v.conjugate(), u]]
    axis = GeneratorFrequencyAxis(2*np.pi*np.array([-1e6, 1e6]), PSR_RF_FRAME)
    t = np.stack((transfer, transfer))
    return NambuTransfer(axis, [1, 1, -1, -1], PSR_NAMBU_MODES, t, np.zeros_like(t), np.zeros_like(t))


@pytest.mark.parametrize("eta", [0., .61, 1.])
def test_sideband_carrier_and_detector_efficiency_against_squeezed_pair(eta):
    r, orientation, lo = .43, .7, -.19
    phase = np.array([0., 17., 90., 180.])
    result = psr_homodyne_readout(_squeezed_pair(r, orientation),
                                  detection_efficiency=eta, phase_degrees=phase, carrier_phase_rad=lo)
    offset = np.deg2rad(phase)+lo-orientation
    for label, sign in (("a", 1), ("b", -1)):
        source = np.cosh(2*r) + sign*np.sinh(2*r)*np.cos(2*offset)
        expected = 1-eta + eta*source
        np.testing.assert_allclose(result["noise_"+label][0], expected, atol=1e-14)
        np.testing.assert_allclose(result["noise_"+label+"_db"][0], 10*np.log10(expected), atol=1e-13)
    if eta:
        assert result["angle_defined"][0]
        assert result["min_angle_deg"][0] == pytest.approx((90+np.degrees(orientation-lo)) % 180)
    else:
        np.testing.assert_array_equal(result["sideband_covariance"][0], np.eye(4)/2)
        np.testing.assert_allclose(result["covariance"][0], np.eye(2), atol=1e-15)


def test_isotropic_conventions_and_rf_angle_resolution_stay_distinct():
    effective = psr_gaussian_readout(0., 0.)
    assert effective["min_angle_deg"] == 0.
    eps = np.finfo(float).eps
    # The eigenvalue splitting is 2 sinh(2r), straddling 64 eps.
    for r, defined in [(0., False), (12*eps, False), (20*eps, True)]:
        rf = psr_homodyne_readout(_squeezed_pair(r))
        assert bool(rf["angle_defined"][0]) == defined
        assert bool(np.isfinite(rf["min_angle_deg"][0])) == defined
    with pytest.raises(ValueError, match="^bad ellipse$"):
        projection.principal_axes(np.diag([0., 1.]), invalid="bad ellipse")
    for phase in ([], [np.inf], [[0.]]):
        with pytest.raises(ValueError, match="phase_degrees must be a nonempty finite vector"):
            psr_homodyne_readout(_squeezed_pair(.1), phase_degrees=phase)
        with pytest.raises(ValueError, match="phase_degrees must be a nonempty finite vector"):
            psr_gaussian_readout(.2, .1, phase_degrees=phase)


def test_fwm_diagonal_formula_requires_zero_difference_cross_term():
    squeeze = np.array([.5, .9])
    source = jasperse_distributed_noise(squeeze, .7, .4, seed_fano=1.2)
    readout = dict(source, effective_squeeze=squeeze, probe_transmission=.7,
                   conjugate_transmission=.4, eta_after_cell_QE=.8)
    result = experimental_quadrature_phase_scan(readout, [0., 2.], .7)
    assert result["available"]
    sigma = result["covariance"]
    # The model fills separate amplitude and phase blocks. Scalar loss and
    # linear interpolation preserve their zero cross block.
    np.testing.assert_array_equal(sigma[::2, 1::2], np.zeros((2, 2)))
    diff = np.hstack((np.eye(2), -np.eye(2))) / np.sqrt(2)
    reduced = diff @ sigma @ diff.T
    assert reduced[0, 1] == 0.
    a, b = projection.phase_variances(reduced, result["phase_degrees"])
    np.testing.assert_allclose(a, result["noise_a"], rtol=2e-15)
    np.testing.assert_allclose(b, result["noise_b"], rtol=2e-15)

    # Simultaneously rotating each physical arm preserves uncertainty but
    # introduces Q-P correlation omitted by the diagonal formula.
    rotation = np.kron(np.eye(2), np.array([[1., -1.], [1., 1.]])/np.sqrt(2))
    rotated = diff @ rotation @ sigma @ rotation.T @ diff.T
    a, _ = projection.phase_variances(rotated, [45.])
    diagonal = np.trace(rotated)/2
    assert abs(rotated[0, 1]) > .1
    assert a[0]-diagonal == pytest.approx(rotated[0, 1], abs=2e-15)
