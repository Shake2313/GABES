"""Independent checks of spatial drive duality and shot-noise units."""
from types import SimpleNamespace

import numpy as np
import pytest

from gabes import constants, detection
from gabes.fwm_spatial_noise_solve import _detector_response, _modal_drive_pair, _pixel_current


@pytest.mark.parametrize("count", [1, 7])
def test_modal_drive_is_the_weighted_map_and_its_complex_adjoint(count):
    rng = np.random.default_rng(1526)
    setup = SimpleNamespace(wavelengths_m=np.array([795., 793., 799.])*1e-9)
    dz = 1.7e-4
    n = 2*count
    a = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    v, u = rng.normal(size=(2, n)) + 1j*rng.normal(size=(2, n))
    forward, reverse = _modal_drive_pair(a, setup, dz)
    root = np.sqrt(2*np.pi/setup.wavelengths_m[1:])
    c = np.tile(root, count)
    r = np.tile(.5*dz*root*[1., -1.], count)
    assert forward(v).tobytes() == (1j*r*(a@(c*v))).tobytes()
    assert reverse(u).tobytes() == (-1j*c*(a.conj().T@(r*u))).tobytes()
    direct = 1j*np.diag(r) @ a @ np.diag(c)
    np.testing.assert_allclose(forward(v), direct @ v, rtol=1e-14)
    np.testing.assert_allclose(reverse(u), direct.conj().T @ u, rtol=1e-14)
    np.testing.assert_allclose(np.vdot(u, forward(v)), np.vdot(reverse(u), v), rtol=1e-14)


def test_pixel_weights_and_shot_reference_in_current_units():
    # Pixel area is already in the carrier amplitude, in sqrt(photons/s).
    beta = np.array([[[2+1j, 3-4j], [1-2j, -2j]], [[1j, -3], [0, 1+4j]]])
    eta = np.array([[[.63, .22], [0., .65]], [[1., .4], [.8, .3]]])
    balance = .83
    h = np.array([[.5-.2j, .8+.5j], [-.1j, -.7-.3j]])
    current, shot = _pixel_current(beta, balance, eta, h)
    e = constants.ELEMENTARY_CHARGE
    photo = e*np.sum(eta*abs(beta)**2, axis=(0, 1))
    for i, response in enumerate(h):
        for pixel in np.ndindex(beta.shape[:2]):
            weights = detection.intensity_difference_weights(beta[pixel], response, balance)
            upper = current[pixel]*response.conj()
            lower = current[pixel].conj()*response.conj()
            np.testing.assert_allclose(np.r_[upper, lower], weights, rtol=1e-15)
        psd = detection.weighted_shot_noise_current_psd(
            *photo, weight=balance, probe_response=response[0], conjugate_response=response[1])
        np.testing.assert_allclose(2*e**2*shot[i], psd, rtol=1e-15, atol=0.)
        # The detected field and the independent vacuum at the loss port add to shot.
        weights = abs(current*response)**2
        total = np.sum(eta**2*weights) + np.sum(eta*(1-eta)*weights)
        np.testing.assert_allclose(total, shot[i], rtol=1e-15)
    with pytest.raises(ValueError, match="no detected signal light"):
        _pixel_current(beta, balance, eta*0, h)


def test_pixel_detector_rejects_unphysical_loss_and_unpaired_responses():
    grid = SimpleNamespace(shape=(2, 3))
    rf = np.array([1., 2.])
    with pytest.raises(ValueError, match="efficiencies"):
        _detector_response(grid, rf, [1.01, .8], None)
    with pytest.raises(ValueError, match="arm_response"):
        _detector_response(grid, rf, .9, np.ones((1, 2)))
