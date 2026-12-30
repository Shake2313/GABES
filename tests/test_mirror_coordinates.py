"""Independent checks for the two real coordinate systems of the pi pump."""
import numpy as np
import pytest

from gabes import core, fwm_zeeman_response as fwm, magneto_multilevel, optical_bloch


def _pump_coordinates():
    atom = magneto_multilevel.build_multilevel_atom("Rb85", "D1")
    sector, u, ms = optical_bloch._build_pi_mirror_basis(atom)
    model = fwm.build_model()
    levels = atom.ground + atom.excited
    np.testing.assert_array_equal(model.level_F, [f for f, m in levels])
    np.testing.assert_array_equal(model.level_m, ms)
    np.testing.assert_array_equal(model.sectors[0], sector)
    v, dual = fwm._mirror_even_basis(tuple(model.level_F), tuple(ms), tuple(sector))
    return model, sector, u, v, dual


def test_signed_reflection_fixes_the_correct_half_of_the_pump_sector():
    model, sector, u, v, dual = _pump_coordinates()
    # Independently reverse each F multiplet, in both manifolds. The four
    # m=0 levels are fixed, but some of their coherences change sign.
    flip = np.concatenate([np.arange(last, first - 1, -1)
                           for first, last in ((0, 4), (5, 11), (12, 16), (17, 23))])
    phase = np.repeat([1, -1, -1, 1], [5, 7, 5, 7])
    i, j = np.divmod(sector, 24)
    partner = np.searchsorted(sector, 24*flip[i] + flip[j])
    unsigned = np.eye(88)[partner]
    signed = (phase[i]*phase[j])[:, None]*unsigned
    even = (np.eye(88) + signed)/2
    zero = model.level_m[i] == 0
    np.testing.assert_array_equal(signed @ signed, np.eye(88))
    assert zero.sum() == 16
    assert np.trace(even[np.ix_(zero, zero)]) == 8
    assert np.trace(even) == 44
    assert np.trace((np.eye(88) + unsigned)/2) == 52
    # A zero-drive test alone would also accept an unsigned swap.
    pump = model.sector_pump[0]
    np.testing.assert_array_equal(signed @ pump @ signed.T, pump)
    assert np.max(abs(unsigned @ pump @ unsigned.T - pump)) > np.max(abs(pump))
    np.testing.assert_allclose(u @ u.conj().T, even, rtol=0, atol=3e-16)
    np.testing.assert_array_equal(v @ dual, even)
    for basis in (u, v):
        full = np.zeros((576, 44), complex)
        full[sector] = basis
        operators = full.T.reshape(44, 24, 24)
        np.testing.assert_array_equal(operators, operators.conj().swapaxes(-1, -2))


def test_coordinates_intertwine_each_generator_input_and_readout():
    model, sector, u, v, dual = _pump_coordinates()
    left = u.conj().T
    s, t = left @ v, dual @ u
    np.testing.assert_array_equal(s.imag, 0)
    np.testing.assert_array_equal(t.imag, 0)
    np.testing.assert_array_equal(np.count_nonzero(s, axis=0), 1)
    np.testing.assert_array_equal(np.count_nonzero(s, axis=1), 1)
    for product in (s @ t, t @ s):
        np.testing.assert_allclose(product, np.eye(44), rtol=0, atol=3e-16)

    # Compare the *same* operator in two bases. The two experiments need
    # not assume the same atomic Hamiltonian or emission channels.
    for operator in (model.sector_bases[0], model.sector_pump[0], model.sector_lindblad[0],
                     model.atom.S_v[np.ix_(sector, sector)]):
        first, second = left @ operator @ u, dual @ operator @ v
        scale = np.max(abs(operator))
        np.testing.assert_allclose(first @ s, s @ second, rtol=0, atol=2e-15*scale)
        np.testing.assert_allclose(operator @ v, v @ second, rtol=0, atol=2e-15*scale)
    initial = model.thermal.ravel()[sector]
    np.testing.assert_allclose(left @ initial, s @ (dual @ initial), rtol=1e-15, atol=0)
    rows = np.stack([np.eye(24).ravel(), model.pump_coupling.T.ravel(),
                     np.diag(np.repeat([0., 1.], 12)).ravel()])[:, sector]
    np.testing.assert_allclose((rows @ u) @ s, rows @ v, rtol=1e-15, atol=0)


@pytest.mark.parametrize("emission_mode", fwm.EMISSION_MODES)
def test_weak_reflection_interchanges_sectors_instead_of_projecting_them(emission_mode):
    model = fwm.build_model(emission_mode=emission_mode)
    perm, signs = fwm._weak_sector_mirror(model.level_F, model.level_m, model.sectors)
    np.testing.assert_array_equal(np.sort(perm), np.arange(80))
    np.testing.assert_array_equal(abs(signs), 1)
    for terms in (model.sector_bases, model.sector_pump, model.sector_lindblad):
        reflected = signs[:, None]*terms[1][np.ix_(perm, perm)]*signs
        # Reflected sums of jump contributions can differ in their last bit.
        # This checks the symmetry of one model, not old/new code parity.
        if terms is model.sector_lindblad:
            np.testing.assert_allclose(reflected, terms[-1], rtol=4*np.finfo(float).eps, atol=0)
        else:
            np.testing.assert_array_equal(reflected, terms[-1])


def test_missing_reset_and_elliptical_light_do_not_force_an_even_pump(monkeypatch):
    unpumped = fwm.prepare_pump(0., [0.], transit_rate=0., mirror_pump=True)
    assert unpumped.diagnostics["steady_sector_dimension"] == 88
    np.testing.assert_array_equal(unpumped.pump_state[0], unpumped.model.thermal)

    def forbidden(*args):
        pytest.fail("elliptical input took the linear-polarization reduction")

    monkeypatch.setattr(optical_bloch, "_pi_mirror_model", forbidden)
    params = dict(intensity_mw_cm2=2., jones_xy=(.8, .6j), ground_relaxation_hz=3e5)
    with core.blas_single_thread():
        reduced = optical_bloch.solve_optical_pump("Rb85", "D1", 450., solver="auto", **params)
        full = optical_bloch.solve_optical_pump("Rb85", "D1", 450., solver="full", **params)
    np.testing.assert_allclose(reduced["rho"], full["rho"], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(reduced["chi_probe"], full["chi_probe"], rtol=1e-12, atol=1e-18)
