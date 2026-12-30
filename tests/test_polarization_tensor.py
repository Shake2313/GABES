"""Polarization moments versus two independent mirror bases and the full pump."""
import numpy as np
import pytest

from gabes import angular, core, fwm_zeeman_response as fwm, magneto_multilevel, optical_bloch
from gabes.polarization_tensor import pi_even_tensor_basis


def _coordinates(model):
    return pi_even_tensor_basis(model.level_F, model.level_m,
                                np.arange(24) >= 12, model.sectors[0])


def test_all_ordered_pairs_have_the_recoupled_phase_and_signed_parity():
    model = fwm.build_model()
    sector = model.sectors[0]
    frame = _coordinates(model)
    w = frame.basis
    assert w.shape == (88, 44)
    np.testing.assert_array_equal(frame.ranks, np.repeat(np.arange(7), [4, 8, 8, 8, 8, 6, 2]))
    np.testing.assert_array_equal(frame.trace, np.r_[np.sqrt([5., 7., 5., 7.]), np.zeros(40)])
    np.testing.assert_allclose(np.eye(24).ravel()[sector] @ w, frame.trace, atol=2e-15, rtol=0)
    np.testing.assert_allclose(w.conj().T @ w, np.eye(44), atol=2e-15, rtol=0)

    # Auzinsh, Budker & Rochester (arXiv:0908.2666, Eq. A6) couple
    # Fa and K to Fb, independently of the Fa x Fb coupling in the builder.
    groups = [(2, 0), (3, 5), (2, 12), (3, 17)]  # F, first level
    offsets = np.searchsorted(frame.ranks, np.arange(7))
    for a, (fa, ia) in enumerate(groups):
        for b, (fb, ib) in enumerate(groups):
            for k in range(abs(fa-fb), fa+fb+1):
                t = np.zeros((24, 24))
                for m in range(-min(fa, fb), min(fa, fb)+1):
                    t[ia+fa+m, ib+fb+m] = (
                        (-1)**(fa-fb) * np.sqrt((2*k+1)/(2*fb+1))
                        * angular.clebsch_gordan(fa, m, k, 0, fb, m))
                v = t.ravel()[sector]
                if k % 2 != ((a < 2) != (b < 2)):
                    np.testing.assert_allclose(w.conj().T @ v, 0., atol=2e-15)
                elif a <= b:
                    j = offsets[k]
                    if a == b:
                        np.testing.assert_allclose(w[:, j], v, atol=2e-15, rtol=0)
                    else:
                        adj = t.T.ravel()[sector]
                        np.testing.assert_allclose(w[:, j], (v+adj)/np.sqrt(2), atol=2e-15, rtol=0)
                        np.testing.assert_allclose(w[:, j+1], 1j*(v-adj)/np.sqrt(2), atol=2e-15, rtol=0)
                    offsets[k] += 1 if a == b else 2
                else:
                    np.testing.assert_allclose(w @ (w.conj().T @ v), v, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(offsets, np.cumsum(np.bincount(frame.ranks)))


def _change_of_basis(frame, mirror, dual):
    w = frame.basis
    forward = core.checked_real_projection(w.conj().T @ mirror)
    reverse = core.checked_real_projection(dual @ w)
    for product in (forward @ reverse, reverse @ forward):
        np.testing.assert_allclose(product, np.eye(len(frame.ranks)), atol=3e-15, rtol=0)
    np.testing.assert_allclose(w @ forward, mirror, atol=3e-15, rtol=0)
    return forward, reverse


@pytest.mark.parametrize("isotope", ("Rb85", "Rb87"))
@pytest.mark.parametrize("line", ("D1", "D2"))
def test_optical_bloch_orthonormal_mirror_and_observables(isotope, line):
    atom = magneto_multilevel.build_multilevel_atom(isotope, line)
    model = optical_bloch._pi_mirror_model(isotope, line)
    fs, ms = np.array(atom.ground + atom.excited).T
    frame = pi_even_tensor_basis(fs, ms, np.arange(len(fs)) >= len(atom.ground), model.dm0)
    s, t = _change_of_basis(frame, model.u_even, model.u_even.conj().T)
    gap = abs(frame.ranks[:, None]-frame.ranks)
    for op in (model.l_emiss, model.l_base, model.l_det, model.l_reset_unit,
               model.s_doppler, model.l_pi_unit):
        reduced = s @ op @ t
        forbidden = gap != int(op is model.l_pi_unit)
        assert np.max(abs(reduced[forbidden])) < 1e-14*np.max(abs(op))
    np.testing.assert_allclose(model.trace_vec @ t, frame.trace, atol=3e-15, rtol=0)
    for row, rank in ((model.w_exc, 0), (model.w_chi_unit, 1)):
        transformed = row @ t
        assert np.max(abs(transformed)) > 0.1
        np.testing.assert_allclose(transformed[frame.ranks != rank], 0., atol=2e-15)


@pytest.mark.parametrize("emission_mode", fwm.EMISSION_MODES)
def test_fwm_closure_and_rank_selection_for_each_generator(emission_mode):
    model = fwm.build_model(emission_mode=emission_mode)
    frame = _coordinates(model)
    w = frame.basis
    sector = model.sectors[0]
    _change_of_basis(frame, *fwm._mirror_even_basis(
        tuple(model.level_F), tuple(model.level_m), tuple(sector)))
    gap = abs(frame.ranks[:, None]-frame.ranks)
    for op in (model.sector_bases[0], model.sector_lindblad[0],
               model.atom.S_v[np.ix_(sector, sector)], model.sector_pump[0]):
        reduced = core.real_operator_in_basis(op, w, w.conj().T)
        scale = np.max(abs(op))
        np.testing.assert_allclose(op @ w, w @ reduced, atol=1e-14*scale, rtol=0)
        assert np.max(abs(reduced[gap != int(op is model.sector_pump[0])])) < 1e-14*scale
    # A transverse drive leaks into a sector that this basis excludes.
    weak = core.comm_super(model.weak_coupling + model.weak_coupling.conj().T)
    assert np.max(abs(weak[np.ix_(model.sectors[1], sector)] @ w)) > 0.1


def test_strong_pump_preserves_the_full_state_including_rank_six():
    model = fwm.build_model()
    frame = _coordinates(model)
    w = frame.basis
    sector = model.sectors[0]
    mhz = 2*np.pi*1e6
    excited = np.diag(np.repeat([0., 1.], 12))
    h = fwm.pump_hamiltonian(300*mhz, model) - (-100*mhz)*excited
    full = core.comm_super(h) + model.atom.lindblad
    with core.blas_single_thread():
        rho = core.steady_state_from_liouvillian(full, 24)
        op = core.real_operator_in_basis(full[np.ix_(sector, sector)], w, w.conj().T)
        x = core.stationary_solve(op, frame.trace)
    lifted = np.zeros((24, 24), complex)
    lifted.flat[sector] = w @ x
    np.testing.assert_allclose(lifted, rho, atol=2e-13, rtol=0)
    assert np.max(abs(x[frame.ranks == 6])) > 1e-3
    probe = model.pump_coupling.T.ravel()[sector] @ w
    np.testing.assert_allclose(probe[frame.ranks != 1], 0., atol=2e-15)
    np.testing.assert_allclose(probe @ x, np.trace(model.pump_coupling @ rho), rtol=1e-12)


def test_cached_basis_is_immutable_and_respects_reordered_levels_and_sector():
    model = fwm.build_model()
    frame = _coordinates(model)
    for array in (frame.basis, frame.ranks, frame.trace):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    rng = np.random.default_rng(85)
    levels = rng.permutation(24)
    rows = rng.permutation(88)
    i, j = np.divmod(model.sectors[0][rows], 24)
    inv = np.argsort(levels)
    sector = inv[i]*24 + inv[j]
    changed = pi_even_tensor_basis(model.level_F[levels], model.level_m[levels],
                                   levels >= 12, sector)
    sector[:] = 0
    np.testing.assert_array_equal(changed.basis, frame.basis[rows])
    np.testing.assert_array_equal(_coordinates(model).basis, frame.basis)


@pytest.mark.parametrize("which, bad", [
    (0, [1, 1, 1.5]), (0, [1, 1, np.inf]), (1, [-1, 0, 0]), (1, [-1, 0, 2]),
    (1, [0, 1]), (2, [0, 0, 0]), (2, [False, True, False]),
    (3, [0, 4]), (3, [0, 4, 4]), (3, [0, 4, 7]), (3, [[0, 4, 8]]), (3, [0., 4., 8.]),
])
def test_invalid_multiplets_or_sector_fail_before_projection(which, bad):
    args = [[1, 1, 1], [-1, 0, 1], [False]*3, [0, 4, 8]]
    args[which] = bad
    with pytest.raises(ValueError):
        pi_even_tensor_basis(*args)
