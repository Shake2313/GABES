"""Selected superoperators agree with the full row-major action and its callers."""

import numpy as np
import pytest

from gabes import core, fwm_spatial_atom, optical_bloch
from gabes.quantum.reservoirs import CollapseChannel, ExplicitReservoirs


def _identical(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_rectangular_block_carries_complex_drives_and_ordered_jumps(n):
    rng = np.random.default_rng(9143 + n)
    rows = rng.permutation(n*n)[:n+1]
    cols = rng.permutation(n*n)[:n]
    take = np.ix_(rows, cols)
    block = core.LiouvilleBlock(n, rows, cols)
    h, j, k, rho = rng.normal(size=(4, n, n)) + 1j*rng.normal(size=(4, n, n))
    jumps = ExplicitReservoirs(n, tuple(
        CollapseChannel(str(i), a, "test", "independent") for i, a in enumerate((j, k))
    ))
    p = np.arange(1., n+1)
    p /= p.sum()

    _identical(core.comm_super(h, block=block), core.comm_super(h)[take])
    _identical(jumps.dissipator(block=block), jumps.dissipator()[take])
    _identical(core.thermal_reset_superoperator(1.3, p, block=block),
               core.thermal_reset_superoperator(1.3, p)[take])

    state = np.zeros(n*n, complex)
    state[cols] = rho.ravel()[cols]
    x = state.reshape(n, n)
    expected = -1j*(h@x - x@h)
    np.testing.assert_allclose(core.comm_super(h, block=block)@state[cols],
                               expected.ravel()[rows], rtol=1e-13, atol=1e-13)
    decay = np.zeros_like(x)
    for a in (j, k):
        product = a.conj().T@a
        decay += a@x@a.conj().T - (product@x + x@product)/2
    np.testing.assert_allclose(jumps.dissipator(block=block)@state[cols],
                               decay.ravel()[rows], rtol=1e-13, atol=1e-13)


def test_loss_survives_when_emission_leaves_selected_subspace():
    j = np.array([[0., 1.], [0., 0.]], complex)
    excited = core.LiouvilleBlock(2, [3])
    assert core.dissipator(j, block=excited).item() == -1
    assert ExplicitReservoirs(2, ()).dissipator(block=excited).shape == (1, 1)
    with pytest.raises(ValueError):
        core.comm_super(np.eye(3), block=excited)
    with pytest.raises(ValueError):
        core.thermal_reset_superoperator(0., [1., 0., 0.], block=excited)
    for bad in ([-1], [4], [0.2], [[1]], [True]):
        with pytest.raises(ValueError):
            core.LiouvilleBlock(2, bad)


@pytest.mark.parametrize("isotope", ["Rb85", "Rb87"])
@pytest.mark.parametrize("line", ["D1", "D2"])
def test_pi_sector_is_closed_for_full_emission_sum(isotope, line):
    model = optical_bloch._pi_mirror_model(isotope, line)
    atom = optical_bloch.magneto_multilevel.build_multilevel_atom(isotope, line)
    channels, p = optical_bloch._emission_and_thermal(atom, isotope, line)
    n, r, basis = model.n_levels, model.dm0, model.u_even
    emission = ExplicitReservoirs(n, tuple(channels)).dissipator()
    outside = np.setdiff1d(np.arange(n*n), r)
    assert not np.any(emission[np.ix_(outside, r)])
    for full, expected in ((emission, model.l_emiss),
                           (core.thermal_reset_superoperator(1., p), model.l_reset_unit)):
        block = full[np.ix_(r, r)]
        _identical(core.real_operator_in_basis(block, basis, basis.conj().T), expected)
        assert np.linalg.norm(block@basis - basis@expected) < 1e-13*np.linalg.norm(block)


@pytest.mark.parametrize("mode", ["hyperfine_secular", "global_polarization"])
def test_complex_spatial_drive_maps_zero_to_minus_one(mode):
    blocks = fwm_spatial_atom._blocks(394.15, mode)
    m = blocks.model
    cut = np.ix_(m.sectors[-1], m.sectors[0])
    w = .5*m.weak_coupling
    expected = np.stack([core.comm_super(h)[cut] @ blocks.basis for h in (w.conj().T, w)])
    _identical(blocks.sources, expected)
