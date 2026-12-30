"""Reset injections use trace normalization only for incoming states."""
import numpy as np
import pytest

from gabes import core, optical_pumping, species
from gabes.schemes.sas import _basis_reset_atom, _basis_reset_pump_pops


@pytest.mark.parametrize("dtype", [np.uint8, bool, np.float32, np.complex128])
def test_selected_replacement_uses_the_same_identity_dtype_as_full_map(dtype):
    trace = np.array([1, 0, 0, 1], dtype=dtype)
    target = np.array([0, 0, 0, 1], dtype=dtype)
    if dtype == np.float32:
        target[0] = 1e-8
    rows = [0, 1, 3]
    block = core.LiouvilleBlock(2, rows)
    expected = core.reset_generator(target, trace)[np.ix_(rows, rows)]
    selected = core.reset_generator(target, trace, block=block)
    assert selected.dtype == expected.dtype
    assert selected.tobytes() == expected.tobytes()


def test_replacement_on_arbitrary_coordinates_preserves_trace():
    trace = np.array([1., 0., 1.])
    thermal = np.array([.3, 0., .7])
    reset = core.reset_generator(thermal, trace)
    np.testing.assert_allclose(trace @ reset, 0., atol=1e-16)
    np.testing.assert_allclose(reset @ thermal, 0., atol=1e-16)
    # A coherence cannot be normalized as a probability distribution.
    np.testing.assert_array_equal(reset[:, 1], [0., -1., 0.])
    with pytest.raises(ValueError):
        core.reset_generator(thermal, trace[:2])


@pytest.mark.parametrize("isotope", [species.RB85, species.RB87])
@pytest.mark.parametrize("line", ["D1", "D2"])
def test_source_batch_matches_separate_injections_across_chunks(isotope, line):
    man = species.build_manifold(isotope, line, transit_rate=0.)
    pump = species.pump_hamiltonian(man, .35*man.gamma)
    atom = man.atom.with_optical_dephasing(.73*man.gamma)
    rate = 2*np.pi*100e3
    axis = man.omega[0] + man.gamma*np.array([-1000., -5., -1., 0., 1., 5., 1000.])
    operators = np.stack([
        core.build_liouvillian(pump, _basis_reset_atom(atom, rate, g))
        for g in atom.ground
    ])
    expected = np.stack([
        np.diagonal(core.steady_state_batched(L, axis, atom.S_v, atom.n_levels),
                    axis1=-2, axis2=-1).real for L in operators
    ])
    for actual in (
        optical_pumping.steady_populations(operators, axis, atom.S_v, atom.n_levels, chunk=5),
        _basis_reset_pump_pops(man, pump, axis, rate, pump_atom=atom),
    ):
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()


def test_source_axis_survives_complex_fallback():
    # A non-Hermiticity-preserving perturbation must not be discarded.
    n = 2
    op = core.thermal_reset_superoperator(2., [.3, .7]).astype(complex)
    op[1, 0] += 1j
    sources = np.stack([op, op*2.])
    scan = np.array([-1., 0., 1.])
    shift = core.comm_super(np.diag([1., 0.]))
    with pytest.warns(core.HermiticityPreservationWarning):
        got = core.steady_state_batched(sources, scan, shift, n)
    reference = core.steady_state_from_liouvillian(
        sources[:, None] - scan[:, None, None]*shift, n)
    assert got.shape == (2, 3, n, n)
    assert got.tobytes() == reference.tobytes()
