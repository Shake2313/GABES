"""Ordered jump contractions and full-resolvent parity at the atomic and field planes."""
import numpy as np
import pytest

from gabes import constants, core
from gabes.fwm_quantum.field import reduced_readout_operators
from gabes.fwm_quantum.model import reduced_pump_noise, reduced_pump_system
from gabes.psr_spectrum import _jump_gram
from gabes.quantum.adjoint_noise import adjoint_port_solutions
from gabes.quantum.contracts import GeneratorFrequencyAxis
from gabes.quantum.diffusion import jump_commutator, ordered_jump_diffusion
from gabes.quantum.reservoirs import CollapseChannel, ExplicitReservoirs
from gabes.quantum.traveling import eliminate_atomic_noise


def _bytes(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_projected_ports_share_commutators_but_keep_grouped_gram_order():
    rng = np.random.default_rng(104)
    jumps = rng.normal(size=(7, 3, 3)) + 1j*rng.normal(size=(7, 3, 3))
    jumps[2] = 0.
    ports = rng.normal(size=(2, 3, 3)) + 1j*rng.normal(size=(2, 3, 3))
    state = np.array([1., 1j, 0.])
    rho = np.outer(state, state.conj()) / 2  # Singular physical state.
    for ops in (ports, ports.conj().transpose(0, 2, 1)):
        per_jump = np.array([[u @ j - j @ u for u in ops] for j in jumps])
        _bytes(jump_commutator(ops, jumps[:, None]), per_jump)
        expected = np.array([[sum(np.trace(rho @ k[i].conj().T @ k[j]) for k in per_jump)
                              for j in range(len(ops))] for i in range(len(ops))])
        actual = _jump_gram(jumps, ops, rho)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        _bytes(actual, np.einsum("kiab,kjab->ij", per_jump.conj(), per_jump @ rho))
    reservoirs = ExplicitReservoirs(3, (
        CollapseChannel("probe", jumps[0], "bath", "projected-port test"),))
    with pytest.raises(ValueError, match="Hermitian operators"):
        ordered_jump_diffusion(reservoirs, rho, ports)


def test_signed_four_level_responses_keep_full_solve_and_both_source_orders():
    tau = 2*np.pi
    args = dict(pump_rabi_rad_s=tau*1e6, effective_one_photon_detuning_rad_s=-tau*.6e9,
                transit_rate_s_inverse=tau*1e4)
    atom = reduced_pump_noise(**args)
    _, reservoirs = reduced_pump_system(**args)
    # A weak off-resonant channel, exact DC, adjacent frequencies and the opposite branch.
    beat = constants.OMEGA_HF - tau*500e6
    axis = GeneratorFrequencyAxis([-beat, -1.e-6, 0., 1.e-6, beat], "sector")
    ops = reduced_readout_operators()
    g, signs, density = np.array([210., 220.]), np.array([1, -1]), 2.e11
    local = eliminate_atomic_noise(atom, ops, g, signs, axis,
                                   linear_density_m_inverse=density, mode_labels=("probe", "conjugate"))
    assert local.reservoir_names == tuple(ch.name for ch in reservoirs.channels)
    spectrum = atom.spectrum(axis)
    rho, f = atom.stationary_state, atom.operators
    c = -1j*np.diag(signs*g) @ np.einsum("jab,iba->ji", ops, f)
    drive = np.column_stack([
        np.einsum("iab,ba->i", f, -1j*g[j]*(op.conj().T @ rho - rho @ op.conj().T))
        for j, op in enumerate(ops)])
    eye = np.eye(len(f))
    diffusion = atom.channel_diffusion
    total = diffusion.sum(axis=0)
    for k, omega in enumerate(axis.omega_rad_s):
        matrix = -atom.drift - 1j*omega*eye
        r = np.linalg.solve(matrix, eye)
        _bytes(spectrum.ordered[k], r @ total @ r.conj().T)
        _bytes(spectrum.symmetrized[k], r @ ((total+total.T)/2) @ r.conj().T)
        y = c @ r
        _bytes(local.drift[k], density*y @ drive)
        _bytes(local.noise_greater_by_reservoir[:, k], density*(y @ diffusion @ y.conj().T))
        _bytes(local.noise_lesser_by_reservoir[:, k],
               density*(y @ diffusion.swapaxes(-1, -2) @ y.conj().T))
        for rows in (y, core.solve_projected_rows(matrix, c)):
            scale = np.linalg.norm(rows)*np.linalg.norm(matrix) + np.linalg.norm(c)
            assert np.linalg.norm(rows @ matrix - c) < 1e-13*scale
        # Independently contract the original jumps at the two optical ports.
        ports = (y @ f.reshape(len(f), -1)).reshape(2, 4, 4)
        for j, channel in enumerate(reservoirs.channels):
            jump = channel.operator[None]
            greater = density*_jump_gram(jump, ports.conj().transpose(0, 2, 1), rho)
            lesser = density*_jump_gram(jump, ports, rho).T
            # These equivalent contractions sum the terms in different orders.
            # Compare on the scale before cancellation in the two complex dot
            # products of length len(f). The original path above is byte-exact.
            for direct, projected, ordered in (
                    (greater, local.noise_greater_by_reservoir[j, k], diffusion[j]),
                    (lesser, local.noise_lesser_by_reservoir[j, k], diffusion[j].T)):
                scale = density*(abs(y) @ abs(ordered) @ abs(y.T))
                assert np.all(abs(projected-direct) <= 4*len(f)*np.finfo(float).eps*scale)


def test_adjoint_keeps_mean_deflation_and_algebraic_transpose_at_dc():
    matrix = np.array([[-2., 1., 0.], [2., -1., 0.], [0., 0., -4.+3j]])
    identity, stationary = np.array([1., 1., 0.]), np.array([1., 2., 0.])/3
    ports = np.array([[1., 2j, 1j], [.3, .4, -.7j]])
    omega = np.array([-1.e-6, 0., 1.e-6])
    rows, residual = adjoint_port_solutions(matrix, ports, omega, stationary=(identity, stationary),
                                            return_residual=True)
    centered = ports - (ports @ stationary)[:, None]*identity
    assert residual < 1.e-14
    np.testing.assert_allclose(rows @ stationary, 0., atol=1.e-14)
    for solution, frequency in zip(rows, omega):
        a = matrix + 1j*frequency*np.eye(len(matrix))
        np.testing.assert_allclose(solution @ a, -centered, atol=1.e-14, rtol=1.e-14)
        shifted = a - 5.*np.outer(stationary, identity)
        scale = np.max(abs(shifted), axis=0)
        expected = core.solve_projected_rows(shifted/scale, -centered/scale)
        np.testing.assert_allclose(solution, expected, atol=1.e-14, rtol=1.e-14)
    # A second conserved mode survives the rank-one deflation.
    singular = np.diag([0., 0., -1.])
    with pytest.raises(np.linalg.LinAlgError):
        adjoint_port_solutions(singular, ports, 0., stationary=(identity, stationary))
