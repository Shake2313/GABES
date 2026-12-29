"""Per-source jump order and the distinction between states and coefficients."""

import numpy as np
import pytest

from gabes.quantum.diffusion import (
    _harmonic_jump_diffusion, _PreparedJumpDiffusion, ordered_jump_diffusion,
)
from gabes.quantum.reservoirs import CollapseChannel, ExplicitReservoirs


def test_ordered_contraction_keeps_sources_and_nonphysical_fourier_coefficients():
    lower = np.array([[0., 1.], [0., 0.]])
    jumps = (lower, 0*lower, .5j*lower.T)
    reservoirs = ExplicitReservoirs(2, tuple(
        CollapseChannel(str(i), op, "transition", "two-level control")
        for i, op in enumerate(jumps)))
    ops = np.array([lower + lower.T, 1j*(lower.T - lower), np.diag([1., -1.])])
    states = np.array([np.diag([.8, .2]), .1j*lower, -.1j*lower.T])
    expected = np.empty((3, 3, 3, 3), complex)
    for r, jump in enumerate(jumps):
        for i, left in enumerate(ops):
            for j, right in enumerate(ops):
                a = jump.conj().T@left - left@jump.conj().T
                b = right@jump - jump@right
                expected[r, :, i, j] = np.trace(states@a@b, axis1=1, axis2=2)
    np.testing.assert_allclose(_harmonic_jump_diffusion(reservoirs, ops, states), expected)
    np.testing.assert_allclose(ordered_jump_diffusion(reservoirs, states[0], ops), expected[:, 0])
    prepared = _PreparedJumpDiffusion(reservoirs, ops)
    ops[:] = 0
    result = prepared.evaluate(states[0])
    np.testing.assert_allclose(result, expected[:, 0])
    assert not result.flags.writeable
    assert result[0, 0, 1] == 1j and result[2, 0, 1] == -.25j
    with pytest.raises(ValueError, match="trace-one"):
        prepared.evaluate(states[1])
    with pytest.raises(ValueError, match="positive semidefinite"):
        prepared.evaluate(np.diag([1.5, -.5]))
    empty = _PreparedJumpDiffusion(ExplicitReservoirs(2, ()), ops)
    assert empty.evaluate(states[0]).shape == (0, 3, 3)
