"""Atoms that cross the pump and a finite seed, for the noise of the spatial FWM model.

The mean seed field belongs to the mean state here and everything is linearized
once about that state. With the four port operators
``B = (A_probe, A_conjugate*, A_probe^dagger, A_conjugate*^dagger)`` and the mean
couplings ``v_b(t)`` of :func:`gabes.fwm_spatial_noise.seed_noise`,

    d rho/dt = W0(t) rho + sum_b v_b(t) [B_b, rho],      rho(0) = entry state.

A field fluctuation or a detector acts through ``O_a(t) = sum_b o_ab(t) B_b``.
Its analysis frequency is a factor ``exp(i W t)`` common to all four ports, since
the seed links the field at ``+W`` to the conjugate field at ``-W``. By quantum
regression

    R_ab = int int_{t>t'} <[O_a(t), O_b^dagger(t')]>,
    G_ab = int int_{t>t'} <O_a(t) O_b^dagger(t')>,
    L_ab = int int_{t>t'} <O_b^dagger(t') O_a(t)>

all follow from ``dY/dt = W(t) Y + source`` with the *same* generator ``W`` as the
mean state, seed included, and the sources ``[O_b^dagger, rho]``, ``O_b^dagger rho``
and ``rho O_b^dagger``. So ``R = G-L`` holds on every mesh and for every truncation
of the harmonics, and the output commutator closes.

``rho`` and ``Y`` are kept as slowly varying amplitudes of harmonics of the beat:
operators even in the number of weak dipoles at harmonic 0, odd ones at +-1. Even
operators at +-2 oscillate 3 GHz or more away from every transition;
``second_harmonic`` keeps them for a check.

The pump is a given classical field. It feels neither the seed nor the
fluctuations, and it brings no noise of its own.
"""

from dataclasses import dataclass

import numpy as np

from . import core
from .fwm_spatial_noise import _TABLEAU, _WEIGHTS
from .quantum.contracts import readonly_array

_SHIFT = (-1, -1, 1, 1)                                # harmonic of the beat of each port
_DAGGER = [2, 3, 0, 1]


@dataclass(frozen=True)
class SeededKernels:
    """Mean pulse ``int <O_a>`` and R, G, L above for one atom, shape (detector, detector)."""

    pulse: np.ndarray
    response: np.ndarray
    greater: np.ndarray
    lesser: np.ndarray

    def __add__(self, other):
        return SeededKernels(self.pulse+other.pulse, self.response+other.response,
                             self.greater+other.greater, self.lesser+other.lesser)


@dataclass(frozen=True)
class _Harmonics:
    """One vector for all kept amplitudes, with the port operators on it."""

    static: np.ndarray
    pump: tuple
    left: np.ndarray            # (port, n, n): B_b X
    right: np.ndarray           # (port, n, n): X B_b
    readout: np.ndarray         # (port, n): Tr(B_b X)
    entry: np.ndarray

    @classmethod
    def of(cls, atom, detuning_rad_s, beat_rad_s, second_harmonic):
        blocks = [(0, 0), (1, 1), (1, -1)]+([(0, 2), (0, -2)] if second_harmonic else [])
        parts = atom.even, atom.odd
        sizes = [len(parts[p][0]) for p, _ in blocks]
        stop = np.cumsum(sizes)
        where = {key: slice(b-a, b) for key, a, b in zip(blocks, sizes, stop)}
        n = stop[-1]
        static, x, y = (np.zeros((n, n), complex) for _ in range(3))
        left, right = np.zeros((4, n, n), complex), np.zeros((4, n, n), complex)
        readout, entry = np.zeros((4, n), complex), np.zeros(n, complex)
        for (p, h), s in where.items():
            g = parts[p]
            static[s, s] = g[0]-float(detuning_rad_s)*g[1]+1j*h*float(beat_rad_s)*np.eye(len(g[0]))
            x[s, s], y[s, s] = g[2], g[3]
            for b in range(4):
                into = where.get((1-p, h+_SHIFT[b]))
                if into is not None:
                    left[b, into, s], right[b, into, s] = atom.left[p][b], atom.right[p][b]
                if p == 1 and h == -_SHIFT[b]:
                    readout[b, s] = atom.readout[b]
        entry[where[0, 0]] = atom.entry
        return cls(static, (x, y), left, right, readout, entry)


def seeded_kernels(atom, detuning_rad_s, beat_rad_s, time_s, pump_rabi_rad_s, seed, detectors,
                   *, second_harmonic=False):
    """Integrate the mean state and all detectors along one chord, to all orders in the seed.

    ``atom`` is a :class:`gabes.fwm_spatial_noise.SeededAtom`. ``pump`` has shape
    (steps, 3), ``seed`` (steps, 3, 4) and ``detectors`` (steps, 3, 4, count) at
    ``radau_times``, with ``exp(i W t)`` in ``detectors``. This is a dense reference
    for single chords: one solve of all harmonics per step.
    """
    dt = np.diff(readonly_array(time_s, real=True))
    pump, v, o = (np.asarray(a, complex) for a in (pump_rabi_rad_s, seed, detectors))
    if pump.shape != (len(dt), 3) or v.shape != (len(dt), 3, 4) or o.shape[:3] != v.shape or o.ndim != 4:
        raise ValueError("pump (steps,3), seed (steps,3,4) and detectors (steps,3,4,count) required")
    if not (np.isfinite(pump).all() and np.isfinite(v).all() and np.isfinite(o).all()):
        raise ValueError("finite fields required")
    m = _Harmonics.of(atom, detuning_rad_s, beat_rad_s, second_harmonic)
    n, count = len(m.entry), o.shape[-1]
    commutator = m.left-m.right
    rho, y = m.entry, np.zeros((n, 2*count), complex)
    pulse, out = np.zeros(count, complex), np.zeros((2, count, count), complex)
    with core.blas_single_thread():
        for h, om, vs, os in zip(dt, pump, v, o):
            system = np.eye(3*n, dtype=complex)
            for j in range(3):
                block = m.static+om[j].real*m.pump[0]+om[j].imag*m.pump[1]+np.tensordot(vs[j], commutator, 1)
                for i in range(3):
                    system[i*n:(i+1)*n, j*n:(j+1)*n] -= h*_TABLEAU[i, j]*block
            inverse = np.linalg.inv(system)
            states = (inverse@np.tile(rho, 3)).reshape(3, n)
            drive = os[:, _DAGGER].conj()
            source = np.stack([np.einsum("ibc,bpq,iq->ipc", drive, side, states)
                               for side in (m.left, m.right)], axis=2).reshape(3, n, 2*count)
            stages = (inverse@(y+h*np.einsum("ij,jpc->ipc", _TABLEAU, source)).reshape(3*n, -1)).reshape(3, n, -1)
            rho, y = states[-1], stages[-1]
            read = np.einsum("iba,bp->iap", os, m.readout)
            pulse += h*np.einsum("i,iap,ip->a", _WEIGHTS, read, states)
            out += h*np.einsum("i,iap,ipkc->kac", _WEIGHTS, read, stages.reshape(3, n, 2, count))
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite seeded kernels")
    return SeededKernels(pulse, out[0]-out[1], out[0], out[1])


def mean_couplings(field):
    """Seed couplings ``v`` of a mean receiver field ``F m`` (..., 2) in the order of ``B``."""
    f = -1j*np.asarray(field, complex)
    return np.concatenate((-f.conj(), f), axis=-1)


def paired_receivers(functions, turn=1.):
    """Detectors of the four-row field ``(a_s, a_c^dagger, a_s^dagger, a_c)`` at one ``W``.

    ``functions`` (steps, 3, 2, count) are the receivers of the first two rows as in
    ``chord_kernels``. The result has ``2*count`` detectors, the conjugate rows last,
    with signs ``(+, -, -, +)``. ``turn`` is ``exp(i W t)`` at (steps, 3).
    """
    f = np.asarray(functions, complex)
    steps, stages, _, count = f.shape
    out = np.zeros((steps, stages, 4, 2*count), complex)
    out[:, :, :2, :count], out[:, :, 2:, count:] = f.conj(), f
    return out*np.broadcast_to(turn, (steps, stages))[..., None, None]
