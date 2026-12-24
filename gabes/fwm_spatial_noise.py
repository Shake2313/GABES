"""Langevin noise of atoms that cross the beams, for the spatial FWM model.

An atom on a chord enters fresh at ``t=0`` and leaves at ``T``. Its state is not
stationary, so the noise is a two-time integral along the chord and not a rate.
With receiver functions ``F_a(t)`` (optical mode, axial slab and arm sampled on
the chord, grating phase included) and port operators ``A_a`` in Nambu order
(probe, conjugate*), one atom gives the force ``int F_a* A_a dt`` and

    R_ab = int int_{t>t'} F_a*(t) <[A_a(t), A_b^dagger(t')]> F_b(t')
    G_ab = int int_{t>t'} F_a*(t) <A_a(t) A_b^dagger(t')>   F_b(t')
    L_ab = int int_{t>t'} F_a*(t) <A_b^dagger(t') A_a(t)>   F_b(t').

``R`` is the weak response behind the gain. The ordered second moments of the
force are ``G+G^dagger`` and ``L+L^dagger``. By quantum regression all three obey
one equation along the chord,

    dY/dt = W(t) Y + F_b(t) s_b[rho(t)],   Y(0) = 0,

with the weak generator ``W(t)`` of the gain. Only the source differs:
``[A_b^dagger, rho]`` for R, ``A_b^dagger rho`` for G, ``rho A_b^dagger`` for L,
and ``R = G-L``. The pump-driven change of the state enters through ``rho(t)``
in the source and through the pump in ``W(t)``. The noise therefore needs extra
right-hand sides on the factorization that the gain already uses, and nothing
else. Atoms arrive independently, so the full second moment counts, without
subtraction of a mean force; here the mean vanishes by the selection rule.

For atoms arriving at a rate ``r`` with couplings ``g`` and signs ``s``,

    P_ab  = -r s_a g_a g_b R_ab,
    N>_ab =  r s_a s_b g_a g_b (G+G^dagger)_ab,   N< likewise with L,

and ``N>-N< = -(P J + J P^dagger)`` holds to roundoff in any quadrature.
``P`` links slabs in both directions. :func:`solve_slabs` drives the atoms with
the mean of the two face fields of each slab, which is the same function that
collects their emission. The output commutator is then exact on every mesh:
``T J T^dagger + G_out (N>-N<) G_out^dagger = J``.

This is a dense NumPy reference for short cases. It knows no optical basis:
the caller samples the receivers. Not included: pump noise, the finite seed and
the atom-number noise that a bright seed's mean polarization would carry.
"""

from dataclasses import dataclass

import numpy as np

from . import constants, core
from .detection import excess_covariance
from .quantum.contracts import readonly_array

_NODES = np.array([(4.-np.sqrt(6.))/10., (4.+np.sqrt(6.))/10., 1.])
# Collocation: A_ij = int_0^{c_i} l_j. The last row holds the weights.
_TABLEAU = (np.vander(_NODES, 3, increasing=True)*_NODES[:, None]/np.arange(1, 4)
            @ np.linalg.inv(np.vander(_NODES, 3, increasing=True)))
_WEIGHTS = _TABLEAU[-1]


@dataclass(frozen=True)
class ChordAtom:
    """Pump state and weak sector of one atom, in any coordinates.

    ``state`` and ``weak`` hold (static, detuning, Re pump, Im pump) generators:
    ``static-detuning*D+Re(Omega)*X+Im(Omega)*Y``. ``left`` and ``right`` map the
    state to ``A_b^dagger rho`` and ``rho A_b^dagger``, shape (port, weak, state).
    ``readout`` is ``Tr(A_a .)``, shape (port, weak).
    """

    state: tuple
    weak: tuple
    left: np.ndarray
    right: np.ndarray
    readout: np.ndarray
    entry: np.ndarray

    @classmethod
    def from_operators(cls, liouvillian, detuning_operator, pump_lowering, ports, entry):
        """Full density-matrix coordinates of a small atom.

        ``H = -detuning*D + (Omega P^dagger+Omega* P)/2`` acts on top of the
        static row-major ``liouvillian``.
        """
        pump = np.asarray(pump_lowering, complex)
        ports, entry = np.asarray(ports, complex), np.asarray(entry, complex)
        n = len(entry)
        generators = (np.asarray(liouvillian, complex), core.comm_super(np.asarray(detuning_operator, complex)),
                      core.comm_super(.5*(pump+pump.conj().T)), core.comm_super(.5j*(pump.conj().T-pump)))
        one = np.eye(n)
        left = np.stack([np.kron(a.conj().T, one) for a in ports])
        right = np.stack([np.kron(one, a.conj()) for a in ports])
        return cls(generators, generators, left, right, ports.swapaxes(1, 2).reshape(len(ports), -1),
                   entry.reshape(-1))

    @classmethod
    def zeeman24(cls, temperature_k, *, entry_f3_fraction=None):
        """The 24-state atom of ``fwm_spatial_atom``: same generators, readout and entry.

        The two weak sectors are mirror images for these products as they are
        for the commutator, because state and pump are even and both weak
        operators odd. One sector with a doubled readout is therefore complete.
        """
        from . import fwm_spatial_atom as spatial
        blocks = spatial._blocks(temperature_k)
        model = blocks.model
        rows, columns = model.sectors[-1], model.sectors[0]
        n = len(model.level_F)
        one = np.eye(n)
        raising = [a.conj().T for a in (model.weak_coupling, model.weak_coupling.conj().T)]
        left = np.stack([np.kron(a, one)[np.ix_(rows, columns)]@blocks.basis for a in raising])
        right = np.stack([np.kron(one, a.T)[np.ix_(rows, columns)]@blocks.basis for a in raising])
        return cls(blocks.pump, blocks.weak, left, right, blocks.readout,
                   spatial._entry_state(blocks, entry_f3_fraction))


@dataclass(frozen=True)
class ChordKernels:
    """R, G and L above for one atom, shape (receiver, receiver), units of ``(F dt)^2``."""

    response: np.ndarray
    greater: np.ndarray
    lesser: np.ndarray

    def __add__(self, other):
        return ChordKernels(self.response+other.response, self.greater+other.greater,
                            self.lesser+other.lesser)


def radau_times(time_s):
    """Sample times of the receivers and the pump, shape (steps, 3)."""
    t = readonly_array(time_s, real=True)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("time must increase strictly from zero")
    return t[:-1, None]+np.diff(t)[:, None]*_NODES


def chord_kernels(atom, detuning_rad_s, beat_rad_s, time_s, pump_rabi_rad_s, receivers):
    """Integrate all receivers along one chord with one factorization per step.

    Pump ``(steps, 3)`` and receivers ``(steps, 3, port, count)`` are sampled at
    :func:`radau_times`; a slab indicator may jump at a step boundary.
    ``beat_rad_s`` is the optical beat plus the signed analysis frequency. The
    scheme is the order-five Radau rule of the gain operator, and the readout
    uses its weights.
    """
    times = radau_times(time_s)
    dt = np.diff(np.asarray(time_s, float))
    pump = readonly_array(pump_rabi_rad_s)
    f = readonly_array(receivers)
    ports = len(atom.readout)
    if pump.shape != times.shape or f.ndim != 4 or f.shape[:3] != (*times.shape, ports):
        raise ValueError("pump (steps,3) and receivers (steps,3,port,count) required")
    beat, detuning = float(beat_rad_s), float(detuning_rad_s)
    if not np.isfinite([beat, detuning]).all():
        raise ValueError("finite detuning and beat required")
    count = f.shape[-1]
    ns, nw = len(atom.entry), atom.readout.shape[1]
    static_s = atom.state[0]-detuning*atom.state[1]
    static_w = atom.weak[0]-detuning*atom.weak[1]+1j*beat*np.eye(nw)
    dtype = np.result_type(static_s, atom.state[2], atom.entry)
    rho = np.asarray(atom.entry, dtype)
    y = np.zeros((nw, 2*count), complex)
    out = np.zeros((2, count, count), complex)
    maps = np.stack((atom.left, atom.right))          # (ordering, port, weak, state)

    def stages(static, x, z, h, drive):
        """The coupled system of the three stage values of one step."""
        n = len(static)
        system = np.zeros((3*n, 3*n), np.result_type(static, x, z))
        for j in range(3):
            block = static+drive[j].real*x+drive[j].imag*z
            for i in range(3):
                system[i*n:(i+1)*n, j*n:(j+1)*n] = -h*_TABLEAU[i, j]*block
        system[np.arange(3*n), np.arange(3*n)] += 1.
        return system

    with core.blas_single_thread():
        for step, h in enumerate(dt):
            om = pump[step]
            rs = np.linalg.solve(stages(static_s, *atom.state[2:], h, om), np.tile(rho, 3)).reshape(3, ns)
            rho = rs[-1]
            products = np.einsum("opws,is->iopw", maps, rs)
            source = np.einsum("iopw,ipc->iwoc", products, f[step]).reshape(3, nw, 2*count)
            rhs = y+h*np.einsum("ij,jwc->iwc", _TABLEAU, source)
            ys = np.linalg.solve(stages(static_w, *atom.weak[2:], h, om), rhs.reshape(3*nw, -1))
            ys = ys.reshape(3, nw, 2, count)
            y = ys[-1].reshape(nw, 2*count)
            collected = np.einsum("pw,iwoc->ipoc", atom.readout, ys)
            out += h*np.einsum("i,ipa,ipoc->oac", _WEIGHTS, f[step].conj(), collected)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite chord kernels")
    return ChordKernels(out[0]-out[1], out[0], out[1])


def photon_coupling(wavenumbers_rad_m):
    """``g`` in ``P = -r s g g R`` for the reference dipole ``d0/sqrt(3)`` of the 24-state atom.

    ``r`` is the arrival rate of the chord in 1/s: number density times support
    volume times ``Path.weight`` over ``Path.duration_s``. Receivers are the mode
    amplitudes in 1/m times the grating phase.
    """
    k = readonly_array(wavenumbers_rad_m, real=True)
    if np.any(k <= 0):
        raise ValueError("positive optical wavenumbers required")
    return np.sqrt(k*constants.DIPOLE_D1**2/(6*constants.EPS_0*constants.HBAR))


@dataclass(frozen=True)
class SlabNoise:
    """Photon-flux drive operator and ordered force moments between all receivers.

    Receivers are ordered (slab, channel); a channel is a mode in one arm with
    sign ``+1`` for probe and ``-1`` for conjugate*.
    """

    drive: np.ndarray
    greater: np.ndarray
    lesser: np.ndarray
    signs: np.ndarray
    slabs: int

    def audit(self):
        """Commutator closure and the lowest eigenvalue of each ordering, relative."""
        j = np.tile(self.signs, self.slabs)
        required = -(self.drive*j+j[:, None]*self.drive.conj().T)
        scale = max(np.linalg.norm(self.greater), np.linalg.norm(self.lesser), np.finfo(float).tiny)
        lowest = []
        for noise in (self.greater, self.lesser):
            values = np.linalg.eigvalsh(noise)
            lowest.append(float(values[0]/max(values[-1], np.finfo(float).tiny)))
        return {"commutator": float(np.linalg.norm(self.greater-self.lesser-required)/scale),
                "minimum_eigenvalue": tuple(lowest)}


def slab_noise(kernels, coupling, signs, slabs):
    """Turn rate-weighted chord kernels into photon-flux slab matrices.

    ``kernels`` is the sum over chords of (arrival rate) times ChordKernels.
    ``coupling`` has one positive entry per channel, see :func:`photon_coupling`.
    """
    signs, g = np.asarray(signs, float), np.asarray(coupling, float)
    if signs.ndim != 1 or g.shape != signs.shape or np.any(abs(signs) != 1) or np.any(g <= 0):
        raise ValueError("one sign and positive coupling per channel required")
    n = len(signs)*int(slabs)
    if kernels.response.shape != (n, n):
        raise ValueError("receivers must be ordered (slab, channel)")
    s, w = np.tile(signs, slabs), np.tile(g, slabs)
    weight = np.outer(w, w)
    ordered = [np.outer(s, s)*weight*(k+k.conj().T) for k in (kernels.greater, kernels.lesser)]
    return SlabNoise(-s[:, None]*weight*kernels.response, *ordered, signs, int(slabs))


@dataclass(frozen=True)
class SlabTransfer:
    """``a_out = transfer a_in + green F`` for the forces ``F`` of all slabs."""

    transfer: np.ndarray
    green: np.ndarray


def solve_slabs(drive, slabs, *, free=None):
    """Solve ``a_{j+1} = U_j (a_j + sum_k P_jk m_k + F_j)`` for all slabs at once.

    ``m_k = (a_k + U_k^dagger a_{k+1})/2`` is the mean field of slab k. ``free``
    holds the unitary free propagation ``U_j`` of each slab in the channel basis
    and defaults to the identity. Forward and backward links of ``P`` are treated
    alike, so this is a boundary-value solve and not a march.
    """
    p = np.asarray(drive, complex)
    n = p.shape[0]//int(slabs)
    if p.shape != (n*slabs, n*slabs):
        raise ValueError("square drive operator over (slab, channel) required")
    u = np.broadcast_to(np.eye(n), (slabs, n, n)) if free is None else np.asarray(free, complex)
    if u.shape != (slabs, n, n) or np.max(abs(u@u.conj().swapaxes(1, 2)-np.eye(n))) > 1e-10:
        raise ValueError("one unitary free propagation per slab required")
    # In the interaction picture a_j -> (U_{j-1}...U_0)^dagger a_j every U is one.
    frames = [np.eye(n, dtype=complex)]
    for step in u:
        frames.append(step@frames[-1])
    frame = np.zeros_like(p)
    for j in range(slabs):
        frame[j*n:(j+1)*n, j*n:(j+1)*n] = frames[j]
    q = frame.conj().T@p@frame
    # a_{j+1} = a_0 + sum_{i<=j} d_i with d = Q m + F and m = E a_0 + B d.
    lower = np.tril(np.ones((slabs, slabs)), -1)+.5*np.eye(slabs)
    mean = np.kron(lower, np.eye(n))
    entry = np.tile(np.eye(n), (slabs, 1))
    increments = np.linalg.solve(np.eye(n*slabs)-q@mean, np.hstack((q@entry, frame.conj().T)))
    total = frames[-1]@increments.reshape(slabs, n, -1).sum(axis=0)
    return SlabTransfer(total[:, :n]+frames[-1], total[:, n:])


@dataclass(frozen=True)
class OutputNoise:
    """``greater=<a a^dagger>`` and ``lesser=<a^dagger a>`` at the exit, with C = V-I/2."""

    greater: np.ndarray
    lesser: np.ndarray
    excess: np.ndarray
    commutator_error: float


def output_noise(solution, noise, *, input_excess=None):
    """Exit covariance for vacuum or coherent input, plus optional ``C(0)``."""
    t, g, s = solution.transfer, solution.green, noise.signs
    adjoint = t.conj().T
    greater = (t*(s > 0))@adjoint+g@noise.greater@g.conj().T
    lesser = (t*(s < 0))@adjoint+g@noise.lesser@g.conj().T
    error = float(np.max(np.abs(greater-lesser-np.diag(s))))
    excess = excess_covariance((greater+lesser)/2)
    if input_excess is not None:
        excess = excess+t@np.asarray(input_excess, complex)@adjoint
    return OutputNoise(greater, lesser, excess, error)


def detected_receiver(solution, detection, receivers):
    """The single chord function whose noise is all that one detector sees.

    ``detection`` is ``u``, one entry per output channel. The detected force is
    ``u^dagger G_out F = mu^dagger F`` with ``mu = G_out^dagger u``, so the double
    integral of ``sum_b mu_b g_b s_b F_b`` replaces the whole receiver matrix.
    Pass receivers that already carry ``g_b s_b``.
    """
    mu = solution.green.conj().T@np.asarray(detection, complex)
    return np.einsum("...b,b->...", np.asarray(receivers), mu)[..., None]
