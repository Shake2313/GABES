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

On optical planes the same identity needs one thing from the gain solver: the
map that carries the field to an atom and the map that carries its emission back
must be adjoint, :class:`Chord` ``gather``. Free propagation on a periodic FFT
window is unitary, so no commutator is lost there, neither at the window edge
nor when the field leaves the mode set of the atoms. An absorbing edge does lose
it, and :class:`WeakPlanes` adds the vacuum of what the edge removes.
:func:`detector_noise` needs one backward solve and one column per chord, not the
receiver matrix.

This is a dense NumPy reference for short cases. Not included: pump noise and the
finite seed in the solver. Its leading effect on the force noise of one atom, the
random arrival of polarized atoms included, is separate: :func:`seed_noise`.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres

from . import constants, core, hyperfine, paraxial
from .detection import excess_covariance
from .feedback import feedback_matrix
from .fwm_spatial_contracts import DEFAULT_EMISSION
from .fwm_spatial_modes import SLOPE_COUPLING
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
    def zeeman24(cls, temperature_k, *, entry_f3_fraction=None,
                 emission_mode=DEFAULT_EMISSION):
        """The 24-state atom of ``fwm_spatial_atom``: same generators, readout and entry.

        The two weak sectors are mirror images for these products as they are
        for the commutator, because state and pump are even and both weak
        operators odd. One sector with a doubled readout is therefore complete.
        """
        from . import fwm_spatial_atom as spatial
        blocks = spatial._blocks(temperature_k, emission_mode)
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
    count = f.shape[-1]
    nw = atom.readout.shape[1]
    y = np.zeros((nw, 2*count), complex)
    out = np.zeros((2, count, count), complex)
    maps = np.stack((atom.left, atom.right))          # (ordering, port, weak, state)
    with core.blas_single_thread():
        for step, (h, rs, system) in enumerate(_steps(atom, detuning_rad_s, beat_rad_s, dt, pump)):
            products = np.einsum("opws,is->iopw", maps, rs)
            source = np.einsum("iopw,ipc->iwoc", products, f[step]).reshape(3, nw, 2*count)
            rhs = y+h*np.einsum("ij,jwc->iwc", _TABLEAU, source)
            ys = np.linalg.solve(system(), rhs.reshape(3*nw, -1)).reshape(3, nw, 2, count)
            y = ys[-1].reshape(nw, 2*count)
            collected = np.einsum("pw,iwoc->ipoc", atom.readout, ys)
            out += h*np.einsum("i,ipa,ipoc->oac", _WEIGHTS, f[step].conj(), collected)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite chord kernels")
    return ChordKernels(out[0]-out[1], out[0], out[1])


def _steps(atom, detuning_rad_s, beat_rad_s, dt, pump):
    """Step length, state at the three stages and the coupled weak system of each step."""
    beat, detuning = float(beat_rad_s), float(detuning_rad_s)
    if not np.isfinite([beat, detuning]).all():
        raise ValueError("finite detuning and beat required")
    ns, nw = len(atom.entry), atom.readout.shape[1]
    static_s = atom.state[0]-detuning*atom.state[1]
    static_w = atom.weak[0]-detuning*atom.weak[1]+1j*beat*np.eye(nw)
    rho = np.asarray(atom.entry, np.result_type(static_s, atom.state[2], atom.entry))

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

    for h, om in zip(dt, pump):
        rs = np.linalg.solve(stages(static_s, *atom.state[2:], h, om), np.tile(rho, 3)).reshape(3, ns)
        rho = rs[-1]
        yield h, rs, lambda h=h, om=om: stages(static_w, *atom.weak[2:], h, om)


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
    increments = np.linalg.solve(feedback_matrix(q, mean), np.hstack((q@entry, frame.conj().T)))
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


@dataclass(frozen=True)
class Chord:
    """One path of the gain ensemble as the noise needs it.

    ``gather`` is sparse, shape (steps*3*2, slabs*points*2). It maps the mean
    field of every slab, in square root of photon flux per plane point, to the
    receiver function at the Radau times: interpolation times grating phase times
    coupling. Its adjoint collects the emission. ``rate_hz`` is the arrival rate.
    """

    atom: ChordAtom
    detuning_rad_s: float
    beat_rad_s: float
    time_s: np.ndarray
    pump_rabi_rad_s: np.ndarray
    rate_hz: float
    gather: object

    def sample(self, field):
        return (self.gather@np.asarray(field, complex).ravel()).reshape(-1, 3, 2)

    @property
    def rule(self):
        return np.diff(self.time_s)[:, None, None]*_WEIGHTS[:, None]

    @property
    def _march(self):
        return self.atom, self.detuning_rad_s, self.beat_rad_s, np.diff(self.time_s), self.pump_rabi_rad_s

    def respond(self, receiver):
        """``Tr(A_a Y)`` at the stages for one driving function, shape (steps, 3, 2)."""
        atom, commutator = self.atom, self.atom.left-self.atom.right
        y = np.zeros(atom.readout.shape[1], complex)
        out = np.empty(np.shape(receiver), complex)
        with core.blas_single_thread():
            for step, (h, rs, system) in enumerate(_steps(*self._march)):
                source = np.einsum("pws,is,ip->iw", commutator, rs, receiver[step])
                ys = np.linalg.solve(system(), (y+h*_TABLEAU@source).ravel()).reshape(3, -1)
                y = ys[-1]
                out[step] = ys@atom.readout.T
        return out

    def respond_adjoint(self, receiver):
        """The transposed march: ``sum rule conj(f) respond(g) = sum rule conj(this(f)) g``.

        It runs from exit to entry on the transposed systems of the gain, so a
        solver that keeps its factors needs no new factorization.
        """
        atom, commutator = self.atom, self.atom.left-self.atom.right
        carry = np.zeros(atom.readout.shape[1], complex)
        out = np.empty(np.shape(receiver), complex)
        with core.blas_single_thread():
            for step, (h, rs, system) in reversed(list(enumerate(_steps(*self._march)))):
                rhs = h*_WEIGHTS[:, None]*(np.conj(receiver[step])@atom.readout)
                rhs[-1] += carry
                z = np.linalg.solve(system().T, rhs.ravel()).reshape(3, -1)
                carry = z.sum(axis=0)
                out[step] = (np.einsum("iw,pws,is->ip", _TABLEAU.T@z, commutator, rs)/_WEIGHTS[:, None]).conj()
        return out


def material_chords(material, pump_field, *, analysis_rad_s=0.):
    """Chords of a ``fwm_spatial_local._Material`` on full cell paths, pixel or modal.

    The pump is sampled as in the gain. On the pixel grid the weak field is
    bilinear between pixel centres; with a modal basis the points are modes. One
    signed analysis frequency moves the weak pair and leaves the pump alone.
    """
    from .fwm_spatial_history import _RABI_PER_FIELD
    setup = replace(material.setup, delta_rad_s=material.setup.delta_rad_s+float(analysis_rad_s))
    group, basis = material.groups[0], material.basis
    if material.integrator != "radau5" or len(material.groups) != 1 or group.layer is not None:
        raise ValueError("radau5 on full cell chords required")
    atom = ChordAtom.zeeman24(setup.temperature_k, entry_f3_fraction=setup.entry_f3_fraction,
                              emission_mode=setup.emission_mode)
    pump = pump_field if basis is None else basis.project(pump_field)
    slabs, (ny, nx) = len(material.z)-1, material.grid.shape
    points = ny*nx if basis is None else basis.count
    scale = photon_coupling(2*np.pi/setup.wavelengths_m[1:])
    if basis is None:
        scale = scale/np.sqrt(material.grid.pixel_area_m2)
    density, k = hyperfine.number_density(setup.temperature_k), setup.wavevectors_rad_m
    for path, t, ids, coords, _, _ in material._segments():
        _, options = material._samples(path, t, coords, pump, None, {})
        times = np.minimum(radau_times(t), path.duration_s)
        xyz = path.at(times)
        phases = (setup.grating_phases(xyz)*scale).reshape(-1, 2)
        layer = np.repeat(ids[0], 3)
        rows, columns, values = [], [], []
        for arm in range(2):
            if basis is None:
                u = [np.clip((xyz[..., d].ravel()-axis[0])/(axis[1]-axis[0]), 0, len(axis)-1)
                     for d, axis in enumerate((material.grid.x_m, material.grid.y_m))]
                low = [np.minimum(v.astype(int), n-2) for v, n in zip(u, (nx, ny))]
                part = [v-i for v, i in zip(u, low)]
                local = np.stack([(low[1]+j)*nx+low[0]+i for j in (0, 1) for i in (0, 1)], axis=1)
                weight = np.stack([(part[1] if j else 1-part[1])*(part[0] if i else 1-part[0])
                                   for j in (0, 1) for i in (0, 1)], axis=1)
            else:
                weight = basis._basis(xyz.reshape(-1, 3), arm+1)
                local = np.broadcast_to(np.arange(points), weight.shape)
            row = np.broadcast_to(2*np.arange(len(layer))[:, None]+arm, weight.shape)
            rows.append(row.ravel())
            columns.append((2*(layer[:, None]*points+local)+arm).ravel())
            values.append((phases[:, arm, None]*weight).ravel())
        gather = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                            shape=(2*len(layer), 2*slabs*points))
        yield Chord(atom, setup.detuning_rad_s-k[0]@path.velocity_m_s, setup.beat_rad_s, t,
                    np.asarray(options["stage_samples"][0])*_RABI_PER_FIELD,
                    density*group.measure*path.weight/path.duration_s, gather)


@dataclass(frozen=True)
class WeakPlanes:
    """Free weak propagation on the planes, in square root of photon flux per point.

    ``half`` is the unit-modulus FFT half step of ``propagate_weak``, shape
    (ny, nx, 2). One slab is ``edge * D (D a + d)``. The atoms of the slab see
    the mean of the field just before and just after the kick ``d``. ``edge`` is
    an optional real transmission of at most one, applied at every slab exit.
    ``modes`` (points, count, 2) restricts the atoms to an orthonormal or
    non-orthonormal mode set. The planes stay complete.

    For linear_moment, each slab has two blocks in order (mean, slope).
    Only the mean kick reaches the next face. The local cross terms use
    the same normalized Legendre functions as the coupled gain solve.
    """

    half: np.ndarray
    slabs: int
    edge: np.ndarray | None = None
    modes: np.ndarray | None = None
    linear_moment: bool = False

    def __post_init__(self):
        if np.shape(self.half)[2:] != (2,) or np.max(abs(abs(np.asarray(self.half))-1.)) > 1e-12:
            raise ValueError("unit-modulus half steps (ny, nx, 2) required")
        if self.edge is not None and (np.shape(self.edge) != np.shape(self.half)[:2]
                                      or np.min(self.edge) < 0 or np.max(self.edge) > 1):
            raise ValueError("edge transmission between zero and one required")

    @classmethod
    def of(cls, setup, grid, slabs, *, edge=None, basis=None):
        half = []
        for sign, k, beam in zip((1, -1), 2*np.pi/setup.wavelengths_m[1:], (setup.probe, setup.conjugate)):
            half.append(paraxial._half_diffraction(grid, sign*k, setup.cell.length_m/slabs,
                                                   slope_x=np.tan(beam.angle_rad)))
        modes = None
        if basis is not None:
            modes = np.stack([np.einsum("yj,xj->yxj", y[:, basis._iy], x[:, basis._ix]).reshape(-1, basis.count)
                              for x, y in basis._axes[1:]], axis=-1)*np.sqrt(grid.pixel_area_m2)
        return cls(np.stack(half, axis=-1), slabs, edge, modes)

    def _lift(self, d):
        if self.modes is None:
            return d.reshape(np.shape(self.half))
        return np.einsum("pja,ja->pa", self.modes, d.reshape(self.modes.shape[1:])).reshape(np.shape(self.half))

    def _project(self, a):
        if self.modes is None:
            return a.ravel()
        return np.einsum("pja,pa->ja", self.modes.conj(), a.reshape(-1, 2)).ravel()

    def forward(self, entrance, kicks):
        """Slab drive moments and exit field."""
        a, d = np.array(entrance, complex), np.asarray(kicks, complex).reshape(self.slabs, -1)
        if self.linear_moment:
            d, slope = np.split(d, 2, axis=1)
        means = []
        for kick in d:
            a, step = paraxial._diffract(a, self.half), self._lift(kick)
            means.append(self._project(a+step/2))
            a = paraxial._diffract(a+step, self.half)
            if self.edge is not None:
                a = a*self.edge[..., None]
        if self.linear_moment:
            means = np.stack((np.asarray(means)-SLOPE_COUPLING*slope, SLOPE_COUPLING*d), axis=1)
        return np.asarray(means).ravel(), a

    def backward(self, exit_field, means):
        """Adjoint of :meth:`forward`; also the flux per arm that the edge removes."""
        a, q = np.array(exit_field, complex), np.asarray(means, complex).reshape(self.slabs, -1)
        if self.linear_moment:
            q, slope = np.split(q, 2, axis=1)
        kicks, lost = [], np.zeros(2)
        for mean in q[::-1]:
            if self.edge is not None:
                lost += np.einsum("yx,yxa->a", 1-self.edge**2, abs(a)**2)
                a = a*self.edge[..., None]
            a, seen = paraxial._diffract(a, self.half.conj()), self._lift(mean)
            kicks.append(self._project(a+seen/2))
            a = paraxial._diffract(a+seen, self.half.conj())
        kicks = np.array(kicks[::-1])
        if self.linear_moment:
            kicks = np.stack((kicks+SLOPE_COUPLING*slope, -SLOPE_COUPLING*q), axis=1)
        return kicks.ravel(), a, lost


def _signs(size):
    return np.tile([1., -1.], size//2)


def chord_drive(chords, mean):
    """``P m``: the kicks of all atoms, at the same points as ``mean``."""
    out = np.zeros(np.size(mean), complex)
    for c in chords:
        out -= c.rate_hz*(c.gather.conj().T@(c.rule*c.respond(c.sample(mean))).ravel())
    return _signs(out.size)*out


def chord_drive_adjoint(chords, receiver):
    """``P^dagger mu``."""
    f = _signs(np.size(receiver))*np.ravel(receiver)
    out = np.zeros(f.size, complex)
    for c in chords:
        out -= c.rate_hz*(c.gather.conj().T@(c.rule*c.respond_adjoint(c.sample(f))).ravel())
    return out


def _fixed_point(apply, start, tolerance):
    """Solve ``x-apply(x) = start``."""
    size = start.size
    operator = LinearOperator((size, size), matvec=lambda x: x-apply(x), dtype=complex)
    x, info = gmres(operator, start, rtol=tolerance, atol=0., restart=60, maxiter=5)
    if info:
        raise ArithmeticError("weak plane solve did not converge")
    return x


def weak_solution(planes, chords, entrance, *, tolerance=1e-12):
    """Slab means and exit field for one entrance field."""
    none = np.zeros(np.shape(planes.half), complex)
    start = chord_drive(chords, planes.forward(entrance, _no_kicks(planes))[0])
    kicks = _fixed_point(lambda d: chord_drive(chords, planes.forward(none, d)[0]), start, tolerance)
    return planes.forward(entrance, kicks)


def _no_kicks(planes):
    points = planes.half.shape[0]*planes.half.shape[1] if planes.modes is None else planes.modes.shape[1]
    return np.zeros(planes.slabs*(1+int(planes.linear_moment))*points*2, complex)


@dataclass(frozen=True)
class DetectorNoise:
    """``X = u^dagger a_out`` of one detector: ``<X X^dagger>``, ``<X^dagger X>``.

    ``commutator_error`` is relative to ``|u|^2``. ``receiver`` is ``mu``, one
    function per slab. ``lost`` is the vacuum let in by an absorbing edge.
    """

    greater: float
    lesser: float
    commutator_error: float
    receiver: np.ndarray
    lost: np.ndarray
    flux: float


def difference_spectrum(plus, minus, *, arrival=0.):
    """``S = 1+2 u^dagger C u/I0`` at ``W`` from the detector noise at ``+W`` and ``-W``.

    For ``u = J <a_out>`` the difference current is ``X(W)+X(-W)^dagger``.
    ``arrival`` is :func:`arrival_noise`.
    """
    return (plus.greater+minus.lesser+arrival)/plus.flux


def detector_receiver(planes, drive_adjoint, detector, *, tolerance=1e-12):
    """``mu = G_out^dagger u``, ``T^dagger u`` on the entrance plane and the edge loss per arm."""
    u = np.asarray(detector, complex)
    none = np.zeros(np.shape(planes.half), complex)
    start = planes.backward(u, _no_kicks(planes))[0]
    mu = _fixed_point(lambda x: planes.backward(none, drive_adjoint(x))[0], start, tolerance)
    return mu, *planes.backward(u, drive_adjoint(mu))[1:]


def detector_noise(planes, chords, detector, *, kernels=chord_kernels, drive_adjoint=None, tolerance=1e-12):
    """Noise of one detector from a backward solve and one column per chord.

    ``detector`` is ``u`` on the exit plane. ``mu = G_out^dagger u`` follows from
    ``mu-L^dagger P^dagger mu = O^dagger u`` with the free maps of
    :class:`WeakPlanes`, and the same solve carries ``u`` back to the entrance,
    where the vacuum of all planes enters. ``kernels`` has the signature of
    :func:`chord_kernels`; a compiled march with a source table can replace it.
    ``drive_adjoint`` applies ``P^dagger`` when the gain solver holds an assembled
    operator; the default runs the transposed march on every chord.
    """
    chords = tuple(chords)
    if drive_adjoint is None:
        def drive_adjoint(receiver):
            return chord_drive_adjoint(chords, receiver)
    u = np.asarray(detector, complex)
    mu, entrance, lost = detector_receiver(planes, drive_adjoint, u, tolerance=tolerance)
    vacuum = np.sum(abs(entrance)**2, axis=(0, 1))+lost
    force = np.zeros(2)
    for c in chords:
        f = c.sample(_signs(mu.size)*mu)[..., None]
        one = kernels(c.atom, c.detuning_rad_s, c.beat_rad_s, c.time_s, c.pump_rabi_rad_s, f)
        force += 2*c.rate_hz*np.array([one.greater[0, 0].real, one.lesser[0, 0].real])
    greater, lesser = vacuum+force
    arms = np.sum(abs(u)**2, axis=(0, 1))
    return DetectorNoise(float(greater), float(lesser), float((greater-lesser-arms[0]+arms[1])/arms.sum()),
                         mu, lost, float(arms.sum()))


def arrival_noise(chords, receivers, mean, analysis_rad_s=0.):
    """Atom-number noise that the seed's mean polarization adds to ``X+X^dagger``.

    Atoms arrive at random. Each sends the pulse that ``mean`` (slab means of
    :func:`weak_solution` at the carrier) drives in it, and the detector sees the
    two sidebands ``q(+-W) = mu(+-W)^dagger p(+-W)`` of that pulse. The arrivals add
    ``sum over chords of r |q(W)+q(-W)*|^2``; divide by ``I0``. ``receivers`` is
    the pair of ``mu`` at ``+W`` and ``-W``. The seed's change of the one-atom
    variance has the same order in the seed and can be larger, see
    :func:`seed_force_noise`.
    """
    total = 0.
    for c in chords:
        pulse = c.rule*c.respond(c.sample(mean))
        phase = np.exp(1j*float(analysis_rad_s)*radau_times(c.time_s))[..., None]
        plus, minus = (np.sum(c.sample(_signs(np.size(mu))*np.ravel(mu)).conj()*pulse*turn)
                       for mu, turn in zip(receivers, (phase, phase.conj())))
        total += c.rate_hz*abs(plus+np.conj(minus))**2
    return float(total)


@dataclass(frozen=True)
class SeededAtom:
    """Both parities of one atom, for orders of the seed beyond the first.

    ``even`` and ``odd`` hold (static, detuning, Re pump, Im pump) generators of
    the operators that are even and odd in the number of weak dipoles. For the
    four operators ``B`` = (A_probe, A_conjugate*, A_probe^dagger,
    A_conjugate*^dagger), ``left`` and ``right`` hold the maps ``B X`` and ``X B``
    from even to odd coordinates and back, and ``readout`` is ``Tr(B X)`` on odd
    coordinates. Annihilating rows carry harmonic -1 of the beat, daggers +1.
    """

    even: tuple
    odd: tuple
    left: tuple
    right: tuple
    readout: np.ndarray
    entry: np.ndarray

    @classmethod
    def from_basis(cls, generators, ports, entry, even, odd):
        """Project full row-major generators on orthonormal operator bases (columns)."""
        ports = np.asarray(ports, complex)
        four = np.concatenate((ports, ports.conj().swapaxes(1, 2)))
        one = np.eye(four.shape[-1])
        bases = even, odd

        def project(matrix, out, into):
            return bases[out].conj().T@matrix@bases[into]
        for g in generators:
            for i in range(2):
                moved = np.asarray(g)@bases[i]
                if np.max(abs(moved-bases[i]@(bases[i].conj().T@moved))) > 1e-9*max(np.max(abs(moved)), 1e-300):
                    raise ValueError("the generators do not conserve the declared parity")
        left = tuple(np.stack([project(np.kron(b, one), 1-i, i) for b in four]) for i in range(2))
        right = tuple(np.stack([project(np.kron(one, b.T), 1-i, i) for b in four]) for i in range(2))
        return cls(tuple(project(g, 0, 0) for g in generators), tuple(project(g, 1, 1) for g in generators),
                   left, right, four.swapaxes(1, 2).reshape(4, -1)@odd, even.conj().T@np.asarray(entry).reshape(-1))

    @classmethod
    def zeeman24(cls, temperature_k, *, entry_f3_fraction=None,
                 emission_mode=DEFAULT_EMISSION):
        """The 24-state atom of the gain, both weak sectors, with its reflection symmetry."""
        from . import fwm_spatial_atom as spatial, fwm_zeeman_response as zeeman
        blocks = spatial._blocks(temperature_k, emission_mode)
        m = blocks.model
        n = len(m.level_F)
        reflection, sign = zeeman._magnetic_reflection(m.level_F, m.level_m)
        jump = np.rint(m.level_m[:, None]-m.level_m).astype(int)
        bases = []
        for parity, sectors in ((1, (0, 2)), (-1, (1,))):
            columns = []
            for i, j in zip(*np.nonzero(np.isin(abs(jump), sectors))):
                a, b = i*n+j, reflection[i]*n+reflection[j]
                factor = parity*sign[i]*sign[j]
                if a < b or (a == b and factor > 0):
                    v = np.zeros(n*n)
                    v[a] += 1.
                    v[b] += factor
                    columns.append(v/np.linalg.norm(v))
            bases.append(np.stack(columns, axis=1))
        p = m.pump_coupling
        generators = (core.comm_super(zeeman._pump_diagonal(m.level_F).astype(complex))+m.atom.lindblad,
                      m.atom.S_v, core.comm_super(.5*(p+p.conj().T)), core.comm_super(.5j*(p.conj().T-p)))
        rho = np.zeros(n*n, complex)
        rho[m.sectors[0]] = blocks.basis@spatial._entry_state(blocks, entry_f3_fraction)
        return cls.from_basis(generators, (m.weak_coupling, m.weak_coupling.conj().T), rho, *bases)


@dataclass(frozen=True)
class SeedNoise:
    """Second-order seed terms of one atom, per arrival.

    ``pulse`` is the mean detector pulse, first order in the seed. ``moment`` is
    the second-order change of ``<i i^dagger>``, symmetrized, so ``rate*moment`` is
    all that the seed adds to the atomic force noise; ``|pulse|^2`` is its
    arrival part. ``gain`` is the mean pulse of a probing field ``c`` at second
    order in the seed, the saturation of the gain. ``zeroth`` is ``<i i^dagger>``
    without seed.
    """

    pulse: complex
    moment: float
    zeroth: float
    gain: complex

    @property
    def variance_change(self):
        return self.moment-abs(self.pulse)**2


def seed_noise(atom, detuning_rad_s, beat_rad_s, time_s, pump_rabi_rad_s, detector, seed,
               *, probing=None, second_harmonic=False):
    """Orders one and two of the seed in one atom's noise at the detector.

    ``detector`` and ``seed`` have shape (steps, 3, 4) at :func:`radau_times`. The
    detector is ``O(t) = sum_b detector_b B_b`` in the order of
    :class:`SeededAtom`, and ``seed`` holds the couplings of the commutators
    ``[B_b, .]`` in the generator. ``probing`` is a second weak field for the
    saturated gain. All orders are nested first-order equations

        dX/dt = L_h X + sum (source of lower order),

    with the weak generator of the gain for the odd ones and the pump generator,
    extended by its |Delta m| = 2 block, for the even ones. ``second_harmonic``
    keeps the even operators at twice the beat.
    """
    dt = np.diff(readonly_array(time_s, real=True))
    pump, o = np.asarray(pump_rabi_rad_s, complex), np.asarray(detector, complex)
    fields = {"seed": np.asarray(seed, complex), "noise": o[..., [2, 3, 0, 1]].conj()}
    nodes = {"e1": (("seed", "r"),), "e2": (("seed", "e1"),), "z0": (("noise", "r"),),
             "z1": (("noise", "e1"), ("seed", "z0")), "z2": (("noise", "e2"), ("seed", "z1"))}
    if probing is not None:
        fields["probe"] = np.asarray(probing, complex)
        nodes.update(c1=(("probe", "r"),), c2=(("probe", "e1"), ("seed", "c1")),
                     c3=(("probe", "e2"), ("seed", "c2")))
    for f in fields.values():
        if f.shape != (len(dt), 3, 4):
            raise ValueError("fields (steps, 3, 4) required")
    odd = {"r": 0, "e1": 1, "e2": 0, "z0": 1, "z1": 0, "z2": 1, "c1": 1, "c2": 0, "c3": 1}
    harmonics = ((0, 2, -2) if second_harmonic else (0,)), (1, -1)
    static = [g[0]-float(detuning_rad_s)*g[1] for g in (atom.even, atom.odd)]
    pumps = [g[2:] for g in (atom.even, atom.odd)]
    maps = {}
    for name in fields:
        maps[name] = [(.5*(a+b) if name == "noise" else a-b) for a, b in zip(atom.left, atom.right)]
    state = {("r", 0): np.asarray(atom.entry, complex)}
    total = {name: 0j for name in ("e1", "z0", "z2", "c3")}
    shift = (-1, -1, 1, 1)
    with core.blas_single_thread():
        for step, h in enumerate(dt):
            factors, now = {}, {}

            def solve(parity, harmonic, start, source):
                key = parity, harmonic
                if key not in factors:
                    n = len(static[parity])
                    a = np.zeros((3*n, 3*n), complex)
                    for j, om in enumerate(pump[step]):
                        block = static[parity]+om.real*pumps[parity][0]+om.imag*pumps[parity][1]
                        block = block+1j*harmonic*float(beat_rad_s)*np.eye(n)
                        for i in range(3):
                            a[i*n:(i+1)*n, j*n:(j+1)*n] = -h*_TABLEAU[i, j]*block
                    a[np.arange(3*n), np.arange(3*n)] += 1.
                    factors[key] = lu_factor(a, check_finite=False)
                rhs = np.tile(start, 3)+(0. if source is None else (h*_TABLEAU@source).ravel())
                return lu_solve(factors[key], rhs, check_finite=False).reshape(3, -1)

            now["r", 0] = solve(0, 0, state["r", 0], None)
            for name, sources in nodes.items():
                parity = odd[name]
                for harmonic in harmonics[parity]:
                    source = np.zeros((3, len(static[parity])), complex)
                    for field, parent in sources:
                        for b in range(4):
                            x = now.get((parent, harmonic-shift[b]))
                            if x is not None:
                                source += fields[field][step, :, b, None]*(x@maps[field][1-parity][b].T)
                    start = state.get((name, harmonic), np.zeros(len(static[parity]), complex))
                    now[name, harmonic] = solve(parity, harmonic, start, source)
                if name in total:
                    for b in range(4):
                        x = now[name, -shift[b]]
                        total[name] += h*np.sum(_WEIGHTS*o[step, :, b]*(x@atom.readout[b]))
            state = {key: x[-1] for key, x in now.items()}
    return SeedNoise(total["e1"], 2*total["z2"].real, 2*total["z0"].real, total["c3"])


def seed_force_noise(chords, atom, receivers, mean, analysis_rad_s=0., **options):
    """Arrival part and whole second-order seed change of the atomic force noise.

    Same arguments and scaling as :func:`arrival_noise`, which is the first
    returned value; ``atom`` is the :class:`SeededAtom` of the chords. The second
    value contains the first and the seed's change of the one-atom variance.
    Both grow in proportion to the seed power. The gain saturates at the same
    order, ``SeedNoise.gain``, so neither value alone is a correction to ``S``.
    """
    total = np.zeros(2)
    for c in chords:
        turn = np.exp(1j*float(analysis_rad_s)*radau_times(c.time_s))[..., None]
        plus, minus = (c.sample(_signs(np.size(mu))*np.ravel(mu)) for mu in receivers)
        detector = np.concatenate((-1j*plus.conj(), 1j*minus), axis=-1)*turn
        field = -1j*c.sample(mean)
        one = seed_noise(atom, c.detuning_rad_s, c.beat_rad_s, c.time_s, c.pump_rabi_rad_s, detector,
                         np.concatenate((-field.conj(), field), axis=-1), **options)
        total += c.rate_hz*np.array([abs(one.pulse)**2, one.moment])
    return tuple(total)
