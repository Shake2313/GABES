"""Evaluate the saturated PSR pump and RF resolvents on a Maxwell grid."""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from . import constants, core, species
from .optical_bloch import _induced_susceptibilities, _sparse_hamiltonian_generators
from .pole_doppler import AffinePoleSystem, _pooled_rows
from .psr_conventions import circular_to_jones, jones_to_circular, stokes_rates
from .psr_spectrum import (
    PSR_NAMBU_MODES, PSR_RF_FRAME, _SIGNS, _atomic_coordinates, _field_readout,
    _grouped_jumps, _line_coupling, _packed_replacement_orders, _replacement_distribution,
)
from .quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
from .quantum.traveling import LocalNambuGenerator


class _VelocityBlock:
    """Pole expansion with a sparse direct fallback for ill-conditioned blocks."""

    def __init__(self, matrix, slope, rhs):
        self.matrix = sparse.csc_matrix(matrix)
        self.absolute = abs(self.matrix)
        self.slope = slope
        self.rhs = rhs
        self.rhs_abs = abs(rhs)[:, None, :]
        self.rhs_bound = 1e-10*self.rhs_abs.max(axis=0)
        # Keep the sparse pattern for direct guard/fallback solves. Only the
        # optical diagonal changes with velocity; no sparse addition is needed.
        self.direct_matrix = self.matrix.copy()
        self.direct_matrix.setdiag(matrix.diagonal())
        self.direct_matrix.sort_indices()
        columns = np.repeat(np.arange(len(slope)), np.diff(self.direct_matrix.indptr))
        self.direct_diagonal = np.flatnonzero(self.direct_matrix.indices == columns)
        try:
            self.poles = AffinePoleSystem(matrix, slope, rhs)
        except (FloatingPointError, np.linalg.LinAlgError):
            self.poles = None

    def _direct(self, shift):
        matrix = self.direct_matrix.copy()
        matrix.data[self.direct_diagonal] -= shift*self.slope
        try:
            return splu(matrix).solve(self.rhs)
        except RuntimeError as error:
            raise np.linalg.LinAlgError("PSR direct velocity block is singular") from error

    def direct_values(self, shifts):
        return np.stack([self._direct(shift) for shift in shifts]), len(shifts)

    def values(self, shifts):
        if self.poles is not None:
            try:
                rows = self.poles.values(shifts)
                # Check every node in the original affine equation, not in the
                # eigenbasis. Check the forward error at the edges and center.
                coordinates = rows.transpose(1, 0, 2)
                flat = coordinates.reshape(len(self.slope), -1)
                term = self.slope[:, None, None]*shifts[None, :, None]*coordinates
                residual = (self.matrix @ flat).reshape(coordinates.shape)
                residual -= term
                residual -= self.rhs[:, None, :]
                error = np.max(abs(residual), axis=0)
                # |rhs| alone is a lower bound on the existing component
                # scale. If it certifies all rows, skip forming the full scale.
                if not np.all(error <= self.rhs_bound):
                    scale = (self.absolute @ abs(flat)).reshape(coordinates.shape)
                    scale += abs(term)
                    scale += self.rhs_abs
                    if not np.all(error <= 1e-10*np.max(scale, axis=0)):
                        raise np.linalg.LinAlgError("PSR affine residual exceeds tolerance")
                for i in {shifts.argmin(), shifts.argmax(), abs(shifts).argmin()}:
                    direct = self._direct(shifts[i])
                    norm = np.max(abs(direct), axis=0)
                    if np.any(np.max(abs(rows[i] - direct), axis=0) > 1e-7*norm):
                        raise np.linalg.LinAlgError("PSR pole expansion failed direct guard")
                return rows, 0
            except (FloatingPointError, np.linalg.LinAlgError):
                pass
        return self.direct_values(shifts)


def _pack(matrices, coordinates):
    vectors = matrices.reshape(*matrices.shape[:-2], -1)
    return np.ascontiguousarray(vectors[..., coordinates])


class _RadiativeGram:
    """Expand the jump commutators using J(X)=sum_k J_k X J_k^dagger."""

    def __init__(self, jumps, coordinates, n_ground):
        operators = [sparse.csr_matrix(jump) for jump in jumps]
        full_map = sum(sparse.kron(jump, jump.conj(), format="csr") for jump in operators)
        rates = (jumps.conj().swapaxes(-1, -2) @ jumps).sum(axis=0)
        flat = coordinates.ravel()
        self.jump_map = full_map[flat, :][:, flat]
        self.rate = _pack(rates, coordinates)
        self.size = flat.size
        self.decay_map = None
        self._compact_decay(coordinates, n_ground, jumps.shape[-1])

    def _compact_decay(self, coordinates, n_ground, n_levels):
        ground_levels = coordinates[:, :, 0]//n_levels < n_ground
        split = int(ground_levels[0].sum())
        if not 0 < split < coordinates.shape[-1] or not np.all(
                ground_levels == (np.arange(coordinates.shape[-1]) < split)):
            return
        packed = np.arange(self.size).reshape(coordinates.shape)
        ground = packed[:, :split, :split].ravel()
        excited = packed[:, split:, split:].ravel()
        decay = self.jump_map[ground, :][:, excited]
        if (decay.nnz != self.jump_map.nnz or np.any(self.rate[:, :split, :])
                or np.any(self.rate[:, split:, :split])):
            return
        self.decay_map = decay
        self.split = split
        self.excited_coordinates = excited.size
        self.excited_rate = self.rate[:, split:, split:]

    def apply(self, matrices):
        vectors = matrices.reshape(-1, self.size)
        return (self.jump_map @ np.ascontiguousarray(vectors.T)).T.reshape(matrices.shape)

    def at_nodes(self, observables, rho, jumped_rho):
        # Expand Tr(rho [Ui,J]† [Uj,J]). Hermitian projection replaces
        # subtracting the two crossed terms by contracting twice one term.
        if self.decay_map is None:
            acted = observables @ rho[:, None]
            moment = observables @ jumped_rho[:, None] + self.rate @ acted
            moment -= 2*self.apply(acted)
        else:
            # Spontaneous decay acts only from excited to ground states.
            # The rate term needs only the excited rows of U rho, and the
            # jump term needs only its excited-excited block.
            split = self.split
            acted_excited = observables[..., split:, :] @ rho[:, None]
            excited_block = acted_excited[..., split:].reshape(-1, self.excited_coordinates)
            jumped = (self.decay_map @ np.ascontiguousarray(excited_block.T)).T.reshape(
                *observables.shape[:-2], split, split)
            moment = np.zeros_like(observables)
            moment[..., split:, :] = self.excited_rate @ acted_excited
            moment[..., :split] += observables[..., :split] @ jumped_rho[:, None, :, :split, :split]
            moment[..., :split, :split] -= 2*jumped
        left = observables.conj().reshape(-1, 4, self.size)
        gram = left @ moment.reshape(-1, 4, self.size).swapaxes(-1, -2)
        return (gram + gram.conj().swapaxes(-1, -2))*0.5


@lru_cache(maxsize=1)
def _laser_diagonal():
    return _sparse_hamiltonian_generators("Rb87", "D1")[1].diagonal()


class ThermalPoleResponse:
    """One pole expansion per RF block, reused across velocity refinements.

    Doppler shift enters only the optical coherences of the Liouvillian. The
    pump is trace-one and the RF response is trace-zero. Diffusion is linear in
    the pump state and quadratic in the resolved observables. Form these
    products at each original node, then sum with the same Maxwell weights.
    """

    def __init__(self, pump, rf):
        analysis = AnalysisFrequencyAxis.from_hz(rf)
        self.axis = GeneratorFrequencyAxis(analysis.omega_rad_s, PSR_RF_FRAME)
        self.pump = pump
        self.atom = species.level_structure("Rb87", "D1")
        self.ng = len(self.atom.ground)
        self.n = len(pump["rho"])
        trace = core.population_trace(self.n)
        self.laser = _laser_diagonal()
        generator = pump["generator_s_inverse"]
        self.generator = sparse.csr_matrix(generator)
        self.generator_diagonal = generator.diagonal().copy()
        self.absolute_off_diagonal = abs(self.generator)
        self.absolute_off_diagonal.setdiag(0)
        self.absolute_off_diagonal.eliminate_zeros()
        matrix = generator.copy()
        scale = float(np.max(abs(generator)))
        matrix[0] = scale*trace
        _, pump_labels = connected_components(sparse.csr_matrix(matrix != 0), directed=False)
        self.pump_indices = np.flatnonzero(pump_labels == pump_labels[0])
        rhs = np.zeros((len(self.pump_indices), 1), complex)
        rhs[0] = scale
        self.steady = _VelocityBlock(matrix[np.ix_(self.pump_indices, self.pump_indices)],
                                     self.laser[self.pump_indices], rhs)

        # Eliminate rho[0, 0] using Tr(delta rho)=0. A resolved observable in
        # these coordinates has its first diagonal entry fixed to zero, which
        # only changes it by the identity and leaves jump commutators invariant.
        drift = generator[1:, 1:] - generator[1:, :1]*trace[None, 1:]
        _, labels = connected_components(sparse.csr_matrix(drift != 0), directed=False)
        _, operators = _atomic_coordinates()
        readout = _field_readout(operators)[:, 1:]
        self.adjoints = operators.conj().swapaxes(-1, -2)
        self.names, jumps = _grouped_jumps(pump)
        replacements = [_replacement_distribution(group) for group in jumps]
        # A circular pump dipole changes both m parity and the excitation
        # label, so m + n_exc mod 2 is conserved by the driven Hamiltonian.
        # Each jump has a definite parity and its jump map preserves the
        # block-diagonal operator space. Pack the two parity blocks for Grams.
        m = np.array([m for _, m in (*self.atom.ground, *self.atom.excited)])
        parity = (m + (np.arange(self.n) >= self.ng)) % 2
        levels = np.stack([np.flatnonzero(parity == p) for p in (0, 1)])
        self.coordinates = self.n*levels[:, :, None] + levels[:, None, :]
        # Resolved row coefficients contract with vec(delta rho); the Gram
        # uses the corresponding operator in Tr(U delta rho), a transpose.
        # Scatter the rows directly into that packed, transposed order.
        self.row_coordinates = self.coordinates.swapaxes(-1, -2)
        packed_indices = np.full(self.n**2, -1, dtype=int)
        packed_indices[self.row_coordinates.ravel()] = np.arange(self.coordinates.size)
        self.grams = [_RadiativeGram(group, self.coordinates, self.ng) if replacement is None else None
                      for group, replacement in zip(jumps, replacements)]
        self.replacements = [None if replacement is None else
                             (replacement[0], _pack(replacement[1], self.coordinates))
                             for replacement in replacements]
        self.coupling = _line_coupling(self.atom, pump["conditions"]["density_m3"])
        self.rf_blocks = {}
        self.mirrors = []
        self._previous = None
        solved = {}
        for i, omega in enumerate(self.axis.omega_rad_s):
            if -omega in solved:
                self.mirrors.append((i, solved[-omega]))
                continue
            solved[omega] = i
            for label in np.unique(labels):
                indices = np.flatnonzero(labels == label)
                ports = np.flatnonzero(np.any(readout[:, indices], axis=1))
                if not ports.size:
                    continue
                a = -drift[np.ix_(indices, indices)].T
                a.flat[::len(indices)+1] -= 1j*omega
                block = _VelocityBlock(a, -self.laser[indices+1], readout[np.ix_(ports, indices)].T)
                packed = packed_indices[indices+1]
                if np.any(packed < 0):
                    raise np.linalg.LinAlgError("PSR resolvent leaves the packed parity blocks")
                self.rf_blocks.setdefault(i, []).append((packed, ports, block))

    def _states(self, shifts):
        solved, fallback = self.steady.values(shifts)
        try:
            rho, health = self._checked_states(shifts, solved)
        except np.linalg.LinAlgError:
            if fallback:
                raise
            # A nearly dark steady state can meet a linear residual check
            # while losing Hermiticity. Keep the independently guarded RF
            # expansions and recompute only the pump states by fixed-grid LU.
            self.steady.poles = None
            solved, fallback = self.steady.direct_values(shifts)
            rho, health = self._checked_states(shifts, solved)
        return rho, health, fallback

    def _checked_states(self, shifts, solved):
        full = np.zeros((len(shifts), self.n**2), complex)
        full[:, self.pump_indices] = solved[:, :, 0]
        rho = full.reshape(-1, self.n, self.n)
        adjoint = rho.conj().swapaxes(-1, -2)
        hermitian = (rho + adjoint)/2
        trace_error = abs(np.trace(rho, axis1=1, axis2=2) - 1)
        hermiticity_error = np.linalg.norm(rho-adjoint, axis=(1, 2))
        minimum = np.linalg.eigvalsh(hermitian)[:, 0]
        vector = full.T
        shifted_diagonal = self.laser[:, None]*shifts*vector
        residual = np.linalg.norm(self.generator @ vector - shifted_diagonal, axis=0)
        reset = self.pump["conditions"]["ground_relaxation_hz"]
        diagonal = self.generator_diagonal[:, None] - self.laser[:, None]*shifts
        absolute_terms = self.absolute_off_diagonal @ abs(vector) + abs(diagonal*vector)
        scale = np.maximum(np.linalg.norm(absolute_terms, axis=0), reset*np.linalg.norm(vector, axis=0))
        health = np.column_stack((trace_error, hermiticity_error, residual/scale, minimum))
        if (not np.isfinite(health).all() or np.any(health[:, -1] < -1e-9)
                or np.any(health[:, :-1] > 1e-9)):
            raise np.linalg.LinAlgError("PSR pole pump state failed the physicality check")
        return hermitian, health

    def _node_kernels(self, observables, packed_drive, packed_rho, jumped_rhos):
        """Contract unweighted local kernels on the same packed velocity nodes."""
        drift = np.einsum("vipab,vjpab->vij", observables, packed_drive)
        adjoint = observables.conj().swapaxes(-1, -2)
        shape = (len(self.names), len(packed_rho), 4, 4)
        greater = np.empty(shape, complex)
        lesser = np.empty_like(greater)
        for k, (gram, replacement) in enumerate(zip(self.grams, self.replacements)):
            if gram is None:
                greater[k], lesser[k] = _packed_replacement_orders(replacement, observables, packed_rho)
            else:
                greater[k] = gram.at_nodes(adjoint, packed_rho, jumped_rhos[k])
                lesser[k] = gram.at_nodes(observables, packed_rho, jumped_rhos[k]).swapaxes(-1, -2)
        return drift, greater, lesser

    def _evaluate_nodes(self, shifts):
        rho, health, fallback = self._states(shifts)
        packed_rho = _pack(rho, self.coordinates)
        jumped_rhos = [gram.apply(packed_rho) if gram is not None else None for gram in self.grams]
        drive = 1j*(self.adjoints @ rho[:, None] - rho[:, None] @ self.adjoints)
        packed_drive = _pack(drive, self.row_coordinates)
        groups = list(self.rf_blocks.items())
        shape = (len(groups), len(shifts), 4, 4)
        drift = np.empty(shape, complex)
        greater = np.empty((len(self.names),) + shape, complex)
        lesser = np.empty_like(greater)

        def evaluate_rows(part):
            count = 0
            resolved = np.empty((len(shifts), 4, self.coordinates.size), complex)
            packed = resolved.reshape(len(shifts), 4, *self.coordinates.shape)
            for row in range(part.start, part.stop):
                resolved.fill(0)
                for indices, ports, block in groups[row][1]:
                    values, direct_count = block.values(shifts)
                    resolved[:, ports[:, None], indices] = values.transpose(0, 2, 1)
                    count += direct_count
                drift[row], greater[:, row], lesser[:, row] = self._node_kernels(
                    packed, packed_drive, packed_rho, jumped_rhos)
            return count

        fallback += sum(_pooled_rows(evaluate_rows, len(groups), minimum_chunk=2))
        return (rho, health, drift.swapaxes(0, 1), greater.transpose(2, 0, 1, 3, 4),
                lesser.transpose(2, 0, 1, 3, 4)), fallback

    def _velocity_nodes(self, shifts):
        """Reuse exact shared nodes and run the full grid's direct sentinels."""
        if self._previous is None:
            samples, fallback = self._evaluate_nodes(shifts)
            return samples, fallback, 0

        previous_shifts, previous = self._previous
        _, old_indices, new_indices = np.intersect1d(previous_shifts, shifts, return_indices=True)
        sentinels = [shifts.argmin(), shifts.argmax(), abs(shifts).argmin()]
        reusable = ~np.isin(new_indices, sentinels)
        old_indices, new_indices = old_indices[reusable], new_indices[reusable]
        fresh_indices = np.ones(len(shifts), dtype=bool)
        fresh_indices[new_indices] = False
        fresh, fallback = self._evaluate_nodes(shifts[fresh_indices])
        if not new_indices.size:
            return fresh, fallback, 0
        if fallback:
            # A failed block check applies to the whole grid. Do not mix its
            # fixed-grid LU result with cached pole rows from a previous grid.
            samples, fallback = self._evaluate_nodes(shifts)
            return samples, fallback, 0
        samples = []
        for old, new in zip(previous, fresh):
            array = np.empty((len(shifts), *new.shape[1:]), dtype=new.dtype)
            array[new_indices] = old[old_indices]
            array[fresh_indices] = new
            samples.append(array)
        return samples, fallback, new_indices.size

    def integrate(self, shifts, weights):
        samples, fallback, reused = self._velocity_nodes(shifts)
        rho, health, drift_nodes, greater_nodes, lesser_nodes = samples
        shape = (len(self.axis.omega_rad_s), 4, 4)
        drift = np.empty(shape, complex)
        greater = np.empty((len(self.names),) + shape, complex)
        lesser = np.empty_like(greater)
        rows = list(self.rf_blocks)
        drift[rows] = np.einsum("v,vrab->rab", weights, drift_nodes)
        greater[:, rows] = np.einsum("v,vkrab->krab", weights, greater_nodes)
        lesser[:, rows] = np.einsum("v,vkrab->krab", weights, lesser_nodes)
        swap = [2, 3, 0, 1]
        for i, mirrored in self.mirrors:
            drift[i] = drift[mirrored].conj()[np.ix_(swap, swap)]
            greater[:, i] = lesser[:, mirrored].conj()[:, swap][:, :, swap]
            lesser[:, i] = greater[:, mirrored].conj()[:, swap][:, :, swap]
        local = LocalNambuGenerator(self.axis, _SIGNS, PSR_NAMBU_MODES, self.coupling*drift,
                                    self.coupling*greater, self.coupling*lesser, self.names)
        if not local.audit()["passed"]:
            raise np.linalg.LinAlgError("PSR pole response failed the local commutator or diffusion audit")
        self._previous = (shifts.copy(), samples) if not fallback else None
        diagnostics = dict(zip(("trace_error", "hermiticity_error", "steady_state_relative_residual"),
                               map(float, health[:, :-1].max(axis=0))))
        diagnostics["min_eigenvalue"] = float(health[:, -1].min())
        return local, self._mean_pump(np.einsum("v,vab->ab", weights, rho)), diagnostics, fallback, reused

    def _mean_pump(self, rho):
        conditions = self.pump["conditions"]
        jones = conditions["jones_xy"]
        circular = jones_to_circular(jones)
        coherence = rho[self.ng:, :self.ng]/(0.5*conditions["rabi_rad_s"])
        induced = _induced_susceptibilities(self.atom, coherence, conditions["density_m3"])
        induced_xy = circular_to_jones(induced[1], induced[-1])
        k = 2*np.pi*conditions["optical_frequency_hz"]/constants.C_LIGHT
        populations = rho.diagonal().real
        return dict(chi_probe=sum(circular[q].conjugate()*induced[q] for q in (-1, 1)),
                    alpha_per_m=stokes_rates(jones, 0.5j*k*induced_xy)[-1],
                    excited_fraction=populations[self.ng:].sum(), ground_populations=populations[:self.ng].copy(),
                    excited_populations=populations[self.ng:].copy(),
                    polarization_xy_c_m2=constants.EPS_0*conditions["peak_field_v_m"]*induced_xy)
