"""Resolved 85Rb D1 pump optical pumping and infinitesimal FWM response.

The 24-level density matrix has trace one over the actual 12 ground sublevels.
Signed dipoles are the Steck/Wigner-Eckart matrices shared with the multilevel
magneto-optics model; no hyperfine-block fit or external 1/12 factor is used.
Pump polarization defines the pi axis. The orthogonal linear weak modes use
the same coherent (sigma-minus - sigma-plus)/sqrt(2) polarization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import weakref

import numpy as np

from . import constants, core, doppler, hyperfine, observables, species
from ._magnetic_symmetry import even_hermitian_basis, magnetic_reflection
from .atoms import AtomModel
from . import _fwm_zeeman_optical as optical

N_LEVELS = 24
N_GROUND = 12
EMISSION_MODES = ("hyperfine_secular", "global_polarization")
_DIRECT_PARITY_RTOL = 1e-12
OPTICAL_ELIMINATION = "optical_elimination"


@dataclass(frozen=True)
class ZeemanModel:
    atom: AtomModel
    level_F: np.ndarray
    level_m: np.ndarray
    sectors: dict
    dipoles: dict
    pump_coupling: np.ndarray
    weak_coupling: np.ndarray
    thermal: np.ndarray
    provenance: dict
    sector_bases: dict
    sector_pump: dict
    sector_lindblad: dict
    weak_mirror: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class PreparedPump:
    model: ZeemanModel
    pump_rabi_rad_s: float
    delta_eff_axis_rad_s: np.ndarray
    velocity_weights: np.ndarray
    pump_state: np.ndarray
    response_bases: dict
    velocity_diagonals: dict
    sources: dict
    readouts: dict
    diagnostics: dict
    frequency_doppler_scale: np.ndarray
    pole_data: dict = field(default_factory=dict)


_OMITTED_MEAN_PUMP = object()
_MODEL_CACHE_LIMIT = 16
_MODEL_PUMP_CACHE: dict[int, tuple[weakref.ref, dict]] = {}
_OPTICAL_RECIPE_CACHE: dict[tuple[int, float], tuple[weakref.ref, object]] = {}
_MIRROR_GEN_CACHE: dict[tuple[int, float], tuple[weakref.ref, dict]] = {}


def _get_model_cached(table, key, model, builder):
    """Bound cache keyed on immutable frozen model instance (never shared across models)."""
    entry = table.get(key)
    if entry is not None and entry[0]() is model:
        return entry[1]
    val = builder()
    if len(table) >= _MODEL_CACHE_LIMIT:
        dead = [k for k, (ref, _) in table.items() if ref() is None]
        for k in dead:
            table.pop(k, None)
        while len(table) >= _MODEL_CACHE_LIMIT:
            table.pop(next(iter(table)))
    table[key] = (weakref.ref(model), val)
    return val


@dataclass(frozen=True)
class ZeemanResponse:
    chi_matrix: np.ndarray
    pump_state: np.ndarray
    mean_pump_state: np.ndarray
    delta_axis_rad_s: np.ndarray
    analysis_frequency_axis_rad_s: np.ndarray
    relative_frequency_rad_s: np.ndarray
    delta_eff_axis_rad_s: np.ndarray
    velocity_weights: np.ndarray
    velocity_chi_matrix: np.ndarray | None
    diagnostics: dict
    provenance: dict

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name == "mean_pump_state" and value is _OMITTED_MEAN_PUMP:
            raise ValueError("mean_pump_state was not computed (compute_mean_pump=False)")
        return value

    @property
    def chi_ss(self):
        return self.chi_matrix[..., 0, 0]

    @property
    def chi_sc(self):
        return self.chi_matrix[..., 0, 1]

    @property
    def chi_cs(self):
        return np.conj(self.chi_matrix[..., 1, 0])

    @property
    def chi_cc(self):
        return np.conj(self.chi_matrix[..., 1, 1])

    @property
    def positive_frequency_chi_matrix(self):
        value = self.chi_matrix.copy()
        value[..., 1, :] = value[..., 1, :].conj()
        return value

    def physical_chi(self, density_m3, *, residual=1.):
        """Positive-frequency (ss,sc;cs,cc) susceptibility, dimensionless.

        Reduced response has units s per reference angular Rabi frequency.
        The reference Rabi uses d0/sqrt(3), so the propagation dipole squared
        is d0^2/3. Actual sublevel populations are already in rho; no additional
        1/12 average is allowed. Residual is a separate practical coefficient.
        """
        density, factor = float(density_m3), float(residual)
        if not np.isfinite([density, factor]).all() or density < 0 or factor < 0:
            raise ValueError("density and residual must be finite and nonnegative")
        return observables.chi_phys(self.positive_frequency_chi_matrix, density,
                                    line_strength=factor/3.)


def _sector_commutator(hamiltonian, indices):
    """Assemble the selected rows and columns of core.comm_super."""
    i, j = np.divmod(indices, N_LEVELS)
    return -1j*(hamiltonian[np.ix_(i, i)]*(j[:, None] == j)
                - hamiltonian[np.ix_(j, j)].T*(i[:, None] == i))


def _pump_diagonal(fs):
    return np.diag(np.r_[np.where(fs[:N_GROUND] == 3, constants.OMEGA_HF, 0.),
                         np.where(fs[N_GROUND:] == 2, -constants.OMEGA_EXCITED_HF, 0.)])


def _magnetic_reflection(fs, ms):
    return magnetic_reflection(fs, ms, N_GROUND)


def _weak_sector_mirror(fs, ms, sectors):
    """Map q=-1 entries to q=+1 under signed m reflection."""
    reflection, signs = _magnetic_reflection(fs, ms)
    i, j = np.divmod(sectors[-1], N_LEVELS)
    permutation = np.searchsorted(sectors[1], reflection[i]*N_LEVELS+reflection[j])
    sign = signs[i]*signs[j]
    permutation.flags.writeable = sign.flags.writeable = False
    return permutation, sign


@lru_cache(maxsize=12)
def build_model(T=394.15, *, transit_rate=constants.GAMMA_GG,
                ground_dephasing_rate=None, optical_dephasing_rate=None,
                emission_mode="hyperfine_secular"):
    """Build full angular operators and a per-temperature dissipator.

    Rates are exponential angular rates in s^-1. Hyperfine-projector collision
    dephasing preserves rotation covariance and within-F Zeeman coherence. The
    thermal reset supplies transit population/coherence relaxation exactly once.
    """
    temperature, reset = float(T), float(transit_rate)
    if not np.isfinite([temperature, reset]).all() or temperature <= 0 or reset < 0:
        raise ValueError("positive temperature and nonnegative transit rate required")
    if emission_mode not in EMISSION_MODES:
        raise ValueError(f"emission_mode must be one of {EMISSION_MODES}")
    density = hyperfine.number_density(temperature)
    ground_rate = (constants.ground_coherence_dephasing(temperature, density, floor=0.)
                   if ground_dephasing_rate is None else float(ground_dephasing_rate))
    optical_rate = (.5*(hyperfine.self_broadened_gamma(density)-constants.GAMMA)
                    if optical_dephasing_rate is None else float(optical_dephasing_rate))
    if not np.isfinite([ground_rate, optical_rate]).all() or min(ground_rate, optical_rate) < 0:
        raise ValueError("dephasing rates must be finite and nonnegative")
    angular = species.level_structure("Rb85", "D1")
    levels = angular.ground+angular.excited
    fs = np.array([level[0] for level in levels])
    ms = np.array([level[1] for level in levels])
    dipoles = {}
    for q in (-1, 0, 1):
        value = np.zeros((N_LEVELS, N_LEVELS), complex)
        value[:N_GROUND, N_GROUND:] = angular.dipoles[q]
        dipoles[q] = value
    emission = []
    if emission_mode == "hyperfine_secular":
        for fg in (2, 3):
            for fe in (2, 3):
                mask = ((fs[:, None] == fg) & (fs[None, :] == fe))
                for q in (-1, 0, 1):
                    emission.append(np.sqrt(constants.GAMMA)*dipoles[q]*mask)
    else:
        emission = [np.sqrt(constants.GAMMA)*dipoles[q] for q in (-1, 0, 1)]
    collapse = []
    if ground_rate:
        for fg in (2, 3):
            projection = np.zeros(N_LEVELS)
            projection[:N_GROUND] = fs[:N_GROUND] == fg
            collapse.append(np.diag(np.sqrt(ground_rate)*projection))
    if optical_rate:
        projection = np.r_[np.zeros(N_GROUND), np.ones(N_LEVELS-N_GROUND)]
        collapse.append(np.diag(np.sqrt(2*optical_rate)*projection))
    atom = AtomModel(
        name="fwm_rb85_d1_resolved_zeeman", n_levels=N_LEVELS,
        labels=tuple(("g" if i < N_GROUND else "e")+f"F{f}m{m:+d}"
                     for i, (f, m) in enumerate(levels)),
        ground=tuple(range(N_GROUND)), excited=tuple(range(N_GROUND, N_LEVELS)),
        decay=(), dephasing=(), doppler_levels=tuple(range(N_GROUND, N_LEVELS)),
        emission_ops=tuple(emission), collapse_ops=tuple(collapse))
    populations = np.full(N_GROUND, 1./N_GROUND)
    thermal = np.diag(np.r_[populations, np.zeros(N_LEVELS-N_GROUND)])
    atom = atom.with_reset(reset, populations, direct=True)
    delta_m = (ms[:, None]-ms[None, :]).ravel()
    sectors = {q: np.flatnonzero(delta_m == q) for q in range(-6, 7)}
    pump_coupling = np.sqrt(3.)*dipoles[0]
    weak_coupling = np.sqrt(1.5)*(dipoles[-1]-dipoles[1])
    provenance = dict(
        species="85Rb D1", levels=N_LEVELS, ground_sublevels=N_GROUND,
        dipole_source="magneto_multilevel signed Steck/Wigner-Eckart Cq; sum_q Cq†Cq=I_excited",
        reference_rabi="constants.rabi_freq(P,w); reference dipole d0/sqrt(3)",
        drive_and_readout="sqrt(3)*Cq; same signed coherent polarization in source and readout",
        pump_polarization="pi q=0; quantization along pump linear polarization",
        weak_polarization="orthogonal linear: (sigma-minus - sigma-plus)/sqrt(2)",
        emission_mode=emission_mode,
        emission_scope=("frequency-secular (Fg,Fe,q) jumps; coherent m-channel sums within each hyperfine transition"
                        if emission_mode == "hyperfine_secular" else
                        "diagnostic nonsecular global-q jumps; combines resolved optical hyperfine frequencies"),
        transit_reset_rate_rad_s=reset, ground_hyperfine_dephasing_rate_rad_s=ground_rate,
        optical_elastic_dephasing_rate_rad_s=optical_rate,
        ground_collision_scope="scalar P_F projectors; inter-F rate gamma; optical extra gamma/2; no individual-m phase randomization",
        propagation_line_strength=1./3., external_sublevel_population_factor=1.,
        # This response carries no noise; fwm_zeeman_noise solves it separately.
        residual_applied=1., microscopic_noise_covariance_available=False,
        scope="pump-only state, infinitesimal full two-frequency response; uniform pi pump; zero B; collinear atomic Doppler")
    for value in (fs, ms, thermal, pump_coupling, weak_coupling, atom.lindblad, atom.S_v, *dipoles.values()):
        value.flags.writeable = False
    diagonal = _pump_diagonal(fs)
    drive = pump_coupling+pump_coupling.conj().T
    sector_bases, sector_pump, sector_lindblad = {}, {}, {}
    # The static Hamiltonian and pi drive have disjoint diagonal/off-diagonal
    # support. Cache their sector blocks at the model's existing cache scope.
    for q in (0, -1, 1):
        indices = sectors[q]
        sector_bases[q] = _sector_commutator(diagonal, indices)
        sector_pump[q] = _sector_commutator(drive, indices)
        sector_lindblad[q] = atom.lindblad[np.ix_(indices, indices)]
        for block in (sector_bases[q], sector_pump[q], sector_lindblad[q]):
            block.flags.writeable = False
    return ZeemanModel(atom, fs, ms, sectors, dipoles, pump_coupling,
                       weak_coupling, thermal, provenance, sector_bases, sector_pump,
                       sector_lindblad, _weak_sector_mirror(fs, ms, sectors))


def pump_hamiltonian(pump_rabi_rad_s, model):
    """Physical pump frame at Delta_eff=0 on the F=2 -> F'=3 origin."""
    omega = float(pump_rabi_rad_s)
    if not np.isfinite(omega) or omega < 0:
        raise ValueError("pump Rabi frequency must be finite and nonnegative")
    return _pump_diagonal(model.level_F)+.5*omega*(model.pump_coupling+model.pump_coupling.conj().T)


def _chunks(size, chunk_size):
    if int(chunk_size) != chunk_size or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    return (slice(start, min(start+int(chunk_size), size)) for start in range(0, size, int(chunk_size)))


@lru_cache(maxsize=1)
def _mirror_even_basis(fs, ms, indices):
    """Hermitian coordinates even under signed reflection of m (direct sectors[0] build)."""
    basis = even_hermitian_basis(np.asarray(fs), np.asarray(ms), N_GROUND,
                                np.asarray(indices), orthonormal=False)
    # Unit entries and a separately normalized dual avoid square-root roundoff.
    return basis, basis.conj().T/np.sum(abs(basis)**2, axis=0)[:, None]


def _minimum_pump_eigenvalue(rho, level_m, mirror_symmetric):
    """Exact minimum eigenvalue exploiting q=0 m-block diagonal structure of rho."""
    m_values = (0, 1, 2, 3) if mirror_symmetric else (-3, -2, -1, 0, 1, 2, 3)
    minimum = np.inf
    for m in m_values:
        idx = np.flatnonzero(level_m == m)
        if idx.size == 2:
            b = rho[:, idx[:, None], idx[None, :]]
            a = b[:, 0, 0].real
            d = b[:, 1, 1].real
            off = b[:, 0, 1]
            disc = np.sqrt((a - d) ** 2 + 4.0 * (off.real ** 2 + off.imag ** 2))
            minimum = min(minimum, float(np.min(0.5 * ((a + d) - disc))))
        elif idx.size:
            block = rho[:, idx[:, None], idx[None, :]]
            minimum = min(minimum, float(np.min(np.linalg.eigvalsh(block))))
    return float(minimum)


def _build_weak_source_maps(model):
    """Precompute exact 12x12 weak source operators and sector index masks per model."""
    indices0 = model.sectors[0]
    i0, j0 = np.divmod(indices0, N_LEVELS)
    lower = model.weak_coupling
    raise_ = lower.conj().T
    p0_eg = np.ascontiguousarray((0.5 * raise_)[N_GROUND:, :N_GROUND])
    p1_ge = np.ascontiguousarray((0.5 * lower)[:N_GROUND, N_GROUND:])
    p0_eg.flags.writeable = p1_ge.flags.writeable = False

    basis, dual = _mirror_even_basis(tuple(model.level_F), tuple(model.level_m), tuple(indices0))
    basis_T = np.ascontiguousarray(basis.T)
    s_v_diag = np.diag(model.atom.S_v)
    vdiag0 = s_v_diag[indices0]
    readout = np.stack((lower.T.reshape(-1), raise_.T.reshape(-1)))

    source_blocks, diagonals, readouts = {}, {}, {}
    for q in (-1, 1):
        ind_q = model.sectors[q]
        iq, jq = np.divmod(ind_q, N_LEVELS)
        gg = (iq < N_GROUND) & (jq < N_GROUND)
        ge = (iq < N_GROUND) & (jq >= N_GROUND)
        eg = (iq >= N_GROUND) & (jq < N_GROUND)
        ee = (iq >= N_GROUND) & (jq >= N_GROUND)
        source_blocks[q] = dict(
            nq=len(ind_q),
            gg=gg, ge=ge, eg=eg, ee=ee,
            iq_gg=iq[gg], jq_gg=jq[gg],
            iq_eg_loc=iq[eg] - N_GROUND, iq_eg=iq[eg], jq_eg=jq[eg],
            iq_ee_loc=iq[ee] - N_GROUND, jq_ee=jq[ee],
            iq_ge=iq[ge], jq_ge=jq[ge], jq_ge_loc=jq[ge] - N_GROUND,
            iq_ee=iq[ee], jq_ee_loc=jq[ee] - N_GROUND,
        )
        diagonals[q] = s_v_diag[ind_q].copy()
        readouts[q] = readout[:, ind_q].copy()

    diag_in_0 = np.flatnonzero(i0 == j0)
    conj_perm_0 = np.searchsorted(indices0, j0 * N_LEVELS + i0)
    trace0 = np.eye(N_LEVELS).reshape(-1)[indices0]
    projected_doppler = core.checked_real_projection(dual @ (vdiag0[:, None] * basis))
    trace_row = (trace0 @ basis).real
    col_norm_sq = np.sum(abs(basis) ** 2, axis=0).astype(float)

    opt0 = (i0 < N_GROUND) != (j0 < N_GROUND)
    opt_cols = np.ascontiguousarray(np.flatnonzero(np.any(abs(basis[opt0, :]) > 0, axis=0)), dtype=np.int64)
    ret_cols = np.ascontiguousarray(np.flatnonzero(np.any(abs(basis[~opt0, :]) > 0, axis=0)), dtype=np.int64)
    no, nr = len(opt_cols), len(ret_cols)
    valid_elim = (
        no % 2 == 0 and no + nr == basis.shape[1]
        and not np.intersect1d(opt_cols, ret_cols).size
        and not np.any(trace_row[opt_cols] != 0.)
        and not np.any(projected_doppler[ret_cols, :] != 0.)
        and not np.any(projected_doppler[:, ret_cols] != 0.)
    )
    oo_dopp = projected_doppler[np.ix_(opt_cols, opt_cols)]
    nb = no // 2
    block_mask = np.kron(np.eye(nb, dtype=bool), np.ones((2, 2), dtype=bool))
    if valid_elim and np.any(oo_dopp[~block_mask] != 0.):
        valid_elim = False
    od_blocks = (np.ascontiguousarray(np.stack([oo_dopp[2*b:2*b+2, 2*b:2*b+2] for b in range(nb)]), dtype=np.float64)
                 if valid_elim else None)

    return dict(
        indices0=indices0, basis=basis, dual=dual, basis_T=basis_T,
        col_norm_sq=col_norm_sq, vdiag0=vdiag0, vdiag_sq=float(np.sum(abs(vdiag0) ** 2)),
        trace0=trace0, projected_doppler=projected_doppler, trace_row=trace_row,
        diag_in_0=diag_in_0, conj_perm_0=conj_perm_0,
        p0_eg=p0_eg, p1_ge=p1_ge, source_blocks=source_blocks,
        diagonals=diagonals, readouts=readouts,
        opt_cols=opt_cols, ret_cols=ret_cols, block_mask=block_mask,
        valid_elim=valid_elim, od_blocks=od_blocks,
    )


def _model_pump_cache(model):
    return _get_model_cached(_MODEL_PUMP_CACHE, id(model), model, lambda: _build_weak_source_maps(model))


def _mirror_gen_cache(model, omega, base, mcache):
    def build():
        basis = mcache["basis"]
        dual = mcache["dual"]
        vdiag0 = mcache["vdiag0"]
        projected = core.real_operator_in_basis(base, basis, dual)
        base_diagonal = base.diagonal()
        off_diagonal = base.copy()
        np.fill_diagonal(off_diagonal, 0.)
        off_norm_sq = float(np.sum(abs(off_diagonal) ** 2))
        base_diag_norm_sq = float(np.sum(abs(base_diagonal) ** 2))
        cross_diag_sum = float(2.0 * np.sum(np.real(base_diagonal.conj() * vdiag0)))
        base_basis_T = np.ascontiguousarray((base @ basis).T)

        elim = None
        if mcache["valid_elim"]:
            opt_cols, ret_cols = mcache["opt_cols"], mcache["ret_cols"]
            oo_base = projected[np.ix_(opt_cols, opt_cols)]
            if not np.any(oo_base[~mcache["block_mask"]] != 0.):
                nb = len(opt_cols) // 2
                o0 = np.ascontiguousarray(np.stack([oo_base[2*b:2*b+2, 2*b:2*b+2] for b in range(nb)]), dtype=np.float64)
                elim = (
                    np.ascontiguousarray(projected[np.ix_(ret_cols, ret_cols)], dtype=np.float64),
                    np.ascontiguousarray(projected[np.ix_(ret_cols, opt_cols)], dtype=np.float64),
                    np.ascontiguousarray(projected[np.ix_(opt_cols, ret_cols)], dtype=np.float64),
                    o0,
                    mcache["od_blocks"],
                    np.ascontiguousarray(mcache["trace_row"][ret_cols], dtype=np.float64),
                    ret_cols,
                    opt_cols,
                )
        return dict(
            projected=projected, base_diagonal=base_diagonal, off_norm_sq=off_norm_sq,
            base_diag_norm_sq=base_diag_norm_sq, cross_diag_sum=cross_diag_sum,
            base_basis_T=base_basis_T, elim=elim,
        )
    return _get_model_cached(_MIRROR_GEN_CACHE, (id(model), float(omega)), model, build)


def _solve_mirror_pump_fast(model, basis, projected, projected_doppler, trace_row, deff, gcache=None):
    """Attempt analytical 11x(2x2) optical elimination for the 44-dim mirror-real pump."""
    if not optical.NUMBA_AVAILABLE:
        return None
    if gcache is not None:
        elim = gcache["elim"]
        if elim is None:
            return None
        return optical.solve_mirror_pump_eliminated(*elim, np.ascontiguousarray(deff, dtype=np.float64))
    i0, j0 = np.divmod(model.sectors[0], N_LEVELS)
    opt0 = (i0 < N_GROUND) != (j0 < N_GROUND)
    opt_cols = np.flatnonzero(np.any(abs(basis[opt0, :]) > 0, axis=0))
    ret_cols = np.flatnonzero(np.any(abs(basis[~opt0, :]) > 0, axis=0))
    no, nr = len(opt_cols), len(ret_cols)
    if no % 2 != 0 or no + nr != basis.shape[1] or np.intersect1d(opt_cols, ret_cols).size:
        return None
    if np.any(trace_row[opt_cols] != 0.):
        return None
    if np.any(projected_doppler[ret_cols, :] != 0.) or np.any(projected_doppler[:, ret_cols] != 0.):
        return None
    oo_base = projected[np.ix_(opt_cols, opt_cols)]
    oo_dopp = projected_doppler[np.ix_(opt_cols, opt_cols)]
    nb = no // 2
    block_mask = np.kron(np.eye(nb, dtype=bool), np.ones((2, 2), dtype=bool))
    if np.any(oo_base[~block_mask] != 0.) or np.any(oo_dopp[~block_mask] != 0.):
        return None
    o0 = np.ascontiguousarray(np.stack([oo_base[2*b:2*b+2, 2*b:2*b+2] for b in range(nb)]), dtype=np.float64)
    od = np.ascontiguousarray(np.stack([oo_dopp[2*b:2*b+2, 2*b:2*b+2] for b in range(nb)]), dtype=np.float64)
    return optical.solve_mirror_pump_eliminated(
        np.ascontiguousarray(projected[np.ix_(ret_cols, ret_cols)], dtype=np.float64),
        np.ascontiguousarray(projected[np.ix_(ret_cols, opt_cols)], dtype=np.float64),
        np.ascontiguousarray(projected[np.ix_(opt_cols, ret_cols)], dtype=np.float64),
        o0,
        od,
        np.ascontiguousarray(trace_row[ret_cols], dtype=np.float64),
        np.ascontiguousarray(ret_cols, dtype=np.int64),
        np.ascontiguousarray(opt_cols, dtype=np.int64),
        np.ascontiguousarray(deff, dtype=np.float64),
    )


def _mirror_pump_states(model, base, velocity_diag, trace, deff, omega, chunk_size, mcache=None):
    if mcache is None:
        mcache = _model_pump_cache(model)
    indices = mcache["indices0"]
    basis, basis_T = mcache["basis"], mcache["basis_T"]
    projected_doppler = mcache["projected_doppler"]
    trace_row = mcache["trace_row"]
    gcache = _mirror_gen_cache(model, omega, base, mcache)
    projected = gcache["projected"]
    base_diagonal = gcache["base_diagonal"]
    off_norm_sq = gcache["off_norm_sq"]
    rho = np.zeros((len(deff), N_LEVELS, N_LEVELS), complex)
    maximum_residual = 0.
    fast_result = None if omega == 0. else _solve_mirror_pump_fast(
        model, basis, projected, projected_doppler, trace_row, deff, gcache=gcache)
    states44_exact = None
    states_all = np.empty((len(deff), len(indices)), dtype=complex)
    with core.blas_single_thread():
        if fast_result is not None:
            states44, bad = fast_result
            states_all = states44 @ basis_T
            detuning = deff[:, None]*velocity_diag
            residual = states44 @ gcache["base_basis_T"] - detuning*states_all
            norm_mat_sq = np.maximum(
                (off_norm_sq + gcache["base_diag_norm_sq"])
                - deff * gcache["cross_diag_sum"]
                + (deff ** 2) * mcache["vdiag_sq"],
                0.0,
            )
            norm = np.sqrt(norm_mat_sq) * np.sqrt((states44 ** 2) @ mcache["col_norm_sq"])
            rel_residuals = np.linalg.norm(residual, axis=1)/np.maximum(norm, 1e-300)
            replay_idx = np.flatnonzero((bad != 0) | ~np.isfinite(rel_residuals) | (rel_residuals > 1e-11))
            if replay_idx.size:
                for chunk in _chunks(len(replay_idx), chunk_size):
                    idx = replay_idx[chunk]
                    matrix = projected - deff[idx, None, None]*projected_doppler
                    matrix[:, 0] = trace_row
                    rhs = np.zeros((*matrix.shape[:2], 1))
                    rhs[:, 0, 0] = 1.
                    scale = np.max(abs(matrix), axis=2)[..., None]
                    replayed = np.linalg.solve(matrix/scale, rhs/scale)[..., 0] @ basis_T
                    states_all[idx] = replayed
                    det_sub = deff[idx, None]*velocity_diag
                    res_sub = replayed @ base.T - det_sub*replayed
                    norm_sub = np.sqrt(off_norm_sq+np.sum(abs(base_diagonal-det_sub)**2, axis=1))
                    norm_sub *= np.linalg.norm(replayed, axis=1)
                    rel_residuals[idx] = np.linalg.norm(res_sub, axis=1)/np.maximum(norm_sub, 1e-300)
            else:
                states44_exact = states44
            rho.reshape(-1, N_LEVELS**2)[:, indices] = states_all
            maximum_residual = float(np.max(rel_residuals))
        else:
            for chunk in _chunks(len(deff), chunk_size):
                if omega == 0.:
                    states = np.broadcast_to(model.thermal.ravel()[indices], (len(deff[chunk]), len(indices)))
                else:
                    matrix = projected-deff[chunk, None, None]*projected_doppler
                    matrix[:, 0] = trace_row
                    rhs = np.zeros((*matrix.shape[:2], 1))
                    rhs[:, 0, 0] = 1.
                    scale = np.max(abs(matrix), axis=2)[..., None]
                    states = np.linalg.solve(matrix/scale, rhs/scale)[..., 0] @ basis_T
                states_all[chunk] = states
                rho[chunk].reshape(-1, N_LEVELS**2)[:, indices] = states
                detuning = deff[chunk, None]*velocity_diag
                residual = states @ base.T-detuning*states
                norm = np.sqrt(off_norm_sq+np.sum(abs(base_diagonal-detuning)**2, axis=1))
                norm *= np.linalg.norm(states, axis=1)
                maximum_residual = max(maximum_residual, float(np.max(
                    np.linalg.norm(residual, axis=1)/np.maximum(norm, 1e-300))))
    return rho, maximum_residual, basis.shape[1], states_all, states44_exact


class _TensorStructureError(ValueError):
    """The pump generator does not have the required tensor structure."""


def _tensor_pump_plan(model, mcache):
    """Check the action on every column *before* assuming the rank pattern."""
    from .polarization_tensor import pi_even_tensor_basis

    if "tensor" in mcache:
        return mcache["tensor"]
    try:
        coords = pi_even_tensor_basis(
            model.level_F, model.level_m, np.arange(N_LEVELS) >= N_GROUND, mcache["indices0"])
    except ValueError as exc:
        raise _TensorStructureError("incompatible tensor geometry") from exc
    w = coords.basis
    distance = abs(np.subtract.outer(coords.ranks, coords.ranks))
    if (coords.ranks[0] != 0 or not coords.trace[0]
            or np.any(coords.trace[coords.ranks != 0])
            or not np.allclose(mcache["trace0"] @ w, coords.trace, rtol=0., atol=1e-13)):
        raise _TensorStructureError("incompatible trace row")

    def project(operator, step):
        reduced = core.real_operator_in_basis(operator, w, w.conj().T)
        band = np.where(distance == step, reduced, 0.)
        # Tests both leakage from the subspace and forbidden rank couplings.
        error = np.max(abs(operator @ w - w @ band))
        if not np.isfinite(error) or error > 1e-13*np.max(abs(operator)):
            raise _TensorStructureError("tensor selection rule failed")
        return band

    # Separate checks keep a small dissipative defect visible next to GHz terms.
    fixed = project(model.sector_bases[0], 0) + project(model.sector_lindblad[0], 0)
    drive = project(model.sector_pump[0], 1)
    velocity = project(np.diag(mcache["vdiag0"]), 0)
    mcache["tensor"] = coords, fixed, drive, velocity
    return mcache["tensor"]


def _tensor_pump_states(model, base, deff, omega, chunk_size, mcache):
    """Restore the full Q=0 state, checking the original unconstrained rows."""
    coords, fixed, drive, velocity = _tensor_pump_plan(model, mcache)
    projected = fixed + .5*omega*drive
    indices = mcache["indices0"]
    states = np.empty((len(deff), len(indices)), complex)
    diagonal = np.diag(base)
    off_norm_sq = np.sum(abs(base - np.diag(diagonal))**2)
    maximum = 0.
    for chunk in _chunks(len(deff), chunk_size):
        matrix = projected - deff[chunk, None, None]*velocity
        matrix[:, 0] = coords.trace
        rhs = np.zeros((*matrix.shape[:2], 1))
        rhs[:, 0, 0] = 1.
        x = core.solve_rank_chain(matrix, rhs, coords.ranks)[..., 0]
        if not np.isfinite(x).all() or np.max(abs(x.imag)) > 1e-13:
            raise np.linalg.LinAlgError("invalid tensor coordinates")
        y = x.real @ coords.basis.T
        shift = deff[chunk, None]*mcache["vdiag0"]
        residual = y @ base.T - shift*y
        norm = np.sqrt(off_norm_sq + np.sum(abs(diagonal-shift)**2, axis=1))
        norm *= np.linalg.norm(y, axis=1)
        error = np.max(np.linalg.norm(residual, axis=1)/np.maximum(norm, 1e-300))
        if (not np.isfinite(error) or error > 1e-12
                or np.max(abs(y @ mcache["trace0"] - 1.)) > 1e-12):
            raise np.linalg.LinAlgError("tensor pump residual or trace failed")
        states[chunk] = y
        maximum = max(maximum, float(error))
    rho = np.zeros((len(deff), N_LEVELS, N_LEVELS), complex)
    rho.reshape(len(deff), -1)[:, indices] = states
    minimum = _minimum_pump_eigenvalue(rho, model.level_m, False)
    if not np.isfinite(minimum) or minimum < -1e-12:
        raise np.linalg.LinAlgError("tensor pump positivity failed")
    return rho, maximum, len(coords.ranks), states, minimum


def prepare_pump(pump_rabi_rad_s, delta_eff_axis_rad_s, *, T=394.15,
                 velocity_weights=None, frequency_doppler_scale=None,
                 chunk_size=64, mirror_pump=False, tensor_pump=False, **model_options):
    """Solve the stationary pump, retaining reusable axial weak blocks.

    tensor_pump requests the rank-chain reference instead of a mirror solve
    (including the automatic mirror choice for optical elimination). Any
    rejected batch replays all velocities on the original Q=0 equations.
    """
    deff = np.atleast_1d(np.asarray(delta_eff_axis_rad_s, float))
    if deff.ndim != 1 or deff.size < 1 or not np.isfinite(deff).all():
        raise ValueError("finite nonempty one-dimensional Delta_eff axis required")
    weights = (np.full(len(deff), 1./len(deff)) if velocity_weights is None
               else np.asarray(velocity_weights, float))
    if weights.shape != deff.shape or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("nonnegative finite velocity weights must match Delta_eff axis")
    weights = weights/weights.sum()
    frequency_scale = (np.ones(len(deff)) if frequency_doppler_scale is None
                       else np.asarray(frequency_doppler_scale, float))
    if frequency_scale.shape != deff.shape or not np.isfinite(frequency_scale).all():
        raise ValueError("frequency Doppler scales must be finite and match velocities")
    model = build_model(float(T), **model_options)
    omega = float(pump_rabi_rad_s)
    if not np.isfinite(omega) or omega < 0:
        raise ValueError("pump Rabi frequency must be finite and nonnegative")
    half_omega = .5*omega
    generator = {q: (model.sector_bases[q]+half_omega*model.sector_pump[q])+model.sector_lindblad[q]
                 for q in (0, -1, 1)}
    mcache = _model_pump_cache(model)
    indices = mcache["indices0"]
    base = generator[0]
    velocity_diag = mcache["vdiag0"]
    trace = mcache["trace0"]
    # Without transit replacement the stationary state need not be unique.
    reset = model.provenance["transit_reset_rate_rad_s"] > 0.
    use_mirror = mirror_pump and not tensor_pump and reset
    states44_exact = None
    tensor_result = None
    if tensor_pump:
        if omega == 0.:
            tensor_status = "zero_pump"
        elif not reset:
            tensor_status = "no_reset"
        else:
            try:
                with core.blas_single_thread():
                    tensor_result = _tensor_pump_states(model, base, deff, omega, chunk_size, mcache)
                tensor_status = "applied"
            except (_TensorStructureError, core.HermiticityPreservationError):
                tensor_status = "structure_fallback"
            except np.linalg.LinAlgError:
                tensor_status = "solve_fallback"
    if tensor_result is not None:
        rho, maximum_residual, steady_dimension, states_all, minimum = tensor_result
    elif use_mirror:
        rho, maximum_residual, steady_dimension, states_all, states44_exact = _mirror_pump_states(
            model, base, velocity_diag, trace, deff, omega, chunk_size, mcache=mcache)
    else:
        steady_dimension = len(indices)
        rho = np.zeros((len(deff), N_LEVELS, N_LEVELS), complex)
        states_all = np.empty((len(deff), len(indices)), dtype=complex)
        maximum_residual = 0.
        with core.blas_single_thread():
            for chunk in _chunks(len(deff), chunk_size):
                matrices = np.broadcast_to(base, (len(deff[chunk]), len(indices), len(indices))).copy()
                diagonal = np.arange(len(indices))
                matrices[:, diagonal, diagonal] -= deff[chunk, None]*velocity_diag
                if omega == 0.:
                    states = np.broadcast_to(model.thermal.reshape(-1)[indices], (len(matrices), len(indices))).copy()
                else:
                    constrained = matrices.copy()
                    scale = np.maximum(np.max(abs(matrices), axis=(1, 2)), 1.)
                    constrained[:, 0, :] = trace[None, :]*scale[:, None]
                    rhs = np.zeros((len(matrices), len(indices), 1), complex)
                    rhs[:, 0, 0] = scale
                    states = np.linalg.solve(constrained, rhs)[..., 0]
                states_all[chunk] = states
                rho[chunk].reshape(-1, N_LEVELS**2)[:, indices] = states
                residual = np.einsum("bij,bj->bi", matrices, states)
                norm = np.linalg.norm(matrices, axis=(1, 2))*np.linalg.norm(states, axis=1)
                maximum_residual = max(maximum_residual, float(np.max(np.linalg.norm(residual, axis=1)/np.maximum(norm, 1e-300))))
    bases, diagonals, sources, readouts = {}, {}, {}, {}
    nv = len(deff)
    p0_eg = mcache["p0_eg"]
    p1_ge = mcache["p1_ge"]
    with core.blas_single_thread():
        # Preserve exact K-ascending OpenBLAS zgemm accumulation order per term before subtraction.
        l0 = (p0_eg @ rho[:, :N_GROUND, :].transpose(1, 0, 2).reshape(N_GROUND, -1)).reshape(12, nv, N_LEVELS).transpose(1, 0, 2)
        r0 = (rho[:, :, N_GROUND:].reshape(-1, 12) @ p0_eg).reshape(nv, N_LEVELS, 12)
        l1 = (p1_ge @ rho[:, N_GROUND:, :].transpose(1, 0, 2).reshape(12, -1)).reshape(N_GROUND, nv, N_LEVELS).transpose(1, 0, 2)
        r1 = (rho[:, :, :N_GROUND].reshape(-1, N_GROUND) @ p1_ge).reshape(nv, N_LEVELS, 12)
    for q in (-1, 1):
        sb = mcache["source_blocks"][q]
        buf = np.zeros((nv, sb["nq"], 2), dtype=complex)
        gg, ge, eg, ee = sb["gg"], sb["ge"], sb["eg"], sb["ee"]
        buf[:, gg, 0] = -1j * (0.0 - r0[:, sb["iq_gg"], sb["jq_gg"]])
        buf[:, eg, 0] = -1j * (l0[:, sb["iq_eg_loc"], sb["jq_eg"]] - r0[:, sb["iq_eg"], sb["jq_eg"]])
        buf[:, ee, 0] = -1j * l0[:, sb["iq_ee_loc"], sb["jq_ee"]]
        buf[:, gg, 1] = -1j * l1[:, sb["iq_gg"], sb["jq_gg"]]
        buf[:, ge, 1] = -1j * (l1[:, sb["iq_ge"], sb["jq_ge"]] - r1[:, sb["iq_ge"], sb["jq_ge_loc"]])
        buf[:, ee, 1] = -1j * (0.0 - r1[:, sb["iq_ee"], sb["jq_ee_loc"]])
        bases[q] = generator[q]
        diagonals[q] = mcache["diagonals"][q].copy()
        sources[q] = buf
        readouts[q] = mcache["readouts"][q].copy()
    diag_sum = np.sum(states_all[:, mcache["diag_in_0"]], axis=1)
    herm_diff = states_all - states_all[:, mcache["conj_perm_0"]].conj()
    diagnostics = dict(
        max_pump_normalized_residual=maximum_residual,
        max_pump_trace_error=float(np.max(abs(diag_sum - 1.))),
        max_pump_hermiticity_error=float(np.max(abs(herm_diff))),
        minimum_pump_eigenvalue=(minimum if tensor_result is not None
                                 else _minimum_pump_eigenvalue(rho, model.level_m, use_mirror)),
        steady_sector_dimension=steady_dimension, response_sector_dimensions={str(q):len(model.sectors[q]) for q in (-1, 1)},
        velocity_classes=len(deff))
    if tensor_pump:
        diagnostics["tensor_pump_status"] = tensor_status
    return PreparedPump(model, omega, deff.copy(), weights.copy(), rho,
                        bases, diagonals, sources, readouts, diagnostics, frequency_scale.copy())


def _pole_response(prepared, frequencies, chunk_size, return_velocity_chi):
    """Reusable residues with direct-resolvent guards; fallback is explicit."""
    nv = len(prepared.delta_eff_axis_rad_s)
    output = np.zeros(frequencies.shape+(2, 2), complex)
    velocity_chi = np.zeros(frequencies.shape+(nv, 2, 2), complex) if return_velocity_chi else None
    guards = np.unique(np.linspace(0, frequencies.size-1, min(3, frequencies.size), dtype=int))
    maximum_error, fallbacks = 0., 0
    with core.blas_single_thread():
        for chunk in _chunks(nv, chunk_size):
            values = np.zeros(frequencies.shape+(len(prepared.delta_eff_axis_rad_s[chunk]), 2, 2), complex)
            for q in (-1, 1):
                base, source = prepared.response_bases[q], prepared.sources[q][chunk]
                n = len(base)
                indices = np.arange(n)
                matrix = np.broadcast_to(base, (len(source), n, n)).copy()
                matrix[:, indices, indices] -= prepared.delta_eff_axis_rad_s[chunk, None]*prepared.velocity_diagonals[q]
                cache_key = (q, chunk.start, chunk.stop)
                if cache_key not in prepared.pole_data:
                    eigenvalues, vectors = np.linalg.eig(matrix)
                    projection = np.linalg.solve(vectors, source)
                    read = np.einsum("oi,vik->vok", prepared.readouts[q], vectors)
                    residues = -np.einsum("vok,vki->voik", read, projection)
                    prepared.pole_data[cache_key] = (eigenvalues, residues)
                eigenvalues, residues = prepared.pole_data[cache_key]
                inverse = 1./(eigenvalues[None, None, :, :]+1j*frequencies[:, :, None, None]
                              *prepared.frequency_doppler_scale[None, None, chunk, None])
                estimate = np.einsum("voik,advk->advoi", residues, inverse)
                error = 0.
                for index in guards:
                    frequency = frequencies.reshape(-1)[index]
                    shifted = matrix.copy()
                    shifted[:, indices, indices] += 1j*frequency*prepared.frequency_doppler_scale[chunk, None]
                    direct = np.einsum("oi,vik->vok", prepared.readouts[q], np.linalg.solve(shifted, -source))
                    approx = estimate.reshape(-1, len(source), 2, 2)[index]
                    denominator = np.maximum(np.linalg.norm(direct, axis=(1, 2)), 1e-25)
                    error = max(error, float(np.max(np.linalg.norm(approx-direct, axis=(1, 2))/denominator)))
                maximum_error = max(maximum_error, error)
                if not np.isfinite(estimate).all() or error > 1e-6:
                    fallbacks += 1
                    for a in range(frequencies.shape[0]):
                        for d in range(frequencies.shape[1]):
                            shifted = matrix.copy()
                            shifted[:, indices, indices] += 1j*frequencies[a, d]*prepared.frequency_doppler_scale[chunk, None]
                            estimate[a, d] = np.einsum("oi,vik->vok", prepared.readouts[q], np.linalg.solve(shifted, -source))
                values += estimate
            output += np.einsum("advij,v->adij", values, prepared.velocity_weights[chunk])
            if velocity_chi is not None:
                velocity_chi[:, :, chunk] = values
    return output, velocity_chi, dict(max_pole_guard_relative_error=maximum_error,
                                    pole_direct_fallback_chunks=fallbacks,
                                    pole_guard_relative_tolerance=1e-6)


def _direct_blocks(prepared, use_mirror_symmetry):
    """Pair the weak inputs in the q=-1 coordinates before solving."""
    p = prepared
    # Retain the existing solve when the reset does not ensure uniqueness.
    if use_mirror_symmetry and p.model.provenance["transit_reset_rate_rad_s"] > 0.:
        permutation, sign = p.model.weak_mirror
        readout = p.readouts[-1]
        # The orthogonal weak polarization is odd under reflection.
        if np.array_equal(readout, -p.readouts[1][:, permutation]*sign):
            mirror_base = p.response_bases[1][np.ix_(permutation, permutation)]
            base = .5*(p.response_bases[-1] + sign[:, None]*mirror_base*sign)
            diagonal = .5*(p.velocity_diagonals[-1] + p.velocity_diagonals[1][permutation])
            # An arithmetic mean of mapped inputs cancels the leading response
            # error from their roundoff mismatch. Doubling one sector does not.
            source = .5*(p.sources[-1] - sign[:, None]*p.sources[1][:, permutation, :])
            return ((base, diagonal, source, readout, 2),)
    return tuple((p.response_bases[q], p.velocity_diagonals[q], p.sources[q],
                  p.readouts[q], 1) for q in (-1, 1))


def _direct_solve(matrix, source, readout, *, equilibrate):
    if equilibrate:
        # GHz optical terms and slow Raman rates have different row scales.
        scale = np.maximum(np.max(abs(matrix), axis=2), np.finfo(float).tiny)[..., None]
        solution = np.linalg.solve(matrix/scale, -source/scale)
    else:
        solution = np.linalg.solve(matrix, -source)
    response = np.einsum("oi,bik->bok", readout, solution)
    residual = np.einsum("bij,bjk->bik", matrix, solution)+source
    norm = np.linalg.norm(matrix, axis=(1, 2))*np.linalg.norm(solution, axis=(1, 2))+np.linalg.norm(source, axis=(1, 2))
    return response, np.linalg.norm(residual, axis=(1, 2))/np.maximum(norm, 1e-300)


def _weak_response_replay_mask(response):
    """Identify cross terms whose size makes relative replay sensitive."""
    magnitude = abs(response)
    resolution = np.finfo(float).eps*np.max(magnitude, axis=(1, 2))
    smallest_cross = np.minimum(magnitude[:, 0, 1], magnitude[:, 1, 0])
    return _DIRECT_PARITY_RTOL*smallest_cross < resolution


def _optical_recipe(prepared):
    model = prepared.model
    if model.provenance["transit_reset_rate_rad_s"] <= 0.:
        return None
    def build():
        permutation, sign = model.weak_mirror
        readout = prepared.readouts[-1]
        if not np.array_equal(readout, -prepared.readouts[1][:, permutation]*sign):
            return None
        mirror_base = prepared.response_bases[1][np.ix_(permutation, permutation)]
        base = .5*(prepared.response_bases[-1] + sign[:, None]*mirror_base*sign)
        doppler_diagonal = .5*(prepared.velocity_diagonals[-1] + prepared.velocity_diagonals[1][permutation])
        i, j = np.divmod(model.sectors[-1], N_LEVELS)
        mask = (i < N_GROUND) != (j < N_GROUND)
        retained_i = i[~mask]
        recipe = optical.prepare_blocks(
            base, doppler_diagonal, readout, mask,
            retained_m=model.level_m[retained_i],
            retained_is_ee=(retained_i >= N_GROUND).astype(np.int64),
        )
        return None if recipe is None else (recipe, mask, permutation, sign)
    return _get_model_cached(
        _OPTICAL_RECIPE_CACHE, (id(model), float(prepared.pump_rabi_rad_s)), model, build)


def _optical_response(prepared, frequencies, return_velocity_chi, *, short_sweeps=False):
    cached = _optical_recipe(prepared)
    if cached is None:
        return None
    recipe, mask, permutation, sign = cached
    neg_source = -.5*(prepared.sources[-1] - sign[:, None]*prepared.sources[1][:, permutation, :])
    retained = np.ascontiguousarray(neg_source[:, ~mask])
    eliminated = np.ascontiguousarray(neg_source[:, mask])
    with core.blas_single_thread():
        output, raw, residual = optical.evaluate(
            recipe, retained, eliminated, prepared.delta_eff_axis_rad_s,
            prepared.frequency_doppler_scale, prepared.velocity_weights, frequencies,
            return_velocity_chi, short_sweeps=short_sweeps)
    return output, raw, residual, (len(recipe.retained), len(recipe.optical))


def evaluate_prepared(prepared, delta_axis_rad_s, *, branch=-1,
                      analysis_frequency_axis_rad_s=(0.,), chunk_size=64,
                      return_velocity_chi=False, method="direct", use_mirror_symmetry=True,
                      short_sweeps=False, compute_mean_pump=True):
    """Resolve the Nambu response. Disable mirroring for the two-sector direct reference."""
    delta = np.atleast_1d(np.asarray(delta_axis_rad_s, float))
    analysis = np.atleast_1d(np.asarray(analysis_frequency_axis_rad_s, float))
    if branch not in (-1, 1):
        raise ValueError("branch must be -1 or +1")
    if any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() for axis in (delta, analysis)):
        raise ValueError("finite nonempty one-dimensional frequency axes required")
    if method not in ("direct", "poles", OPTICAL_ELIMINATION):
        raise ValueError("method must be direct, poles or optical_elimination")
    chunks = tuple(_chunks(len(prepared.delta_eff_axis_rad_s), chunk_size))
    frequencies = branch*constants.OMEGA_HF+delta[None, :]+analysis[:, None]
    nv = len(prepared.delta_eff_axis_rad_s)
    output = np.zeros((len(analysis), len(delta), 2, 2), complex)
    velocity_chi = (np.zeros((len(analysis), len(delta), nv, 2, 2), complex)
                    if return_velocity_chi else None)
    maximum_residual = 0.
    eliminated = (_optical_response(prepared, frequencies, return_velocity_chi, short_sweeps=short_sweeps)
                  if method == OPTICAL_ELIMINATION else None)
    use_direct = method == "direct" or (method == OPTICAL_ELIMINATION and eliminated is None)
    direct_blocks = _direct_blocks(prepared, use_mirror_symmetry) if use_direct else ()
    with core.blas_single_thread():
        for chunk in chunks:
            if not direct_blocks:
                break
            class_response = np.zeros((len(analysis), len(delta), len(prepared.delta_eff_axis_rad_s[chunk]), 2, 2), complex)
            effective_detuning = prepared.delta_eff_axis_rad_s[chunk]
            frequency_scale = prepared.frequency_doppler_scale[chunk]
            for base, velocity_diagonal, sources, readout, multiplicity in direct_blocks:
                n = len(base)
                diagonal = np.arange(n)
                generator = np.broadcast_to(base, (class_response.shape[2], n, n)).copy()
                generator[:, diagonal, diagonal] -= effective_detuning[:, None]*velocity_diagonal
                source = sources[chunk]
                paired = multiplicity == 2
                for a in range(len(analysis)):
                    for d in range(len(delta)):
                        shift = 1j*frequencies[a, d]*frequency_scale
                        matrix = generator.copy()
                        matrix[:, diagonal, diagonal] += shift[:, None]
                        response, residual = _direct_solve(matrix, source, readout, equilibrate=paired)
                        response *= multiplicity
                        if paired and prepared.pump_rabi_rad_s > 0.:
                            replay = _weak_response_replay_mask(response)
                            if replay.any():
                                response[replay] = 0.
                                residual[replay] = 0.
                                for qb, qv, qs, qr, _ in _direct_blocks(prepared, False):
                                    exact = np.broadcast_to(qb, (np.count_nonzero(replay), n, n)).copy()
                                    exact[:, diagonal, diagonal] -= effective_detuning[replay, None]*qv
                                    exact[:, diagonal, diagonal] += shift[replay, None]
                                    raw, raw_residual = _direct_solve(exact, qs[chunk][replay], qr, equilibrate=False)
                                    response[replay] += raw
                                    residual[replay] = np.maximum(residual[replay], raw_residual)
                        class_response[a, d] += response
                        maximum_residual = max(maximum_residual, float(np.max(residual)))
            output += np.einsum("advij,v->adij", class_response, prepared.velocity_weights[chunk])
            if velocity_chi is not None:
                velocity_chi[:, :, chunk] = class_response
    if eliminated is not None:
        output, velocity_chi, maximum_residual, dimensions = eliminated
    diagnostics = dict(prepared.diagnostics,
        max_response_normalized_residual=maximum_residual,
        max_response_trace_error=0.,
        finite=bool(np.isfinite(output).all() and np.isfinite(prepared.pump_state).all()))
    if method == "poles":
        output, velocity_chi, pole_diagnostics = _pole_response(prepared, frequencies, chunk_size, return_velocity_chi)
        diagnostics.update(pole_diagnostics, max_response_normalized_residual=None,
                           finite=bool(np.isfinite(output).all() and np.isfinite(prepared.pump_state).all()))
    provenance = dict(prepared.model.provenance,
        branch=branch, method=method,
        relative_frequency="(branch*Omega_HF+delta+Omega_analysis)*frequency_doppler_scale; laboratory beat stays separate",
        nambu_order="outputs/inputs=(probe,conjugate-star); conjugate second row only for historical positive-frequency tuple",
        all_hyperfine_weak_couplings=True, block_reduction="exact axial Delta-m sectors; no state elimination")
    if method == OPTICAL_ELIMINATION:
        diagnostics["optical_elimination_used"] = eliminated is not None
        provenance["response_solver"] = OPTICAL_ELIMINATION if eliminated is not None else "direct"
        if eliminated is not None:
            provenance["block_reduction"] = "paired axial response with exact optical-coherence elimination"
            diagnostics["retained_response_dimension"], diagnostics["eliminated_response_dimension"] = dimensions
        provenance["pump_solver"] = ("mirror_real_44"
                                     if prepared.diagnostics["steady_sector_dimension"] == 44 else "complex_88")
    if prepared.diagnostics.get("tensor_pump_status") == "applied":
        provenance["pump_solver"] = "tensor_schur_44"
    mean_pump = (np.einsum("v,vij->ij", prepared.velocity_weights, prepared.pump_state)
                 if compute_mean_pump else _OMITTED_MEAN_PUMP)
    return ZeemanResponse(output, prepared.pump_state,
        mean_pump,
        delta.copy(), analysis.copy(), frequencies, prepared.delta_eff_axis_rad_s.copy(),
        prepared.velocity_weights.copy(), velocity_chi, diagnostics, provenance)


def pump_weak_response_reference(pump_rabi_rad_s, delta_axis_rad_s, delta_eff_axis_rad_s,
                                *, T=394.15, velocity_weights=None, branch=-1,
                                analysis_frequency_axis_rad_s=(0.,), chunk_size=64,
                                return_velocity_chi=False, frequency_doppler_scale=None,
                                method="direct", **model_options):
    model_options.setdefault("mirror_pump", method == OPTICAL_ELIMINATION)
    prepared = prepare_pump(pump_rabi_rad_s, delta_eff_axis_rad_s, T=T,
        velocity_weights=velocity_weights, frequency_doppler_scale=frequency_doppler_scale,
        chunk_size=chunk_size, **model_options)
    return evaluate_prepared(prepared, delta_axis_rad_s, branch=branch,
        analysis_frequency_axis_rad_s=analysis_frequency_axis_rad_s, chunk_size=chunk_size,
        return_velocity_chi=return_velocity_chi, method=method)


def prepare_response(D_GHz, *, T, pump_power_W, pump_waist_m,
                     velocity_step=4., velocity_cutoff=4., velocities=None,
                     velocity_weights=None, chunk_size=64, **model_options):
    """Prepare the exact physical velocity/carrier map for reusable δ queries."""
    values = np.asarray([D_GHz, T, pump_power_W, pump_waist_m], float)
    if not np.isfinite(values).all() or T <= 0 or pump_power_W < 0 or pump_waist_m <= 0:
        raise ValueError("finite detuning, positive T/waist and nonnegative pump power required")
    if velocities is None:
        velocity, weights = doppler.velocity_grid(T, dv=velocity_step, cutoff_sigma=velocity_cutoff)
    else:
        velocity = np.asarray(velocities, float)
        weights = np.asarray(velocity_weights, float) if velocity_weights is not None else None
        if velocity.ndim != 1 or not velocity.size or not np.isfinite(velocity).all() or weights is None:
            raise ValueError("provided finite velocity nodes require explicit weights")
    origin = (7*constants.OMEGA_HF+5*constants.OMEGA_EXCITED_HF)/12.
    pump_k = (constants.OMEGA_D1+origin+2*np.pi*float(D_GHz)*1e9)/constants.C_LIGHT
    effective = 2*np.pi*float(D_GHz)*1e9-pump_k*velocity
    return prepare_pump(constants.rabi_freq(pump_power_W, pump_waist_m), effective,
        T=T, velocity_weights=weights, frequency_doppler_scale=1.-velocity/constants.C_LIGHT,
        chunk_size=chunk_size, **model_options)


def compute_response(D_GHz, delta_mhz, *, T, pump_power_W, pump_waist_m,
                     velocity_step=4., velocity_cutoff=4., branch=-1,
                     analysis_frequency_mhz=(0.,), chunk_size=64,
                     return_velocity_chi=False, velocities=None, velocity_weights=None,
                     method="direct", **model_options):
    """Convenience Maxwell response with the unchanged physical pump power map."""
    model_options.setdefault("mirror_pump", method == OPTICAL_ELIMINATION)
    prepared = prepare_response(D_GHz, T=T, pump_power_W=pump_power_W,
        pump_waist_m=pump_waist_m, velocity_step=velocity_step, velocity_cutoff=velocity_cutoff,
        velocities=velocities, velocity_weights=velocity_weights, chunk_size=chunk_size, **model_options)
    return evaluate_prepared(prepared, np.asarray(delta_mhz, float)*2*np.pi*1e6,
        branch=branch, analysis_frequency_axis_rad_s=np.asarray(analysis_frequency_mhz)*2*np.pi*1e6,
        chunk_size=chunk_size, return_velocity_chi=return_velocity_chi, method=method)


def pump_weak_response(D_GHz, delta_mhz, *, T, pump_power_W, pump_waist_m,
                       velocity_step=4., velocity_cutoff=4., velocities=None,
                       velocity_weights=None, method="direct", **kwargs):
    """Adapter dictionary; chi is positive-frequency [[ss,sc],[cs,cc]] in s.

    The physical prefactor is observables.chi_phys(..., line_strength=residual/3).
    Uniform pump, zero B and collinear Doppler are fixed model assumptions.
    """
    response = compute_response(D_GHz, delta_mhz, T=T, pump_power_W=pump_power_W,
        pump_waist_m=pump_waist_m, velocity_step=velocity_step, velocity_cutoff=velocity_cutoff,
        velocities=velocities, velocity_weights=velocity_weights, method=method, **kwargs)
    if velocities is None:
        velocity, _ = doppler.velocity_grid(T, dv=velocity_step, cutoff_sigma=velocity_cutoff)
    else:
        velocity = np.asarray(velocities, float)
    chi = response.positive_frequency_chi_matrix
    return dict(chi=chi[0] if chi.shape[0] == 1 else chi,
        chi_by_analysis=chi, chi_units="seconds per reference angular Rabi frequency",
        physical_chi=response.physical_chi(hyperfine.number_density(T))[0] if chi.shape[0] == 1
                     else response.physical_chi(hyperfine.number_density(T)),
        pump_state=response.mean_pump_state, diagnostics=response.diagnostics,
        provenance=response.provenance, delta_mhz=np.atleast_1d(np.asarray(delta_mhz, float)),
        velocities_m_s=velocity.copy(), velocity_weights=response.velocity_weights,
        delta_eff_axis_rad_s=response.delta_eff_axis_rad_s,
        normalization=dict(propagation_line_strength_multiplier=1./3., residual_applied=1.,
                           external_sublevel_population_factor=1., reference_dipole="d0/sqrt(3)",
                           signed_drive_and_readout="sqrt(3)*C", thermal_ground_population_each=1./12.))
