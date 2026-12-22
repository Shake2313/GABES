"""
Atom / level-scheme models and a small registry.

`AtomModel` is pure data describing a level scheme: dimension, which levels are
ground / excited, spontaneous-emission channels, generic collapse operators,
dephasing channels, and which diagonal entries shift with velocity (Doppler).
It precomputes the Lindblad super-operator and the velocity-shift super-operator
once at construction.

The registry contains the default 85Rb D1 double-Λ model; `double_lambda` builds
the F-resolved double-Λ cell of 85Rb or 87Rb on D1 or D2. Factory functions also
construct two-level, three-level Λ, and saturated-absorption models; the SAS
species builder supplies isotope-specific hyperfine manifolds.
"""
from copy import copy
from dataclasses import dataclass, field, fields, replace

import numpy as np

from . import constants, species
from .core import comm_super, dissipator, thermal_reset_superoperator


@dataclass
class AtomModel:
    """A level scheme. Indices are 0-based into the n_levels Hilbert space."""
    name: str
    n_levels: int
    labels: tuple
    ground: tuple
    excited: tuple
    decay: tuple          # incoherent rate channels (i->j, rate): population only
    dephasing: tuple      # coherence decay on ρ_{ij}: (i, j, rate) tuples
    doppler_levels: tuple  # diagonal entries shifted by Δ_eff (= excited states)
    doppler_ratios: tuple = ()  # optional ((level, k_ratio), …) for ladders whose
                              # legs carry different photon momenta: the diagonal
                              # shift on `level` is k_ratio·Δ_eff instead of 1·Δ_eff.
                              # Empty -> every `doppler_levels` entry gets ratio 1
                              # (single optical k), so existing schemes are unchanged.
    emission_ops: tuple = ()  # full n×n jump operators L; D[L] each. Use the
                              # polarization-grouped Σ_q form to carry spontaneous-
                              # emission transfer of coherence (TOC); a per-(i,j)
                              # `decay` channel only refeeds populations.
    collapse_ops: tuple = ()  # other full n×n Lindblad jump operators. Kept
                              # separate from emission_ops so elastic collisions,
                              # depolarization, etc. cannot acquire spontaneous-
                              # emission or TOC provenance.
    generator_terms: tuple = field(default=(), repr=False)
                              # closed-form vec(ρ) superoperators added after the
                              # channels (`with_reset(direct=True)`); a field, so
                              # copies rebuilt from the fields keep them.

    lindblad: np.ndarray = field(init=False, repr=False)
    S_v: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.lindblad = self._build_lindblad()
        self.S_v = self._build_velocity_shift()

    @property
    def rho_dim(self):
        return self.n_levels * self.n_levels

    def rho_index(self, row, col):
        return row * self.n_levels + col

    def with_reset(self, rate, populations, name=None, *, direct=False):
        """Copy with a transit/thermal reset ρ̇ += rate·(ρ_th·Trρ − ρ).

        ρ_th = Σ_g p_g|g⟩⟨g| with `populations` aligned to `self.ground`. Every
        state s gets a rate channel s → g at rate·p_g (zero weights skipped),
        appended after the existing `decay`. Attributes a builder attached after
        construction (`couplings`, `m_ground`, …) are carried over.

        `direct=True` applies the closed-form sum for normalized populations
        without enumerating the jumps. Use it when the caller consumes only
        the superoperator and needs to preserve its replacement arithmetic.
        The sum is kept in `generator_terms`, so later copies such as
        `with_optical_dephasing` rebuild it instead of dropping it.
        """
        if len(populations) != len(self.ground):
            raise ValueError("reset populations must align with `ground`")
        if direct:
            full = np.zeros(self.n_levels)
            full[list(self.ground)] = populations
            if not np.isclose(full.sum(), 1.0, atol=1e-12, rtol=0.0):
                raise ValueError("direct reset populations must sum to one")
            term = thermal_reset_superoperator(rate, full)
            clone = copy(self)
            if name is not None:
                clone.name = name
            clone.generator_terms = self.generator_terms + (term,)
            clone.lindblad = self.lindblad + term
            clone.S_v = self.S_v.copy()
            return clone
        reset = tuple((s, g, rate * p) for s in range(self.n_levels)
                      for g, p in zip(self.ground, populations) if p)
        kwargs = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        kwargs["decay"] = self.decay + reset
        if name is not None:
            kwargs["name"] = name
        clone = type(self)(**kwargs)
        declared = {f.name for f in fields(self)}
        for key, value in vars(self).items():
            if key not in declared:
                setattr(clone, key, value)
        return clone

    def with_optical_dephasing(self, rate):
        """Add common excited-manifold phase noise at optical HWHM rate [s^-1].

        A single projector preserves excited-manifold internal coherences and
        leaves population decay and spontaneous emission branching untouched.
        """
        rate = float(rate)
        if not np.isfinite(rate) or rate < 0.0:
            raise ValueError("optical dephasing must be finite and nonnegative")
        if rate == 0.0:
            return self
        projector = np.zeros((self.n_levels, self.n_levels))
        projector[self.excited, self.excited] = np.sqrt(2.0 * rate)
        clone = replace(self, collapse_ops=self.collapse_ops + (projector,))
        declared = {item.name for item in fields(self)}
        for key, value in vars(self).items():
            if key not in declared:
                setattr(clone, key, value)
        return clone

    def _build_lindblad(self):
        """Dissipator from rate channels, full collapse ops, and dephasing.

        Reproduces the original `_build_lindblad_fixed` for the 4-level model.
        """
        n = self.n_levels
        kets = np.eye(n, dtype=complex)
        D = np.zeros((n * n, n * n), dtype=complex)

        for (i, j, rate) in self.decay:                  # decay i -> j
            D += dissipator(np.sqrt(rate) * np.outer(kets[j], kets[i]))  # |j⟩⟨i|
        for L in self.emission_ops:                      # full jump operator L
            D += dissipator(L)
        for L in self.collapse_ops:                       # non-emission jump L
            D += dissipator(L)

        for (i, j, rate) in self.dephasing:
            idx = self.rho_index(i, j)
            D[idx, idx] -= rate
        for term in self.generator_terms:                # closed-form additions
            D = D + term
        return D

    def _build_velocity_shift(self):
        """S_v = comm_super(diag over doppler_levels), so L₀(Δ_eff)=L₀(0)−Δ_eff·S_v.

        Each shifted level carries a k-ratio (default 1, single optical k). A
        cascade ladder whose legs differ in wavelength sets `doppler_ratios` so an
        intermediate level keeps ratio 1 (probe k) while the two-photon level gets
        the residual (k_probe − k_coupling)/k_probe — the kernel still passes a
        single kv = k_probe·v.
        """
        ratios = {k: 1.0 for k in self.doppler_levels}
        ratios.update({k: r for k, r in self.doppler_ratios})
        Dee = np.zeros((self.n_levels, self.n_levels), dtype=complex)
        for k, r in ratios.items():
            Dee[k, k] = r
        return comm_super(Dee)


DOUBLE_LAMBDA_CELLS = (("Rb85", "D1"), ("Rb85", "D2"), ("Rb87", "D1"), ("Rb87", "D2"))


@dataclass(frozen=True)
class DoubleLambdaCell:
    """F-resolved double-Λ level scheme of one isotope's D line (FWM generalization G2).

    Levels follow `species.f_values`: both ground F, then every excited F of the
    line, so `decay` is `species.hyperfine_decay` without remapping. Energies,
    Γ and line strengths come from the isotope record; no collision, transit or
    saturation value is built in (`gamma_gg` and `gamma_opt` are supplied).

    `legs` are the allowed (ground level, excited level) pairs, `common_legs`
    the excited levels that couple to both ground F (the two-photon legs) and
    `off_resonant` the excited levels that couple to one ground F only (the
    outer F' of D2); those stay in the model as off-resonant levels.
    """
    isotope: str
    line: str
    ground_f: tuple                  # ground F, level indices 0 … n_ground-1
    excited_f: tuple                 # excited F, level indices n_ground …
    ground_energy_rad_s: np.ndarray  # hyperfine shift of each ground F [rad/s]
    excited_energy_rad_s: np.ndarray  # hyperfine shift of each excited F [rad/s]
    gamma: float                     # natural Γ of the line [rad/s]
    frequency_hz: float              # line centroid ν [Hz]
    line_strength: np.ndarray        # S(F→F') per (ground F, excited F); rows sum to 1
    legs: tuple                      # ((ground level, excited level), …) with S > 0
    common_legs: tuple               # excited levels coupled to every ground F
    off_resonant: tuple              # excited levels coupled to one ground F only
    atom: AtomModel

    @property
    def ground(self):
        return self.atom.ground

    @property
    def excited(self):
        return self.atom.excited


def _f_label(f):
    return f"{f:g}"


def double_lambda(isotope, line, *, gamma_gg, gamma_opt=0.0, name=None):
    """Double-Λ cell for `isotope` ("Rb85", "Rb87" or the record) on `line` ("D1"/"D2").

    `gamma_gg` [s⁻¹] relaxes the ground hyperfine coherence and must be given:
    it is a transit/collision rate of the cell, not an atomic constant.
    `gamma_opt` [s⁻¹] is an added collisional dephasing of every optical (g, e)
    coherence (0: natural width only, carried by the decay channels). D1 has
    2 + 2 levels; D2 has 2 + 4 with the outer F' kept as off-resonant levels.
    """
    key = isotope.name if isinstance(isotope, species.Isotope) else isotope
    if (key, line) not in DOUBLE_LAMBDA_CELLS:
        raise ValueError(f"double-Λ builder supports {DOUBLE_LAMBDA_CELLS}; "
                         f"got isotope {key!r}, line {line!r}")
    if gamma_gg is None:
        raise ValueError("gamma_gg must be supplied for the cell (no default outside "
                         "double_lambda_rb85)")
    iso = species.ISOTOPES[key]
    Je, nu0, gamma_mhz, A_e, B_e = iso.line(line)
    fg = tuple(species.f_values(iso.I, iso.Jg))
    fe = tuple(species.f_values(iso.I, Je))
    ng, ne = len(fg), len(fe)
    ground = tuple(range(ng))
    excited = tuple(range(ng, ng + ne))
    strength = np.array([[species.line_strength(g, e, iso.I, iso.Jg, Je) for e in fe]
                         for g in fg])
    legs = tuple((ig, ng + ie) for ig in range(ng) for ie in range(ne)
                 if strength[ig, ie] > 0)
    coupled = {e: {g for g, e2 in legs if e2 == e} for e in excited}
    common = tuple(e for e in excited if len(coupled[e]) == ng)
    off = tuple(e for e in excited if 0 < len(coupled[e]) < ng)

    dephasing = [(0, 1, gamma_gg), (1, 0, gamma_gg)]
    if gamma_opt:
        for g in ground:
            for e in excited:
                dephasing.append((g, e, gamma_opt))
                dephasing.append((e, g, gamma_opt))
    atom = AtomModel(
        name=name or f"double_lambda_{key.lower()}_{line.lower()}",
        n_levels=ng + ne,
        labels=tuple(f"F={_f_label(f)}" for f in fg) + tuple(f"F'={_f_label(f)}" for f in fe),
        ground=ground,
        excited=excited,
        decay=species.hyperfine_decay(iso, line),
        dephasing=tuple(dephasing),
        doppler_levels=excited,
    )
    hz = species.MHZ
    return DoubleLambdaCell(
        isotope=key, line=line, ground_f=fg, excited_f=fe,
        ground_energy_rad_s=np.array([species.hf_energy_mhz(iso.A_S, 0.0, iso.I, iso.Jg, f)
                                      for f in fg]) * hz,
        excited_energy_rad_s=np.array([species.hf_energy_mhz(A_e, B_e, iso.I, Je, f)
                                       for f in fe]) * hz,
        gamma=gamma_mhz * hz, frequency_hz=nu0, line_strength=strength,
        legs=legs, common_legs=common, off_resonant=off, atom=atom)


def double_lambda_rb85(gamma_gg=None, gamma_opt=0.0):
    """85Rb D1 4-level double-Λ: g₁=F2, g₂=F3, e₂=F'2, e₃=F'3 (indices 0,1,2,3).

    Compatible entry to `double_lambda("Rb85", "D1", …)`: same name, labels,
    level order and arrays as before G2.
    `gamma_gg` is the ground Raman-coherence relaxation rate (default
    `constants.GAMMA_GG`). `gamma_opt` is an optional *collisional* dephasing
    rate added to every optical (g,e) coherence — Rb self-broadening, the
    density-dependent decoherence that grows at high vapor temperature. With
    `gamma_opt=0` (the registry default) the optical coherence keeps its natural
    Γ/2 width, so existing schemes/tests are unchanged. The natural Γ is already
    carried by the spontaneous-emission `decay` channels, so `gamma_opt` should
    be the *added* collisional half-width (Γ_eff − Γ)/2 to stay consistent with
    the AutoOD-validated `hyperfine.self_broadened_gamma`.
    """
    gamma_gg = constants.GAMMA_GG if gamma_gg is None else gamma_gg
    return double_lambda("Rb85", "D1", gamma_gg=gamma_gg, gamma_opt=gamma_opt,
                         name="double_lambda_rb85").atom


def _double_lambda_rb85():
    """Registry default: natural-linewidth double-Λ (gamma_opt=0)."""
    return double_lambda_rb85()


def two_level(gamma=None):
    """Closed 2-level absorber: g(0) ↔ e(1). Single decay channel at full Γ."""
    gamma = constants.GAMMA if gamma is None else gamma
    return AtomModel(
        name="two_level", n_levels=2, labels=("g", "e"),
        ground=(0,), excited=(1,),
        decay=((1, 0, gamma),), dephasing=(), doppler_levels=(1,),
    )


def lambda3(gamma_gg=None, gamma=None, two_photon_doppler_ratio=0.0):
    """
    3-level Λ: ground g₁(0), g₂(1), excited e(2). Excited decays to each ground
    at Γ/2 (symmetric branching, total Γ). `gamma_gg` is the ground-coherence
    decay that sets the EIT/CPT (dark-resonance) linewidth — exposed as a knob.
    """
    gamma = constants.GAMMA if gamma is None else gamma
    gamma_gg = constants.GAMMA_GG if gamma_gg is None else gamma_gg
    two_photon_doppler_ratio = float(two_photon_doppler_ratio)
    if abs(two_photon_doppler_ratio) > 1e-15:
        doppler_levels = (1, 2)
        doppler_ratios = ((1, two_photon_doppler_ratio), (2, 1.0))
    else:
        doppler_levels = (2,)
        doppler_ratios = ()
    return AtomModel(
        name="lambda3", n_levels=3, labels=("g1", "g2", "e"),
        ground=(0, 1), excited=(2,),
        decay=((2, 0, gamma / 2), (2, 1, gamma / 2)),
        dephasing=((0, 1, gamma_gg), (1, 0, gamma_gg)),
        doppler_levels=doppler_levels,
        doppler_ratios=doppler_ratios,
    )


def sas_atom(n_excited=1, gamma=None):
    """
    Saturated-absorption manifold: one ground g(0) and `n_excited` excited states
    (1, 2, …) sharing it, each decaying to g at full Γ. Excited splittings are
    applied in the Hamiltonian by the scheme; all excited levels are Doppler-shifted.
    """
    gamma = constants.GAMMA if gamma is None else gamma
    n = 1 + n_excited
    excited = tuple(range(1, n))
    labels = ("g",) + tuple(f"e{i}" for i in range(1, n))
    decay = tuple((e, 0, gamma) for e in excited)
    return AtomModel(
        name=f"sas_{n_excited}", n_levels=n, labels=labels,
        ground=(0,), excited=excited, decay=decay, dephasing=(),
        doppler_levels=excited,
    )


REGISTRY = {
    "double_lambda_rb85": _double_lambda_rb85(),
}


def get(name):
    return REGISTRY[name]


# Back-compat name (archive/fwm_obe.py, older scripts); defined in `species`.
rb85_density = species.rb85_natural_density
