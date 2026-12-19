"""Stimulated-emission and correlated noise sources of a microscopic sector (A09).

Photon-flux Nambu coordinates with signs ``s``. For coordinate ``i`` the
ordering ``(1+s_i)/2`` (greater for an annihilator, lesser for a creator)
holds the absorption source and the other ordering the stimulated-emission
source: ``emission_i - absorption_i = 2 Re M_ii`` for any valid sector. The
off-diagonal entries of both orderings are the correlated (pair) sources,
kept separately because ``D_greater[0,1] - D_lesser[0,1] = K[0,1]`` only fixes
their difference.

Sources are read from a :class:`~gabes.quantum.traveling.LocalNambuGenerator`
that was derived from an explicit atomic model, reservoir by reservoir, with a
provenance record. Nothing here builds a bath from a drift: a candidate bath
for a given drift is only *checked*, and a diagonal (uncorrelated) or
sign-folded substitute for an active or nonreciprocal drift is rejected.
"""

from dataclasses import dataclass

import numpy as np

from ..quantum.contracts import GeneratorFrequencyAxis, readonly_array
from ..quantum.traveling import LocalNambuGenerator, ordered_noise_difference

PROVENANCE_KEYS = ("model", "derivation", "reservoirs_source")

DIAGONAL_SUBSTITUTE = "DIAGONAL_SUBSTITUTE_FOR_CORRELATED_K"
COMMUTATOR_MISMATCH = "COMMUTATOR_MISMATCH"
NOT_POSITIVE = "ORDERING_NOT_POSITIVE"
NOT_HERMITIAN = "ORDERING_NOT_HERMITIAN"


def _provenance(value):
    record = dict(value)
    missing = [key for key in PROVENANCE_KEYS
               if not isinstance(record.get(key), str) or not record[key].strip()]
    if missing:
        raise ValueError(f"noise-source provenance needs nonempty {missing}")
    return record


@dataclass(frozen=True)
class NoiseSources:
    """Per-reservoir sources of one sector [m^-1]; see the module docstring."""

    frequency_axis: GeneratorFrequencyAxis
    signs: np.ndarray
    mode_labels: tuple[str, ...]
    reservoir_names: tuple[str, ...]
    absorption_by_reservoir: np.ndarray        # (reservoir, frequency, mode), real >= 0
    emission_by_reservoir: np.ndarray          # (reservoir, frequency, mode), real >= 0
    correlated_greater_by_reservoir: np.ndarray  # (reservoir, frequency), D_greater[0,1]
    correlated_lesser_by_reservoir: np.ndarray   # (reservoir, frequency), D_lesser[0,1]
    drift: np.ndarray
    provenance: dict

    @property
    def absorption(self):
        return self.absorption_by_reservoir.sum(axis=0)

    @property
    def emission(self):
        return self.emission_by_reservoir.sum(axis=0)

    @property
    def correlated_greater(self):
        return self.correlated_greater_by_reservoir.sum(axis=0)

    @property
    def correlated_lesser(self):
        return self.correlated_lesser_by_reservoir.sum(axis=0)

    def orderings(self):
        """Rebuild the total ``(D_greater, D_lesser)`` from the separated sources."""
        greater_mode = (1+self.signs)/2
        lesser_mode = (1-self.signs)/2
        diag_g = greater_mode*self.absorption+lesser_mode*self.emission
        diag_l = lesser_mode*self.absorption+greater_mode*self.emission
        shape = self.drift.shape
        greater = np.zeros(shape, complex)
        lesser = np.zeros(shape, complex)
        idx = np.arange(2)
        greater[:, idx, idx] = diag_g
        lesser[:, idx, idx] = diag_l
        greater[:, 0, 1], greater[:, 1, 0] = self.correlated_greater, self.correlated_greater.conj()
        lesser[:, 0, 1], lesser[:, 1, 0] = self.correlated_lesser, self.correlated_lesser.conj()
        return greater, lesser

    def balance(self):
        """Residuals of the identities the sources must satisfy, relative to scale."""
        k = ordered_noise_difference(self.drift, self.signs)
        net = self.emission-self.absorption
        expected = 2*np.real(np.diagonal(self.drift, axis1=-2, axis2=-1))
        scale = max(float(np.max(np.abs(self.absorption)+np.abs(self.emission))),
                    float(np.max(np.abs(self.drift))), np.finfo(float).tiny)
        pair = self.correlated_greater-self.correlated_lesser-k[:, 0, 1]
        cs = []
        g_mode, l_mode = (1+self.signs)/2, (1-self.signs)/2
        for res in range(len(self.reservoir_names)):
            a, e = self.absorption_by_reservoir[res], self.emission_by_reservoir[res]
            dg = g_mode*a+l_mode*e
            dl = l_mode*a+g_mode*e
            cs.append(np.maximum(np.abs(self.correlated_greater_by_reservoir[res])**2-dg[:, 0]*dg[:, 1],
                                 np.abs(self.correlated_lesser_by_reservoir[res])**2-dl[:, 0]*dl[:, 1]))
        return {
            "net_gain_relative_residual": float(np.max(np.abs(net-expected))/scale),
            "pair_commutator_relative_residual": float(np.max(np.abs(pair))/scale),
            "minimum_rate_relative": float(min(np.min(self.absorption_by_reservoir),
                                               np.min(self.emission_by_reservoir))/scale),
            "cauchy_schwarz_excess_relative": float(np.max(cs)/scale**2),
        }


def derive_noise_sources(local, *, provenance, rtol=1e-8):
    """Split a validated microscopic sector into separate sources, per reservoir.

    ``local`` must pass its own commutator/PSD audit. ``provenance`` names the
    atomic model, the derivation and where the reservoirs come from; a sector
    without it is refused so that no source is used without its origin.
    """
    if not isinstance(local, LocalNambuGenerator):
        raise TypeError("microscopic LocalNambuGenerator required; a drift alone has no sources")
    if len(local.signs) != 2:
        raise ValueError("two-mode (probe, conjugate) sector required")
    audit = local.audit(rtol=rtol)
    if not audit["passed"]:
        raise ValueError("sector failed its commutator/PSD audit; sources not derived")
    record = _provenance(provenance)
    record.setdefault("frame", local.frequency_axis.frame)
    signs = np.asarray(local.signs, float)
    greater_mode = (1+signs)/2
    lesser_mode = (1-signs)/2
    dg = np.real(np.diagonal(local.noise_greater_by_reservoir, axis1=-2, axis2=-1))
    dl = np.real(np.diagonal(local.noise_lesser_by_reservoir, axis1=-2, axis2=-1))
    absorption = greater_mode*dg+lesser_mode*dl
    emission = lesser_mode*dg+greater_mode*dl
    return NoiseSources(
        local.frequency_axis, readonly_array(signs, real=True), local.mode_labels,
        local.reservoir_names, readonly_array(absorption, real=True),
        readonly_array(emission, real=True),
        readonly_array(local.noise_greater_by_reservoir[..., 0, 1]),
        readonly_array(local.noise_lesser_by_reservoir[..., 0, 1]),
        readonly_array(local.drift), record)


def sideband_consistency(main, companion, analysis_axis):
    """Compare a sector at +Omega with its conjugate companion at -Omega.

    Both sectors must be sampled on the same signed RF ``analysis_axis``. The
    companion uses ``x' = x^dagger`` (signs flipped). Each physical mode must
    then have the same absorption and emission rate in both, and the pair
    sources must map as ``greater'(-Omega) = conj(lesser(Omega))``.
    """
    for item in (main, companion):
        if not isinstance(item, NoiseSources):
            raise TypeError("NoiseSources required")
    if not np.array_equal(main.signs, -companion.signs):
        raise ValueError("companion must carry the flipped signs")
    rf = np.asarray(analysis_axis.omega_rad_s, float)
    if len(rf) != len(main.frequency_axis.omega_rad_s) or len(rf) != len(companion.frequency_axis.omega_rad_s):
        raise ValueError("both sectors must be sampled on the given RF axis")
    mirror = np.array([int(np.flatnonzero(rf == -w)[0]) if np.any(rf == -w) else -1 for w in rf])
    if np.any(mirror < 0):
        raise ValueError("every RF frequency needs its mirror on the axis")
    scale = max(float(np.max(main.absorption+main.emission)), np.finfo(float).tiny)
    return {
        "absorption": float(np.max(np.abs(main.absorption-companion.absorption[mirror]))/scale),
        "emission": float(np.max(np.abs(main.emission-companion.emission[mirror]))/scale),
        "correlated": float(max(
            np.max(np.abs(companion.correlated_greater[mirror]-main.correlated_lesser.conj())),
            np.max(np.abs(companion.correlated_lesser[mirror]-main.correlated_greater.conj())))/scale),
        "drift": float(np.max(np.abs(companion.drift[mirror]-main.drift.conj()))
                       / max(float(np.max(np.abs(main.drift))), np.finfo(float).tiny)),
    }


def check_candidate_bath(drift, noise_greater, noise_lesser, signs, *, rtol=1e-8):
    """Check a proposed bath for a drift; never repairs or builds one.

    Rejects a bath whose orderings do not satisfy ``D_greater - D_lesser = K``,
    that is not Hermitian positive semidefinite, or that is diagonal while
    ``K`` has a correlated (off-diagonal) part, the arbitrary diagonal
    substitution of an active or nonreciprocal drift.
    """
    drift = np.asarray(drift, complex)
    greater = np.asarray(noise_greater, complex)
    lesser = np.asarray(noise_lesser, complex)
    if drift.ndim == 2:
        drift, greater, lesser = drift[None], greater[None], lesser[None]
    if not (drift.shape == greater.shape == lesser.shape) or drift.shape[-2:] != (2, 2):
        raise ValueError("matching (frequency, 2, 2) drift and orderings required")
    k = ordered_noise_difference(drift, signs)
    scale = np.maximum(np.linalg.norm(drift, axis=(-2, -1))
                       + np.linalg.norm(greater, axis=(-2, -1))
                       + np.linalg.norm(lesser, axis=(-2, -1)), np.finfo(float).tiny)
    reasons = []
    residual = np.linalg.norm(greater-lesser-k, axis=(-2, -1))/scale
    if np.any(residual > rtol):
        reasons.append(COMMUTATOR_MISMATCH)
    for matrix in (greater, lesser):
        if np.any(np.linalg.norm(matrix-matrix.conj().swapaxes(-1, -2), axis=(-2, -1)) > rtol*scale):
            reasons.append(NOT_HERMITIAN)
        elif np.any(np.linalg.eigvalsh((matrix+matrix.conj().swapaxes(-1, -2))/2)[..., 0] < -rtol*scale):
            reasons.append(NOT_POSITIVE)
    correlated_k = np.abs(k[:, 0, 1]) > rtol*scale
    diagonal_bath = (np.abs(greater[:, 0, 1]) <= rtol*scale) & (np.abs(lesser[:, 0, 1]) <= rtol*scale)
    if np.any(correlated_k & diagonal_bath):
        reasons.append(DIAGONAL_SUBSTITUTE)
    reasons = list(dict.fromkeys(reasons))
    return {"accepted": not reasons, "reasons": reasons,
            "maximum_commutator_relative_residual": float(np.max(residual)),
            "bath_constructed": False}


REDUCED_PAIR_PROVENANCE = {
    "model": "fwm_quantum reduced D1 four-level static-pump sector (model.reduced_pump_system)",
    "derivation": ("quantum.traveling.eliminate_atomic_noise: D_field = lambda C0 R D_atom R^dagger "
                   "C0^dagger per atomic reservoir, both orderings"),
    "reservoirs_source": ("GABES D1 radiative CF2 branching and natural decay; explicitly "
                          "supplied Markov thermal replacement rate"),
}


def reduced_pair_noise_sources(pair, *, provenance=None):
    """Sources of both sectors of a :class:`~gabes.fwm_quantum.field.ReducedFieldPair`.

    Returns the main and companion sources and their +/-Omega consistency.
    """
    from .field import ReducedFieldPair

    if not isinstance(pair, ReducedFieldPair):
        raise TypeError("ReducedFieldPair required")
    record = dict(REDUCED_PAIR_PROVENANCE if provenance is None else provenance)
    main = derive_noise_sources(pair.main, provenance={**record, "sector": "main"})
    companion = derive_noise_sources(pair.companion, provenance={**record, "sector": "companion"})
    return {"main": main, "companion": companion,
            "sideband_consistency": sideband_consistency(main, companion, pair.analysis_axis)}
