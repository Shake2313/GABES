"""Opt-in importance sampling of the axial lattice for whole-arm gain.

A scrambled proposal is reduced *before* tracing any trajectories.
Randomized null-space steps preserve the candidate measure in expectation
and selected low moments in every draw. Independent batches, not Sobol
points, give the degrees of freedom of a within-run error estimate.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import qmc

from . import constants
from .fwm_spatial_chords import (
    AxialVelocityMixture, _finite_real, _invert_impact_mixture_cdf, _lattice_paths,
    _nonneg_int, _positive_int, _require_cell, _sample_axial_velocity_mixture,
)


def _thin(features, count, rng):
    """Positive unbiased reduction. Column zero is the constant one.

    For d constraints, d+1 weights admit a nonzero null direction h.
    Move to either end of the feasible interval with probabilities
    giving mean step zero. Eliminate one weight, then regroup survivors.
    Work on disjoint groups in parallel, never rescale surviving weights.
    """
    n, d = features.shape
    if not d <= count <= n:
        raise ValueError(f"need at least {d} flights per batch and enough candidates")
    idx = np.arange(n)
    mass = np.full(n, 1./n)
    while len(idx) > count:
        size = min(len(idx)//(d+1), len(idx)-count)
        rng.shuffle(idx)
        batch = idx[:size*(d+1)].reshape(size, d+1)
        q, _ = np.linalg.qr(features[batch], mode="complete")
        h = q[:, :, -1]
        w = mass[batch]
        with np.errstate(divide="ignore"):
            step = w/h
        left = np.min(np.where(h > 0, step, np.inf), axis=1)
        right = np.min(np.where(h < 0, -step, np.inf), axis=1)
        delta = np.where(rng.random(size) < left/(left+right), right, -left)
        updated = w + delta[:, None]*h
        # Force the analytically zero endpoint to zero despite roundoff.
        row = np.arange(size)
        updated[row, np.argmin(updated, axis=1)] = 0.
        mass[batch] = updated
        idx = idx[mass[idx] > 0.]
    if len(idx) != count or not np.isfinite(mass[idx]).all():
        raise ArithmeticError("degenerate candidate reduction")
    return idx, mass[idx]


def _features(b, half, vz, vp, weight, sigma, core, waists, proposal):
    # Conditional on b the along-chord coordinate is uniform. After
    # averaging rotations, HG2 overlaps are a Gaussian times an even
    # quartic. Extending the line past the wall here only approximates
    # control functions. The actual solver still integrates finite chords.
    radial = []
    for a in waists:
        x = (b/a)**2
        line = weight*np.exp(-2*x)*a/half
        radial.extend((line, line*x, line*x*x))
    residence = weight*np.sqrt(np.maximum(core**2-b*b, 0.))/half
    z = vz/sigma
    core_terms = (residence, residence*z*z, residence*(vp/sigma)**2,
                  residence*(abs(vz) < 50.), residence*(vp < 100.))
    extra = []
    if proposal.balance_peak:
        # Preserve both even and dispersive profiles of the first pilot
        # peak. These are quadrature controls, never atomic responses.
        peak = proposal.axial.centers_m_s[0]
        width = proposal.axial.widths_m_s[0]
        u = (vz-peak)/width
        for g in (radial[0], radial[1]):
            line = g/(1.+u*u)
            extra.extend((line, line*u, line/(1.+u*u), line*u/(1.+u*u)))
        extra.extend((radial[0]*vp/sigma, radial[0]*z*vp/sigma,
                      radial[0]/(1.+u*u)*vp/sigma, radial[1]*z*z))
    return np.column_stack((np.ones(len(b)), weight, *radial, *core_terms,
                            radial[0]*z, radial[0]*z*z, radial[1]*z, *extra))


def _batch(radius, core, waists, sigma, proposal, rotations, count, batches, seed, power):
    # Independent scrambles and reduction coins. No optical solves or
    # pilot gains enter the candidate moments.
    sobol, coins = seed.spawn(2)
    net = qmc.Sobol(5, scramble=True, bits=52, seed=np.random.default_rng(sobol))
    ub, uz, up, angle, shift = (net.random_base2(power) + 2.**-53).T
    b, qb = _invert_impact_mixture_cdf(ub, radius, (proposal.impact_sigma_m,),
                                      (1.-proposal.background,), proposal.background)
    half = np.sqrt(radius**2-b*b)
    vp = sigma*np.sqrt(-2.*np.log(up))
    phi = (2.*np.pi/rotations)*angle
    c, s = np.cos(phi), np.sin(phi)
    vx, vy = vp*c, vp*s
    vz, ratio = _sample_axial_velocity_mixture(uz, sigma, vx, vy, proposal.axial)
    weight = 2.*half/(np.pi*radius**2*qb)*ratio
    features = _features(b, half, vz, vp, weight, sigma, core, waists, proposal)
    ids, mass = _thin(features, count, np.random.default_rng(coins))
    for i, p in zip(ids, mass):
        xy = (-half[i]*c[i]-b[i]*s[i], -half[i]*s[i]+b[i]*c[i])
        yield xy, (vx[i], vy[i], vz[i]), 2.*half[i]/vp[i], weight[i]*p/batches, shift[i]


@dataclass(frozen=True)
class GainProposal:
    """Independent Maxwell/Lorentzian and disk/Gaussian mixtures.

    Both background fractions must be positive. Specify the signed axial
    centres and widths in m/s from physics or an independent pilot.
    impact_sigma_m is the Gaussian standard deviation in signed b.
    balance_peak also preserves line shapes around the first centre.
    """
    axial: AxialVelocityMixture
    impact_sigma_m: float
    background: float = .2
    balance_peak: bool = False

    def __post_init__(self):
        if not isinstance(self.axial, AxialVelocityMixture):
            raise TypeError("AxialVelocityMixture required")
        if not isinstance(self.balance_peak, bool) or (self.balance_peak and not self.axial.centers_m_s):
            raise ValueError("balance_peak must be boolean and needs an axial peak when enabled")
        _finite_real(self.impact_sigma_m, "impact_sigma_m", positive=True)
        if _finite_real(self.background, "background", positive=True) > 1.:
            raise ValueError("background must be in (0, 1]")


def gain_lattice_paths(setup, *, radius_m, core_radius_m, slabs, n_base, rotations,
                       seed, proposal, batches=4, candidate_power=13):
    """Return a CylinderPathSet in equal, independently scrambled batches.

    Each batch traces n_base / batches flights (minimum 16, or 28 with
    balance_peak) from 2**candidate_power
    proposal coordinates. Only selected coordinates get chords. Weights
    include the exact thermal/proposal ratio and a positive randomized
    quadrature weight. There is no sample normalization. Use a fresh seed
    after choosing a proposal. Unbiasedness is for linear integrals, not
    the nonlinear solution, log gain or ratios of moments.
    """
    if not isinstance(proposal, GainProposal):
        raise TypeError("GainProposal required")
    radius = _finite_real(radius_m, "radius_m", positive=True)
    core = _finite_real(core_radius_m, "core_radius_m", positive=True)
    if core >= radius:
        raise ValueError("core radius must be smaller than the sampling radius")
    cell = _require_cell(setup.cell.sampled(radius))
    slabs = _positive_int(slabs, "slabs")
    rotations = _positive_int(rotations, "rotations")
    n = _positive_int(n_base, "n_base")
    batches = _positive_int(batches, "batches")
    power = _positive_int(candidate_power, "candidate_power")
    if batches < 2 or n % batches:
        raise ValueError("at least two equal independent batches required")
    if not 1 <= power <= 20 or not (28 if proposal.balance_peak else 16) <= n//batches <= 2**power:
        raise ValueError("candidate_power must be in [1, 20] with enough candidates and flights per batch")
    streams = np.random.SeedSequence(_nonneg_int(seed, "seed")).spawn(batches)
    mass = constants.MASS_85RB
    sigma = constants.thermal_speed(setup.temperature_k, mass, sqrt=math.sqrt)
    waists = (setup.probe.waist_m, setup.pump.waist_m)
    crossings = (item for stream in streams for item in _batch(
        radius, core, waists, sigma, proposal, rotations, n//batches, batches, stream, power))
    return _lattice_paths(cell, setup.temperature_k, mass, rotations, slabs, crossings)


def batch_standard_error(flight, batches):
    """Linearized log-gain SE of gain_lattice_paths at the solved pump.

    Input is GainInfluence.flight in original order, including 1/batches.
    Each independent batch estimates the same two derivatives. This omits
    changes to the pump and the sampled basis and nonlinear remainder.
    Do not split one Sobol net into pseudo-replicates.
    """
    x = np.asarray(flight, dtype=float)
    batches = _positive_int(batches, "batches")
    if (x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all()
            or batches < 2 or len(x) % batches):
        raise ValueError("expected equal independent batches of two-arm flight contributions")
    totals = x.reshape(batches, -1, 2).sum(axis=1)
    return np.sqrt(batches)*totals.std(axis=0, ddof=1)
