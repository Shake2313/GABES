"""Finite-age, small-signal Zeeman24 response to prescribed complex fields.

All amplitudes are angular Rabi frequencies. The caller supplies the pump
detuning in the moving frame and the signed LAB beat. The two weak drives
already contain their spatial phases. This module has no wavevectors,
propagation model, transit reset or gain correction.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import core, fwm_zeeman_response as zeeman
from ._sdirk import SDIRK_DIAGONAL, coupled_stages
from .fwm_spatial_contracts import DEFAULT_EMISSION, LIMITS, _entry_fraction, _scalar
from .quantum.contracts import readonly_array


@dataclass(frozen=True)
class AtomHistory:
    """Endpoint density and dimensionless dipoles in the pump frame.

    The weak readout is in Nambu order (probe, conjugate*), with columns
    following the two supplied drives. No further conjugation is needed.
    The two weak perturbations have zero trace. Only the pump state must
    be positive. State checks do not certify time or velocity refinement.
    """

    density: np.ndarray
    pump_polarization: np.ndarray
    weak_polarization: np.ndarray | None
    diagnostics: dict


@dataclass(frozen=True)
class _Blocks:
    model: zeeman.ZeemanModel
    basis: np.ndarray
    initial: np.ndarray
    pump: tuple
    weak: tuple
    sources: np.ndarray
    readout: np.ndarray


def _without_roundoff(generator):
    """Drop the canceled F'=2/F'=3 terms of the emission products from the sparsity pattern."""
    return np.where(abs(generator) > 1e-13*np.max(abs(generator)), generator, 0.)


@lru_cache(maxsize=4)
def _blocks(temperature_k, emission_mode=DEFAULT_EMISSION):
    """Use the stationary solver's signed dipoles, basis and dissipator.

    The entry populations and a pi pump are even under signed m reflection at
    every age. The crossed weak polarization is odd. The two weak sectors
    therefore give equal readouts even for a complex time-varying pump.
    This symmetry of the initial-value problem requires no stationary
    uniqueness. The q=-1 state remains complex and retains both inputs.
    """
    m = zeeman.build_model(temperature_k, transit_rate=0., emission_mode=emission_mode)
    maps = zeeman._model_pump_cache(m)
    basis, dual = maps["basis"], maps["dual"]
    initial = (dual @ m.thermal.ravel()[m.sectors[0]]).real
    # H_drive = (Omega P† + Omega* P)/2, P lowers the atom.
    imag_h = .5j * (m.pump_coupling.conj().T - m.pump_coupling)

    def coefficients(q):
        i = m.sectors[q]
        static = m.sector_bases[q] + m.sector_lindblad[q]
        return (_without_roundoff(static),
                np.diag(np.diag(m.atom.S_v)[i]), .5 * m.sector_pump[q],
                zeeman._sector_commutator(imag_h, i))

    pump = [np.ascontiguousarray((dual @ a @ basis).real) for a in coefficients(0)]
    pump = (_without_roundoff(pump[0]), *pump[1:])
    q = -1
    w = .5 * m.weak_coupling
    drive = core.LiouvilleBlock(m.atom.n_levels, m.sectors[q], m.sectors[0])
    sources = np.stack([core.comm_super(h, block=drive) @ basis
                        for h in (w.conj().T, w)])
    return _Blocks(m, basis, initial, pump, coefficients(q),
                   sources, 2 * maps["readouts"][q])


def _entry_state(blocks, entry_f3_fraction):
    """Initial coordinates of the chosen entry, kept out of the block cache.

    The populations depend on F alone, so they are even in m as _blocks needs.
    """
    fraction = _entry_fraction(entry_f3_fraction)
    if fraction is None:
        return blocks.initial
    m = blocks.model
    ground = np.isin(np.arange(len(m.level_F)), m.atom.ground)
    upper, lower = ground & (m.level_F == 3), ground & (m.level_F == 2)
    rho = np.diag(fraction*upper/upper.sum() + (1.-fraction)*lower/lower.sum())
    return (zeeman._model_pump_cache(m)["dual"] @ rho.ravel()[m.sectors[0]]).real


def _generators(blocks, detuning, beat):
    """L0 and Lweak+i*beat in the exp(-i*beat*t) frame before the pump."""
    p, w = blocks.pump, blocks.weak
    return (p[0] - detuning*p[1],
            w[0] - detuning*w[1] + 1j*beat*np.eye(len(w[0])))


def _integrate(blocks, initial, detuning, beat, times, pump, weak):
    """L-stable two-stage SDIRK with linear interpolation of field samples.

    At each implicit stage the joint system is block triangular. First
    solve for rho, then use that stage's rho in both weak commutators.
    """
    p, w = blocks.pump, blocks.weak
    ap, aw = _generators(blocks, detuning, beat)
    ip, iw = np.eye(len(ap)), np.eye(len(aw))
    rho = np.empty((len(times), len(ap)))
    rho[0] = initial
    y = np.zeros((len(aw), 2), complex)
    out = None if weak is None else np.zeros_like(weak)
    g = SDIRK_DIAGONAL
    # (-i[W†/2,rho], -i[W/2,rho]) as a linear function of rho.
    sources = blocks.sources.reshape(-1, len(ap))

    def stage(r_rhs, y_rhs, h, om, drive):
        r = np.linalg.solve(ip - h*(ap + om.real*p[2] + om.imag*p[3]), r_rhs)
        if drive is None:
            return r, None
        src = (sources @ r).reshape(2, len(aw)).T @ drive
        a = iw - h*(aw + om.real*w[2] + om.imag*w[3])
        return r, np.linalg.solve(a, y_rhs + h*src)

    first_pump = pump[:-1] + g*np.diff(pump)
    first_weak = None if weak is None else weak[:-1] + g*np.diff(weak, axis=0)
    for i, h in enumerate(g*np.diff(times)):
        drive = None if weak is None else first_weak[i]
        _, _, rho[i+1], y = coupled_stages(
            stage, rho[i], y, (h, first_pump[i], drive),
            (h, pump[i+1], None if weak is None else weak[i+1]))
        if weak is not None:
            out[i+1] = blocks.readout @ y
    return rho, out


def evolve_atom(temperature_k, detuning_eff_rad_s, beat_rad_s, time_s,
                pump_rabi_rad_s, weak_rabi_rad_s=None, *, entry_f3_fraction=None,
                emission_mode=DEFAULT_EMISSION):
    """Evolve one uninterrupted chord from its entry state and zero response.

    time_s starts at zero and increases strictly. The pump has shape (n,).
    Each optional (n,2,2) weak sample has rows (probe, conjugate*) and
    arbitrary input columns. All fields are linearly interpolated in the
    complex plane. Repeat with a finer sampling to establish convergence.
    entry_f3_fraction and emission_mode are defined on Setup.
    """
    temperature = _scalar(temperature_k, "temperature", positive=True)
    detuning = _scalar(detuning_eff_rad_s, "pump detuning")
    beat = _scalar(beat_rad_s, "beat")
    t = readonly_array(time_s, real=True)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0. or np.any(np.diff(t) <= 0):
        raise ValueError("time must increase strictly from zero")
    pump = readonly_array(pump_rabi_rad_s)
    if pump.shape != t.shape:
        raise ValueError("expected one complex pump sample per time")
    weak = None if weak_rabi_rad_s is None else readonly_array(weak_rabi_rad_s)
    if weak is not None and weak.shape != (len(t), 2, 2):
        raise ValueError("expected two Nambu input columns per time")
    with core.blas_single_thread():
        b = _blocks(temperature, emission_mode)
        initial = _entry_state(b, entry_f3_fraction)
        values, out = _integrate(b, initial, detuning, beat, t, pump, weak)
        m = b.model
        density = np.zeros((len(t), m.thermal.size), complex)
        density[:, m.sectors[0]] = values @ b.basis.T
        density = density.reshape((len(t),) + m.thermal.shape)
        pol = np.einsum("ij,tji->t", m.pump_coupling, density)
        if not np.isfinite(density).all() or (out is not None and not np.isfinite(out).all()):
            raise ArithmeticError("nonfinite trajectory response")
        low = zeeman._minimum_pump_eigenvalue(density, m.level_m, True)
    trace = float(np.max(abs(density.trace(axis1=1, axis2=2) - 1.)))
    herm = float(np.max(abs(density - density.conj().swapaxes(1, 2))))
    # The propagated weak sectors have Delta m = ±1, so their trace vanishes
    # identically. No trace repair, population clipping or normalization.
    diagnostics = dict(max_pump_trace_error=trace, max_pump_hermiticity_error=herm,
                       minimum_pump_eigenvalue=low, max_response_trace_error=0.,
                       state_valid=bool(trace <= LIMITS.trace and herm <= LIMITS.hermiticity
                                        and low >= LIMITS.min_eigenvalue),
                       steps=len(t)-1, max_time_step_s=float(np.max(np.diff(t))))
    return AtomHistory(density, pol, out, diagnostics)
