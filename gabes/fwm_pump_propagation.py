"""Coarse skeleton: Gaussian radial pump profile and self-(de)focusing for seeded FWM.

Status: opt-in research skeleton (checklist ``fwm-pump-transverse-profile-and-self-focusing``).
Nothing in the scheme calls it. Codex refines it; see "Open refinements" below.

Model
-----
1. Response table. The atomic model is solved at a few pump-power scales ``f``
   (``f = I / I_ref`` with ``I_ref = 2P/(pi w^2)``, the input peak intensity the
   scheme uses everywhere today). Each scale gives the pump self-susceptibility
   ``chi_p(f)`` (``observables.chi_phys`` convention: Im > 0 absorbs, the scheme's
   pump-index term is ``k_p Re chi_p``) and the probe/conjugate Maxwell drift
   ``M(f)`` per probe detuning. The table is model-agnostic: lumped today, the
   24-level response later.
2. Pump propagation. Cylindrical paraxial envelope,
       dA/dz = (i/2k) (d2/dr2 + (1/r) d/dr) A + i (k/2) chi_p(|A|^2/I_ref) A,
   solved with Crank-Nicolson on the whole operator and the nonlinear term at
   the implicit midpoint (fixed-point iterations). No operator splitting, so no
   Strang aliasing (Gemini, hub 20261209-1341).
3. Probe/conjugate gain. Local plane-wave response: at each z the drift is the
   probe-mode-weighted average of ``M(f(r, z))`` (drift is linear in chi; lane H2),
   the angular crossing profile multiplies the off-diagonal terms as in the
   scheme, and the 2x2 transfer is accumulated undepleted.

Limits built in: with a uniform pump at f = 1 the transfer equals
``fwm_chi_gain.undepleted_transfer`` on the scheme drift; with ``lens=False`` and
``absorption=False`` the pump keeps its input Gaussian (vacuum diffraction only)
and the gain reduces to the lane-H2 transverse average.

Open refinements (for Codex)
----------------------------
- Probe and conjugate are fixed Gaussian modes: no cross-phase lens on them, no
  diffraction, no projection onto the detection mode after the cell.
- The pump's extra transverse phase (Gouy, nonlinear curvature) is not fed back
  into phase matching beyond the local ``k_p Re chi_p(f)`` term in each drift.
- Pump depletion by FWM is ignored (unit seed, undepleted transfer).
- The crossing profile is the scheme's max-normalized axial overlap; displaced
  Gaussians with the averaged profile are the correct combination (H2 caveat).
- Table resolution in f and the r/z grids are not convergence-tested.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_banded

from .core import matrix_exp_2x2

__all__ = ["ResponseTable", "PumpField", "propagate_pump", "mode_weighted_gain"]


@dataclass(frozen=True)
class ResponseTable:
    """Atomic response at pump-intensity scales ``f`` (sorted, positive)."""

    scales: np.ndarray            # (nf,)
    chi_pump: np.ndarray          # (nf,) complex physical susceptibility
    drift: np.ndarray             # (nf, n_delta, 2, 2) complex, 1/m

    def __post_init__(self):
        f = np.asarray(self.scales, float)
        if f.ndim != 1 or len(f) < 2 or np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise ValueError("scales must be positive and strictly increasing")
        if np.shape(self.chi_pump) != f.shape or np.shape(self.drift)[0] != len(f):
            raise ValueError("table shapes do not match the scales")
        x = np.log(f)
        chi = np.asarray(self.chi_pump, complex)
        d = np.asarray(self.drift, complex)
        object.__setattr__(self, "_x", x)
        object.__setattr__(self, "_chi", (PchipInterpolator(x, chi.real), PchipInterpolator(x, chi.imag)))
        flat = d.reshape(len(f), -1)
        object.__setattr__(self, "_drift_shape", d.shape[1:])
        object.__setattr__(self, "_drift", (PchipInterpolator(x, flat.real, axis=0),
                                            PchipInterpolator(x, flat.imag, axis=0)))

    def _clip(self, f):
        # Below the table the response is taken as linear (flat in f); above it
        # is held at the top value. Both are flagged by the caller via ``scales``.
        return np.clip(np.log(np.maximum(np.asarray(f, float), 1e-300)), self._x[0], self._x[-1])

    def chi_at(self, f):
        x = self._clip(f)
        return self._chi[0](x) + 1j*self._chi[1](x)

    def drift_at(self, f):
        x = np.atleast_1d(self._clip(f))
        out = self._drift[0](x) + 1j*self._drift[1](x)
        return out.reshape((len(x),) + tuple(self._drift_shape))


@dataclass(frozen=True)
class PumpField:
    r_m: np.ndarray               # (nr,)
    z_m: np.ndarray               # (nz+1,)
    intensity: np.ndarray         # (nz+1, nr) W/m^2
    power_W: np.ndarray           # (nz+1,)
    i_ref: float                  # 2P/(pi w^2), input peak
    f_max: float                  # largest I/I_ref reached
    f_out_of_table: bool          # some f above the table range


def _laplacian_bands(r, k):
    """Banded (i/2k) * cylindrical Laplacian, A(r_max) = 0, symmetric at r = 0."""
    n, dr = len(r), r[1] - r[0]
    lower, diag, upper = np.zeros(n, complex), np.zeros(n, complex), np.zeros(n, complex)
    c = 1j/(2*k*dr**2)
    diag[0], upper[0] = -4*c, 4*c                      # 2 d2A/dr2 at the axis
    j = np.arange(1, n)
    diag[1:] = -2*c
    upper[1:] = c*(1 + 1/(2*j))
    lower[1:] = c*(1 - 1/(2*j))
    upper[-1] = 0.
    return lower, diag, upper


def propagate_pump(table, power_W, waist_m, wavelength_m, length_m, *, nr=256, nz=200,
                   r_max_factor=4.0, lens=True, absorption=True, iterations=3):
    """Propagate a collimated Gaussian pump (waist at the cell entrance)."""
    if power_W <= 0 or waist_m <= 0 or wavelength_m <= 0 or length_m <= 0:
        raise ValueError("positive power, waist, wavelength and length required")
    k = 2*np.pi/wavelength_m
    r = np.linspace(0., r_max_factor*waist_m, nr)
    dz = length_m/nz
    i_ref = 2*power_W/(np.pi*waist_m**2)
    a = np.sqrt(i_ref)*np.exp(-(r/waist_m)**2) + 0j
    lower, diag, upper = _laplacian_bands(r, k)
    # Ring weights under which the discrete Laplacian is symmetric, so the lossless
    # Crank-Nicolson step conserves this power exactly (w_0 = dr^2/8, w_j = j dr^2).
    dr = r[1] - r[0]
    weights = 2*np.pi*dr**2*np.r_[1/8, np.arange(1, nr)]

    def nonlinear(field):
        chi = table.chi_at(np.abs(field)**2/i_ref)
        chi = (chi.real if lens else 0.) + 1j*(chi.imag if absorption else 0.)
        return 0.5j*k*chi

    def apply(field, nl, sign):
        out = (1 + sign*0.5*dz*(diag + nl))*field
        out[:-1] += sign*0.5*dz*upper[:-1]*field[1:]
        out[1:] += sign*0.5*dz*lower[1:]*field[:-1]
        return out

    fields = [np.abs(a)**2]
    f_max = 1.
    for _ in range(nz):
        guess = a
        for _ in range(max(1, iterations)):
            nl = nonlinear(0.5*(a + guess))
            rhs = apply(a, nl, +1)
            ab = np.zeros((3, nr), complex)
            ab[0, 1:] = -0.5*dz*upper[:-1]
            ab[1] = 1 - 0.5*dz*(diag + nl)
            ab[2, :-1] = -0.5*dz*lower[1:]
            guess = solve_banded((1, 1), ab, rhs)
        a = guess
        a[-1] = 0.
        intensity = np.abs(a)**2
        f_max = max(f_max, float(intensity.max()/i_ref))
        fields.append(intensity)
    intensity = np.array(fields)
    return PumpField(r_m=r, z_m=np.linspace(0., length_m, nz + 1), intensity=intensity,
                     power_W=intensity @ weights, i_ref=i_ref, f_max=f_max,
                     f_out_of_table=bool(f_max > table.scales[-1]*(1 + 1e-9)))


def mode_weighted_gain(table, pump, probe_waist_m, segment_profile=None,
                       conjugate_power_ratio=1.0, weight_cutoff=1e-10):
    """Undepleted probe/conjugate gain with the probe-mode-weighted local drift.

    Returns ``(G_s, G_c)`` per probe detuning of the table (unit seed).
    """
    r, z = pump.r_m, pump.z_m
    w = np.exp(-2*(r/probe_waist_m)**2)*np.pi*np.gradient(r**2)
    w /= w.sum()
    keep = w > weight_cutoff*w.max()
    r_w, w = r[keep], w[keep]/w[keep].sum()
    nz = len(z) - 1
    dz = (z[-1] - z[0])/nz
    profile = None if segment_profile is None else np.asarray(segment_profile, float)
    transfer = None
    log_scale = 0.
    for s in range(nz):
        f = 0.5*(pump.intensity[s, keep] + pump.intensity[s + 1, keep])/pump.i_ref
        step = np.tensordot(w, table.drift_at(f), axes=(0, 0))
        if profile is not None:
            overlap = profile[min(int((s + 0.5)*len(profile)/nz), len(profile) - 1)]
            step[:, 0, 1] *= overlap
            step[:, 1, 0] *= overlap
        t = matrix_exp_2x2(step, dz)
        transfer = t if transfer is None else t @ transfer
        norm = np.maximum(np.max(np.abs(transfer), axis=(1, 2)), 1e-300)
        transfer = transfer/norm[:, None, None]
        log_scale = log_scale + np.log(norm)
    scale = np.exp(2*np.minimum(log_scale, 345.))
    g_s = np.abs(transfer[:, 0, 0])**2*scale
    g_c = np.abs(transfer[:, 1, 0])**2*scale*conjugate_power_ratio
    return g_s, g_c
