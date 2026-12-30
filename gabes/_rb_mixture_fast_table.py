"""Per-(isotope, line) tabulated rest-frame excess for Rb D1/D2 mixtures.

Each table stores rest-frame nonlinear absorption excess on a fixed physical
detuning mesh (common6) over:
  - relative homogeneous HWHM ``g = width / (0.5 * gamma)`` in [1.00, 1.30]
  - isotope-mass-independent crossing-time ratio
    ``tau_ratio = (w / 0.53 mm) * sqrt(372.15 K / T_kinetic)`` in [0.48, 4.60]
  - exact normalized fluence knots ``phi_grid`` evaluated at physical
    intensities ``I(tau_ratio, j) = phi_grid[j] / tau_ratio`` (zero Phi
    interpolation, zero extrapolation).
"""
from functools import lru_cache
from hashlib import sha256
import inspect
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ._ballistic_reference_table import _lagrange_weights

_DATA_DIR = Path(__file__).with_name('data')
_T_REF_K = 372.15
_W_REF_M = 0.53e-3
_V2_MAX_POWER_UW = 160.0
_MAX_PHI_W_M2 = (2.0 * _V2_MAX_POWER_UW * 1e-6) / (np.pi * _W_REF_M ** 2)
_TAU_RATIO_KNOTS = np.array([0.48, 0.75, 1.17, 1.83, 2.86, 4.60], dtype=np.float64)
_G_KNOTS = np.array([1.00, 1.09, 1.19, 1.30], dtype=np.float64)
_COMMON_PANEL_ORDER = 6
_COMMON_WING_WIDTHS = 1024.0 * 1.30


def _mixture_phi_grid():
    from . import ballistic_spectrum as bs, beam
    return bs._intensity_nodes(beam.peak_intensity(160e-6, _W_REF_M), bs._REFERENCE).astype(np.float64)

_MIXTURE_TABLES = {
    ('Rb85', 'D1'): (
        'rb_mixture_fast_rb85_d1_v1.npz',
        '18c9a2c20874fed204182db4beaa92cb39a6db64c42beecf606963c5a188f05d',
    ),
    ('Rb85', 'D2'): (
        'rb_mixture_fast_rb85_d2_v2.npz',
        '38df1c0fd32500241d5bef8ecd1cd89461f3e6b8f4b28a5ed5dbb1997051f055',
    ),
    ('Rb87', 'D1'): (
        'rb_mixture_fast_rb87_d1_v2.npz',
        '36ab958e1a7bc8c3c5a2bf470dd19d3bcd9364912822c9b25d118a7d0db06011',
    ),
    ('Rb87', 'D2'): (
        'rb_mixture_fast_rb87_d2_v2.npz',
        '99b1b40afa649739ae2405bdb3de56b22e6ef33438134c106ca39873199318ad',
    ),
}


# Exact (published, live) signatures for the same flight and panel inputs.
_SHARED_FLIGHT_SIGNATURES = {
    ('Rb85', 'D1'): (
        '1b84e2c40d5b5d9f7f57df91d87ad71c4596aef87fa374b65975b56251135bc9',
        '745ee8e6f64308d4031dff9b941d4e4b8c07be0ebb602206b0f276047e76d7d7'),
    ('Rb85', 'D2'): (
        '7de5ccd137d7251632f8f32306fddf7d1a3f2385e6d2287d62c93b2532195d86',
        '7e5892a371c077701d3f3ec8ffc5fb3d8edd6573feedd2a296cbfce030c3396e'),
    ('Rb87', 'D1'): (
        'c501c9815f86327a5649f3dce04de92438e50874a432b09bd9e365fe7c73b83c',
        '86ce85e08d38949a5541bc1237320a5985f4f249f1f5c1dcb6f8eee06995dee5'),
    ('Rb87', 'D2'): (
        '6d55ab2e44ea213edaa26c0ee5d2ac919615d72d1f35b36e5550a801f3496d71',
        '3034beba8f27efbcf4c520f7bfd65c5fb2a54639b04f255d5911f5f0ca5d9c52'),
}


def mixture_tau_ratio(waist_m, temp_k):
    """Dimensionless crossing-time ratio ``(w / 0.53 mm) * sqrt(372.15 K / T)``."""
    return float((float(waist_m) / _W_REF_M) * np.sqrt(_T_REF_K / float(temp_k)))


def mixture_max_power_uw(waist_mm, temp_k):
    """Maximum eligible probe power [uW] at ``(waist_mm, temp_k)`` (v2-equivalent fluence cap)."""
    return float(_V2_MAX_POWER_UW * (float(waist_mm) / (_W_REF_M * 1e3)) * np.sqrt(float(temp_k) / _T_REF_K))


@lru_cache(maxsize=8)
def source_signature(isotope_name, line):
    """SHA-256 of the direct trajectory solver and fixed common6 grid for ``(isotope_name, line)``."""
    from . import _ballistic_kernel, ballistic_atom, ballistic_pumping, ballistic_spectrum as bs, beam, species

    iso = species.RB85 if isotope_name == 'Rb85' else species.RB87
    manifold = species.build_manifold(iso, line)
    nodes, weights = bs._panels(0.5 * manifold.gamma, _COMMON_PANEL_ORDER, _COMMON_WING_WIDTHS, iso, line)
    phi_grid = _mixture_phi_grid()

    digest = sha256(f"GABES Rb mixture ballistic table v1 {isotope_name} {line}\0".encode("ascii"))
    for src in (_ballistic_kernel, ballistic_pumping, ballistic_atom, bs._atom,
                bs._path_grid, bs._panels, bs._resonance_panels, bs._rest_excess, bs._intensity_nodes):
        digest.update(inspect.getsource(src).replace("\r\n", "\n").encode("utf-8"))
        digest.update(b"\0")
    for arr in (_TAU_RATIO_KNOTS, _G_KNOTS, phi_grid, nodes, weights):
        a = np.asarray(arr, dtype=np.float64)
        digest.update(str(a.shape).encode("ascii"))
        for v in a.flat:
            digest.update(format(float(v) if v else 0.0, ".10g").encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _load_mixture_table(isotope_name, line):
    entry = _MIXTURE_TABLES.get((isotope_name, line))
    if entry is None:
        return None, f'No mixture Fast table for {isotope_name} {line}.'
    fname, expected_sha = entry
    try:
        content = (_DATA_DIR / fname).read_bytes()
        if sha256(content).hexdigest() != expected_sha:
            return None, f'Mixture Fast table checksum mismatch for {isotope_name} {line}.'
        with np.load(BytesIO(content), allow_pickle=False) as archive:
            recorded, live = str(archive['source_signature']), source_signature(isotope_name, line)
            verified = _SHARED_FLIGHT_SIGNATURES.get((isotope_name, line))
            if recorded != live and (recorded, live) != verified:
                return None, f'The direct trajectory model differs from the {isotope_name} {line} mixture table.'
            data = {k: archive[k] for k in (
                'natural_hwhm_rad_s', 'g_knots', 'tau_ratio_knots',
                'fluence_intensities', 'nodes', 'weights', 'rest_excess', 'refinements',
            )}
            data['sha256'] = expected_sha
        return data, None
    except (OSError, TypeError, ValueError, KeyError, BadZipFile) as error:
        return None, f'Mixture Fast table unavailable for {isotope_name} {line} ({type(error).__name__}).'


def lookup_mixture_component(optics, peak_intensity):
    """Interpolate rest-frame excess in ``(g, log tau_ratio)`` on exact fluence intensities.

    Returns ``(intensities, nodes, weights, rest_excess, provenance)`` or
    ``(None, None, None, None, provenance)`` when outside domain or unavailable.
    """
    iso_name, line = optics.isotope.name, optics.line
    data, reason = _load_mixture_table(iso_name, line)
    if reason:
        return None, None, None, None, {'rest_table_fallback_reason': reason}

    natural_hwhm = float(data['natural_hwhm_rad_s'])
    g_val = float(optics.width) / natural_hwhm
    tau_r = mixture_tau_ratio(optics.waist, optics.temperature)
    g_axis = data['g_knots']
    tau_axis = data['tau_ratio_knots']
    phi_axis = data['fluence_intensities']

    g_lo_tol, g_hi_tol = 8 * np.spacing(g_axis[0]), 8 * np.spacing(g_axis[-1])
    t_lo_tol, t_hi_tol = 8 * np.spacing(tau_axis[0]), 8 * np.spacing(tau_axis[-1])
    if not (g_axis[0] - g_lo_tol <= g_val <= g_axis[-1] + g_hi_tol):
        return None, None, None, None, {
            'rest_table_fallback_reason': f'Relative HWHM g={g_val:.4f} outside [{g_axis[0]:g}, {g_axis[-1]:g}] for {iso_name} {line}.'
        }
    if not (tau_axis[0] - t_lo_tol <= tau_r <= tau_axis[-1] + t_hi_tol):
        return None, None, None, None, {
            'rest_table_fallback_reason': f'Crossing-time ratio {tau_r:.4f} outside [{tau_axis[0]:g}, {tau_axis[-1]:g}] for {iso_name} {line}.'
        }

    i_grid = phi_axis / tau_r
    max_i = min(float(i_grid[-2]), _MAX_PHI_W_M2 / tau_r)
    if peak_intensity > max_i * (1.0 + 8 * np.finfo(float).eps):
        return None, None, None, None, {
            'rest_table_fallback_reason': 'Intensity exceeds the mixture Fast validated fluence cap.'
        }
    hi = max(4, min(len(i_grid), int(np.searchsorted(i_grid, peak_intensity, side='right')) + 3))
    i_slice = i_grid[:hi]

    g_clamped = float(np.clip(g_val, g_axis[0], g_axis[-1]))
    tau_clamped = float(np.clip(tau_r, tau_axis[0], tau_axis[-1]))
    g_idx, g_fac, g_exact = _lagrange_weights(g_axis, g_clamped)
    tau_idx, tau_fac, tau_exact = _lagrange_weights(np.log(tau_axis), np.log(tau_clamped))

    rows = data['rest_excess']
    g_interp = sum(gf * rows[gi, :, :hi].astype(np.float64, copy=False) for gi, gf in zip(g_idx, g_fac))
    result = sum(tf * g_interp[ti] for ti, tf in zip(tau_idx, tau_fac))
    ref_sub = data['refinements'][np.ix_(g_idx, tau_idx, np.arange(hi))]
    provenance = {
        'rest_method': 'tabulated Rb mixture fluence reference trajectories',
        'rest_table_sha256': data['sha256'],
        'rest_relative_hwhm': g_val,
        'rest_tau_ratio': tau_r,
        'rest_g_nodes': g_axis[g_idx].tolist(),
        'rest_g_interpolation': 'exact knot' if g_exact else 'local cubic',
        'rest_tau_ratio_nodes': tau_axis[tau_idx].tolist(),
        'rest_tau_interpolation': 'exact knot' if tau_exact else 'cubic log-tau',
        'rest_common_nodes': int(len(data['nodes'])),
        'rest_table_refined_rows_at_knots': ref_sub[:, :, :, 0].sum(axis=(1, 2)).tolist(),
        'rest_table_max_steps_at_knots': ref_sub[:, :, :, 1].max(axis=(1, 2)).tolist(),
    }
    return i_slice, data['nodes'], data['weights'], result, provenance
