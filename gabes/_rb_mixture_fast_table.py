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
        'rb_mixture_fast_rb85_d2_v1.npz',
        '83d69c908c89db5327f7509a10f84a36ad98be74e729825f7fe5b76f7fa612b3',
    ),
    ('Rb87', 'D1'): (
        'rb_mixture_fast_rb87_d1_v1.npz',
        'e698be21cd2280a82aa82aee17bbf46a12b3aed1ae85c82d084aef80e0730641',
    ),
    ('Rb87', 'D2'): (
        'rb_mixture_fast_rb87_d2_v1.npz',
        '98b775ce282aae4a9575f4a7f4c9eaccce827eb8b0d670ae57870bcdc3a43727',
    ),
}


# Exact (published, shared flight constructor) signatures. All four lines
# retain the same thermal, free, sparse and driven arrays on their g grids.
# Keep these separate from the checksums of the immutable table files.
_SHARED_FLIGHT_SIGNATURES = {
    ('Rb85', 'D1'): (
        '1b84e2c40d5b5d9f7f57df91d87ad71c4596aef87fa374b65975b56251135bc9',
        '0f46e447349858c345c5c0db207b92c5a75999baed27707e338553cd65adacac',
    ),
    ('Rb85', 'D2'): (
        '3aa1367565a83ce5eb08d36478ffa6aa3e25525f6a97318330ba59c5faa10063',
        'bfb95bfa3278bf4e3a78b33a73b5e2ae939a80149bd64b55560d415dfeeb0319',
    ),
    ('Rb87', 'D1'): (
        '3aa1684dde238fa7d81733e871909c3de22466f678d85b8f88f031bb876f3eb2',
        '11fe191aad33911df429aa062dced38b2f0f8ea18b17d044d1cc3febbb96546f',
    ),
    ('Rb87', 'D2'): (
        'ade4e614b705ecc4500ba2d27a5b0f4e8770a86f49c92f14a81a60eea9a55d1a',
        'd10b342454220d0ae4ebb2a1d374d5a15ada1930cae65688cdae0e05867308e5',
    ),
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
                bs._path_grid, bs._panels, bs._rest_excess, bs._intensity_nodes):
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
