"""Opt-in, display-only spectra. No result here is a precision raw or readout.

Call scheme.preview(params) without a browser. A missing profile keeps the
selected physics on its normal path. Only the Zeeman adapter approximates
the scan. Other adapters avoid extra conditions, figures and reports.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable

import numpy as np

VERSION = "preview-1"
_cancel = ContextVar("gabes_preview_cancel", default=None)


def checkpoint():
    """Never interrupt a linear solve. Check at a row or batch boundary."""
    token = _cancel.get()
    if token is not None and token.is_set():
        raise CancelledError("Superseded calculation")


@contextmanager
def cancellable(token):
    scope = _cancel.set(token)
    try:
        checkpoint()
        yield
        checkpoint()
    finally:
        _cancel.reset(scope)


@dataclass(frozen=True)
class Profile:
    evaluate: Callable
    numpy_only: bool = False
    adaptive: bool = False
    solve: Callable | None = None
    extra_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class Curve:
    x_label: str
    y_label: str
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        for key in ("x", "y"):
            a = np.array(getattr(self, key), dtype=float, copy=True)
            a.setflags(write=False)
            object.__setattr__(self, key, a)
        if (self.x.ndim != 1 or self.x.size < 2 or self.y.shape != self.x.shape
                or not np.isfinite(self.x).all()):
            raise ValueError("A preview requires matching one-dimensional samples.")


@dataclass(frozen=True)
class Preview:
    scheme: str
    curves: tuple[Curve, ...]
    method: str
    converged: bool
    tolerance: float | None
    provenance: dict
    tier = "preview"


def compute_preview(scheme, params, *, tolerance=0.01, max_rounds=6, cancel=None, resolve=None):
    """Run only the selected scheme. resolve, if given, is a preview-local solve cache."""
    from . import kernels
    from .core import blas_single_thread

    p = {**scheme.defaults(), **params}
    profile = scheme.preview_profile(p)
    if profile is None:
        raise ValueError("Preview unavailable for this configuration. Run precision instead.")
    if not 0 < tolerance <= 1 or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("Expected a relative tolerance in (0, 1] and a positive round limit.")

    def solve():
        inputs = {key: p[key] for key in (*scheme.solve_param_keys(p), *profile.extra_keys)}
        solver = profile.solve or scheme.compute
        raw = solver(inputs) if resolve is None else resolve(inputs, solver)
        checkpoint()
        return scheme.materialize_raw(raw, p)

    with cancellable(cancel), blas_single_thread(), (kernels.numpy_only() if profile.numpy_only else nullcontext()):
        if profile.adaptive:
            data = profile.evaluate(p, tolerance=tolerance, max_rounds=max_rounds)
            return Preview(scheme.name, _gain_curves(data["delta_mhz"], data, data["NF_dB"]),
                           "Adaptive Zeeman24", data["converged"], tolerance, data["provenance"])
        curves = profile.evaluate(scheme, p, solve())
        # No estimated error budget for native single-condition sampling.
        return Preview(scheme.name, tuple(curves), "Single condition", True, None,
                       dict(grid="native", numpy_only=profile.numpy_only))


def transmission(source, x_key="x", unit=None, label="Detuning"):
    def extract(scheme, p, raw):
        values = scheme.headless_observables(raw, p)[source]
        return [Curve(f"{label} ({unit or values['x_unit']})", "Transmission",
                      values[x_key], values["transmission"])]
    return extract


def psr_curves(scheme, p, raw):
    from .schemes.psr import PHASE_VIEW

    result = scheme.headless_observables(raw, p)["psr_readout"]
    if p["view"] == PHASE_VIEW:
        phase = result["phase_scan"]
        if phase is None:
            raise ValueError("Noise unavailable at the selected detuning.")
        return [Curve("Phase (°)", "Conditional noise A (dB)", phase["phase_degrees"], phase["noise_a_db"]),
                Curve("Phase (°)", "Conditional noise B (dB)", phase["phase_degrees"], phase["noise_b_db"])]
    data = result["spectrum"]
    return [Curve("Detuning (MHz)", "Minimum conditional noise (dB)", data["detunings_mhz"], data["minimum_db"])]


def _gain_curves(delta, gains, noise):
    axis = "Internal δ (MHz)"
    return (Curve(axis, "Probe gain", delta, gains["G_s"]),
            Curve(axis, "Conjugate gain", delta, gains["G_c"]),
            Curve(axis, "Effective noise (dB)", delta, noise))


def _seeded_curves(scheme, p, raw):
    from .schemes.fwm.readout import seeded_operating_readout

    result = seeded_operating_readout(raw, p)
    gains = result["gain_curve"]
    return _gain_curves(gains["internal_delta_mhz"], gains, result["jasperse_readout"]["NF_dB"])


def fwm_profile(params):
    from .fwm_zeeman_scan import preview_scan, supports_map, supports_preview
    from .schemes.fwm.common import SEEDED_GAIN_LUMPED

    if supports_preview(params):
        return Profile(preview_scan, adaptive=True)
    if (supports_map(params) and params.get("seeded_gain_model") == SEEDED_GAIN_LUMPED
            and params.get("probe_uw", 0.) > 0.):
        return Profile(_seeded_curves)
    return None
