"""Shared coordinates, gain sampling and profile loading for FWM calibration."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import hyperfine


FEATURE_LIMIT = 3.0
LITERATURE_TRAINING_DIPOLES = "summed-hyperfine-over-12"


def reduced_literature_validation(raw, record, passed_label):
    """Scope grouped gain diagnostics to the reduced atomic source used in training."""
    ledger = raw.get("coupling_normalization_ledger") or {}
    applied = ((raw.get("gain_source_model") or {}).get("dipole_normalization")
               or ledger.get("dipole_normalization"))
    if applied is None and (raw.get("legacy_coupling_fixture")
                            or ledger.get("dipole_strength_source") == "sqrt(3 C_F^2) in drive and readout"):
        applied = LITERATURE_TRAINING_DIPOLES
    training = record.get("training_dipole_normalization", LITERATURE_TRAINING_DIPOLES)
    archived = record.get("validation_status", "NOT_EVALUATED")
    if applied == training:
        status = archived
        label = (passed_label if record.get("predictive_gate_passed") else
                 "Experimental · grouped prediction not established")
    elif applied is None:
        status = "SOURCE_DIPOLE_NORMALIZATION_UNKNOWN"
        label = "Experimental · grouped prediction not established for an unreported dipole normalization"
    else:
        status = "NOT_REVALIDATED_FOR_CHANGED_DIPOLE_NORMALIZATION"
        label = "Experimental · grouped prediction not established for the changed dipole normalization"
    return {"validation_status": status, "validation_label": label,
            "archived_validation_status": archived,
            "dipole_normalization": {"training": training, "applied": applied}}


def cached_profile_loader(path: Callable[[], Path]):
    """Make a model's one-entry cache. Callers copy before exposing the profile.

    Resolve the path on cache miss so clearing one model's cache reloads its
    current profile path without invalidating another model's cached record.
    """
    @lru_cache(maxsize=1)
    def load():
        return json.loads(path().read_text(encoding="utf-8"))

    return load


def calibration_axis(raw):
    branch = raw.get("branch", -1)
    center_key = "raman_center_plus_GHz" if branch == 1 else "raman_center_minus_GHz"
    center = raw.get(center_key, raw.get("raman_center_minus_GHz"))
    if center is None:
        raise ValueError("calibration requires the Raman scan center")
    axis = (np.asarray(raw["probe_axis_GHz"], dtype=float)-float(center))*1e3
    if axis.ndim != 1 or axis.size < 2 or np.any(~np.isfinite(axis)):
        raise ValueError("calibration requires at least two finite scan points")
    return axis


def sample_model_gain(axis, gain, positions, *, arm):
    """Positive interpolation with a finite explicit continuation past the scan.

    Log interpolation avoids negative cubic overshoot. Beyond the computed scan,
    a positive exponential continuation approaches the passive asymptote over
    one fifth of the computed span. That scope is reported separately from the
    much narrower experimental calibration interval.
    """
    gain = np.asarray(gain, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if gain.shape != axis.shape or np.any(~np.isfinite(gain)) or np.any(gain < 0):
        raise ValueError("calibration gain arrays must be finite, nonnegative and match scan points")
    order = np.argsort(axis)
    x, g = axis[order], gain[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError("calibration scan points must be distinct")
    outside = (positions < x[0]) | (positions > x[-1])
    if not np.any(g):
        return np.zeros_like(positions), outside
    bounded = np.clip(positions, x[0], x[-1])
    sampled = np.exp(PchipInterpolator(x, np.log(np.maximum(g, 1e-30)), extrapolate=False)(bounded))
    asymptote = 1.0 if arm == "probe" else 0.0
    length = max(float((x[-1]-x[0])/5.0), 1.0)
    distance = np.abs(positions-bounded)
    sampled = np.where(outside, asymptote+(sampled-asymptote)*np.exp(-distance/length), sampled)
    return sampled, outside


def literature_features(temperature_K, pump_power_W, pump_waist_m):
    """Fixed dimensionless physics coordinates, never test-set standardization."""
    t, power, waist = map(float, (temperature_K, pump_power_W, pump_waist_m))
    if not np.isfinite([t, power, waist]).all() or t <= 0 or power < 0 or waist <= 0:
        raise ValueError("literature gain context must have finite positive T/waist and nonnegative pump")
    density_ratio = hyperfine.number_density(t) / hyperfine.number_density(386.15)
    intensity_ratio = (max(power, 1e-30) / waist**2) / (0.3 / (530e-6)**2)
    return np.array([1.0, np.clip(np.log(density_ratio), -FEATURE_LIMIT, FEATURE_LIMIT),
                     np.clip(np.log(intensity_ratio), -FEATURE_LIMIT, FEATURE_LIMIT)])


def literature_domain(raw, delta, record):
    outside = []
    for key, limits in record.get("raw_training_bounds", {}).items():
        value = raw.get(key)
        if value is None or not np.isfinite(float(value)) or not limits[0]-1e-12 <= float(value) <= limits[1]+1e-12:
            outside.append(key)
    bounds = record.get("training_delta_bounds_mhz", [-16.0, 26.0])
    within = (delta >= bounds[0]-1e-9) & (delta <= bounds[1]+1e-9) & (not outside)
    if int(raw.get("branch", -1)) != -1:
        within = np.zeros(np.shape(delta), dtype=bool)
        outside.append("branch")
    return within, outside


# --- Training-versus-current condition disclosure (product review B1) -------

CONDITION_SAME = "same"
CONDITION_DIFFERS = "differs"
CONDITION_UNKNOWN = "unknown"


def _same_value(trained, current, rtol):
    try:
        a, b = float(trained), float(current)
    except (TypeError, ValueError):
        return trained == current
    return bool(np.isfinite(a) and np.isfinite(b) and np.isclose(a, b, rtol=rtol, atol=1e-12))


def condition_rows(training, current, *, group, rtol=1e-6):
    """Rows comparing each training condition with the current value.

    A current value that is missing or None is ``unknown``, never assumed equal,
    unless the training value is None too (not applicable in either).
    The rows only report; they change no calibration value or status.
    """
    rows = []
    for key, trained in training.items():
        value = None if current is None else current.get(key)
        if value is None and trained is None and current is not None:
            status = CONDITION_SAME   # not applicable in both
        elif value is None:
            status = CONDITION_UNKNOWN
        else:
            status = CONDITION_SAME if _same_value(trained, value, rtol) else CONDITION_DIFFERS
        rows.append({"group": group, "key": key, "training": trained,
                     "current": value, "status": status})
    return rows


def condition_summary(rows):
    """Collapse condition rows to one label per group plus an overall label."""
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], set()).add(row["status"])
    by_group = {
        group: (CONDITION_DIFFERS if CONDITION_DIFFERS in statuses else
                CONDITION_UNKNOWN if CONDITION_UNKNOWN in statuses else CONDITION_SAME)
        for group, statuses in groups.items()
    }
    changed = sorted(group for group, label in by_group.items() if label == CONDITION_DIFFERS)
    unknown = sorted(group for group, label in by_group.items() if label == CONDITION_UNKNOWN)
    return {"by_group": by_group, "changed_groups": changed, "unknown_groups": unknown,
            "matches_training": not changed and not unknown}


def _range(values, delta, axis):
    if values is None:
        return None
    values = np.broadcast_to(np.asarray(values, dtype=float), axis.shape)
    sampled = np.interp(np.clip(np.atleast_1d(delta), axis[0], axis[-1]), axis, values)
    return [float(np.min(sampled)), float(np.max(sampled))]


def literature_phase_disclosure(raw, delta_mhz, *, training_basis, current_basis,
                                total=None, vacuum=None, total_axis=None,
                                supplied_total_used=True):
    """Phase-mismatch basis of a literature profile, training versus now.

    ``supplied_total_used`` says whether the correction removes and restores
    the spectrum's own total Δk (once) or rebuilds Δk itself.  Values are the
    range over the requested detunings in 1/m.  Report only.
    """
    axis = calibration_axis(raw) if total_axis is None else np.asarray(total_axis, float)
    delta = np.asarray(delta_mhz, dtype=float)
    status = (CONDITION_UNKNOWN if current_basis is None else
              CONDITION_SAME if current_basis == training_basis else CONDITION_DIFFERS)
    return {
        "training_basis": training_basis,
        "current_basis": current_basis,
        "status": status,
        "total_delta_k_per_m": _range(total, delta, axis),
        "vacuum_delta_k_per_m": _range(vacuum, delta, axis),
        "supplied_total_used": bool(supplied_total_used),
        "pump_index_applications": 1 if current_basis and "pump index" in current_basis else 0,
    }
