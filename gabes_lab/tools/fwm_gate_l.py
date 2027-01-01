"""Gate L of the FWM generalization DAG (G0): freeze legacy vectors as a hash manifest.

usage:
    python -m gabes_lab.tools.fwm_gate_l --write PATH [--groups g1,g2]
    python -m gabes_lab.tools.fwm_gate_l --check PATH [--groups g1,g2]

⟦AI⟧ Every later node G1-G21 must keep the outputs listed here bit-identical on
these frozen inputs (docs/checklist.json `_fwm_generalization_dag_2026_12_21`,
gate_L; docs/fwm_generalization/G0_freeze.md). The manifest stores, per leaf of
each case's result, its kind, dtype, shape and the SHA-256 of its canonical bytes,
plus a small numeric summary used only for the cross-environment layer. No raw
array is stored, so the manifest stays small.

Two layers (tests/test_fwm_generalization_gate_l.py):
- bit layer: every SHA-256 equal. Enforced only when the running environment
  fingerprint equals the manifest's; float roundoff differs between platforms,
  BLAS builds and the NumPy/Numba paths.
- portable layer: kinds, dtypes, shapes, NaN/inf positions, the strict string,
  integer and boolean leaves (STRING_RULE) and the float summaries within
  SUMMARY_RTOL. Leaves whose summary differs between the Numba and NumPy paths of
  one machine are marked `roundoff` and checked for structure only. Leaves and
  elements that a few-ulp input perturbation moves by more than 1e-10
  (NOISE_RULE: roundoff-scale values, ratios with a near-zero denominator,
  solver residuals) are checked against a magnitude envelope instead of rtol,
  relative errors and ratios over a denominator at roundoff are checked for
  finiteness and scale (CONDITIONING_RULE), and numerical checks already at
  roundoff scale only need to stay near it (FLOOR_RULE).

Both layers of the committed test (scope "gate") fail on a missing numeric or
strict leaf and on any changed number, unit, default, preset value, code or model
ID; display text (labels, help, Markdown, prose) and leaves added after the
freeze are reported as information. --check reports everything (scope "all").

On another machine, freeze the base and compare the head with --write/--check on
git-ignored paths (for example runs/gate_l/<sha>.json): that is the bit-identical
gate there.
"""
import argparse
import hashlib
import json
import math
import numbers
import os
import platform
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

from gabes_lab.blocks.provenance import sha256_bytes

SCHEMA = "gabes.fwm_gate_l/2"
BASE_SHA = "214431c"
SUMMARY_RTOL = 1e-9

# The two focused configs of tests/capture_baseline.py (the test checks they agree).
CAPTURE_WINDOW_GHZ = 0.55
CAPTURE_CONFIGS = {
    "sim_optimum": dict(D_GHz=0.9, T=394.15, P_pump=0.6, P_probe=8e-6,
                        line_strength=1.0, loss_frac=0.055),
    "detuned": dict(D_GHz=1.5, T=383.15, P_pump=0.4, P_probe=10e-6,
                    line_strength=1.0, loss_frac=0.0),
}
# Default-scheme part of the historical 1119-array snapshot (product review DAG waves 4-5).
LEGACY_SCHEMES = ("sas", "lambda", "eit", "at", "cpt", "rydberg_eit")
OTHER_SCHEMES = ("fwm", "magneto", "hanle", "eia", "nmor", "psr")
PRESET_SCHEMES = ("magneto", "fwm", "eit", "at", "cpt")
EXTRAPOLATION_TPD_MHZ = -60.0   # outside every calibration's measured interval

# ParamSpec fields that carry values, units, ranges and behaviour (UI wording is left out).
SCHEMA_FIELDS = ("name", "group", "default", "vmin", "vmax", "step", "unit", "recompute",
                 "choices", "hidden", "control", "visible_if", "applies_defaults",
                 "preserve_conditional_defaults", "atom_menu")

# Which string leaves the committed gate holds exactly (see string_class).
STRING_RULE = (
    "Integer, boolean and None leaves are strict. A string leaf is strict when it is a "
    "parameter value (under /defaults/, /presets[i]/values/ or a param_schema entry's "
    "name, default, choices, visible_if, atom_menu or unit), when its key is unit/units "
    "or ends in _unit/_units, or when it is one token: no whitespace, no '|' and not a "
    "rendering of a number. Every other string (labels, help, Markdown, prose reasons) "
    "is display text: changes are reported, not failed. Leaves added after the freeze "
    "are reported; a missing strict or numeric leaf fails.")
# Roundoff-dominated leaves, found by a perturbation run at --write --classify time.
NOISE_PERTURBATION = 1e-15    # relative input change: a few ulps, like another platform's roundoff
NOISE_SEEDS = (0, 1, 2, 3, 4, 5)  # sign patterns of the perturbation runs
NOISE_CUT = 1e-10             # SUMMARY_RTOL / 10: larger output changes mark noise elements
NOISE_TOL_FACTOR = 100.0      # noise elements are compared within 100x the change seen
NOISE_LOUD = 1e-2             # elements that change more are checked by magnitude only
NOISE_WHOLE = 0.25            # a leaf with this share of such elements is roundoff as a whole
NOISE_ENVELOPE_FACTOR = 10.0  # portable bound on |noise elements| relative to the freeze
# Numerical checks that sit at roundoff scale without moving under the perturbation.
CHECK_FLOOR = 1e-10           # SUMMARY_RTOL / 10: a check at or below this is at roundoff scale
CHECK_FLOOR_BOUND = 1e-9      # SUMMARY_RTOL: what such a check must stay within afterwards
CHECK_WORDS = ("residual", "error", "difference", "defect")
FLOOR_RULE = (
    "A float leaf whose key ends in residual, error, difference or defect (a numerical "
    "check) and whose every finite value is within 1e-10 of zero at the freeze is at "
    "roundoff scale: the portable layer only requires the same NaN/inf positions and "
    "every finite value within 1e-9 of zero (ten times the classification cut, so a "
    "check frozen at the cut has room).")
# Relative errors and ratios whose denominator is at roundoff, so that their value
# measures conditioning, not physics; they need not move under the perturbation.
CONDITIONING_WORDS = ("relative_error", "rel_error", "ratio")
CONDITIONING_MIN = 1e6        # an unphysically large relative error or ratio
CONDITIONING_RULE = (
    "An element of a float leaf whose key ends in relative_error, rel_error or ratio "
    "and whose frozen magnitude is at least 1e6 is a ratio over a denominator at "
    "roundoff. It is classified with the roundoff-dominated noise elements (same NaN/inf "
    "positions, magnitude within 10x the largest seen) even when the perturbation runs "
    "did not move it; it does not count toward the quarter that makes a whole leaf "
    "roundoff. Elements below 1e6 in the same leaf keep their own rule.")
NOISE_RULE = (
    "Each case is rerun six times with every nonzero float input multiplied by "
    "1 +/- 1e-15 (a few ulps; six fixed sign patterns), which imitates the roundoff of "
    "another platform. An element of a float leaf that moves by more than 1e-10 "
    "relative in any run is a noise element (roundoff-scale values, ratios with a "
    "near-zero denominator, solver residuals). The portable layer checks the other "
    "elements within SUMMARY_RTOL. Noise elements that moved by less than 1e-2 are "
    "checked within 100x the largest such change (at least SUMMARY_RTOL); those that "
    "moved more are roundoff-dominated: same NaN/inf positions and magnitude within "
    "10x the largest seen; when they are a quarter of the leaf or more, the whole leaf "
    "is. A "
    "string, integer or boolean leaf that a run changes is decided by roundoff and "
    "leaves the strict set. The bit layer still compares every hash.")

# Numeric lists with a null element (G1 recapture, Windows review, memo 1850).
NULL_RULE = (
    "A list of numbers that also holds None (null) is one float leaf with NaN at the "
    "nulls, not one leaf per element, so that its kind does not depend on whether one "
    "element came out null. An element whose finiteness a perturbation run changes "
    "(null or NaN in one run, finite in another) is free: it may be null or finite and "
    "is not checked; every other element keeps its NaN/inf position and its tolerance.")
# Elements at the roundoff level of their own leaf that the perturbation did not move.
NOISE_FLOOR_SHARE = 1e-6      # loud elements this small against the leaf mark its roundoff level
NOISE_FLOOR_RULE = (
    "When the roundoff-dominated elements of a float leaf (moved by the perturbation, not "
    "conditioning) are all within 1e-6 of the leaf's largest finite magnitude, every "
    "element whose frozen magnitude is at or below the largest of them (exact zeros "
    "included) is at the leaf's roundoff level and is classified with them, even when "
    "no run moved it.")

# Leaves that are not functions of the inputs. Matched as path suffixes; the reason is
# recorded in every manifest file.
EXCLUDED_SUFFIXES = {
    "/runtime_seconds": "wall-clock timing of the dressed-cell absorption readout",
}


# ---------------------------------------------------------------- canonical leaves
def _is_number(value):
    return isinstance(value, (numbers.Number, np.number)) and not isinstance(value, (bool, np.bool_))


def _is_null_numeric(values):
    """A list of numbers and None with at least one None and one inexact number."""
    return (any(v is None for v in values)
            and any(isinstance(v, (float, complex, np.inexact)) for v in values)
            and all(v is None or _is_number(v) for v in values))


def _key(key):
    return key if isinstance(key, str) else repr(key)


def iter_leaves(obj, prefix=""):
    """Yield (path, value) for every leaf; numeric lists and tuples are one leaf.

    ⟦AI⟧ Not gabes_lab.blocks.snapshot.capture: that block keeps raw arrays and
    splits numeric lists into scalars, while this manifest stores hashes only and
    counts a numeric list as one leaf (the historical 1119-array definition).
    """
    if isinstance(obj, np.ndarray) and obj.dtype.kind != "O":
        yield prefix, obj
    elif isinstance(obj, np.ndarray):
        yield from iter_leaves(obj.tolist(), prefix)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from iter_leaves(value, f"{prefix}/{_key(key)}")
    elif isinstance(obj, (list, tuple)):
        if obj and all(_is_number(v) for v in obj):
            yield prefix, list(obj)
        elif _is_null_numeric(obj):       # NULL_RULE: one float leaf, NaN at the nulls
            yield prefix, [float("nan") if v is None else v for v in obj]
        else:
            for index, value in enumerate(obj):
                yield from iter_leaves(value, f"{prefix}[{index}]")
    else:
        yield prefix, obj


def _scalar_bytes(value):
    if isinstance(value, (bool, np.bool_)):
        return "bool", "?", b"1" if value else b"0"
    if isinstance(value, np.generic):
        arr = np.asarray(value)
        return "npscalar", arr.dtype.str, arr.tobytes()
    if isinstance(value, float):
        return "float", "<f8", struct.pack("<d", value)
    if isinstance(value, int):
        return "int", "int", str(value).encode()
    if isinstance(value, complex):
        return "complex", "<c16", struct.pack("<dd", value.real, value.imag)
    if isinstance(value, str):
        return "str", "utf-8", value.encode("utf-8")
    if value is None:
        return "none", "", b""
    return "other", type(value).__qualname__, repr(value).encode("utf-8")


def encode(value):
    """(kind, dtype, shape, canonical bytes) of one leaf."""
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return "ndarray", arr.dtype.str, list(arr.shape), arr.tobytes()
    if isinstance(value, list):
        parts = []
        for item in value:
            kind, dtype, data = _scalar_bytes(item)
            parts.append(f"{kind}:{dtype}:".encode() + data.hex().encode())
        return "numlist", "list", [len(value)], b"|".join(parts)
    kind, dtype, data = _scalar_bytes(value)
    return kind, dtype, [], data


def sha256(kind, dtype, shape, data):
    head = f"{kind}|{dtype}|{','.join(map(str, shape))}|".encode()
    return sha256_bytes(head + data)


def _float_view(value):
    """Real float64 values of a float or complex leaf, else None."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            return value.astype(np.float64).ravel()
        if value.dtype.kind == "c":
            return np.concatenate([value.real.astype(np.float64).ravel(),
                                   value.imag.astype(np.float64).ravel()])
        return None
    if isinstance(value, list):
        if all(isinstance(v, (int, np.integer)) for v in value):
            return None
        return np.asarray([complex(v) for v in value]).view(np.float64) \
            if any(isinstance(v, (complex, np.complexfloating)) for v in value) \
            else np.asarray(value, dtype=np.float64)
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (float, np.floating)):
        return np.asarray([float(value)])
    if isinstance(value, (complex, np.complexfloating)):
        return np.asarray([complex(value).real, complex(value).imag])
    return None


def summary(value):
    """Portable numeric summary of a float leaf: nonfinite mask hash and finite statistics."""
    x = _float_view(value)
    if x is None:
        return None
    finite = np.isfinite(x)
    mask = np.where(np.isnan(x), 1, np.where(np.isposinf(x), 2, np.where(np.isneginf(x), 3, 0)))
    y = x[finite]
    if y.size == 0:
        stats = [0.0, 0.0, 0.0, 0.0, 0.0]
    else:
        w = (np.arange(y.size, dtype=np.float64) + 1.0) / y.size
        stats = [float(np.sum(y)), float(np.sum(np.abs(y))), float(np.sum(w * y)),
                 float(np.min(y)), float(np.max(y))]
    return dict(mask=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()[:16],
                stats=stats)


def summaries_match(a, b, rtol=SUMMARY_RTOL):
    """Equal nonfinite masks; sums within rtol of sum|x|; extremes within rtol."""
    if a is None or b is None:
        return a is b
    if a["mask"] != b["mask"]:
        return False
    s, sa, ws, lo, hi = a["stats"]
    t, ta, wt, lo2, hi2 = b["stats"]
    scale = max(sa, ta)
    if abs(sa - ta) > rtol * scale or abs(s - t) > rtol * scale or abs(ws - wt) > rtol * scale:
        return False
    for u, v in ((lo, lo2), (hi, hi2)):
        if abs(u - v) > rtol * max(abs(u), abs(v)):
            return False
    return True


def legacy_counted(kind, value):
    """Leaf counted by the historical 1119-array definition."""
    if kind in ("ndarray", "numlist"):
        return True
    return isinstance(value, (float, np.floating)) and not isinstance(value, bool)


def exact_digest(lines, skip=()):
    """SHA-256 over sorted 'path, kind, dtype, sha256' lines, leaving out paths in skip."""
    skip = set(skip)
    kept = [line for line in lines if line.split("\t", 1)[0] not in skip]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def _float_text(kind, dtype, value):
    """Exact, portable text of a scalar float or complex leaf (float.hex keeps every bit)."""
    if kind == "complex" or dtype.startswith("<c"):
        c = complex(value)
        return f"{kind}:{dtype}:{c.real.hex()},{c.imag.hex()}"
    return f"{kind}:{dtype}:{float(value).hex()}"


def parse_float_text(text):
    kind, dtype, body = text.split(":", 2)
    return kind, dtype, [float.fromhex(part) for part in body.split(",")]


_INDEX = re.compile(r"\[(\d+)\]$")
_PARAMETER_VALUE = re.compile(
    r"^/(defaults/|presets\[\d+\]/values/"
    r"|param_schema\[\d+\]/(name|default|choices|visible_if|atom_menu|unit)(\b|\[|/))")


def _last_key(path):
    last = path.rsplit("/", 1)[-1]
    while _INDEX.search(last):
        last = _INDEX.sub("", last)
    return last


def _is_number_text(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def string_class(path, kind, value):
    """'strict' or 'display' for a string, integer, boolean or None leaf (STRING_RULE)."""
    if kind != "str":
        return "strict"
    if _PARAMETER_VALUE.search(path):
        return "strict"
    key = _last_key(path)
    if key in ("unit", "units") or key.endswith(("_unit", "_units")):
        return "strict"
    if re.search(r"\s", value) or "|" in value or (value and _is_number_text(value)):
        return "display"
    return "strict"


def _strict_key(path):
    """Elements of one list share an entry, so a list is one line of the manifest."""
    match = _INDEX.search(path)
    return (path[:match.start()] + "[]", int(match.group(1))) if match else (path, None)


def exact_gate(meta, excluded=()):
    """(strict map, display digest) from (path, class, sha256) triples, leaving out paths
    in `excluded` (roundoff-decided or environment-dependent leaves)."""
    excluded = set(excluded)
    grouped, display = {}, []
    for path, cls, digest in meta:
        if path in excluded:
            continue
        if cls == "display":
            display.append(f"{path}\t{digest}")
            continue
        key, index = _strict_key(path)
        grouped.setdefault(key, []).append(f"{index}:{digest}")
    strict = {key: (lines[0].split(":", 1)[1][:16] if len(lines) == 1 and lines[0].startswith("None:")
                    else hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()[:16])
              for key, lines in sorted(grouped.items())}
    return strict, hashlib.sha256("\n".join(sorted(display)).encode("utf-8")).hexdigest()


def _ranges(mask):
    """[[start, stop], ...] of the True runs of a flat boolean mask."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [[int(edges[i]), int(edges[i + 1])] for i in range(0, len(edges), 2)]


def _mask(ranges, size):
    mask = np.zeros(size, dtype=bool)
    for start, stop in ranges:
        mask[start:stop] = True
    return mask


def _envelope(x):
    finite = x[np.isfinite(x)] if x is not None and x.size else np.zeros(0)
    return float(np.max(np.abs(finite))) if finite.size else 0.0


def _packed(x):
    if x is None or not x.size:
        return None
    summ = summary(x)
    return [summ["mask"], summ["stats"]]


def noise_evaluation(value, entry):
    """[clean, quiet, loud summaries, loud envelope] of a fresh leaf, for compare()."""
    x = _float_view(value)
    if x is None or x.size != entry["size"]:
        return None
    noisy, loud = _mask(entry["noisy"], x.size), _mask(entry["loud"], x.size)
    checked = loud & ~_mask(entry.get("free", ()), x.size)     # free elements: NULL_RULE
    return [_packed(x[~noisy]), _packed(x[noisy & ~loud]), _packed(x[checked]), _envelope(x[checked])]


def _relative_change(x0, x1):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        scale = np.maximum(np.abs(x0), np.abs(x1))
        rel = np.where(scale > 0, np.abs(x0 - x1) / np.where(scale > 0, scale, 1.0), 0.0)
    both_nonfinite = ~np.isfinite(x0) & ~np.isfinite(x1)
    same_nonfinite = both_nonfinite & ((np.isnan(x0) & np.isnan(x1)) | (x0 == x1))
    rel = np.where(same_nonfinite, 0.0, rel)
    return np.where(np.isfinite(x0) != np.isfinite(x1), np.inf, np.where(np.isnan(rel), np.inf, rel))


def is_conditioning_key(path):
    return _last_key(path).lower().endswith(CONDITIONING_WORDS)


def conditioning_mask(path, x):
    """Elements of a float leaf that CONDITIONING_RULE classifies as roundoff-dominated."""
    if not is_conditioning_key(path):
        return np.zeros(x.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & (np.abs(x) >= CONDITIONING_MIN)


def classify_noise(base, perturbed_runs):
    """Noise entries and roundoff-decided exact leaves of one case (NOISE_RULE)."""
    missing = object()
    others = [dict(iter_leaves(run)) for run in perturbed_runs]
    noise, decided = {}, []
    for path, value in iter_leaves(base):
        if any(path.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
            continue
        kind, dtype, shape, data = encode(value)
        own = sha256(kind, dtype, shape, data)
        twins = [other.get(path, missing) for other in others]
        floating = kind in ("ndarray", "numlist") or kind in ("float", "complex") or (
            kind == "npscalar" and dtype[1] in "fc")
        x0 = _float_view(value) if floating else None
        if x0 is None:
            if any(t is missing or sha256(*encode(t)) != own for t in twins):
                if floating:      # integer or boolean array: structure only
                    noise[path] = dict(structure_only=True)
                else:
                    decided.append(path)
            continue
        rel = np.zeros(x0.shape)
        free = np.zeros(x0.shape, dtype=bool)
        seen = [x0]
        for twin in twins:
            x1 = None if twin is missing else _float_view(twin)
            if x1 is None or x1.shape != x0.shape:
                rel[:] = np.inf
                continue
            rel = np.maximum(rel, _relative_change(x0, x1))
            free |= np.isfinite(x0) != np.isfinite(x1)          # NULL_RULE
            seen.append(x1)
        noisy = ~(rel <= NOISE_CUT)
        conditioning = conditioning_mask(path, x0)
        if not (noisy.any() or conditioning.any()):
            continue
        loud = noisy & ~(rel < NOISE_LOUD)
        if loud.sum() >= NOISE_WHOLE * loud.size:
            noisy = loud = np.ones_like(noisy)
        elif loud.any():                                        # NOISE_FLOOR_RULE
            level = max(_envelope(x[loud & ~free]) for x in seen)
            scale = _envelope(x0)
            if level <= NOISE_FLOOR_SHARE * scale:
                with np.errstate(invalid="ignore"):
                    floor = np.isfinite(x0) & (np.abs(x0) <= level)
                noisy, loud = noisy | floor, loud | floor
        noisy, loud = noisy | conditioning, loud | conditioning
        quiet = noisy & ~loud
        tol = float(min(1.0, max(SUMMARY_RTOL, NOISE_TOL_FACTOR * rel[quiet].max()))) \
            if quiet.any() else None
        checked = loud & ~free
        noise[path] = dict(size=int(x0.size), noisy=_ranges(noisy), loud=_ranges(loud), tol=tol,
                           envelope=max(_envelope(x[checked]) for x in seen),
                           clean=_packed(x0[~noisy]), quiet=_packed(x0[quiet]),
                           loud_summary=_packed(x0[checked]))
        if free.any():
            noise[path]["free"] = _ranges(free)
    return noise, sorted(decided)


def freeze_result(result, *, legacy=False, full=False, noise=None):
    """Compact record of one case: arrays by hash and summary, scalars by exact value,
    and one digest over all string, integer, boolean and None leaves."""
    arrays, floats, exact, meta, legacy_paths = {}, {}, [], [], 0
    noise = noise or {}
    noise_eval = {}
    for path, value in iter_leaves(result):
        if any(path.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
            continue
        kind, dtype, shape, data = encode(value)
        if legacy and legacy_counted(kind, value):
            legacy_paths += 1
        if path in noise and not noise[path].get("structure_only"):
            noise_eval[path] = noise_evaluation(value, noise[path])
        if kind in ("ndarray", "numlist"):
            entry = [kind, dtype, shape, sha256(kind, dtype, shape, data)]
            summ = summary(value)
            entry.append(None if summ is None else [summ["mask"], summ["stats"]])
            arrays[path] = entry
        elif kind in ("float", "complex") or (kind == "npscalar" and dtype[1] in "fc"):
            floats[path] = _float_text(kind, dtype, value)
        else:
            leaf_sha = sha256(kind, dtype, shape, data)
            exact.append(f"{path}\t{kind}\t{dtype}\t{leaf_sha}")
            meta.append((path, string_class(path, kind, value), leaf_sha))
    exact.sort()
    digest = exact_digest(exact)
    strict, display = exact_gate(meta)
    record = dict(arrays=arrays, floats=floats,
                  exact=dict(n=len(exact), sha256=digest, portable_sha256=digest,
                             environment_dependent=[], roundoff_decided=[],
                             strict=strict, display_sha256=display),
                  _exact_lines=exact, _exact_meta=meta, _noise_eval=noise_eval)
    if full:
        record["exact"]["leaves"] = {line.split("\t")[0]: line.split("\t")[3][:16] for line in exact}
    if legacy:
        record["legacy_1119"] = legacy_paths
    return record


# ---------------------------------------------------------------- frozen cases
_PERTURBATION = 0.0   # set only by perturbed(); 0 means the frozen inputs themselves


class perturbed:
    """Context in which every case runs on inputs moved by NOISE_PERTURBATION."""

    def __init__(self, eps=NOISE_PERTURBATION, seed=0):
        self.eps, self.seed = eps, seed

    def __enter__(self):
        global _PERTURBATION, _SEED
        self._old = (_PERTURBATION, _SEED)
        _PERTURBATION, _SEED = self.eps, self.seed
        return self

    def __exit__(self, *exc):
        global _PERTURBATION, _SEED
        _PERTURBATION, _SEED = self._old
        return False


_SEED = 0


def _sign(key):
    digest = hashlib.sha256(f"{_SEED}:{key}".encode()).digest()
    return 1.0 if digest[0] % 2 == 0 else -1.0


def _perturb(values, limits=None):
    """Copy of a parameter mapping with every nonzero float moved by +/- _PERTURBATION,
    kept inside its schema range (the sign flips at a bound)."""
    if not _PERTURBATION:
        return dict(values)
    out = dict(values)
    for key, value in values.items():
        if type(value) is not float or value == 0.0 or not math.isfinite(value):
            continue
        moved = value * (1.0 + _sign(key) * _PERTURBATION)
        lo, hi = (limits or {}).get(key, (None, None))
        if (lo is not None and moved < lo) or (hi is not None and moved > hi):
            moved = value * (1.0 - _sign(key) * _PERTURBATION)
        out[key] = moved
    return out


def _perturb_array(values):
    return np.asarray(values, dtype=np.float64) * (1.0 + _sign("array") * _PERTURBATION)


def _limits(scheme):
    return {spec.name: (spec.vmin, spec.vmax) for spec in scheme.param_schema()}


def _scheme(name):
    from gabes import schemes
    return schemes.get(name)


# The recorded FWM runs used the lumped gains, the default until 2027-01-01.
FROZEN_GAIN = {"fwm": dict(seeded_gain_model="lumped_legacy")}


def _defaults_run(name, overrides=None):
    scheme = _scheme(name)
    params = dict(scheme.defaults(), **FROZEN_GAIN.get(name, {}))
    params.update(overrides or {})
    params = scheme.normalize_params(_perturb(params, _limits(scheme)))
    raw = scheme.compute(params)
    return dict(raw=raw, observables=scheme.headless_observables(raw, params))


def _capture(config):
    from gabes.schemes import fwm
    config = _perturb(config)
    center = fwm.branch_center_GHz(config["D_GHz"], -1)
    return fwm.compute_spectrum(
        config["D_GHz"], T=config["T"], P_pump=config["P_pump"], P_probe=config["P_probe"],
        line_strength=config["line_strength"], loss_frac=config["loss_frac"],
        coarse_points=121, fine_points=0,
        scan_min=center - CAPTURE_WINDOW_GHZ, scan_max=center + CAPTURE_WINDOW_GHZ,
        velocity_step=5.0, velocity_cutoff=3.0, branch=-1)


def _zeeman24():
    from gabes.schemes.fwm.common import SEEDED_GAIN_ZEEMAN24
    return _defaults_run("fwm", dict(seeded_gain_model=SEEDED_GAIN_ZEEMAN24))


def _zeeman24_map():
    from gabes import fwm_zeeman_scan
    from gabes.schemes.fwm.common import SEEDED_GAIN_ZEEMAN24
    scheme = _scheme("fwm")
    params = scheme.normalize_params(_perturb(
        dict(scheme.defaults(), seeded_gain_model=SEEDED_GAIN_ZEEMAN24), _limits(scheme)))
    return fwm_zeeman_scan.map_scan(params, opd_ghz=_perturb_array([0.9, 1.2]),
                                    delta_mhz=_perturb_array([-30.0, -8.0, 8.0, 30.0]))


def _calibration(model, tpd):
    from gabes import fwm_gain_calibration
    # The calibration is a readout (recompute=False): the raw solve is default/fwm.
    result = _defaults_run("fwm", dict(experimental_gain_calibration=True,
                                       gain_calibration_model=model, tpd=tpd))
    return dict(observables=result["observables"],
                profile=fwm_gain_calibration.profile(model=model))


def _schema_record(name):
    scheme = _scheme(name)
    specs = [{field: getattr(spec, field) for field in SCHEMA_FIELDS} for spec in scheme.param_schema()]
    presets = [dict(name=preset.name, values=preset.values) for preset in scheme.presets()]
    return dict(param_schema=specs, defaults=scheme.defaults(), presets=presets,
                recompute_keys=list(scheme.recompute_keys()))


def _preset_run(name, preset_name):
    scheme = _scheme(name)
    preset = next(p for p in scheme.presets() if p.name == preset_name)
    return _defaults_run(name, dict(preset.values, **FROZEN_GAIN.get(name, {})))


def _registry_record():
    from gabes import atoms, schemes, species
    return dict(
        choices=[[c.name, c.title, c.cluster] for c in schemes.choices()],
        registry=list(schemes.REGISTRY),
        atoms=list(atoms.REGISTRY),
        isotopes=list(species.ISOTOPES), species=list(species.SPECIES_ORDER),
        planned_isotopes=list(species.PLANNED_ISOTOPES))


def _refusal(call):
    """Exception type and message of a call that must refuse, or its result if it does not."""
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 - the refusal itself is the frozen output
        return dict(refused=True, type=type(exc).__name__, message=str(exc))
    return dict(refused=False, value=value)


def _rejections():
    from gabes import atoms, fwm_gain_calibration, fwm_zeeman_scan, species
    from gabes.schemes.fwm import seeded
    fwm = _scheme("fwm")
    lam = _scheme("lambda")
    base = dict(fwm.defaults(), **FROZEN_GAIN["fwm"])
    center = seeded.branch_center_GHz(0.9, -1)
    tiny = dict(coarse_points=3, fine_points=0, scan_min=center - 0.01, scan_max=center + 0.01,
                velocity_step=200.0, velocity_cutoff=0.1)
    cases = {
        "fwm_unknown_gain_model": lambda: fwm.normalize_params(dict(base, seeded_gain_model="x")),
        "fwm_unknown_noise_channel": lambda: fwm.normalize_params(dict(base, noise_channel="x")),
        "fwm_unknown_beta_option": lambda: fwm.normalize_params(dict(base, beta_option="x")),
        "fwm_replay_flag_not_bool": lambda: fwm.migrate_default_params(
            dict(base, gain_closure_enabled="yes")),
        "fwm_retired_replay": lambda: fwm.migrate_default_params(dict(base, gain_closure_enabled=True)),
        "fwm_branch_summation": lambda: seeded.compute_spectrum(0.9, branches=seeded.BRANCHES, **tiny),
        "fwm_branch_value": lambda: seeded.compute_spectrum(0.9, branch=2, **tiny),
        "fwm_floquet_order_zero": lambda: seeded.compute_spectrum(0.9, branch=-1, floquet_order=0, **tiny),
        "fwm_calibration_unknown_model": lambda: fwm_gain_calibration.profile(model="x"),
        "fwm_zeeman24_map_with_calibration": lambda: fwm_zeeman_scan.map_scan(
            dict(base, experimental_gain_calibration=True)),
        "fwm_zeeman24_map_quadrature": lambda: fwm_zeeman_scan.map_scan(
            dict(base, squeezing_view="Quadrature phase scan")),
        "fwm_rb87_double_lambda_atom": lambda: atoms.get("double_lambda_rb87"),
        "lambda_unknown_isotope_model": lambda: lam.compute(dict(lam.defaults(), isotope_model="x")),
        "lambda_unknown_isotope_density": lambda: lam.compute(dict(lam.defaults(), isotope_density="x")),
        "species_planned_isotope_density": lambda: species.number_density(species.NA23, 400.0),
        "species_unknown_level_structure": lambda: species.level_structure("Rb86", "D1"),
    }
    out = {name: _refusal(call) for name, call in cases.items()}
    # Readout refusals are part of the result, not exceptions.
    out["fwm_microscopic_beta_at_default_geometry"] = _defaults_run(
        "fwm", dict(noise_channel="Microscopic beta"))["observables"]
    out["fwm_supports_map"] = {
        "default": fwm_zeeman_scan.supports_map(base),
        "calibrated": fwm_zeeman_scan.supports_map(dict(base, experimental_gain_calibration=True)),
        "branch_plus": fwm_zeeman_scan.supports_map(dict(base, branch=1)),
    }
    return out


def cases():
    """case id -> (group, callable). Order is the manifest order."""
    from gabes.fwm_gain_calibration import MODELS
    table = {}
    for name, config in CAPTURE_CONFIGS.items():
        table[f"capture_baseline/{name}"] = ("legacy_1119", lambda c=config: _capture(c))
    for name in LEGACY_SCHEMES:
        table[f"default/{name}"] = ("legacy_1119", lambda n=name: _defaults_run(n))
    for name in OTHER_SCHEMES:
        table[f"default/{name}"] = ("scheme_defaults", lambda n=name: _defaults_run(n))
    table["zeeman24/default"] = ("zeeman24", _zeeman24)
    table["zeeman24/map_2x4"] = ("zeeman24", _zeeman24_map)
    for index, model in enumerate(MODELS):
        for label, tpd in (("default_tpd", 8.0), ("extrapolated_tpd", EXTRAPOLATION_TPD_MHZ)):
            table[f"calibration/{index}/{label}"] = (
                "gain_calibrations", lambda m=model, t=tpd: _calibration(m, t))
    table["schema/registry"] = ("presets_units", _registry_record)
    from gabes import schemes
    for name in schemes.REGISTRY:
        table[f"schema/{name}"] = ("presets_units", lambda n=name: _schema_record(n))
    for name in PRESET_SCHEMES:
        for preset in _scheme(name).presets():
            table[f"preset/{name}/{preset.name}"] = (
                "preset_runs", lambda n=name, p=preset.name: _preset_run(n, p))
    table["rejection/all"] = ("rejection_states", _rejections)
    return table


GROUPS = ("legacy_1119", "scheme_defaults", "zeeman24", "gain_calibrations",
          "presets_units", "preset_runs", "rejection_states")


# ---------------------------------------------------------------- environment and manifest
def environment():
    import scipy
    try:
        import numba
        numba_version = numba.__version__
    except ImportError:  # pragma: no cover - optional dependency
        numba_version = None
    return dict(system=platform.system(), machine=platform.machine(),
                python=".".join(platform.python_version_tuple()[:2]),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba_version,
                numba_disabled=os.environ.get("GABES_DISABLE_NUMBA", "") not in ("", "0"))


def freeze(groups=GROUPS, *, full=False, progress=None, reference=None, classify=False):
    """{case id: record}, {case id: seconds} for the selected groups.

    reference: stored cases whose noise entries are evaluated on the fresh results.
    classify: also run every case under perturbed() and record its noise entries and
    roundoff-decided exact leaves (NOISE_RULE); used when writing a manifest."""
    frozen, timings = {}, {}
    reference = reference or {}
    for case_id, (group, call) in cases().items():
        if group not in groups:
            continue
        start = time.perf_counter()
        result = call()
        timings[case_id] = round(time.perf_counter() - start, 3)
        noise, decided = {}, []
        if classify:
            runs = []
            for seed in NOISE_SEEDS:
                with perturbed(seed=seed):
                    runs.append(call())
            noise, decided = classify_noise(result, runs)
        record = freeze_result(result, legacy=group == "legacy_1119", full=full,
                               noise=noise or reference.get(case_id, {}).get("noise"))
        if classify:
            record["noise"] = noise
            set_roundoff_decided(record, decided)
        record["group"] = group
        frozen[case_id] = record
        if progress:
            progress(f"{case_id}: {len(record['arrays'])} arrays, {len(record['floats'])} floats, "
                     f"{record['exact']['n']} exact, {timings[case_id]} s")
    return frozen, timings


def counts(frozen):
    out = {"by_group": {}, "arrays": 0, "floats": 0, "exact": 0, "legacy_1119": 0}
    for record in frozen.values():
        n = len(record["arrays"]) + len(record["floats"]) + record["exact"]["n"]
        out["by_group"][record["group"]] = out["by_group"].get(record["group"], 0) + n
        out["arrays"] += len(record["arrays"])
        out["floats"] += len(record["floats"])
        out["exact"] += record["exact"]["n"]
        out["legacy_1119"] += record.get("legacy_1119", 0)
    out["total"] = out["arrays"] + out["floats"] + out["exact"]
    return out


def _floats_close(a, b, rtol):
    return all(u == v or (math.isfinite(u) and math.isfinite(v)
                          and abs(u - v) <= rtol * max(abs(u), abs(v)))
               or (math.isnan(u) and math.isnan(v)) for u, v in zip(a, b))


def _compare_exact_gate(case_id, old, new, bit, problems, info):
    """Strict string/int/bool/None leaves fail; display text and added leaves are info."""
    if "strict" not in old["exact"]:
        problems.append(f"{case_id}: manifest has no strict-leaf map (schema {SCHEMA} needed)")
        return
    skip = set(old["exact"].get("roundoff_decided", ()))
    if not bit:
        skip |= set(old["exact"].get("environment_dependent", ()))
    if "_exact_meta" in new:
        strict, display = exact_gate(new["_exact_meta"], skip)
    else:
        strict, display = new["exact"]["strict"], new["exact"]["display_sha256"]
    a = old["exact"]["strict"]
    for key in sorted(set(a) - set(strict)):
        problems.append(f"{case_id}{key}: missing strict leaf")
    for key in sorted(set(a) & set(strict)):
        if a[key] != strict[key]:
            problems.append(f"{case_id}{key}: strict leaf changed (unit, default, code, ID or count)")
    added = sorted(set(strict) - set(a))
    if added:
        info.append(f"{case_id}: {len(added)} strict leaves added after the freeze "
                    f"({', '.join(added[:6])}{' ...' if len(added) > 6 else ''})")
    if old["exact"].get("display_sha256") != display:
        info.append(f"{case_id}: display text changed (labels, help, Markdown or prose)")


def is_check_key(path):
    return _last_key(path).lower().endswith(CHECK_WORDS)


def _at_floor(values, bound=CHECK_FLOOR):
    return all(not math.isfinite(v) or abs(v) <= bound for v in values)


def _noise_problem(entry, fresh_eval, rtol):
    """Problem text for a noise leaf, or None (NOISE_RULE)."""
    if fresh_eval is None:
        return "noise leaf could not be evaluated"
    clean, quiet, loud, envelope = fresh_eval
    for name, stored, fresh, tol in (("well-conditioned", entry["clean"], clean, rtol),
                                     ("sensitive", entry["quiet"], quiet, entry["tol"])):
        if (stored is None) != (fresh is None):
            return f"{name} elements differ in presence"
        if stored is not None and not summaries_match(
                dict(mask=stored[0], stats=stored[1]), dict(mask=fresh[0], stats=fresh[1]), tol):
            return f"{name} elements outside {tol:.3g}"
    stored = entry["loud_summary"]
    if (stored is None) != (loud is None) or (stored is not None and stored[0] != loud[0]):
        return "NaN/inf positions of roundoff-dominated elements differ"
    bound = NOISE_ENVELOPE_FACTOR * entry["envelope"]
    if envelope > bound:
        return f"roundoff-dominated elements {envelope:.3g} above envelope {bound:.3g}"
    return None


def compare(stored_cases, frozen, *, bit=True, rtol=SUMMARY_RTOL, scope="all", info=None):
    """Differences between stored records and a fresh freeze (bit or portable layer).

    scope "all" (--check) reports every leaf. scope "gate" (the committed test) applies
    STRING_RULE and NOISE_RULE: display text and added leaves go to `info`."""
    gate = scope == "gate"
    info = [] if info is None else info
    problems = [f"{case_id}: in manifest, not recomputed" for case_id in stored_cases
                if case_id not in frozen]
    for case_id, new in frozen.items():
        old = stored_cases.get(case_id)
        if old is None:
            (info if gate else problems).append(f"{case_id}: not in manifest")
            continue
        roundoff = set(old.get("roundoff", ()))
        noise = old.get("noise", {}) if gate and not bit else {}
        fresh_noise = new.get("_noise_eval", {})
        if gate:
            _compare_exact_gate(case_id, old, new, bit, problems, info)
        else:
            if bit:
                same_exact = old["exact"]["sha256"] == new["exact"]["sha256"]
            else:
                skip = old["exact"].get("environment_dependent", ())
                fresh = (exact_digest(new["_exact_lines"], skip) if "_exact_lines" in new
                         else new["exact"]["portable_sha256"])
                same_exact = old["exact"]["portable_sha256"] == fresh
            if old["exact"]["n"] != new["exact"]["n"] or not same_exact:
                detail = ""
                if "leaves" in old["exact"] and "leaves" in new["exact"]:
                    a, b = old["exact"]["leaves"], new["exact"]["leaves"]
                    changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                    detail = f" ({', '.join(changed[:8])}{' ...' if len(changed) > 8 else ''})"
                problems.append(f"{case_id}: string/int/bool/None leaves differ "
                                f"({old['exact']['n']} -> {new['exact']['n']}){detail}")
        for table in ("arrays", "floats"):
            a, b = old[table], new[table]
            for path in sorted(set(a) - set(b)):
                problems.append(f"{case_id}{path}: missing {table[:-1]}")
            for path in sorted(set(b) - set(a)):
                (info if gate else problems).append(f"{case_id}{path}: new {table[:-1]}")
            for path in sorted(set(a) & set(b)):
                if table == "arrays":
                    x, y = a[path], b[path]
                    if x[:3] != y[:3]:
                        problems.append(f"{case_id}{path}: kind/dtype/shape {x[:3]} -> {y[:3]}")
                    elif bit or x[4] is None:
                        if x[3] != y[3] and not (path in noise and noise[path].get("structure_only")):
                            problems.append(f"{case_id}{path}: sha256 differs")
                    elif x[4][0] != y[4][0] and not (path in noise and noise[path].get("free")):
                        problems.append(f"{case_id}{path}: NaN/inf positions differ")
                    elif path in roundoff:
                        continue
                    elif gate and is_check_key(path) and _at_floor(x[4][1][3:5]):
                        if not _at_floor(y[4][1][3:5], CHECK_FLOOR_BOUND):
                            problems.append(f"{case_id}{path}: check left roundoff scale "
                                            f"({y[4][1][3]:.3g}..{y[4][1][4]:.3g})")
                    elif path in noise:
                        text = _noise_problem(noise[path], fresh_noise.get(path), rtol)
                        if text:
                            problems.append(f"{case_id}{path}: {text}")
                    elif not summaries_match(
                            dict(mask=x[4][0], stats=x[4][1]), dict(mask=y[4][0], stats=y[4][1]), rtol):
                        problems.append(f"{case_id}{path}: float summary outside rtol {rtol:g}")
                else:
                    if a[path] == b[path]:
                        continue
                    ka, da, va = parse_float_text(a[path])
                    kb, db, vb = parse_float_text(b[path])
                    if (ka, da) != (kb, db):
                        problems.append(f"{case_id}{path}: scalar type {ka},{da} -> {kb},{db}")
                    elif bit:
                        problems.append(f"{case_id}{path}: {a[path]} -> {b[path]}")
                    elif gate and is_check_key(path) and _at_floor(va):
                        if [math.isfinite(v) for v in va] != [math.isfinite(v) for v in vb] \
                                or not _at_floor(vb, CHECK_FLOOR_BOUND):
                            problems.append(f"{case_id}{path}: check {va} -> {vb} left roundoff scale")
                    elif path in roundoff or path in noise:
                        if [math.isfinite(v) for v in va] != [math.isfinite(v) for v in vb]:
                            problems.append(f"{case_id}{path}: finiteness differs")
                        elif path in noise:
                            text = _noise_problem(noise[path], noise_evaluation(
                                np.asarray(vb, dtype=np.float64), noise[path]), rtol)
                            if text:
                                problems.append(f"{case_id}{path}: {va} -> {vb}: {text}")
                    elif not _floats_close(va, vb, rtol):
                        problems.append(f"{case_id}{path}: {va} -> {vb} outside rtol {rtol:g}")
    return problems


def mark_environment(frozen, other, *, rtol=SUMMARY_RTOL):
    """Mark what differs in `other`, a --full freeze of the same cases in another
    environment (the NumPy path): float leaves beyond rtol become `roundoff`, and
    string/int/bool leaves with another hash leave the portable digest."""
    marked = 0
    for case_id, record in frozen.items():
        twin = other.get(case_id)
        if twin is None:
            continue
        found = set()
        for line in compare({case_id: twin}, {case_id: record}, bit=False, rtol=rtol):
            path = line[len(case_id):].split(": ", 1)[0]
            if path.startswith(("/", "[")):
                found.add(path)
        if found:
            record["roundoff"] = sorted(found)
        theirs = twin["exact"].get("leaves")
        if theirs is None:
            raise ValueError("mark_environment needs a --full manifest")
        ours = {line.split("\t")[0]: line.split("\t")[3][:16] for line in record["_exact_lines"]}
        changed = sorted(k for k in set(ours) | set(theirs) if ours.get(k) != theirs.get(k))
        record["exact"]["environment_dependent"] = changed
        record["exact"]["portable_sha256"] = exact_digest(record["_exact_lines"], changed)
        marked += len(found) + len(changed)
    return marked


def set_roundoff_decided(record, decided):
    """Record the roundoff-decided exact leaves and rebuild the strict map without them."""
    record["exact"]["roundoff_decided"] = sorted(decided)
    skip = set(decided) | set(record["exact"].get("environment_dependent", ()))
    record["exact"]["strict"], record["exact"]["display_sha256"] = exact_gate(
        record["_exact_meta"], skip)


def keep_marks(frozen, stored):
    """Copy the `roundoff` and environment-dependent marks of a committed manifest onto a
    fresh freeze of the same cases (they come from a NumPy-path run, see mark_environment)."""
    for case_id, record in frozen.items():
        old = stored.get(case_id)
        if old is None:
            continue
        if old.get("roundoff"):
            record["roundoff"] = list(old["roundoff"])
        changed = list(old["exact"].get("environment_dependent", ()))
        record["exact"]["environment_dependent"] = changed
        record["exact"]["portable_sha256"] = exact_digest(record["_exact_lines"], changed)
        set_roundoff_decided(record, record["exact"].get("roundoff_decided", ()))


def manifest_files(directory):
    return {group: Path(directory) / f"{group}.json" for group in GROUPS}


def rules():
    return dict(strings=STRING_RULE, noise=NOISE_RULE, floor=FLOOR_RULE,
                conditioning=CONDITIONING_RULE,
                noise_perturbation=NOISE_PERTURBATION, noise_seeds=list(NOISE_SEEDS),
                noise_cut=NOISE_CUT, noise_tol_factor=NOISE_TOL_FACTOR, noise_loud=NOISE_LOUD, noise_whole=NOISE_WHOLE,
                noise_envelope_factor=NOISE_ENVELOPE_FACTOR, check_floor=CHECK_FLOOR,
                check_floor_bound=CHECK_FLOOR_BOUND, check_words=list(CHECK_WORDS),
                conditioning_words=list(CONDITIONING_WORDS), conditioning_min=CONDITIONING_MIN,
                nulls=NULL_RULE, noise_floor=NOISE_FLOOR_RULE, noise_floor_share=NOISE_FLOOR_SHARE)


def write_manifest(directory, frozen, timings, *, note=""):
    """One JSON file per group, one case per block, one leaf per line."""
    written = {}
    for group, path in manifest_files(directory).items():
        group_cases = {k: v for k, v in frozen.items() if v["group"] == group}
        if not group_cases:
            continue
        head = dict(schema=SCHEMA, base=BASE_SHA, group=group, environment=environment(),
                    summary_rtol=SUMMARY_RTOL, excluded=EXCLUDED_SUFFIXES,
                    rules=rules(), note=note,
                    regenerate="python -m gabes_lab.tools.fwm_gate_l --write DIR",
                    counts=counts(group_cases),
                    timings_s={k: timings[k] for k in group_cases})
        lines = ["{"] + [f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in head.items()]
        lines.append('"cases": {')
        items = list(group_cases.items())
        for i, (case_id, record) in enumerate(items):
            lines.append(f"{json.dumps(case_id, ensure_ascii=False)}: {{")
            meta = {k: v for k, v in record.items()
                    if k not in ("arrays", "floats") and not k.startswith("_")}
            lines.append(", ".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}"
                                   for k, v in meta.items()) + ",")
            for table in ("arrays", "floats"):
                entries = list(record[table].items())
                lines.append(f'"{table}": {{')
                for j, (leaf, entry) in enumerate(entries):
                    comma = "," if j < len(entries) - 1 else ""
                    lines.append(f"{json.dumps(leaf, ensure_ascii=False)}: "
                                 f"{json.dumps(entry, separators=(',', ':'))}{comma}")
                lines.append("}" + ("," if table == "arrays" else ""))
            lines.append("}" + ("," if i < len(items) - 1 else ""))
        lines += ["}", "}"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written[group] = path
    return written


def load_manifest(directory, groups=GROUPS):
    """(heads by group, cases) from the per-group files that exist."""
    heads, stored = {}, {}
    for group, path in manifest_files(directory).items():
        if group in groups and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            stored.update(data.pop("cases"))
            heads[group] = data
    return heads, stored


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="DIR")
    action.add_argument("--check", metavar="DIR")
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--full", action="store_true",
                        help="with --write: keep a short hash per string/int/bool leaf (diagnosis)")
    parser.add_argument("--environment-from", metavar="DIR",
                        help="with --write: mark leaves that differ in DIR, a --full freeze "
                             "made with GABES_DISABLE_NUMBA=1")
    parser.add_argument("--marks-from", metavar="DIR",
                        help="with --write: copy the roundoff and environment-dependent marks "
                             "of the manifest in DIR (instead of --environment-from)")
    parser.add_argument("--no-classify", action="store_true",
                        help="with --write: skip the perturbation run (no noise entries)")
    parser.add_argument("--portable", action="store_true",
                        help="with --check: compare float summaries, not hashes")
    parser.add_argument("--gate", action="store_true",
                        help="with --check: apply the committed test's string and noise rules")
    args = parser.parse_args(argv)
    groups = tuple(g for g in args.groups.split(",") if g)
    reference = None if args.write else load_manifest(args.check, groups)[1]
    frozen, timings = freeze(groups, full=args.full, progress=lambda line: print(line, flush=True),
                             reference=reference, classify=bool(args.write) and not args.no_classify)
    if args.write:
        if args.environment_from:
            _, other = load_manifest(args.environment_from, groups)
            print(f"environment-dependent leaves: {mark_environment(frozen, other)}")
            for record in frozen.values():
                set_roundoff_decided(record, record["exact"].get("roundoff_decided", ()))
        if args.marks_from:
            keep_marks(frozen, load_manifest(args.marks_from, groups)[1])
        print(f"noise leaves: {sum(len(r.get('noise', {})) for r in frozen.values())}, "
              f"roundoff-decided exact leaves: "
              f"{sum(len(r['exact']['roundoff_decided']) for r in frozen.values())}")
        for group, path in write_manifest(args.write, frozen, timings).items():
            print(f"{path}: {path.stat().st_size} bytes")
        print(json.dumps(counts(frozen), indent=1))
        return 0
    info = []
    problems = compare(reference, frozen, bit=not args.portable,
                       scope="gate" if args.gate else "all", info=info)
    for line in info:
        print(f"info: {line}")
    for line in problems:
        print(line)
    print(f"{len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
