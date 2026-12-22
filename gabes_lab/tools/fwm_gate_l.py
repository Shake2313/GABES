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
- portable layer: kinds, dtypes, shapes, exact hashes of strings, integers and
  booleans, NaN/inf positions and the float summaries within SUMMARY_RTOL.
  Leaves whose summary differs between the Numba and NumPy paths of one machine
  are marked `roundoff` and checked for structure only.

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
import struct
import sys
import time
from pathlib import Path

import numpy as np

from gabes_lab.blocks.provenance import sha256_bytes

SCHEMA = "gabes.fwm_gate_l/1"
BASE_SHA = "b39aefe"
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

# Leaves that are not functions of the inputs. Matched as path suffixes; the reason is
# recorded in every manifest file.
EXCLUDED_SUFFIXES = {
    "/runtime_seconds": "wall-clock timing of the dressed-cell absorption readout",
}


# ---------------------------------------------------------------- canonical leaves
def _is_number(value):
    return isinstance(value, (numbers.Number, np.number)) and not isinstance(value, (bool, np.bool_))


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


EXACT_KINDS = ("str", "int", "bool", "none", "other")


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


def freeze_result(result, *, legacy=False, full=False):
    """Compact record of one case: arrays by hash and summary, scalars by exact value,
    and one digest over all string, integer, boolean and None leaves."""
    arrays, floats, exact, legacy_paths = {}, {}, [], 0
    for path, value in iter_leaves(result):
        if any(path.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
            continue
        kind, dtype, shape, data = encode(value)
        if legacy and legacy_counted(kind, value):
            legacy_paths += 1
        if kind in ("ndarray", "numlist"):
            entry = [kind, dtype, shape, sha256(kind, dtype, shape, data)]
            summ = summary(value)
            entry.append(None if summ is None else [summ["mask"], summ["stats"]])
            arrays[path] = entry
        elif kind in ("float", "complex") or (kind == "npscalar" and dtype[1] in "fc"):
            floats[path] = _float_text(kind, dtype, value)
        else:
            exact.append(f"{path}\t{kind}\t{dtype}\t{sha256(kind, dtype, shape, data)}")
    exact.sort()
    digest = exact_digest(exact)
    record = dict(arrays=arrays, floats=floats,
                  exact=dict(n=len(exact), sha256=digest, portable_sha256=digest,
                             environment_dependent=[]),
                  _exact_lines=exact)
    if full:
        record["exact"]["leaves"] = {line.split("\t")[0]: line.split("\t")[3][:16] for line in exact}
    if legacy:
        record["legacy_1119"] = legacy_paths
    return record


# ---------------------------------------------------------------- frozen cases
def _scheme(name):
    from gabes import schemes
    return schemes.get(name)


def _defaults_run(name, overrides=None):
    scheme = _scheme(name)
    params = scheme.defaults()
    params.update(overrides or {})
    params = scheme.normalize_params(params)
    raw = scheme.compute(params)
    return dict(raw=raw, observables=scheme.headless_observables(raw, params))


def _capture(config):
    from gabes.schemes import fwm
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
    params = scheme.normalize_params(dict(scheme.defaults(), seeded_gain_model=SEEDED_GAIN_ZEEMAN24))
    return fwm_zeeman_scan.map_scan(params, opd_ghz=np.array([0.9, 1.2]),
                                    delta_mhz=np.array([-30.0, -8.0, 8.0, 30.0]))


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
    return _defaults_run(name, dict(preset.values))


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
    base = fwm.defaults()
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


def freeze(groups=GROUPS, *, full=False, progress=None):
    """{case id: record}, {case id: seconds} for the selected groups."""
    frozen, timings = {}, {}
    for case_id, (group, call) in cases().items():
        if group not in groups:
            continue
        start = time.perf_counter()
        result = call()
        timings[case_id] = round(time.perf_counter() - start, 3)
        record = freeze_result(result, legacy=group == "legacy_1119", full=full)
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


def compare(stored_cases, frozen, *, bit=True, rtol=SUMMARY_RTOL):
    """Differences between stored records and a fresh freeze (bit or portable layer)."""
    problems = [f"{case_id}: in manifest, not recomputed" for case_id in stored_cases
                if case_id not in frozen]
    for case_id, new in frozen.items():
        old = stored_cases.get(case_id)
        if old is None:
            problems.append(f"{case_id}: not in manifest")
            continue
        roundoff = set(old.get("roundoff", ()))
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
            for path in sorted(set(a) ^ set(b)):
                problems.append(f"{case_id}{path}: {'missing' if path in a else 'new'} {table[:-1]}")
            for path in sorted(set(a) & set(b)):
                if table == "arrays":
                    x, y = a[path], b[path]
                    if x[:3] != y[:3]:
                        problems.append(f"{case_id}{path}: kind/dtype/shape {x[:3]} -> {y[:3]}")
                    elif bit or x[4] is None:
                        if x[3] != y[3]:
                            problems.append(f"{case_id}{path}: sha256 differs")
                    elif x[4][0] != y[4][0]:
                        problems.append(f"{case_id}{path}: NaN/inf positions differ")
                    elif path not in roundoff and not summaries_match(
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
                    elif path in roundoff:
                        if [math.isfinite(v) for v in va] != [math.isfinite(v) for v in vb]:
                            problems.append(f"{case_id}{path}: finiteness differs")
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


def manifest_files(directory):
    return {group: Path(directory) / f"{group}.json" for group in GROUPS}


def write_manifest(directory, frozen, timings, *, note=""):
    """One JSON file per group, one case per block, one leaf per line."""
    written = {}
    for group, path in manifest_files(directory).items():
        group_cases = {k: v for k, v in frozen.items() if v["group"] == group}
        if not group_cases:
            continue
        head = dict(schema=SCHEMA, base=BASE_SHA, group=group, environment=environment(),
                    summary_rtol=SUMMARY_RTOL, excluded=EXCLUDED_SUFFIXES, note=note,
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
    parser.add_argument("--portable", action="store_true",
                        help="with --check: compare float summaries, not hashes")
    args = parser.parse_args(argv)
    groups = tuple(g for g in args.groups.split(",") if g)
    frozen, timings = freeze(groups, full=args.full, progress=lambda line: print(line, flush=True))
    if args.write:
        if args.environment_from:
            _, other = load_manifest(args.environment_from, groups)
            print(f"environment-dependent leaves: {mark_environment(frozen, other)}")
        for group, path in write_manifest(args.write, frozen, timings).items():
            print(f"{path}: {path.stat().st_size} bytes")
        print(json.dumps(counts(frozen), indent=1))
        return 0
    _, stored = load_manifest(args.check, groups)
    problems = compare(stored, frozen, bit=not args.portable)
    for line in problems:
        print(line)
    print(f"{len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
