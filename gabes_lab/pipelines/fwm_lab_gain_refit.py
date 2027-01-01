"""Fit the 2026-10-13 FWM pump-off gain ratios on the exact Ultra source.

Run python -m gabes_lab.pipelines.fwm_lab_gain_refit [--out runs/...] .
Calibration data and fit results are development data, not a held-out test.

⟦AI⟧ Every run records what it was fitted on (provenance.json and the
"provenance" block of profile.json): the engine revision, SHA-256 of the engine
and calibration sources, of the measured ratios and of the fit configuration,
and the runtime versions. The output is a candidate: it never writes into
gabes/data/ and refuses a folder that holds the applied v3 record. Compare two
runs with --reproduces DIR: the same inputs must give the same fit.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from gabes import fwm_experiment_gain, fwm_measured_gain as measured
from gabes.schemes import fwm
from gabes_lab.blocks import io, provenance, runner
from gabes_lab.blocks.paths import REPO_ROOT

PROVENANCE_SCHEMA = "gabes_lab.fwm_lab_gain_refit.provenance/1"
CANDIDATE_MODEL_ID = "fwm_20261013_warp_affine_residual_refit_candidate"
APPLIED_RECORD = Path(fwm_experiment_gain.__file__).with_name("data") / "fwm_lab_gain_refit_v3.json"
PROTECTED_FOLDER = APPLIED_RECORD.parent
OUTPUT_FILES = ("profile.json", "training.json", "native-reference.npz", "provenance.json")
# Engine sources whose content defines the refit: every Python file of the gabes
# package (the solve also loads constants, species, beam, hyperfine and, lazily, core,
# atoms and pole_doppler, so a hand-kept list goes stale) and this pipeline.
ENGINE_SOURCES = ("gabes", "gabes_lab/pipelines/fwm_lab_gain_refit.py")
# Profile and training keys compared by --reproduces (everything they hold).
REPRODUCED_FILES = ("profile.json", "training.json")


def exact_gains(raw, delta_mhz):
    """Return solved rows at the specified source positions in input order."""
    delta_mhz = np.asarray(delta_mhz)
    probe = raw["raman_center_minus_GHz"] + delta_mhz * 1e-3
    context = raw["stark_recompute_context"]
    dense = fwm.compute_spectrum(**context, _readout_probe_points_GHz=np.unique(probe))
    method = dense["response_estimator"]
    if (method["method"] != fwm.RESPONSE_POLE or method["interpolation"] != "none"
            or method["pole_guard_fallback_rows"]):
        raise RuntimeError("The fit requires the exact pole solution at every source node.")
    index = np.searchsorted(dense["probe_axis_GHz"], probe)
    np.testing.assert_array_equal(dense["probe_axis_GHz"][index], probe)
    return {key: dense[key][index] for key in ("G_s", "G_c")}


def fit_arm(raw, nodes, data, key):
    """Optimize the warp and affine gain on solved coordinates, including its Jacobian."""
    native = 1e3 * (raw["probe_axis_GHz"] - raw["raman_center_minus_GHz"])
    peak = float(native[np.argmax(raw[key])])
    target = float(nodes[data >= np.max(data) * (1 - 1e-12)].mean())
    displacement = nodes - target
    derivative_step = 0.0001  # MHz, symmetric numerical derivative of the atomic gain

    @lru_cache(maxsize=1)
    def samples(shift, width):
        positions = peak + shift + width * displacement
        x = np.array([positions, positions - derivative_step, positions + derivative_step])
        current, left, right = exact_gains(raw, x)[key]
        return current, (right - left) / (2 * derivative_step)

    def residual(params):
        shift, width, log_scale, offset = params
        gains, _ = samples(shift, width)
        return np.log(np.exp(log_scale) * gains + offset) - np.log(data)

    def jacobian(params):
        shift, width, log_scale, offset = params
        gains, slope = samples(shift, width)
        amp = np.exp(log_scale)
        derivatives = np.column_stack((amp*slope, amp*slope*displacement,
                                       amp*gains, np.ones_like(gains)))
        return derivatives / (amp*gains + offset)[:, None]

    fit = least_squares(
        residual, [0., 1., np.log(np.max(data) / np.max(raw[key])), .001],
        jac=jacobian, bounds=([-8., .25, -12., 0.], [8., 4., 3., 1.]),
        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1500)
    if not fit.success:
        raise RuntimeError(f"{key} fit failed: {fit.message}")
    shift, width, log_scale, offset = fit.x
    positions = peak + shift + width * displacement
    gain = exact_gains(raw, positions)[key]
    if not np.all(np.isfinite(gain) & (gain > 0)):
        raise ValueError(f"{key} requires finite positive reference gains")
    affine = np.exp(log_scale) * gain + offset
    arm = dict(model_peak_delta_mhz=peak, measured_peak_delta_mhz=target,
               source_center_delta_mhz=float(peak + shift), frequency_scale=float(width),
               gain_scale=float(np.exp(log_scale)), gain_offset=float(offset),
               affine_max_relative_error=float(np.max(np.abs(affine / data - 1))),
               affine_rms_log_error=float(np.sqrt(np.mean(np.log(affine / data)**2))),
               log_total_coefficient_at_nodes=np.log(data / gain).tolist())
    training = dict(model_gain_at_exact_nodes=gain.tolist(), source_delta_mhz=positions.tolist(),
                    measured_ratios=data.tolist(), affine_predictions=affine.tolist(),
                    optimizer_status=int(fit.status), objective_evaluations=int(fit.nfev),
                    optimality=float(fit.optimality), message=fit.message)
    return arm, training


def fit_params():
    """Engine parameters of the refit: the 2026-10-13 preset on the exact Ultra solve."""
    scheme = fwm.FWMScheme()
    lab = next(p.values for p in scheme.presets() if p.name == "2026-10-13 experiment")
    return dict(lab, resolution=fwm.FIDELITY_ULTRA, velocity_measure="exact",
                floquet_order=3, experimental_gain_calibration=False,
                seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)   # the fit corrects the lumped gains


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      default=lambda v: v.tolist() if hasattr(v, "tolist") else repr(v))


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_hashes(root=REPO_ROOT, sources=ENGINE_SOURCES):
    """{portable path: SHA-256} of every Python file of the engine sources, sorted."""
    files = []
    for entry in sources:
        path = Path(root) / entry
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return {path.relative_to(root).as_posix(): provenance.sha256_file(path) for path in files}


def raw_data_hashes(source=None):
    """SHA-256 of the measured ratios the fit uses and of their recorded origin."""
    source = measured.observations() if source is None else source
    arrays = {key: np.asarray(source[key], dtype=np.float64)
              for key in ("eom_MHz", "probe_ratio", "conjugate_ratio")}
    return dict(
        observations={key: provenance.sha256_bytes(value.tobytes()) for key, value in arrays.items()},
        source_workbook_sha256=measured.SOURCE_WORKBOOK_SHA256,
        reference_record_sha256=measured.REFERENCE_RECORD_SHA256,
        measured_model_id=measured.MODEL_ID,
    )


def versions():
    import os
    import scipy
    try:
        import numba
        numba_version = numba.__version__
    except ImportError:  # pragma: no cover - optional dependency
        numba_version = None
    return dict(provenance.runtime_info(), scipy=scipy.__version__, numba=numba_version,
                gabes_disable_numba=os.environ.get("GABES_DISABLE_NUMBA", ""))


def inputs_record(params, *, source=None, root=REPO_ROOT):
    """(engine source hashes, inputs, inputs_sha256): what decides the fitted values."""
    sources = source_hashes(root)
    inputs = dict(engine_sources_sha256=_sha256_text(_canonical(sources)),
                  raw_data=raw_data_hashes(source),
                  fit_config_sha256=_sha256_text(_canonical(params)))
    return sources, inputs, _sha256_text(_canonical(inputs))


def provenance_record(params, *, source=None, root=REPO_ROOT):
    """What a refit is a function of: engine revision and sources, data, configuration."""
    sources, inputs, inputs_sha256 = inputs_record(params, source=source, root=root)
    return dict(
        schema=PROVENANCE_SCHEMA,
        engine_revision=provenance.git_state(root),
        engine_sources=sources,
        versions=versions(),
        applied_record=dict(path=APPLIED_RECORD.relative_to(root).as_posix(),
                            model_id=fwm_experiment_gain.CURRENT_MODEL_ID,
                            sha256=provenance.sha256_file(APPLIED_RECORD)),
        fit_config=params,
        inputs=inputs,
        inputs_sha256=inputs_sha256,
    )


def guard_output(out):
    """Refuse output folders that could overwrite the applied v3 calibration.

    A folder inside gabes/data/ is refused outright; any other folder is refused if
    it already holds a file this run writes whose content is the v3 record, or a
    profile.json carrying the applied model ID."""
    if out is None:
        return
    folder = Path(out).expanduser().resolve()
    protected = PROTECTED_FOLDER.resolve()
    if folder == protected or protected in folder.parents:
        raise ValueError(f"refit output must not be written under {protected}: "
                         "the applied calibration is changed only by a reviewed C5/C6 step")
    applied_sha = provenance.sha256_file(APPLIED_RECORD)
    for name in OUTPUT_FILES:
        target = folder / name
        if not target.is_file():
            continue
        if provenance.sha256_file(target) == applied_sha:
            raise ValueError(f"{target} is a copy of the applied v3 record; refusing to overwrite it")
        if name == "profile.json":
            try:
                model_id = json.loads(target.read_text(encoding="utf-8")).get("model_id")
            except (ValueError, AttributeError):
                model_id = None
            if model_id == fwm_experiment_gain.CURRENT_MODEL_ID:
                raise ValueError(f"{target} holds the applied model {model_id}; refusing to overwrite it")


def refit(params, source=None, compute=None):
    """(profile, training, native arrays) of one refit; no files written."""
    source = measured.observations() if source is None else source
    compute = fwm.FWMScheme().compute if compute is None else compute
    nodes = measured.internal_delta_mhz_from_eom(source["eom_MHz"])
    raw = compute(params)
    profile = dict(model_id=CANDIDATE_MODEL_ID,
                   applied_model_id=fwm_experiment_gain.CURRENT_MODEL_ID,
                   source_workbook_sha256=measured.SOURCE_WORKBOOK_SHA256,
                   frozen_source_model=dict(raw["gain_source_model"]), arms={})
    training = dict(observation_eom_mhz=np.asarray(source["eom_MHz"]).tolist(),
                    internal_delta_mhz=nodes.tolist(), arms={})
    for arm, key in (("probe", "G_s"), ("conjugate", "G_c")):
        profile["arms"][arm], training["arms"][arm] = fit_arm(
            raw, nodes, source[arm+"_ratio"], key)
    native = dict(probe_axis_GHz=raw["probe_axis_GHz"], G_s=raw["G_s"], G_c=raw["G_c"])
    return profile, training, native


def compare_runs(first, second):
    """Differences between two refit folders: inputs first, then every fitted value."""
    first, second = Path(first), Path(second)
    a = io.read_json(first / "provenance.json")
    b = io.read_json(second / "provenance.json")
    if a["inputs_sha256"] != b["inputs_sha256"]:
        changed = sorted(key for key in set(a["inputs"]) | set(b["inputs"])
                         if a["inputs"].get(key) != b["inputs"].get(key))
        return [f"inputs differ ({', '.join(changed)}): not a reproduction of the same refit"]
    problems = []
    if a["versions"] != b["versions"]:
        print(f"info: runtime versions differ: {a['versions']} -> {b['versions']}")
    for name in REPRODUCED_FILES:
        if _canonical(io.read_json(first / name)) != _canonical(io.read_json(second / name)):
            problems.append(f"{name}: same inputs, different fit")
    with np.load(first / "native-reference.npz") as x, np.load(second / "native-reference.npz") as y:
        for key in sorted(set(x.files) | set(y.files)):
            if key not in x.files or key not in y.files or not np.array_equal(x[key], y[key]):
                problems.append(f"native-reference.npz/{key}: same inputs, different values")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="output directory; default is an independent runs/ folder")
    parser.add_argument("--reproduces", metavar="DIR",
                        help="after the run, require the same fit as the earlier run in DIR")
    args = parser.parse_args(argv)
    guard_output(args.out)
    params = fit_params()
    record = provenance_record(params)
    with runner.start_run("fwm_lab_gain_refit", out=args.out, config=params, argv=argv) as run:
        profile, training, native = refit(params)
        profile["provenance"] = dict(inputs_sha256=record["inputs_sha256"],
                                     record="provenance.json")
        io.write_json(run.path("provenance.json"), record)
        io.write_json(run.path("profile.json"), profile)
        io.write_json(run.path("training.json"), training)
        np.savez(run.path("native-reference.npz"), **native)
        print(run.dir)
    if args.reproduces:
        problems = compare_runs(args.reproduces, run.dir)
        for line in problems:
            print(line)
        print("reproduced" if not problems else f"{len(problems)} differences")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
