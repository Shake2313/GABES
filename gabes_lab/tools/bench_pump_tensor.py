"""Compare the 85Rb D1 Zeeman pump in dense, mirror and tensor coordinates.

Run from the checkout root in a dedicated process (the model caches are cleared):
    python -B -m gabes_lab.tools.bench_pump_tensor --repeats 6
Inputs are Sim Gold beam and cell settings on the response and gain velocity
grids. Use --grid point --repeats 1 for a single zero-velocity smoke check.
The run record and benchmark.json go to runs/bench_pump_tensor/ or --out.
Only pump preparation and model construction are timed. There is no speed gate.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
from itertools import cycle, islice, permutations
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_info

from gabes import core, native, fwm_zeeman_gain as gain, fwm_zeeman_response as atom
from gabes import polarization_tensor
from gabes.schemes.fwm import FWMScheme
from gabes_lab.blocks import provenance
from gabes_lab.blocks.io import write_json
from gabes_lab.blocks.paths import REPO_ROOT
from gabes_lab.blocks.runner import start_run
from gabes_lab.tools.benchmark_psr_thermal import _difference, _measure, _serialize


_ROUTES = {
    "dense88": dict(mirror_pump=False),
    "mirror44": dict(mirror_pump=True),
    "tensor44": dict(mirror_pump=False, tensor_pump=True),
}
_GRIDS = {"response": (4., 4.), "gain": (2., 6.)}
_DELTA_MHZ = np.array([-16., 8., 26.])  # internal delta, red-branch lab TPD = -delta
_SOURCES = (
    "gabes_lab/tools/bench_pump_tensor.py", "gabes_lab/tools/benchmark_psr_thermal.py",
    "gabes/fwm_zeeman_response.py", "gabes/fwm_zeeman_gain.py", "gabes/fwm_chi_gain.py",
    "gabes/_fwm_zeeman_optical.py", "gabes/_magnetic_symmetry.py", "gabes/polarization_tensor.py",
    "gabes/angular.py", "gabes/atoms.py", "gabes/constants.py", "gabes/core.py", "gabes/doppler.py",
    "gabes/_lazy_numba.py", "gabes/native.py", "gabes/native_lib/SOURCE.sha256",
    "gabes/hyperfine.py", "gabes/kernels.py", "gabes/species.py", "gabes/observables.py",
    "gabes/schemes/fwm/common.py", "gabes/schemes/fwm/scheme.py",
)


@contextmanager
def _single_thread():
    with core.blas_single_thread():
        if not atom.optical.NUMBA_AVAILABLE:
            yield dict(numba_available=False)
            return
        import numba

        saved, rust = numba.get_num_threads(), native.library()
        rust_threads = rust and rust.threads
        try:
            numba.set_num_threads(1)
            if rust:
                rust.threads = 1
            yield dict(numba_available=True, numba_version=numba.__version__,
                       numba_threads=numba.get_num_threads(), jit_disabled=bool(numba.config.DISABLE_JIT),
                       native_library=rust is not None)
        finally:
            if rust:
                rust.threads = rust_threads
            numba.set_num_threads(saved)


def _clear():
    atom.build_model.cache_clear()
    atom._MODEL_PUMP_CACHE.clear()
    atom._MIRROR_GEN_CACHE.clear()
    atom._OPTICAL_RECIPE_CACHE.clear()
    atom._mirror_even_basis.cache_clear()
    polarization_tensor._pi_even_tensors.cache_clear()


def _check(name, prepared):
    diagnostics = prepared.diagnostics
    if name == "tensor44" and diagnostics.get("tensor_pump_status") != "applied":
        raise RuntimeError(f"tensor pump unavailable: {diagnostics}")
    if diagnostics["steady_sector_dimension"] != (88 if name == "dense88" else 44):
        raise RuntimeError(f"unexpected {name} pump dimension: {diagnostics}")


def _sample(call, name, record, trace):
    if trace:
        value, allocations = _measure(call)
        # Wall times come exclusively from the untraced passes.
        allocations.pop("elapsed_seconds")
        record.update(allocations)
    else:
        start = perf_counter()
        value = call()
        record["seconds"].append(perf_counter() - start)
    if name != "model":
        _check(name, value)


def _timings(inputs, repeats):
    # prepare_response calls prepare_pump directly, bypassing both gain result caches.
    calls = {name: partial(atom.prepare_response, **inputs, **opts) for name, opts in _ROUTES.items()}
    build = partial(atom.build_model, inputs["T"], transit_rate=inputs["transit_rate"])
    for name, call in calls.items():
        _check(name, call())  # warm shared atomic tables, BLAS and optional JIT before all trials

    model = dict(seconds=[])
    times = {phase: {name: dict(seconds=[]) for name in calls} for phase in ("cold", "warm")}
    orders = list(islice(cycle(permutations(calls)), repeats))
    for i, order in enumerate([*orders, tuple(calls)]):
        trace = i == repeats
        _clear()
        _sample(build, "model", model, trace)
        for name in order:
            _clear()
            for phase in times:
                _sample(calls[name], name, times[phase][name], trace)
    model["median_seconds"] = median(model["seconds"])
    for rows in times.values():
        for name, row in rows.items():
            row["median_seconds"] = median(row["seconds"])
            row["median_paired_dense_over_route"] = median(
                x/y for x, y in zip(rows["dense88"]["seconds"], row["seconds"]))
        rows["tensor44"]["median_paired_mirror_over_tensor"] = median(
            x/y for x, y in zip(rows["mirror44"]["seconds"], rows["tensor44"]["seconds"]))
    return dict(model=model, orders=orders, **times)


def _readouts(raw, inputs, name):
    _clear()
    cold = atom.prepare_response(**inputs, **_ROUTES[name])
    _check(name, cold)
    prepared = atom.prepare_response(**inputs, **_ROUTES[name])
    _check(name, prepared)
    if cold.model is not prepared.model or np.shares_memory(cold.pump_state, prepared.pump_state):
        raise RuntimeError("expected a reused model with a freshly solved pump")
    repeated = all(np.array_equal(a, b) for a, b in (
        (cold.pump_state, prepared.pump_state), (cold.sources[-1], prepared.sources[-1]),
        (cold.sources[1], prepared.sources[1])))
    # The same direct, unpaired weak solver isolates the change to the pump.
    response = atom.evaluate_prepared(
        prepared, _DELTA_MHZ*2*np.pi*1e6, method="direct", branch=raw["branch"],
        use_mirror_symmetry=False, return_velocity_chi=True)
    chi = response.positive_frequency_chi_matrix[0]
    resolved = gain.propagate_response(
        raw, _DELTA_MHZ, inputs, (chi, response.mean_pump_state, response.diagnostics,
                                  response.provenance), method="direct")
    phase = resolved["zeeman_response_provenance"]["pump_phase"]
    values = dict(pump_chi=complex(phase["pump_chi_real"], phase["pump_chi_imag"]),
                  pump_mismatch_per_m=phase["pump_index_added_mismatch_per_m"],
                  excited_fraction=resolved["zeeman_pump_populations"]["excited_total"],
                  positive_frequency_chi_s=chi, G_s=resolved["G_s"], G_c=resolved["G_c"])
    arrays = dict(values, pump_state=response.pump_state, mean_pump_state=response.mean_pump_state,
                  velocity_nambu_chi_s=response.velocity_chi_matrix,
                  source_minus=prepared.sources[-1], source_plus=prepared.sources[1])
    if not response.diagnostics["finite"] or not all(np.isfinite(a).all() for a in arrays.values()):
        raise FloatingPointError(f"nonfinite {name} output")
    return arrays, dict(values=values, diagnostics=response.diagnostics, cold_warm_arrays_equal=repeated,
                        stability_clipped=resolved["stability_clipped"])


def _errors(reference, candidate):
    result = {}
    for key, ref in reference.items():
        value = candidate[key]
        entry = _difference(ref, value)
        if np.ndim(ref) > 2:
            norms = np.linalg.norm(ref, axis=(-2, -1))
            errors = np.linalg.norm(value - ref, axis=(-2, -1))
            entry["max_relative_per_nonzero_matrix"] = float(
                np.max(errors[norms > 0]/norms[norms > 0], initial=0.))
        result[key] = entry
    return result


def _case(raw, grid, repeats):
    inputs = gain.atomic_inputs(raw, *_GRIDS.get(grid, _GRIDS["response"]))
    if grid == "point":
        inputs.update(velocities=[0.], velocity_weights=[1.])
    timing = _timings(inputs, repeats)
    ref, dense = _readouts(raw, inputs, "dense88")
    parity = dict(dense88=dense)
    for name in ("mirror44", "tensor44"):
        values, parity[name] = _readouts(raw, inputs, name)
        parity[name]["errors_vs_dense88"] = _errors(ref, values)
    return dict(inputs=inputs, timing=timing, readouts=parity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("both", "point", *_GRIDS), default="both")
    parser.add_argument("--repeats", type=int, default=6,
                        help="Use a multiple of six to balance every route order.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.out and args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    if tracemalloc.is_tracing():
        parser.error("start a fresh process without tracemalloc enabled")
    raw = gain.context_from_params(FWMScheme()._squeezing_defaults(), legacy_hz_first=True)
    grids = list(_GRIDS) if args.grid == "both" else [args.grid]
    config = dict(grids=grids, repeats=args.repeats, routes=_ROUTES, context=raw,
                  internal_delta_mhz=_DELTA_MHZ, lab_tpd_mhz=-_DELTA_MHZ)
    with start_run("bench_pump_tensor", out=args.out, argv=argv, config=config) as run:
        hashes = {name: provenance.sha256_file(REPO_ROOT/name) for name in _SOURCES}
        with _single_thread() as backend:
            cases = {grid: _case(raw, grid, args.repeats) for grid in grids}
            backend["blas"] = [dict(api=p["internal_api"], version=p["version"], threads=p["num_threads"])
                               for p in threadpool_info() if p["user_api"] == "blas"]
        result = dict(
            source_sha256=hashes, backend=backend, cases=cases,
            scope=dict(
                model="build_model alone with a cold model cache",
                cold="prepare_response including model, geometry, velocity grid, pump and weak sources",
                warm="repeat cold inputs with cached model and geometry, solving every velocity again",
                excluded="Imports, JIT startup, shared atomic tables, weak solve and propagation",
                memory="Separate tracemalloc pass per call. Excludes pre-existing inputs and untracked native allocations.",
                readout="Cold/warm equality on states and weak sources. Untimed direct two-sector weak solve and "
                        "uncalibrated gain on the warm result, red branch at zero analysis frequency",
                errors="Absolute and Frobenius differences against dense88. Per-matrix maxima omit zero-norm references."))
        path = write_json(run.path("benchmark.json"), _serialize(result))
    print(path)


if __name__ == "__main__":
    main()
