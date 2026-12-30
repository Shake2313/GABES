"""Time repeated Fast OD displays and a synthetic offset fit in one process.

Run python -B -m gabes_lab.tools.bench_ballistic_readout --repeats 6
from the checkout root. For cold costs run each --first route separately
with a fresh NUMBA_CACHE_DIR. The first call includes first table access
and possible JIT startup, excluding interpreter startup and input creation.
Use a dedicated, single-threaded process as the partial routes temporarily
disable one of the two kernels. No solver or table settings are changed.
"""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from gabes import _ballistic_fast as fast, ballistic_spectrum, core, od_model, od_models, species
from gabes.od_spectrum_fit import ODFitInput, fit_od_spectrum, od_transmission
from gabes.schemes.sas import SASScheme
from gabes_lab.blocks import io, snapshot
from gabes_lab.blocks.runner import start_run


ROUTES = ("numpy", "thermal", "axial", "both", "cache_denied")
CASES = ("pure", "multiwaist", "natural_D1", "natural_D2", "fit")


def _caller(case):
    params = dict(SASScheme().defaults(), species=species.RB85.label, line="D1",
                  pump_power_mw=0., probe_power_uw=100., probe_waist_mm=.53,
                  cell_mm=12.5, temp_c=107., scan_points=2001,
                  od_transit_model=od_models.BALLISTIC_FAST_TRANSIT)
    if case == "multiwaist":
        params.update(probe_waist_mm=.6, temp_c=99.)
    if case.startswith("natural"):
        params.update(species="Rb (natural)", line=case[-2:], probe_waist_mm=1., temp_c=90.)
    data = od_model.ODConditions.from_params(params)
    if case == "fit":
        x = np.linspace(-2980., 3010., 631)
        y = od_transmission(x, params, model_id=data.model_id, offset_mhz=3.)
        sample = ODFitInput(x, y, np.full_like(x, .001), 0, x.size, "synthetic")
        return lambda: fit_od_spectrum(sample, params, free=("offset_mhz",), model_id=data.model_id)
    axis = od_model.rate_model_axis(data, points=2001)
    return lambda: od_model.evaluate_od_display(data, axis)


@contextmanager
def _route(route):
    def denied(*args):
        raise PermissionError("read-only cache")

    with ExitStack() as stack:
        if route != "numpy":
            stack.enter_context(ballistic_spectrum.compiled_readout())
        if route == "axial":
            stack.enter_context(patch.object(fast, "gaussian", lambda *args: None))
        if route == "thermal":
            stack.enter_context(patch.object(fast, "deplete", lambda *args: None))
        if route == "cache_denied":
            for name in ("_gaussian", "_axial"):
                stack.enter_context(patch.object(fast, name, denied))
        yield


def _measure(case, routes, repeats, process):
    caller = _caller(case)
    reference = None
    samples = {name: [] for name in routes}
    report = {}
    for i in range(repeats + 1):
        for name in routes if i % 2 == 0 else reversed(routes):
            with _route(name):
                start = perf_counter()
                result = caller()
                elapsed = 1000*(perf_counter() - start)
            peak = getattr(process.memory_info(), "peak_wset", None) if process else None
            if not i:
                report[name] = dict(first_ms=elapsed, process_peak_bytes=peak,
                                    numba_loaded="numba" in sys.modules)
            else:
                samples[name].append(elapsed)
            actual = snapshot.capture(result)
            if reference is None:
                reference = actual
            diff = snapshot.compare(reference, actual)
            if not diff.identical:
                raise AssertionError(f"{case}/{name}/{i} disagrees with {routes[0]}\n{diff.report(5)}")
    for name, times in samples.items():
        report[name].update(warm_ms=times, median_ms=median(times), worst_ms=max(times))
    return dict(routes=report, identical_leaves=len(reference))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--first", choices=ROUTES, default="numpy")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    routes = (args.first,) + tuple(r for r in ROUTES if r != args.first)
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    config = dict(routes=routes, cases=args.cases, repeats=args.repeats)
    with start_run("bench_ballistic_readout", argv=argv, config=config, out=args.out) as run:
        with core.blas_single_thread():
            results = {case: _measure(case, routes, args.repeats, process) for case in args.cases}
        if not fast._gaussian.signatures or not fast._axial.signatures:
            raise RuntimeError("Both JIT dispatchers must be active for a timing comparison.")
        path = io.write_json(run.path("benchmark.json"), results)
    print(path)


if __name__ == "__main__":
    main()
