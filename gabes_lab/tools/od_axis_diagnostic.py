"""Compare beam-crossing representations against the production k-axis spectrum.

From the repository root run the following in fresh processes, substituting
k, E, mirror and tensor in turn for MODE. The last command replays each
disputed row with the original solver before the thermal average.

    python -B -m gabes_lab.tools.od_axis_diagnostic MODE --out runs/m3/MODE
    python -B -m gabes_lab.tools.od_axis_diagnostic controls
    python -B -m gabes_lab.tools.od_axis_diagnostic timings
    python -B -m gabes_lab.tools.od_axis_diagnostic compare --inputs runs/m3

The full k run can take tens of minutes. Use an isolated single-threaded
process. The experiment temporarily patches internal numerical routines and
clears the field-history row cache. No trial may be used as a production path.
"""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg, sparse

from gabes import beam, core, field_ballistic as fb, field_history, field_spectrum as fs, species
from gabes import magneto_multilevel, optical_bloch, polarization_tensor
from gabes.od_model import ODConditions, evaluate_od_display
from gabes.schemes.sas import SASScheme, FIELD_HISTORY_TRANSIT
from gabes_lab.blocks import io, provenance, snapshot
from gabes_lab.blocks.runner import start_run


MODES = ("k", "E", "mirror", "tensor")


@contextmanager
def k_axis_only():
    """Recreate the pre-H1 fixed-step route: every row on the k axis and the k gate.

    Since rejected-sharing-adoption-20270101 the product uses the E axis for
    eligible orientations. This study compares against the k route, so it pins it.
    """
    with patch.object(fb.FieldBallisticProbe, "_fixed_step_axis", lambda self: "k"):
        yield


def scan_case():
    scheme = SASScheme()
    params = dict(scheme.defaults(), species=species.RB85.label, line="D1", temp_c=99.,
                  constrain_doppler_temp=True, cell_mm=12.5, line_strength=1., pump_power_mw=0.,
                  probe_power_uw=100., probe_waist_mm=.53, ne_pressure_torr=0.,
                  paraffin_coated=False, od_transit_model=FIELD_HISTORY_TRANSIT,
                  od_field_x_ut=0., od_field_y_ut=0., od_field_z_ut=0.,
                  od_probe_azimuth_deg=0., od_probe_ellipticity_deg=0., scan_points=2001)
    return scheme, params


def eligible(probe, mode, *, fixed_step=True):
    """Limit the trial to a straight trajectory and a supported quantization."""
    _, _, orientation = probe._orientation()
    if mode == "k":
        return True
    if not fixed_step or orientation != "E":
        return False
    if mode == "E":
        return True
    return mode in ("mirror", "tensor") and not any(probe.field_ut)


@lru_cache(maxsize=4)
def geometry(isotope, line):
    model = optical_bloch._pi_mirror_model(isotope, line)
    unitary = optical_bloch._pi_to_z_unitary(model, optical_bloch.jones_to_circular((1., 0.)))
    # The pi-frame density has equal m on each pair of levels. The rotation
    # never connects different F manifolds, so populations alone suffice.
    i, j = np.divmod(model.dm0, len(unitary))
    assert not np.any(unitary[:, i[i != j]] * unitary[:, j[i != j]].conj())
    weights = (unitary * unitary.conj()).real.copy()
    np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=1e-14)
    return model, weights


def e_axis(self, delta):
    field, jones, axis = self._orientation()
    return field_history.operators(self.isotope.name, self.line, delta / species.MHZ,
                                   field_ut=field, jones=jones, quantization=axis,
                                   optical_hwhm_increment_rad_s=self.width - .5*self.manifold.gamma)


@lru_cache(maxsize=8)
def basis(isotope, line, mode):
    model, _ = geometry(isotope, line)
    if mode == "mirror":
        return model.u_even
    if mode != "tensor":
        raise ValueError("Expected mirror or tensor basis")
    atom = magneto_multilevel.build_multilevel_atom(isotope, line)
    f, m = np.asarray(atom.ground + atom.excited).T
    return polarization_tensor.pi_even_tensor_basis(
        f, m, np.arange(len(f)) >= model.n_ground, model.dm0).basis


def _real(projected):
    real = core.checked_real_projection(np.atleast_2d(projected))
    return np.ascontiguousarray(real.reshape(projected.shape))


class _DenseDrive(np.ndarray):
    """The fixed-step solver calls toarray on the scaled driver."""

    def toarray(self):
        return np.asarray(self)


def _dense_lu(matrix):
    # The pilot used dense factors for the two projected representations.
    factors = linalg.lu_factor(matrix.toarray(), check_finite=False)
    return SimpleNamespace(solve=partial(linalg.lu_solve, factors))


def project(ops, mode):
    """Restrict zero-field pi dynamics, checking both maps and their source."""
    u = basis(ops.isotope, ops.line, mode)
    v = u.conj().T
    if u.shape[0] != len(ops.initial):
        raise ValueError("Expected the complete equal-m sector")
    initial = _real(v @ ops.initial)
    if (np.linalg.norm(v @ u - np.eye(len(v))) > 1e-12
            or np.linalg.norm(u @ initial - ops.initial) > 1e-12 * np.linalg.norm(ops.initial)):
        raise ArithmeticError("Initial state escapes the projected subspace")

    def restrict(operator):
        # Preserve the pilot order V @ (L @ U), including sparse arithmetic.
        action = operator @ u
        block = _real(v @ action)
        if np.linalg.norm(action - u @ block) > 1e-12 * np.linalg.norm(action):
            raise ArithmeticError("Operator leaks from the projected subspace")
        return block

    # Ask the original stages for all reduced coordinates. The observer
    # restores the physical diagonal before testing either axis.
    rows = _real(u[ops.population_rows])
    reduced = replace(ops, base=sparse.csc_matrix(restrict(ops.base)),
                      driver=restrict(ops.driver).view(_DenseDrive), initial=initial,
                      trace=_real(ops.trace @ u),
                      excited_population=_real(ops.excited_population @ u),
                      population_rows=np.arange(len(initial)))
    return reduced, rows


class _IllConditioned(ArithmeticError):
    """A reduced eigenbasis failed the production reciprocal-condition gate."""


class Audit:
    """Monitor both SDIRK stages and the accepted time grid for every row."""

    def __init__(self, mode, *, retain=False):
        self.stages = [] if retain else None
        self.setup = 0.
        self.mode = mode
        self.rows = []
        self.attempts = []
        self.arrays = {}
        self.rest_row = fs._rest_row
        self.fixed = fb._fixed_steps
        self.check = fb._check
        self.excess = fs._maxwell_excess
        self.last = -1

    def record_check(self, populations, trace):
        event = self.attempts[-1]
        ix = event["checks"] % 2
        event["checks"] += 1
        event["minimum"][ix] = min(event["minimum"][ix], float(populations.min()))
        event["trace"][ix] = max(event["trace"][ix], float(np.max(np.abs(trace-1))))
        restored = populations if self.mode == "k" else self.weights @ populations
        if self.stages is not None:
            self.stages.append((populations, restored, trace))
        if self.mode == "k":
            self.check(populations, trace)
            return
        event["k_minimum"][ix] = min(event["k_minimum"][ix], float(restored.min()))
        # The axis-only experiment uses E as its acceptance gate. The two
        # reduced pilots use k. Capture disagreements for original-row replay.
        rejected = None
        for name, values in (("E", populations), ("k", restored)):
            try:
                self.check(values, trace)
            except ArithmeticError as exc:
                event.setdefault(name + "_rejection", event["checks"])
                if name == ("E" if self.mode == "E" else "k"):
                    rejected = exc
        if rejected is not None:
            raise rejected

    def record_attempt(self, ops, first, *args):
        event = dict(row=len(self.rows), nx=first.shape[1], minimum=[1., 1.], trace=[0., 0.],
                     checks=0, fallback=False)
        if self.mode != "k":
            _, self.weights = geometry(ops.isotope, ops.line)
            event["k_minimum"] = [1., 1.]
        self.attempts.append(event)
        try:
            if self.mode in ("mirror", "tensor"):
                start = perf_counter()
                reduced, populations = project(ops, self.mode)
                self.setup += perf_counter() - start

                def check(coords, trace):
                    self.record_check(populations @ coords, trace)

                with patch.object(fb, "splu", _dense_lu), patch.object(fb, "_check", check):
                    out = self.fixed(reduced, first, *args)
                if out is None:
                    raise _IllConditioned("Ill-conditioned reduced stages")
            else:
                out = self.fixed(ops, first, *args)
        except ArithmeticError as exc:
            event["failure"] = str(exc)
            raise
        event["fallback"] = out is None
        return out

    @contextmanager
    def observe(self):
        # Scope the trial to fixed-step total cross sections. Radial calls
        # and the oblique-field Schur solver must keep their own checks.
        original = fb.FieldBallisticProbe.cross_sections

        def trial(probe, *args, **kwargs):
            if (not kwargs.get("accelerated", True) or not eligible(probe, self.mode)
                    or probe._bipartite_model() is not None):
                return original(probe, *args, **kwargs)
            start_index = len(self.stages) if self.stages is not None else 0
            with ExitStack() as stack:
                if self.mode != "k":
                    stack.enter_context(patch.object(probe, "_operators", partial(e_axis, probe)))
                stack.enter_context(patch.object(fb, "_fixed_steps", self.record_attempt))
                stack.enter_context(patch.object(fb, "_check", self.record_check))
                try:
                    return original(probe, *args, **kwargs)
                except _IllConditioned:
                    event = self.attempts[-1]
            # Replay on k only after undoing both the E axis and reduced LU.
            # Let the original exception, if any, reach the mesh retry loop.
            replay = Audit("k", retain=self.stages is not None)
            start = perf_counter()
            try:
                with (patch.object(fb, "_fixed_steps", replay.record_attempt),
                      patch.object(fb, "_check", replay.record_check)):
                    return original(probe, *args, **kwargs)
            finally:
                event.update(fallback=True, k_replay_s=perf_counter()-start)
                self.attempts.extend(dict(e, row=event["row"], replay="k") for e in replay.attempts)
                if self.stages is not None:
                    self.stages[start_index:] = replay.stages

        with k_axis_only(), patch.object(fb.FieldBallisticProbe, "cross_sections", trial):
            yield

    def record_row(self, *args):
        if len(self.rows) >= self.total:
            return self.rest_row(*args)
        start = perf_counter()
        values, mesh = self.rest_row(*args)
        self.rows.append((mesh.nx, values, perf_counter()-start))
        return values, mesh

    def record_excess(self, scan, weak, nodes, weights, rest, sigma, **kwargs):
        self.arrays.update(nodes=nodes, weights=weights, rest=rest, sigma=sigma, weak=weak)
        return self.excess(scan, weak, nodes, weights, rest, sigma, **kwargs)

    def progress(self, status):
        _, ix, self.total = status
        if ix > self.last and (ix % 8 == 0 or ix == self.total):
            print(ix, self.total, round(perf_counter()-self.start, 3), len(self.attempts), flush=True)
            self.last = ix
        return True


def full_scan(mode, run, *, case=None):
    s, p = scan_case() if case is None else case
    c = ODConditions.from_params(p)
    params = {k: p[k] for k in s.solve_param_keys(p)}
    audit = Audit(mode)
    timings = []
    fs._rest_row.cache_clear()
    with (audit.observe(), fs.field_progress(audit.progress),
          patch.object(fs, "_rest_row", audit.record_row),
          patch.object(fs, "_maxwell_excess", audit.record_excess)):
        audit.start = perf_counter()
        for i in range(6):
            start = perf_counter()
            raw = s.compute(params)
            timings.append(perf_counter()-start)
            if i == 0:
                original = raw
                view = s.headless_observables(raw, p)
            else:
                np.testing.assert_array_equal(raw["ballistic_depth"], original["ballistic_depth"])
        y = evaluate_od_display(c, raw["scan"])
        np.testing.assert_array_equal(y.optical_depth, raw["ballistic_depth"])
    cache = audit.rest_row.cache_info()._asdict()
    fs._rest_row.cache_clear()
    nx, values, times = zip(*audit.rows)
    assert len(nx) == audit.total and len(y.transmission) == 2001
    np.savez(run.path("spectrum.npz"), nx=nx, cross_sections=np.array(values).T, cost_s=times,
             scan=raw["scan"], offsets_hz=y.offsets_hz, transmission=y.transmission, od0=y.od0,
             optical_depth=y.optical_depth, **audit.arrays)
    io.write_json(run.path("attempts.json"), audit.attempts)
    summary = dict(mode=mode, timings=timings, conditions=c.recorded_conditions(),
                   diagnostics=y.diagnostics, retries=int(np.sum(np.array(nx) > min(nx))),
                   cache=cache, peak_bytes=peak_bytes(), projection_s=audit.setup)
    io.write_json(run.path("summary.json"), summary, default=lambda val: val.item())
    np.savez(run.path("view.npz"), **snapshot.capture(dict(raw=original, view=view)))


def difference(actual, reference):
    """Measure on the original axis, checking reference zeros separately."""
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Finite arrays of equal shape required")
    delta = np.abs(a-b)
    nz = b != 0
    return dict(identical=a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                absolute=float(np.max(delta, initial=0.)),
                relative=float(np.max(delta[nz]/np.abs(b[nz]), initial=0.)),
                zeros=int(np.count_nonzero((a != 0) != nz)),
                above=int(np.count_nonzero(delta > 1e-12 * np.abs(b))))


def _trial(probe, mode, frequency, peak, waist, grid, *, retain=False):
    audit = Audit(mode, retain=retain)
    with audit.observe():
        values = probe.cross_sections([frequency], peak, waist, grid=grid)
    return values[:, 0], audit


def _photon_sum(probe, frequency, intensity, waist, grid):
    """Independent direct integrator counts emissions plus remaining excitation."""
    from gabes.ballistic_pumping import _geometry

    impact, *_ = _geometry(grid, ())
    *_, scales, flux = probe._geometry._measure(grid, waist)
    ops = probe._operators(frequency)
    total = 0.
    for i, b in enumerate(impact):
        for j, scale in enumerate(scales):
            ray = field_history.crossing(ops, intensity, waist, waist / scale,
                                         impact_over_waist=b, steps=grid.nx,
                                         half_span_waist=grid.xcut)
            total += flux[i, j] * ray["photons"]
    return total * probe.photon_energy_j / (0.5*np.pi*waist**2 * intensity)


def _case(isotope, line, mhz, grid, *, field=(0., 0., 0.), jones=(1., 0.),
          high=False, photons=False):
    """Compare fixed-path batches, the restored populations and both stage traces."""
    probe = fb.FieldBallisticProbe(isotope, line, 372.15, field_ut=field, jones=jones)
    waist, frequency = .00053, mhz * species.MHZ
    powers = [0., 1., 10., 100.] + ([500.] if high else [])
    peak = np.array([beam.peak_intensity(p * 1e-6, waist) for p in powers])
    data = dict(isotope=isotope, line=line, frequency_mhz=mhz, grid=vars(grid),
                field_ut=field, jones=repr(jones), powers_uw=powers, paths={})
    if photons:
        data["spontaneous_and_exit_m2"] = _photon_sum(probe, frequency, peak[1], waist, grid)
    if high:
        direct = probe.cross_sections([frequency], peak[-2:], waist, grid=grid, accelerated=False)
        data["direct_k_m2"] = direct[:, 0].tolist()
    for mode in MODES:
        if not eligible(probe, mode):
            data["paths"][mode] = "excluded"
            continue
        result = data["paths"][mode] = {}
        try:
            values, audit = _trial(probe, mode, frequency, peak, waist, grid, retain=True)
            result.update(values_m2=values.tolist(), attempts=audit.attempts)
            _, restored, trace = (np.stack(group) for group in zip(*audit.stages))
            if mode == "k":
                original, states, traces = values, restored, trace
            result.update(vs_k=difference(values, original),
                          population_abs=[float(np.max(abs(restored[i::2]-states[i::2])))
                                          for i in range(2)],
                          trace_abs=[float(np.max(abs(trace[i::2]-traces[i::2])))
                                     for i in range(2)])
            split = [_trial(probe, mode, frequency, batch, waist, grid)[0]
                     for batch in (peak[:2], peak[2:])]
            result["split"] = difference(np.concatenate(split), values)
            if high:
                result["vs_direct"] = difference(values[-2:], direct[:, 0])
        except ArithmeticError as exc:
            if mode == "k":
                raise
            result["rejection"] = str(exc)
    return data


def _cancel(mode):
    """Check cancellation from within an in-flight row, including guard cleanup."""
    from concurrent.futures import CancelledError

    _, params = scan_case()
    conditions = ODConditions.from_params(params)
    audit = Audit(mode)
    progress = []

    def cancel(status):
        progress.append(status)
        return not audit.attempts

    fs._rest_row.cache_clear()
    with audit.observe(), fs.field_progress(cancel):
        try:
            fs.evaluate_field_ballistic_spectrum(conditions, np.array([0.]))
        except CancelledError:
            assert audit.attempts and not fs._rest_row.cache_info().currsize
            return progress
        raise AssertionError("A cancelled spectrum returned a value")


def controls(run):
    checks = []
    grid = fb.TrajectoryGrid(48, 2, 2, 4, 4, 7)
    for iso in ("Rb85", "Rb87"):
        for line in ("D1", "D2"):
            checks.append(_case(iso, line, -1114.22976625 if iso == "Rb85" else -100.,
                                grid, photons=(iso, line) == ("Rb85", "D1")))
    for b in (-35., 35.):
        checks.append(_case("Rb87", "D1", -100., grid, field=(.6*b, .8*b, 0.), jones=(.6j, .8j)))
    for nx in (96, 192):
        checks.append(_case("Rb85", "D1", -1474.81076625,
                            fb.TrajectoryGrid(nx, 3, 3, 4, 4, 7), high=True))
    io.write_json(run.path("controls.json"), dict(cases=checks, cancel={m: _cancel(m) for m in MODES}))


def _spectrum_difference(candidate, original):
    report = {key: difference(candidate[key], original[key])
              for key in ("transmission", "optical_depth", "od0")}
    a, b = candidate["transmission"], original["transmission"]
    for threshold in (.5, .001):
        report[f"T>={threshold}"] = int(np.count_nonzero((a >= threshold) != (b >= threshold)))
    report["max_T_outside_gate"] = float(b[np.abs(a-b) > 1e-12*np.abs(b)].max(initial=0.))
    return report


def _replay(c, original, cases):
    """Recompute the disputed rows once with the original, uncached solver."""
    (part, _, _), = fs._rb_components(c)
    peak = beam.peak_intensity(c.probe_power_uw * 1e-6, part.waist)
    intensities = tuple(fs._intensity_nodes(peak, fs._REFERENCE))
    grid = fs._path_grid(fs._REFERENCE)
    field, jones = tuple(c.field_ut), tuple(c.probe_jones)
    replayed, costs = {}, {}
    for i in cases:
        start = perf_counter()
        with k_axis_only():
            row, mesh = fs._rest_row.__wrapped__(
                part.isotope, part.line, part.temperature, part.width, part.waist, field, jones,
                original["nodes"][i], intensities, grid)
        costs[i] = perf_counter() - start
        assert mesh.nx == original["nx"][i]
        np.testing.assert_array_equal(row, original["cross_sections"][:, i])
        replayed[i] = row, mesh
    return replayed, costs


def _reassemble(c, data, replayed):
    # Let the actual evaluator choose the mesh-matched weak subtraction,
    # Maxwell weighting, axial depletion and readout.
    def row(*args):
        _, i, _ = fs._current_row.get()
        assert data["nodes"][i] == args[-3]
        if i in replayed:
            return replayed[i]
        return data["cross_sections"][:, i], replace(args[-1], nx=int(data["nx"][i]))

    with patch.object(fs, "_rest_row", row):
        value = fs.evaluate_field_ballistic_spectrum(c, data["scan"])
    return {k: getattr(value, k) for k in ("transmission", "optical_depth", "od0")}


def compare(folder, run):
    """Compare the four independent scans, including shadow rejection masks."""
    _, params = scan_case()
    c = ODConditions.from_params(params)
    data, masks, report = {}, {}, {}
    for mode in MODES:
        source = folder / mode
        summary = io.read_json(source / "summary.json")
        assert summary["conditions"] == c.recorded_conditions() and summary["mode"] == mode
        events = io.read_json(source / "attempts.json")
        with np.load(source / "spectrum.npz") as z:
            current = data[mode] = dict(z)
        original = data["k"]
        for key in ("scan", "offsets_hz", "nodes", "weights", "sigma", "weak"):
            np.testing.assert_array_equal(current[key], original[key])
        accepted = [(e["row"], e["nx"]) for e in events if "failure" not in e]
        assert accepted == list(enumerate(current["nx"]))
        failed = np.flatnonzero(current["nx"] > fs._REFERENCE.path_nodes[0]).tolist()
        assert len(failed) == summary["retries"]
        fallback = [e for e in events if "k_replay_s" in e]
        conflicts = set(np.flatnonzero(current["nx"] != original["nx"]).tolist())
        shadow = {e["row"] for e in events if "failure" not in e
                  and ("E_rejection" in e or "k_rejection" in e)}
        masks[mode] = conflicts | shadow
        visible = snapshot.compare(snapshot.load(folder / "k" / "view.npz"),
                                   snapshot.load(source / "view.npz"))
        assert not visible.extra and not visible.missing
        report[mode] = dict(sha256=provenance.sha256_file(source / "spectrum.npz"),
                            retried=failed, retry_mismatch=sorted(conflicts),
                            condition_replays=[e["row"] for e in fallback],
                            condition_replay_s=sum(e["k_replay_s"] for e in fallback),
                            accepted_despite_other_axis=sorted(shadow),
                            changed_snapshot_keys=[k for k, _ in visible.changed],
                            cross_sections=difference(current["cross_sections"], original["cross_sections"]),
                            raw=_spectrum_difference(current, original))
    cases = sorted(set.union(*masks.values()))
    replayed, costs = _replay(c, original, cases)
    repaired = {}
    for mode in MODES:
        baseline = _reassemble(c, data[mode], {})
        for key, values in baseline.items():
            np.testing.assert_array_equal(values, data[mode][key])
        values = _reassemble(c, data[mode], {i: replayed[i] for i in masks[mode]})
        report[mode].update(replay_s=sum(costs[i] for i in masks[mode]),
                            after_replay=_spectrum_difference(values, original))
        repaired.update({mode + "_" + k: v for k, v in values.items()})
    np.savez(run.path("repaired.npz"), **repaired)
    io.write_json(run.path("comparison.json"), dict(paths=report, k_replay_s=costs))


def timings(run):
    """Alternate small fixed grids, counting a fresh k solve on either rejection."""
    probe = fb.FieldBallisticProbe("Rb85", "D1", 372.15)
    waist = .00053
    cases = [("normal", -1114.22976625, (48, 2, 2), (1., 10., 100.)),
             ("disagreement", -1475.81076625, (64, 2, 3), (500.,))]
    results = {}
    for name, delta, shape, powers in cases:
        peak = [beam.peak_intensity(power * 1e-6, waist) for power in powers]
        args = delta * species.MHZ, peak, waist, fb.TrajectoryGrid(*shape, 4, 4, 7)
        series = results[name] = {mode: [] for mode in MODES}
        for i in range(7):
            for mode in MODES if i % 2 == 0 else reversed(MODES):
                start = perf_counter()
                try:
                    values, audit = _trial(probe, mode, *args)
                    retry = any("E_rejection" in e or "k_rejection" in e for e in audit.attempts)
                except ArithmeticError:
                    if mode == "k":
                        raise
                    retry = True
                replay = perf_counter()
                if retry:
                    values, _ = _trial(probe, "k", *args)
                end = perf_counter()
                if not i and mode == "k":
                    original = values
                if retry:
                    np.testing.assert_array_equal(values, original)
                series[mode].append(dict(total_s=end-start, replay_s=end-replay if retry else 0.,
                                         vs_k=difference(values, original)))
    io.write_json(run.path("timings.json"), dict(samples=results, peak_bytes=peak_bytes()))


def peak_bytes():
    try:
        import psutil
    except ImportError:
        return None
    return getattr(psutil.Process().memory_info(), "peak_wset", None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "controls", "compare", "timings"))
    parser.add_argument("--inputs", type=Path, default=Path("runs/m3"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        raise FileExistsError(args.out)
    config = dict(vars(args), source=provenance.sha256_file(__file__))
    with start_run("m3", out=args.out, config=config) as run, core.blas_single_thread():
        if args.mode == "compare":
            compare(args.inputs, run)
        elif args.mode == "timings":
            timings(run)
        elif args.mode == "controls":
            controls(run)
        else:
            full_scan(args.mode, run)


if __name__ == "__main__":
    main()
