"""Check numerical source lists against real calls, including imported aliases."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

from gabes import _magnetic_symmetry, single_beam_profile as beam
from gabes_lab.blocks.paths import REPO_ROOT
from gabes_lab.pipelines import beam_self_action as legacy, rb_spectrum_validation as rb
from gabes_lab.tools import benchmark_psr_propagation as propagated, benchmark_psr_thermal as thermal
from gabes_ui.sabes import beam_profiler


@contextmanager
def _covered_by(sources):
    # Line constants are read at import, before any of the numerical calls.
    modules = {"gabes.line_data"}

    def record(frame, event, arg):
        if event == "call" and frame.f_code.co_name != "<module>":
            name = frame.f_globals.get("__name__", "")
            if name.startswith("gabes."):
                modules.add(name)

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        yield
    finally:
        sys.setprofile(previous)
    paths = {Path(sys.modules[m].__file__).resolve().relative_to(REPO_ROOT).as_posix()
             for m in modules}
    assert paths <= set(sources), sorted(paths - set(sources))


def test_profiler_tracks_real_table_sources_and_invalidates_on_mirror_change(monkeypatch):
    reads = set()
    original = Path.read_bytes
    mirror = Path(_magnetic_symmetry.__file__).resolve()

    changed = False

    def read(path):
        reads.add(path.resolve().relative_to(REPO_ROOT).as_posix())
        return original(path) + (b"\n# change" if changed and path.resolve() == mirror else b"")

    with monkeypatch.context() as ctx:
        ctx.setattr(Path, "read_bytes", read)
        version = beam_profiler.cache_version()
        assert version == beam_profiler.cache_version()
        changed = True
        assert version != beam_profiler.cache_version()
    with _covered_by(reads):
        freq = beam.RbOpticalFrequency.from_detuning("Rb87", "D1", 1.5e9,
                                                     reference="upper_ground_centroid")
        settings = beam.AtomicSettings(freq, rb85_fraction=0., temp_c=100.,
                                       velocity_order=2, cutoff_sigma=4.)
        table = beam.build_response_table(settings, 100., cell_length_m=.01,
                                          initial_nodes=3, max_nodes=3)
        assert table["checks"]["evaluated_response_points"] > 0


def test_self_action_and_spectrum_record_their_respective_atomic_solvers():
    args = legacy.parse_args([])
    args.velocity_order = 2
    with _covered_by(legacy.SOURCES):
        sample = legacy.solve_rb87_d1_mean(args.detuning_mhz, 100., **legacy.atomic_config(args))
        assert np.isfinite(sample["chi"])
    with _covered_by(rb.SOURCES):
        sample = rb.solve_rb_mean(rb.RbOpticalFrequency("D1", 1.5e9), 100.,
                                  rb85_fraction=.5, temp_c=100., ground_relaxation_hz=1e5,
                                  density_m3=1e16, velocity_order=2, cutoff_sigma=4.)
        assert np.isfinite(sample["chi"])


def test_psr_benchmarks_cover_thermal_and_propagated_readouts():
    rf = np.array([-4e5, 4e5])
    with _covered_by(thermal._SOURCES):
        q = thermal.solve_psr_thermal(400., rf, intensity_mw_cm2=12.5, temp_c=70.,
                                      ground_relaxation_hz=1e5, density_m3=1e16,
                                      velocity_order=2, max_order=2, method="optimized",
                                      reference=True)
        assert np.isfinite(thermal._readout(q, .025, .9025)["minimum_db"]).all()
    with _covered_by(propagated._SOURCES):
        path = propagated.solve_psr_propagation(
            -900., rf, .001, intensity_mw_cm2=.1, temp_c=70., ground_relaxation_hz=1000.,
            density_m3=1e15, velocity_model="thermal", jones_xy=propagated.jones_from_angles(.31, .17),
            segments=1, max_segments=2, thermal_options=dict(velocity_order=2, max_order=6, rtol=.02),
            max_atomic_evaluations=10000, freeze_pump=True)
        assert "readout" in propagated._result(path)
