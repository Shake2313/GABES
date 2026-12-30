"""Exact reuse of time-resolved optical histories, including mesh retries."""
from concurrent.futures import CancelledError
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from gabes import _field_table as tables, field_spectrum as fs
from gabes.ballistic_spectrum import _Resolution
from gabes.od_model import ODConditions, FIELD_HISTORY_REFERENCE


def _conditions():
    return ODConditions("Rb (natural)", "D2", 83.25, 18.25, FIELD_HISTORY_REFERENCE,
                        rb_composition="Custom", rb85_fraction=.375, probe_waist_mm=.73,
                        probe_power_uw=7.3)


def _solve(c, axis=(1., -3., 4., 0.)):
    return fs.evaluate_field_ballistic_spectrum(
        c, np.asarray(axis)*2*np.pi*1.e9, _resolution=_Resolution(path_nodes=(96, 2, 1)))


def _same(first, second):
    for key in ("transmission", "optical_depth", "od0"):
        left, right = getattr(first, key), getattr(second, key)
        assert left.tobytes() == right.tobytes()
        assert not left.flags.writeable and not right.flags.writeable
    assert first.diagnostics == second.diagnostics


@pytest.fixture
def short_panels(monkeypatch):
    # Keep two actual rest-frequency nodes. These are cache tests, not a
    # reduced quadrature for use in product spectra.
    original = fs._field_panels

    def panels(*args):
        nodes, weights = original(*args)
        return nodes[:2], weights[:2]

    monkeypatch.setattr(fs, "_field_panels", panels)
    fs._rest_row.cache_clear()
    fs._grid_weak.cache_clear()
    yield
    fs._rest_row.cache_clear()
    fs._grid_weak.cache_clear()


@pytest.mark.parametrize("line", ["D1", "D2"])
def test_cached_rest_frames_preserve_reintegration_and_propagation(short_panels, tmp_path, line):
    c = replace(_conditions(), line=line)
    changed = replace(c, rb85_fraction=.62, cell_mm=81., probe_power_uw=7.31)
    with fs.field_table_cache(tmp_path) as cache:
        raw = _solve(c)
        assert cache.misses == cache.writes == 2
    fs._rest_row.cache_clear()
    with fs.field_table_cache(tmp_path, read_only=True) as replay:
        _same(raw, _solve(c))
        alternate = _solve(changed, (-2., 1., 0.))
        pure = _solve(replace(c, rb85_fraction=1.))
        assert replay.hits == 5 and replay.misses == 0
        assert not fs._rest_row.cache_info().currsize
    _same(alternate, _solve(changed, (-2., 1., 0.)))
    _same(pure, _solve(replace(c, rb85_fraction=1.)))
    with fs.field_table_cache(tmp_path, read_only=True) as cache:
        _solve(replace(c, probe_power_uw=.7))
        assert cache.misses == 2 and not cache.hits and not cache.writes


def test_cancelled_or_stale_tables_do_not_replace_good_solves(short_panels, tmp_path, monkeypatch):
    c = replace(_conditions(), rb85_fraction=0., line="D1")
    with fs.field_table_cache(tmp_path) as status:
        with fs.field_progress(lambda stage: stage[1] < stage[2]), pytest.raises(CancelledError):
            _solve(c)
        assert not status.writes
        original = _solve(c)
        assert status.writes == 1
        with fs.field_progress(lambda stage: stage[1] < 1), pytest.raises(CancelledError):
            _solve(c)
        assert status.hits == 1
        file, = tmp_path.glob("*.odflight")
        data = file.read_bytes()
        for damaged in (data[:-1], data + b"!", bytes(32) + data[32:]):
            file.write_bytes(damaged)
            _same(original, _solve(c))
            assert file.read_bytes() == damaged and str(file.resolve()) in status.reason
        assert status.invalid == 3 and status.writes == 1
        with fs.field_table_cache(tmp_path, read_only=True) as other:
            monkeypatch.setattr(tables, "_engine", lambda: b"new engine")
            _same(original, _solve(c))
            assert other.misses == 1 and not other.hits and not other.invalid

        def unavailable():
            raise FileNotFoundError()

        monkeypatch.setattr(tables, "_engine", unavailable)
        _same(original, _solve(c))
        assert status.bypassed == 1 and status.reason == "FileNotFoundError"


def test_key_and_retry_ledger_are_exact(tmp_path):
    c = _conditions()
    part = fs._rb_components(c)[0][0]
    grid = fs._path_grid(_Resolution())
    args = dict(part=part, field=c.field_ut, jones=c.probe_jones, grid=grid,
                nodes=(1., 2.), weights=(3., 4.), intensities=(1., 5.), policy="k")
    assert tables.entry(**args) is None
    with fs.field_table_cache(tmp_path) as cache:
        entry = tables.entry(**args)
        for name in ("temperature", "waist", "width"):
            new = replace(part, **{name: np.nextafter(getattr(part, name), np.inf)})
            assert tables.entry(**dict(args, part=new)).key != entry.key
        for name in ("nx", "nb", "nv", "xcut", "bcut", "vcut"):
            new = replace(grid, **{name: getattr(grid, name)*2})
            assert tables.entry(**dict(args, grid=new)).key != entry.key
        for key in ("nodes", "weights", "intensities"):
            assert tables.entry(**dict(args, **{key: (2., 1.)})).key != entry.key
        for changes in (dict(field=(1.e-15, 0, 0)), dict(jones=(1j, 0)), dict(policy="checked-E")):
            assert tables.entry(**dict(args, **changes)) is None
        assert cache.bypassed == 3

        entry.save(np.ones((2, 2)), [grid.nx, 2*grid.nx])
        rest, steps = entry.load()
        assert not rest.flags.writeable and not steps.flags.writeable
        np.testing.assert_array_equal(steps, [grid.nx, 2*grid.nx])
        for bad, value in ((3*grid.nx, 1.), (grid.nx, np.nan)):
            payload = np.array([bad, grid.nx], "<u4").tobytes() + np.full((2, 2), value, "<f8").tobytes()
            entry.path.write_bytes(sha256(entry.key + payload).digest() + payload)
            assert entry.load() is None
        assert cache.invalid == 2


def test_engine_binds_the_reservoir_array_contract(monkeypatch):
    read = tables.Path.read_bytes

    def changed(path):
        data = read(path)
        if path.parts[-2:] == ("quantum", "contracts.py"):
            return data + b"\n# different reservoir conversion"
        return data

    original = tables._engine()
    try:
        monkeypatch.setattr(tables.Path, "read_bytes", changed)
        tables._engine.cache_clear()
        assert tables._engine() != original
    finally:
        tables._engine.cache_clear()


def test_flight_modules_are_in_the_engine_signature(short_panels):
    import sys

    c = replace(_conditions(), rb85_fraction=0., line="D1")
    (part, _, _), = fs._rb_components(c)
    resolution = _Resolution(path_nodes=(96, 2, 1))
    fs._atom.cache_clear()
    field, jones = c.field_ut, c.probe_jones
    seen = set()

    def trace(frame, event, arg):
        if event == "call":
            name = frame.f_globals.get("__name__", "")
            if name.startswith("gabes."):
                module = name[6:].replace(".", "/")
                seen.add(module + "/__init__" if "__path__" in frame.f_globals else module)

    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        fs._isotope_table(part, np.array([0.]), (1., 3.), field, jones, resolution)
    finally:
        sys.setprofile(previous)
    assert {"field_history", "field_ballistic", "field_weak"} <= seen
    assert seen <= set(tables._MODULES)


def test_interrupted_or_competing_writer_cannot_publish_partial_table(tmp_path, monkeypatch):
    path = tmp_path / "entry.odflight"
    original = tables.NamedTemporaryFile

    def failing(*args, **kwargs):
        stream = original(*args, **kwargs)
        write = stream.write

        def partial(data):
            write(data[:2])
            assert not path.exists()
            raise OSError("write interrupted")

        stream.write = partial
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(tables, "NamedTemporaryFile", failing)
        with pytest.raises(OSError, match="interrupted"):
            tables._publish(path, b"payload")
    assert not list(tmp_path.iterdir())
    tables._publish(path, b"first")
    with pytest.raises(FileExistsError):
        tables._publish(path, b"other")
    assert path.read_bytes() == b"first" and list(tmp_path.iterdir()) == [path]
