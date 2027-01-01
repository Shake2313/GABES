"""Optional local reuse of complete field-history rest frames.

Only the nonlinear excess and accepted step counts survive between processes.
A digest detects accidental damage. It cannot authenticate third-party files.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import os
import platform
import sys
from tempfile import NamedTemporaryFile

import numpy as np


@dataclass
class _Cache:
    directory: Path
    read_only: bool
    hits: int = 0
    misses: int = 0
    writes: int = 0
    invalid: int = 0
    bypassed: int = 0
    reason: str = ""


_current = ContextVar("field_table_cache", default=None)


@contextmanager
def field_table_cache(directory, *, read_only=False):
    """Reuse exact fixed-step (E-axis) flight tables in a trusted directory for this context.

    Zero field and x-linear polarization only. No disk I/O outside the scope.
    No eviction or replacement. A miss, unavailable source or damaged file
    leaves the ordinary solver in charge. The yielded object counts events.
    """
    cache = _Cache(Path(directory).resolve(), read_only)
    token = _current.set(cache)
    try:
        yield cache
    finally:
        _current.reset(token)


_MODULES = """
        _field_table field_spectrum field_weak field_ballistic field_history
        _arrays hyperfine magneto_coordinates magneto_optical quantum/__init__
        _field_sdirk _sdirk _structural_components ballistic_atom ballistic_pumping
        ballistic_spectrum magneto_multilevel optical_bloch quantum/reservoirs quantum/contracts
        core species atoms constants angular line_data beam zeeman psr_conventions
        linear_hyperfine doppler collisions optical_pumping kernels probe_saturation
        _ballistic_kernel _magnetic_symmetry pole_doppler
    """.split()


@lru_cache(maxsize=1)
def _engine():
    import scipy

    package = Path(__file__).parent
    version = (sys.version, np.__version__, scipy.__version__, platform.system(),
               platform.machine(), platform.processor())
    # v2: zero-field x-linear rows use the E axis and its population gate. Tables
    # written by the k route (v1) must never be read for them.
    digest = sha256(b"od_rb_field_history_v2/E/rest-v1")
    digest.update(repr(version).encode("utf-8"))
    for module in _MODULES:
        source = (package / (module + ".py")).read_bytes().replace(b"\r\n", b"\n")
        digest.update(sha256(source).digest())
    return digest.digest()


def _identity(part, field, jones, grid, nodes, weights, intensities):
    digest = sha256(_engine())
    digest.update(repr((part.isotope.name, part.line)).encode("utf-8"))
    for values in ((part.temperature, part.width, part.waist, part.sigma),
                   (grid.nx, grid.nb, grid.nv, grid.xcut, grid.bcut, grid.vcut),
                   field, np.real(jones), np.imag(jones), nodes, weights, intensities):
        payload = np.asarray(values, dtype="<f8").tobytes()
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.digest()


@dataclass(frozen=True)
class _Entry:
    cache: _Cache
    key: bytes
    nx: int
    shape: tuple

    @property
    def path(self):
        return self.cache.directory / (self.key.hex() + ".odflight")

    def load(self):
        # Dimensions come from the current solve. Never deserialize objects.
        rows, columns = self.shape
        length = 32 + columns * (4 + rows * 8)
        try:
            with self.path.open("rb") as stream:
                data = stream.read(length + 1)
        except OSError as error:
            self.cache.reason = type(error).__name__
        else:
            if len(data) == length and data[:32] == sha256(self.key + data[32:]).digest():
                steps = np.frombuffer(data, "<u4", count=columns, offset=32)
                rest = np.frombuffer(data, "<f8", offset=32 + 4 * columns).reshape(self.shape)
                if (np.isin(steps, [self.nx * 2**j for j in range(5)]).all()
                        and np.isfinite(rest).all()):
                    self.cache.hits += 1
                    return rest, steps
            self.cache.invalid += 1
            self.cache.reason = f"Invalid flight table, set aside before rebuilding: {self.path}"
        self.cache.misses += 1
        return None

    def save(self, rest, steps):
        if self.cache.read_only:
            return
        payload = np.asarray(steps, "<u4").tobytes() + np.asarray(rest, "<f8").tobytes()
        try:
            self.cache.directory.mkdir(parents=True, exist_ok=True)
            _publish(self.path, sha256(self.key + payload).digest() + payload)
        except FileExistsError:
            return
        except OSError as error:
            self.cache.reason = type(error).__name__
        else:
            self.cache.writes += 1


def _publish(path, data):
    """Publish only a closed, complete file and never overwrite a competing writer."""
    stream = NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        if os.name == "nt":
            # Windows rename fails if a writer already published this key.
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def entry(part, field, jones, grid, nodes, weights, intensities):
    cache = _current.get()
    if cache is None:
        return None
    if any(field) or tuple(jones) != (1, 0):
        cache.bypassed += 1
        cache.reason = "Requires zero field and x polarization"
        return None
    try:
        key = _identity(part, field, jones, grid, nodes, weights, intensities)
    except OSError as error:
        cache.bypassed += 1
        cache.reason = type(error).__name__
        return None
    return _Entry(cache, key, grid.nx, (len(intensities), len(nodes)))
