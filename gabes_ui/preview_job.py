"""Transient, session-owned preview requests. Never seed the precision caches."""
from threading import Event, RLock

from gabes.preview import VERSION
from .spectral_sweep import RowSweep, digest


def identity(scheme, params, readout_version):
    # No rounding. A changed model or display version invalidates both levels.
    return digest([VERSION, scheme.name, scheme.cache_version, readout_version, params])


class PreviewSession:
    """Reuse completed previews and the latest native response within one session."""

    def __init__(self):
        self.runner = RowSweep(max_entries=4, cache_native=False)
        self.key = None
        self.confirmed = None
        self.cancelled = Event()
        self._native = None
        self._lock = RLock()

    def cancel(self):
        with self._lock:
            self.cancelled.set()
            self.runner.cancel()
            self.key = self.confirmed = None
            self._native = None

    def select(self, key):
        with self._lock:
            if key != self.key:
                if self.key is not None:
                    previous = self.runner.solution(self.key, 0)
                    if previous is not None:
                        self._native = previous[0]
                self.cancelled.set()
                self.runner.cancel()
                self.cancelled = Event()
                self.confirmed = None
                self.key = key
            return self.cancelled

    def edit(self, token):
        with self._lock:
            if token is self.cancelled:
                self.confirmed = None

    def confirm(self, token):
        with self._lock:
            if token is self.cancelled:
                self.cancelled.set()
                self.runner.cancel()
                self.cancelled = Event()
                self.confirmed = self.key

    def start(self, scheme, params, readout_version, token, *, delay=0.18):
        p = dict(params)
        key = identity(scheme, p, readout_version)
        with self._lock:
            # An older rerun can reach this point after a newer selection,
            # including A -> B -> A. Never queue the wrong inputs under a new key.
            if token is not self.cancelled or token.is_set() or self.key != key or self.confirmed:
                return None
            snapshot = self.runner.snapshot()
            if snapshot and snapshot["request"] == key and snapshot["status"] != "cancelled":
                return snapshot
            prior = self._native

            def evaluate(_):
                response = {}

                def resolve(inputs, solver):
                    solve_key = identity(scheme, inputs, readout_version)
                    raw = prior[1] if prior is not None and prior[0] == solve_key else solver(inputs)
                    response["_native_raw"] = (solve_key, raw)
                    return raw

                response["preview"] = scheme.preview(p, cancel=token, resolve=resolve)
                return response

            self.runner.start(key, [0], evaluate, request=key, delay=delay)
            return self.runner.snapshot()
