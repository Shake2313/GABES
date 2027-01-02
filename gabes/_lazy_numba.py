"""Load optional Numba dispatchers only when a solver requests them.

One source per kernel. Python calls use the original function, including
nested calls. Compiled calls bind the same code to Numba's prange and
dispatchers without replacing module globals shared by other requests.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, update_wrapper
import os
from threading import RLock
from types import FunctionType

from . import native

_numpy_only = ContextVar("gabes_numpy_only", default=False)
_disabled = bool(os.environ.get("GABES_DISABLE_NUMBA"))
_lock = RLock()
prange = range


def numpy_only_active():
    """Detect a reference-only request without querying the optional backend."""
    return _numpy_only.get()


@contextmanager
def numpy_only():
    """Use the existing reference paths in this request, including nested calls."""
    token = _numpy_only.set(True)
    try:
        yield
    finally:
        _numpy_only.reset(token)


@cache
def _backend():
    if not _disabled:
        try:
            import numba
            from numba.extending import register_jitable
        except ImportError:
            return None
        return numba, register_jitable
    return None


class _Availability:
    """Also honor the request context in existing direct and imported flag checks."""

    def __bool__(self):
        return not numpy_only_active() and _backend() is not None


NUMBA_AVAILABLE = _Availability()


def register_jitable(fn):
    """Leave Python helpers callable without importing Numba."""
    fn._register_jitable = True
    return fn


@cache
def _register_helper(fn):
    return _backend()[1](fn)


class _Kernel:
    def __init__(self, fn, native, options):
        update_wrapper(self, fn)
        self.py_func = fn
        self._native = native
        self._options = options
        self._dispatcher = None

    def _compiled(self):
        if self._dispatcher is None:
            # Another request may first use the same kernel concurrently.
            with _lock:
                if self._dispatcher is None:
                    self._dispatcher = self._bind()
        return self._dispatcher

    def _bind(self):
        numba, _ = _backend()
        fn = self.py_func
        scope = fn.__globals__.copy()
        for name in fn.__code__.co_names:
            value = scope.get(name)
            if isinstance(value, _Kernel):
                scope[name] = value._compiled()
            elif name == "prange" and value is prange:
                scope[name] = numba.prange
            elif isinstance(value, FunctionType) and getattr(value, "_register_jitable", False):
                scope[name] = _register_helper(value)
        bound = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        bound.__kwdefaults__ = fn.__kwdefaults__
        return numba.njit(**self._options)(bound)

    def __call__(self, *args, **kwargs):
        if not NUMBA_AVAILABLE:
            return self.py_func(*args, **kwargs)
        if self._native and not kwargs:
            library = native.library()
            if library is not None:
                try:
                    return getattr(library, self._native)(*args)
                except native.Mismatch:
                    pass
        return self._compiled()(*args, **kwargs)

    @property
    def signatures(self):
        return [] if self._dispatcher is None else self._dispatcher.signatures


def njit(*, native=None, **options):
    """Delay decoration as well as compilation until the first accelerated call.

    ``native`` names the Rust twin in ``gabes.native``. It is used when this system has
    the library; Numba remains for other systems and for arrays the twin does not take.
    """
    return lambda fn: _Kernel(fn, native, options)
