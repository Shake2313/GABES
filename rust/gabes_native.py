"""Call the compiled Rust kernels (rust/native). Pilot: nothing in gabes imports this yet."""
import ctypes
import os
from pathlib import Path

import numpy as np

_KINDS = {np.dtype(np.int64): 0, np.dtype(np.float64): 1, np.dtype(np.complex128): 2}


class _View(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_size_t), ("kind", ctypes.c_int64)]


def _views(arrays):
    views = (_View*len(arrays))()
    for view, array in zip(views, arrays):
        if not array.flags.c_contiguous:
            raise ValueError("native kernels need C-contiguous arrays")
        view.data, view.len, view.kind = array.ctypes.data, array.size, _KINDS[array.dtype]
    return views


def load(path=None):
    """The library at `path`, or at GABES_NATIVE_LIB."""
    return ctypes.CDLL(str(Path(path or os.environ["GABES_NATIVE_LIB"])))


def call(function, inputs, outputs, threads):
    """Run a kernel without the GIL. Wrong counts, kinds or lengths raise; they never read past an array."""
    inputs = [np.asarray(x) if isinstance(x, np.ndarray) else np.array([x], dtype=float) for x in inputs]
    status = function(_views(inputs), ctypes.c_size_t(len(inputs)),
                      _views(outputs), ctypes.c_size_t(len(outputs)), ctypes.c_size_t(threads))
    if status:
        raise ValueError("the arrays do not match the native kernel" if status == 1 else "native kernel panicked")


def tridiagonal_sweep(library, *args, threads):
    """Same arguments and results as gabes._fwm_zeeman_optical._solve_tridiag_sweep."""
    *inputs, want_raw = args
    count, velocities = len(inputs[-1]), len(inputs[-2])
    average = np.empty((count, 2, 2), complex)
    raw = np.empty((count if want_raw else 0, velocities, 2, 2), complex)
    residual = np.empty(count)
    call(library.gabes_zeeman_tridiagonal_sweep, inputs, (average, residual, raw), threads)
    return average, raw, residual
