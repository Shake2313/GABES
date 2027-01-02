"""Call the compiled Rust kernels (source and rules: rust/README.md).

Each `Kernels` method takes the arguments of its Numba twin and returns the same values.
`_lazy_numba.njit(native=...)` names the twin and calls it.
"""
import ctypes
from functools import cache
import os
from pathlib import Path
import platform

import numpy as np

from . import _cpu

_KINDS = {np.dtype(np.int64): 0, np.dtype(np.float64): 1, np.dtype(np.complex128): 2}
_NONE = np.empty(0, np.int64)


class Mismatch(ValueError):
    """The arrays do not fit the Rust kernel. Nothing was read or written."""


class _View(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_size_t), ("kind", ctypes.c_int64)]


def _views(arrays):
    views = (_View*len(arrays))()
    for view, array in zip(views, arrays):
        if array.dtype not in _KINDS:
            raise Mismatch(f"no native kernel takes {array.dtype}")
        view.data, view.len, view.kind = array.ctypes.data, array.size, _KINDS[array.dtype]
    return views


def _array(value):
    """C order. An absent plan is empty; a scalar is an array of one."""
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if value is None:
        return _NONE
    return np.array([value], dtype=np.int64 if isinstance(value, (int, np.integer)) else float)


class Kernels:
    def __init__(self, path, threads):
        self._library = ctypes.CDLL(str(path))
        self.threads = threads

    def _run(self, name, inputs, outputs):
        """Run without the GIL. Wrong counts, kinds or lengths raise and read nothing."""
        inputs = [_array(x) for x in inputs]
        status = getattr(self._library, name)(
            _views(inputs), ctypes.c_size_t(len(inputs)), _views(outputs), ctypes.c_size_t(len(outputs)),
            ctypes.c_size_t(self.threads))
        if status == 1:
            raise Mismatch("the arrays do not match the native kernel")
        if status:
            raise RuntimeError("native kernel panicked")
        return outputs

    def solve_tridiag_sweep(self, *args):
        *inputs, want_raw = args
        count, velocities = len(inputs[-1]), len(inputs[-2])
        return self._run("gabes_zeeman_tridiagonal_sweep", inputs, (
            np.empty((count, 2, 2), complex),
            np.empty((count if want_raw else 0, velocities, 2, 2), complex), np.empty(count)))

    def floquet_chi_grid_hermitian(self, *args):
        shape = len(args[4]), len(args[5])
        *head, levels, harmonics = args
        if harmonics < 1:
            raise ValueError("n_f must be at least 1")
        return self._run("gabes_floquet_grid", (*head[:6], *map(float, head[6:8]), *head[8:], levels, harmonics),
                         (np.empty(shape, complex), np.empty(shape, complex), np.empty((shape[0], 3), np.int64)))

    def pole_schur_rows(self, *args):
        rows, r, q = len(args[13]), len(args[10]), len(args[11])
        *values, status = self._run("gabes_pole_schur", args, (
            np.empty((rows, r, r)), np.empty((rows, r)), np.empty((rows, q), complex),
            np.empty((rows, q, r), complex), np.empty(rows, np.int64)))
        return *values, _failures(status)

    def pole_residue_rows(self, vectors, g, weff):
        residues, status = self._run("gabes_pole_residues", (vectors.astype(complex, copy=False),
                                     g.astype(complex, copy=False), weff),
                                     (np.empty(weff.shape, complex), np.empty(len(g), np.int64)))
        return residues, _failures(status)

    def pole_discrete_mean(self, poles, residues, constant, nodes, weights):
        poles, residues, constant = (np.ascontiguousarray(x, complex) for x in (poles, residues, constant))
        mean, = self._run("gabes_pole_mean", (poles, residues, constant, nodes, weights, constant.shape[1]),
                          (np.empty(constant.shape, complex),))
        return mean

    def solve_mirror_pump_eliminated(self, *args):
        count = len(args[8])
        states, bad = self._run("gabes_zeeman_pump", args, (
            np.empty((count, len(args[6]) + len(args[7]))), np.empty(count, np.int64)))
        return states, bad.astype(np.int8)

    def depletion_propagation_rows(self, M, lengths, profiles, budget, area_ratio, dynamic, clamp):
        n = len(M)
        probe, conjugate, clipped = self._run(
            "gabes_depletion", (M, lengths, profiles, budget, area_ratio, dynamic.astype(np.int64), float(clamp)),
            (np.empty(n), np.empty(n), np.empty(n, np.int64)))
        return probe, conjugate, clipped.astype(bool)

    def infer_batch(self, probe, conjugate, common):
        values, done = self._run("gabes_infer_gains", (probe, conjugate, float(common)),
                                 (np.empty((4, len(probe))), np.empty(1, np.int64)))
        return values, bool(done[0])


def _failures(status):
    """Row failures in the (status, j, harmonic) form that `kernels._check_lu_batch` reads."""
    table = np.zeros((len(status), 3), np.int64)
    table[:, 0] = status
    return table


def library_path():
    """The library for this system, or the one in GABES_NATIVE_LIB ("off" for none)."""
    chosen = os.environ.get("GABES_NATIVE_LIB")
    if chosen:
        return None if chosen == "off" else Path(chosen)
    machine = {"amd64": "x86_64"}.get(platform.machine().lower(), platform.machine().lower())
    name = f"{platform.system().lower()}-{machine}"
    path = Path(__file__).parent/"native_lib"/(name + (".dll" if os.name == "nt" else ".so"))
    return path if path.is_file() else None


@cache
def library():
    """Loaded kernels, or None where there is no library or it cannot be loaded."""
    path = library_path()
    try:
        return None if path is None else Kernels(path, _cpu.threads())
    except (OSError, AttributeError):
        return None
