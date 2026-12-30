"""Optional repeated readouts from certified OD tables.

The rest-frame coefficients, matrix product, interpolation and reference
trajectory solver are unchanged. Compile only on explicit request.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pickle import UnpicklingError

import numpy as np

from . import kernels


_requested = ContextVar("gabes_compiled_ballistic_readout", default=False)


@contextmanager
def compiled_readout():
    """Opt into Numba for repeated tabulated Fast OD scans or fits.

    The first eligible call may compile two loops. Ordinary single scans,
    models without a current table, and kernels.numpy_only() keep NumPy.
    The request is local to the calling context and can be nested.
    """
    token = _requested.set(True)
    try:
        yield
    finally:
        _requested.reset(token)


def requested():
    # Numba does not honor NumPy's floating-point exception callbacks. Even
    # valid far-wing detunings can underflow in the Gaussian or the tail.
    if not _requested.get():
        return False
    policy = np.geterr()
    return policy["under"] == "ignore" and all(v in ("warn", "ignore") for v in policy.values())


def _run(kernel, *args):
    if not requested() or not kernels.available():
        return None
    from numba import config
    if config.DISABLE_JIT:
        return None
    try:
        return kernel(*args)
    except (OSError, EOFError, UnpicklingError):
        # The cache is read-only or an interrupted write left a partial entry.
        pass
    except RuntimeError as error:
        if "cannot cache function" not in str(error) or "no locator" not in str(error):
            raise
    # Don't compile again at every frequency block or fit iteration.
    _requested.set(False)
    return None


def _vectors(*arrays):
    return all(isinstance(a, np.ndarray) and a.ndim == 1 and a.size
               and a.dtype == np.float64 and a.flags.c_contiguous
               and np.isfinite(a).all() for a in arrays)


@kernels.njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _gaussian(scan, nodes, weights, sigma, norm, weights_first):
    result = np.empty((len(scan), len(nodes)))
    for i in range(len(scan)):
        for j in range(len(nodes)):
            z = (scan[i] - nodes[j])/sigma
            g = np.exp(-.5*(z**2))
            result[i, j] = (g if weights_first else g/norm)*weights[j]
    return result


def gaussian(scan, nodes, weights, sigma, norm, weights_first):
    """Return None for a NumPy replay on unsupported inputs or cache failure."""
    if not (_vectors(scan, nodes, weights) and len(nodes) == len(weights)
            and np.isfinite(norm) and norm > 0 and np.isfinite(sigma) and sigma > 0):
        return None
    return _run(_gaussian, scan, nodes, weights, sigma, norm, weights_first)


@kernels.njit(cache=True, fastmath=False, nogil=True, error_model="numpy")
def _axial(weak, nodes, table, peak, column, first_high):
    # Use the same piecewise logarithmic law as _deplete. Frequencies
    # whose remaining column has reached zero no longer need any work.
    count = np.searchsorted(nodes, peak)
    od = np.zeros_like(weak)
    remaining = np.full(len(weak), column)
    current = peak
    for i in range(count - 1, -1, -1):
        bottom = nodes[i]
        span = np.log(current/bottom)
        active = 0
        for j in range(len(weak)):
            if remaining[j] == 0.:
                continue
            high = first_high[j] if i == count - 1 else table[i+1, j]
            relative = (table[i, j] - high)/high
            ratio = np.log1p(relative)/relative if relative else 1.
            used = min((span/high)*ratio, remaining[j])
            x = relative*high/span*used
            od[j] += high*used*(np.expm1(x)/x if x else 1.)
            remaining[j] = max(0., remaining[j] - used)
            active += remaining[j] > 0.
        if not active:
            return od
        current = bottom
    for j in range(len(weak)):
        difference = (table[0, j]/weak[j] - 1.)*min(1., peak/nodes[0])
        if difference <= -1.:
            raise ArithmeticError("Distributed-transit low-intensity extrapolation failed.")
        depth = remaining[j]*weak[j]
        od[j] += depth + np.log1p(difference*(-np.expm1(-depth)))
    return od


def deplete(weak, nodes, table, peak, column, at_peak):
    """Require positive ordered input and a bracket for every indexed row."""
    if not (_vectors(weak, nodes) and np.all(weak > 0.) and nodes[0] > 0.
            and np.all(np.diff(nodes) > 0.) and 0. <= peak <= nodes[-1]
            and isinstance(column, (float, np.float64)) and np.isfinite(column) and column > 0.
            and isinstance(table, np.ndarray) and table.dtype == np.float64
            and table.shape == (len(nodes), len(weak)) and table.flags.c_contiguous
            and np.isfinite(table).all() and np.all(table > 0.)):
        return None
    high = at_peak(peak, nodes, table) if peak > nodes[0] else table[0]
    result = _run(_axial, weak, nodes, table, float(peak), column, high)
    return result if result is not None and np.isfinite(result).all() else None
