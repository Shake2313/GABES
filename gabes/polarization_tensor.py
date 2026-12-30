"""Polarization moments for an axial pi pump in zero magnetic field."""
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np

from .angular import clebsch_gordan


@dataclass(frozen=True, slots=True, eq=False)
class PiEvenTensorBasis:
    """Hermitian synthesis columns, their ranks K and the analytic trace row."""

    basis: np.ndarray
    ranks: np.ndarray
    trace: np.ndarray


def pi_even_tensor_basis(level_F, level_m, excited, sector):
    """Real coordinates on the signed-mirror-even, Q=0 Hermitian subspace.

    Each (excited, F) labels one complete integer-F manifold. The sector
    gives all row-major operator indices with equal m on the two levels,
    in the desired row order. Columns are sorted by K, then by manifold
    pair a <= b in (excited, F) order. Both ordered coherences are retained
    as the Hermitian sum and i times the difference with the adjoint.

    For a state in this subspace x = basis.conj().T @ rho.ravel()[sector]
    is real and basis @ x recovers the sector. Callers must check that their
    dynamics preserve the subspace. In particular this is not a basis for
    the transverse weak fields at Q = +/-1.
    """
    fs, ms, mask, indices = map(np.asarray, (level_F, level_m, excited, sector))
    if (fs.ndim != 1 or not fs.size or ms.shape != fs.shape or mask.shape != fs.shape
            or mask.dtype.kind != "b"):
        raise ValueError("Expected 1D F, m and boolean excited arrays of equal length")
    for a in (fs, ms):
        if a.dtype.kind in "iu":
            continue
        if a.dtype.kind != "f" or not np.isfinite(a).all() or np.any(a != np.trunc(a)):
            raise ValueError("F and m must be finite integers")
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("Expected a 1D sector of integer indices")

    # Only immutable bytes are cached. Fresh array headers isolate changes
    # to shape and dtype as well as preventing writes to shared buffers.
    columns, ranks, trace = _pi_even_tensors(
        tuple(map(int, fs)), tuple(map(int, ms)), tuple(mask.tolist()), tuple(indices.tolist()))
    return PiEvenTensorBasis(
        np.frombuffer(columns, complex).reshape(indices.size, -1),
        np.frombuffer(ranks, np.intp), np.frombuffer(trace, float))


@lru_cache(maxsize=8)
def _pi_even_tensors(fs, ms, excited, sector):
    n = len(fs)
    level = {(e, f, m): i for i, (e, f, m) in enumerate(zip(excited, fs, ms))}
    manifolds = sorted(set(zip(excited, fs)))
    if (len(level) != n or any(abs(m) > f for f, m in zip(fs, ms))
            or sum(2*f + 1 for _, f in manifolds) != n):
        raise ValueError("Each (excited, F) must contain every m from -F to F exactly once")
    indices = np.asarray(sector)
    if not np.array_equal(np.sort(indices), np.flatnonzero(np.equal.outer(ms, ms))):
        raise ValueError("Sector must contain exactly all Q=0 operator indices")

    columns, ranks, trace = [], [], []
    for k in range(2*max(fs) + 1):
        for a, (ea, fa) in enumerate(manifolds):
            for eb, fb in manifolds[a:]:
                # Reflection m -> -m with level phase (-1)^(F+e) gives
                # tensor parity (-1)^(K+ea+eb). Optical pairs retain odd K.
                if (k + ea + eb) % 2 or not abs(fa-fb) <= k <= fa+fb:
                    continue
                t = np.zeros((n, n))
                limit = min(fa, fb)
                for m in range(-limit, limit+1):
                    t[level[ea, fa, m], level[eb, fb, m]] = (
                        (-1)**(fb-m) * clebsch_gordan(fa, m, fb, -m, k, 0))
                if (ea, fa) == (eb, fb):
                    columns.append(t.ravel()[indices])
                    ranks.append(k)
                    trace.append(sqrt(2*fa+1) if k == 0 else 0.)
                else:
                    # T_ab^dagger = (-1)^(Fa-Fb) T_ba in the Q=0 convention.
                    t /= sqrt(2.)
                    columns.extend(((t+t.T).ravel()[indices], 1j*(t-t.T).ravel()[indices]))
                    ranks.extend((k, k))
                    trace.extend((0., 0.))
    basis = np.column_stack(columns).astype(complex, copy=False)
    return basis.tobytes(), np.asarray(ranks, np.intp).tobytes(), np.asarray(trace).tobytes()
