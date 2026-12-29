"""Signed Fourier block placement for one or several driving phases."""
from functools import lru_cache
from operator import index as integer_index

import numpy as np


@lru_cache(maxsize=16)
def _placements(labels, modes):
    """Cache only the lattice indices. The generators and noise vary independently."""
    positions = {label: i for i, label in enumerate(labels)}
    entries = []
    for i, h in enumerate(modes):
        for j, k in enumerate(modes):
            index = positions.get(tuple(a - b for a, b in zip(h, k, strict=True)))
            if index is not None:
                entries.append((i, j, index))
    return tuple(entries)


def harmonic_matrix(coefficients, modes, *, labels=None):
    """Place D[h-k] on the requested modes, leaving absent coefficients zero.

    A one-dimensional series without labels is centered on its DC coefficient.
    Explicit labels follow the columns of the phase coordinates. The caller
    owns any operator transpose, frequency shift and choice of output rows.
    """
    coeff = np.asarray(coefficients)
    if labels is None:
        order = len(coeff) // 2
        labels = tuple((q,) for q in range(-order, order + 1))
        modes = tuple((integer_index(h),) for h in modes)
    else:
        labels = tuple(tuple(q) for q, _ in zip(labels, coeff))
        # NumPy unsigned subtraction can wrap and poison an equal signed key.
        modes = tuple(tuple(int(x) if isinstance(x, np.integer) else x for x in h)
                      for h in modes)
    n, m = len(modes), coeff.shape[-1]
    out = np.zeros((n, m, n, m), complex)
    for i, j, index in _placements(labels, modes):
        out[i, :, j, :] = coeff[index]
    return out.reshape(n*m, n*m)
