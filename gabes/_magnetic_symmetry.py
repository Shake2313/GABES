"""Signed magnetic reflection of integer-F ground and excited multiplets."""
import numpy as np


def magnetic_reflection(fs, ms, n_ground):
    """Return the partner and phase of each level under m -> -m."""
    excited = np.arange(len(fs)) >= n_ground
    levels = {(e, f, m): i for i, (e, f, m) in enumerate(zip(excited, fs, ms))}
    partner = np.array([levels[e, f, -m] for e, f, m in zip(excited, fs, ms)])
    return partner, (-1)**(fs + excited)


def even_hermitian_basis(fs, ms, n_ground, indices, *, orthonormal):
    """Real coordinates of mirror-even Hermitian operators at delta m = 0.

    The two solvers use different representatives and scales for each orbit.
    Orthonormal columns start at positive m. Unit-entry columns use the first
    member in level order and require a separate dual. Both put populations
    before the real and imaginary coordinates of each coherence.
    """
    n = len(ms)
    partner, phase = magnetic_reflection(fs, ms, n_ground)
    i, j = np.divmod(indices, n)
    mirror = np.searchsorted(indices, partner[i]*n + partner[j])
    transpose = np.searchsorted(indices, j*n + i)
    signs = phase[i]*phase[j]
    fixed = ms[i] == 0
    # At m=0 an odd coherence is its own negative, so it cannot contribute.
    keep = ms[i] >= 0 if orthonormal else np.arange(len(i)) <= mirror
    diag = np.flatnonzero(keep & (i == j))
    pairs = np.flatnonzero(keep & (i < j) & (~fixed | (signs == 1)))
    d = np.arange(len(diag))
    c = len(diag) + 2*np.arange(len(pairs))
    basis = np.zeros((len(i), len(diag) + 2*len(pairs)), complex)
    if orthonormal:
        # Scatter the two members of each orbit directly. Assigning a fixed
        # point twice is intentional. It has only one orbit member.
        basis[diag, d] = basis[mirror[diag], d] = np.where(fixed[diag], 1., 1/np.sqrt(2.))
        weights = np.where(fixed[pairs], 1/np.sqrt(2.), .5)
        for rows, scale in ((pairs, weights), (mirror[pairs], signs[pairs]*weights)):
            basis[rows, c] = basis[transpose[rows], c] = scale
            # Scalar complex signs also preserve the signed zero of -1j.
            imag = np.empty_like(scale, dtype=complex)
            imag.real = np.copysign(0., scale)
            imag.imag = scale
            basis[rows, c+1] = imag
            basis[transpose[rows], c+1] = -imag
        return basis

    basis[diag, d] = 1.
    basis[pairs, c] = basis[transpose[pairs], c] = 1.
    basis[pairs, c+1] = 1j
    basis[transpose[pairs], c+1] = -1j
    basis += signs[:, None]*basis[mirror]
    return np.asfortranarray(basis / np.max(abs(basis), axis=0))
