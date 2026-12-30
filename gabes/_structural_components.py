"""Connected components of a family of linear operators in fixed coordinates."""

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def structural_components(first, *others):
    """Return the component count and a label for each original coordinate.

    Use undirected edges so that each component is closed under both the
    operator and its transpose. Pass all coefficient matrices of an affine
    family separately. A zero at one parameter value need not persist.
    """
    return connected_components(csr_matrix(structural_support(first, *others)), directed=False)


def structural_support(first, *others):
    """Boolean union of the exact nonzero patterns. Keep sparse inputs sparse."""
    if first.ndim != 2 or first.shape[0] != first.shape[1]:
        raise ValueError("structural components require square matrices")
    support = first != 0
    for term in others:
        if term.shape != first.shape:
            raise ValueError("all coefficient matrices must have the same shape")
        # Addition of boolean arrays or sparse matrices forms the union.
        support = support + (term != 0)
    return support
