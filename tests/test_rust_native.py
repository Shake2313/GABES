"""The Rust pilot kernel against its Numba twin. Needs a built library (rust/README.md)."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from gabes import _fwm_zeeman_optical as optical
from gabes.schemes import fwm

if not os.environ.get("GABES_NATIVE_LIB"):
    pytest.skip("GABES_NATIVE_LIB is not set", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rust"))
import gabes_native  # noqa: E402

FREQUENCIES, RAW = 30, 31


@pytest.fixture(scope="module")
def library():
    return gabes_native.load()


@pytest.fixture(scope="module")
def arguments():
    """A real call at the default condition, thinned to 21 frequencies."""
    seen, solve = [], optical._solve_tridiag_sweep
    patch = pytest.MonkeyPatch()
    patch.setattr(optical, "_solve_tridiag_sweep", lambda *a: (seen.append(a), solve(*a))[1])
    scheme = fwm.FWMScheme()
    scheme.compute(scheme.defaults())
    patch.undo()
    args = list(seen[0])
    args[FREQUENCIES] = args[FREQUENCIES][::20].copy()
    return args


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("threads", [1, 4])
def test_rust_matches_numba(library, arguments, raw, threads):
    args = [*arguments[:RAW], raw]
    for ours, numba in zip(gabes_native.tridiagonal_sweep(library, *args, threads=threads),
                           optical._solve_tridiag_sweep(*args), strict=True):
        assert ours.shape == numba.shape
        np.testing.assert_allclose(ours, numba, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(np.signbit(ours.view(float)), np.signbit(numba.view(float)))


def test_a_failed_elimination_has_residual_one(library, arguments):
    args = list(arguments)
    args[24] = args[24].copy()
    args[24][5, 3, 0] = np.nan
    assert np.all(gabes_native.tridiagonal_sweep(library, *args, threads=2)[2] == 1)


@pytest.mark.parametrize("index, change", [
    (29, lambda x: x[:-1]), (29, lambda x: x.astype(complex)), (11, lambda x: x + 1000),
    (14, lambda x: -x - 1), (24, lambda x: x[:, :, ::-1])],
    ids=["short", "kind", "index", "negative", "order"])
def test_arrays_that_do_not_fit_are_refused(library, arguments, index, change):
    args = list(arguments)
    args[index] = change(args[index])
    with pytest.raises(ValueError):
        gabes_native.tridiagonal_sweep(library, *args, threads=1)
