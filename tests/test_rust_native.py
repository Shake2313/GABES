"""The Rust kernels against their Numba twins, and how GABES loads them."""
import numpy as np
import pytest

from gabes import _fwm_zeeman_optical as optical
from gabes import fwm_experiment_noise as noise
from gabes import kernels, native
from gabes.schemes import fwm
from gabes_lab.tools import build_native

needs_library = pytest.mark.skipif(native.library() is None or not kernels.available(),
                                   reason="no native library for this system, or no Numba")

TWINS = {
    "solve_tridiag_sweep": (optical, "_solve_tridiag_sweep"),
    "solve_mirror_pump_eliminated": (optical, "solve_mirror_pump_eliminated"),
    "floquet_chi_grid_hermitian": (kernels, "_floquet_chi_grid_hermitian"),
    "pole_schur_rows": (kernels, "_pole_schur_rows"),
    "pole_residue_rows": (kernels, "_pole_residue_rows"),
    "pole_discrete_mean": (kernels, "pole_discrete_mean"),
    "depletion_propagation_rows": (kernels, "depletion_propagation_rows"),
    "infer_batch": (noise, "_infer_batch_nb"),
}
# These call exp, log, sinh or hypot, whose last bit belongs to the system library.
SYSTEM_MATH = {"depletion_propagation_rows", "infer_batch"}
FREQUENCIES, RAW = 30, 31


def loaded(threads):
    return native.Kernels(native.library_path(), threads)


def numba_twin(name):
    module, twin = TWINS[name]
    return getattr(module, twin)._compiled()


@pytest.fixture(scope="module")
def calls():
    """Real calls of both gain models, a few per kernel and array size."""
    seen = {name: {} for name in TWINS}
    patch = pytest.MonkeyPatch()
    for name, (module, twin) in TWINS.items():
        def spy(*args, _solve=getattr(module, twin), _seen=seen[name]):
            _seen.setdefault(tuple(np.shape(x) for x in args if x is not None), args)
            return _solve(*args)
        patch.setattr(module, twin, spy)
    scheme = fwm.FWMScheme()
    for model in (fwm.SEEDED_GAIN_DEFAULT, fwm.SEEDED_GAIN_LUMPED):
        # An unusual power: a default point may already be in a cache of this process.
        params = dict(scheme.defaults(), seeded_gain_model=model, pump_mw=612.5)
        scheme.headless_observables(scheme.compute(params), params)
    patch.undo()
    # One gain pair per branch of the inference: loss only, lossless, either loss, out of reach.
    gains = np.array([0.5, 2.0, 14.0, 14.0, 1.0, 1e3]), np.array([0.0, 1.0, 13.4, 12.0, 0.4, 1e5])
    for common in (1.0, 0.95):
        seen["infer_batch"][common] = (*gains, common)
    args = list(next(iter(seen["solve_tridiag_sweep"].values())))
    args[FREQUENCIES] = args[FREQUENCIES][::20].copy()
    seen["solve_tridiag_sweep"] = {raw: (*args[:RAW], raw) for raw in (False, True)}
    return {name: list(found.values()) for name, found in seen.items()}


@needs_library
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("name", TWINS)
def test_rust_matches_numba(calls, name, threads):
    rust = getattr(loaded(threads), name)
    assert calls[name]
    for args in calls[name][:6]:
        ours, numba = rust(*args), numba_twin(name)(*args)
        pairs = zip(ours, numba, strict=True) if isinstance(numba, tuple) else [(ours, numba)]
        for x, y in pairs:
            x, y = np.asarray(x), np.asarray(y)
            assert x.shape == y.shape and x.dtype == y.dtype
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=0)
            if name not in SYSTEM_MATH:
                x, y = (np.stack((v.real, v.imag)) for v in (x, y))
                np.testing.assert_array_equal(x == 0, y == 0)
                np.testing.assert_array_equal(np.signbit(x.astype(float)), np.signbit(y.astype(float)))


@needs_library
def test_failures_are_reported_like_numba(calls):
    rust = loaded(2)
    args = list(calls["solve_tridiag_sweep"][0])
    args[24] = args[24].copy()
    args[24][5, 3, 0] = np.nan
    assert np.all(rust.solve_tridiag_sweep(*args)[2] == 1)

    vectors, g, weff = (x[:3].copy() for x in calls["pole_residue_rows"][0])
    vectors[1] = 0
    vectors[2, 0, 0] = np.nan
    for solve in (rust.pole_residue_rows, numba_twin("pole_residue_rows")):
        assert solve(vectors, g, weff)[1][:, 0].tolist() == [
            kernels._LU_OK, kernels._LU_SINGULAR, kernels._LU_NONFINITE]

    args = list(calls["floquet_chi_grid_hermitian"][0])
    args[0] = args[0]*np.nan
    np.testing.assert_array_equal(rust.floquet_chi_grid_hermitian(*args)[2],
                                  numba_twin("floquet_chi_grid_hermitian")(*args)[2])


@needs_library
@pytest.mark.parametrize("index, change", [
    (29, lambda x: x[:-1]), (29, lambda x: x.astype(complex)), (11, lambda x: x + 1000),
    (14, lambda x: -x - 1), (29, lambda x: x.astype(np.float32))],
    ids=["short", "kind", "index", "negative", "single"])
def test_arrays_that_do_not_fit_are_refused(calls, index, change):
    args = list(calls["solve_tridiag_sweep"][0])
    args[index] = change(args[index])
    with pytest.raises(native.Mismatch):
        loaded(1).solve_tridiag_sweep(*args)


@needs_library
@pytest.mark.parametrize("name", TWINS)
def test_every_kernel_refuses_a_short_array(calls, name):
    """Drop the last entry of each array in turn; nothing may be read past an end."""
    rust = getattr(loaded(1), name)
    args = calls[name][0]
    for index, value in enumerate(args):
        if isinstance(value, np.ndarray) and value.ndim == 1 and value.size > 1:
            if name == "pole_schur_rows" and index == 13:
                continue        # fewer scan points are a valid call
            if (name, index) in {("solve_tridiag_sweep", FREQUENCIES), ("floquet_chi_grid_hermitian", 4),
                                 ("solve_mirror_pump_eliminated", 8)}:
                continue
            with pytest.raises((ValueError, IndexError)):
                rust(*args[:index], value[:-1].copy(), *args[index + 1:])


@needs_library
def test_strided_arrays_are_copied_into_order(calls):
    vectors, g, weff = calls["pole_residue_rows"][0]
    expected, _ = loaded(1).pole_residue_rows(vectors, g, weff)
    result, _ = loaded(1).pole_residue_rows(np.repeat(vectors, 2, axis=0)[::2], g, np.asfortranarray(weff))
    np.testing.assert_array_equal(result, expected)


@needs_library
def test_product_call_uses_rust_and_falls_back_to_numba(calls, monkeypatch):
    args, used = calls["pole_residue_rows"][0], []
    monkeypatch.setattr(native.Kernels, "pole_residue_rows",
                        lambda self, *a: used.append(1) or numba_twin("pole_residue_rows")(*a))
    expected = kernels._pole_residue_rows(*args)
    assert used

    def refuse(self, *a):
        raise native.Mismatch
    monkeypatch.setattr(native.Kernels, "pole_residue_rows", refuse)
    np.testing.assert_array_equal(kernels._pole_residue_rows(*args)[0], expected[0])

    with kernels.numpy_only():
        kernels._pole_residue_rows(*(x[:2] for x in args))
    monkeypatch.setattr(native, "library", lambda: None)
    np.testing.assert_array_equal(kernels._pole_residue_rows(*args)[0], expected[0])


def test_library_can_be_switched_off_or_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("GABES_NATIVE_LIB", "off")
    assert native.library_path() is None
    broken = tmp_path/"broken.dll"
    broken.write_bytes(b"not a library")
    monkeypatch.setenv("GABES_NATIVE_LIB", str(broken))
    assert native.library.__wrapped__() is None
    monkeypatch.delenv("GABES_NATIVE_LIB")
    monkeypatch.setattr(native.platform, "machine", lambda: "riscv64")
    assert native.library_path() is None


def test_shipped_libraries_were_built_from_this_source():
    """After a change in rust/, run python -m gabes_lab.tools.build_native."""
    stamp = (build_native.LIBRARIES/"SOURCE.sha256").read_text(encoding="ascii").strip()
    assert stamp == build_native.source_hash()
    assert all((build_native.LIBRARIES/shipped).is_file() for *_, shipped in build_native.BUILDS)
