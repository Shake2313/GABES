"""Fresh interpreter checks for optional acceleration and request isolation."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def _fresh(script, **settings):
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)],
                   env={**os.environ, **settings}, cwd=Path(__file__).resolve().parents[1],
                   check=True, timeout=180)


def test_schemas_and_numpy_request_defer_numba_until_precision():
    _fresh("""
        import sys
        import numpy as np
        from gabes import kernels, schemes
        from gabes import _fwm_zeeman_optical as optical

        for scheme in schemes.all_schemes():
            assert scheme.param_schema()
        assert 'numba' not in sys.modules

        scheme = schemes.get('sas')
        params = dict(scheme.defaults(), scan_points=101)
        with kernels.numpy_only():
            assert not kernels.available() and not optical.NUMBA_AVAILABLE
            preview = scheme.compute(params)
            # A direct call must honor the same policy as an availability check.
            assert kernels._interp_bracket(np.arange(6.), 2.5, 1.) == (2, False)
            assert not kernels._interp_bracket.signatures
        assert 'numba' not in sys.modules

        precision = scheme.compute(params)
        for key in ('alpha_unit', 'chi_real_unit'):
            scale = np.abs(precision[key]).max()
            np.testing.assert_allclose(preview[key], precision[key], rtol=0, atol=scale*1e-11)
        if kernels.available():
            assert 'numba' in sys.modules
            assert kernels._sas_velocity_sums.signatures
            assert kernels._sas_velocity_sums._dispatcher.targetoptions['parallel']
    """)


def test_disabled_backend_stays_unloaded_even_for_direct_calls():
    _fresh("""
        import sys
        import numpy as np
        from gabes import kernels

        assert not kernels.available()
        np.testing.assert_array_equal(
            kernels.velocity_interp_mean(np.array([0., 1.]), np.array([0.]), np.array([1.]),
                                         np.arange(3.), np.array([[0., 1., 4.]])),
            [[0., 1.]])
        assert 'numba' not in sys.modules
    """, GABES_DISABLE_NUMBA="1")


def test_numpy_request_does_not_change_concurrent_precision_or_leak_after_error():
    from concurrent.futures import ThreadPoolExecutor
    from gabes import kernels

    initial = kernels.available()
    with ThreadPoolExecutor(max_workers=1) as pool, kernels.numpy_only():
        assert not kernels.available()
        assert pool.submit(kernels.available).result() == initial
        with pytest.raises(ValueError), kernels.numpy_only():
            raise ValueError
        assert not kernels.available()
    assert kernels.available() == initial


def test_rydberg_reference_request_cannot_read_or_warm_precision_cache(monkeypatch):
    import numpy as np
    from gabes import kernels
    from gabes.schemes.rydberg import RydbergEITScheme

    scheme = RydbergEITScheme()
    calls = []

    def simulated_scan(atom, h_of, scan, *args, **kwargs):
        calls.append(kernels.numpy_only_active())
        return np.full(scan.shape, len(calls), complex)

    monkeypatch.setattr(scheme, "_scan_chi", simulated_scan)
    params = scheme.defaults()
    with kernels.numpy_only():
        actual = scheme.compute(params)["chi_bar"]
    first = scheme.compute(params)["chi_bar"]
    with kernels.numpy_only():
        second = scheme.compute(params)["chi_bar"]
    restored = scheme.compute(params)["chi_bar"]
    assert calls == [True, False, True]
    assert (actual[0], first[0], second[0], restored[0]) == (1, 2, 3, 2)


@pytest.mark.parametrize("name,changes", [
    ("lambda", {"view": "EIT"}),
    ("lambda", {"view": "CPT"}),
    ("lambda", {"view": "AT"}),
    ("rydberg_eit", {"scan_axis": "Probe detuning", "coupling_detuning_mhz": 2.75}),
    ("rydberg_eit", {"scan_axis": "Coupling detuning", "probe_detuning_mhz": -2.31}),
])
def test_numpy_stationary_curve_matches_precision(name, changes):
    import numpy as np
    from gabes import kernels, schemes

    scheme = schemes.get(name)
    params = {**scheme.defaults(), **changes, "doppler": "off"}
    with kernels.numpy_only():
        preview = scheme.compute(params)
    reference = scheme.compute(params)
    np.testing.assert_array_equal(preview["scan"], reference["scan"])
    scale = np.max(np.abs(reference["chi_bar"]))
    np.testing.assert_allclose(preview["chi_bar"], reference["chi_bar"], rtol=0, atol=scale*1e-11)
