"""Whole-cell frequency scans on common Radau cuts, including independent defects."""
from dataclasses import replace

import numpy as np
import pytest

from gabes import fwm_spatial_atom_fast as fast
from gabes.fwm_spatial_chords import cylinder_lattice_paths
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_gain import gain_influence
from gabes.fwm_spatial_global_solve import solve_global, solve_global_beats
from gabes.fwm_spatial_local import Controls
from gabes.paraxial import ParaxialGrid


def _case(**options):
    s = replace(comparison_setup("P", radius_m=.004), temperature_k=337., entry_f3_fraction=1.)
    grid = ParaxialGrid.square(.0032, 64)
    z = np.linspace(0., s.cell.length_m, 4)
    rays = cylinder_lattice_paths(s.cell.sampled(.00285), s.temperature_k, slabs=3,
                                  n_base=2, rotations=2, core_radius_m=.0004, seed=2)
    c = Controls(10, mode_order=1, pump_map="radial", weak_map="radial",
                 weak_radial_order=2, azimuthal_order=1, integrator="radau5",
                 drive="slab_linear", cache_operator=True, polar_pump=True, anderson_pump=True)
    return s, grid, z, rays, replace(c, **options)


def _compare(args, scans, frequencies):
    s, grid, z, rays, c = args
    assert len(scans) == len(frequencies)
    for i, (scan, mhz) in enumerate(zip(scans, frequencies)):
        assert scan.setup.beat_rad_s == pytest.approx(-2*np.pi*mhz*1.e6, rel=1.e-14)
        assert scan.setup == replace(s, delta_rad_s=scan.setup.delta_rad_s)
        one = solve_global(scan.setup, grid, z, rays, c, initial=None)
        assert one.status == scan.status
        assert scan.pump is scans[0].pump
        assert bool(scan.pump_calls) == (i == 0)
        assert scan.weak_calls == one.weak_calls
        np.testing.assert_array_equal(scan.pump.field, one.pump.field)
        assert (scan.pump_residual, scan.transmission_residual) == (
            one.pump_residual, one.transmission_residual)
        for name in ("whole_gain", "modal_gain", "transfer"):
            np.testing.assert_allclose(getattr(scan.receiver, name), getattr(one.receiver, name),
                                       rtol=1.e-9, atol=0.)
        for key in ("direct_checks", "defect_corrections", "state_valid", "steps"):
            assert scan.diagnostics.get(key) == one.diagnostics.get(key)
        assert scan.weak_residual == pytest.approx(one.weak_residual, rel=1.e-9, abs=1.e-14)


def test_compressed_scan_reuses_pump_stages_and_preserves_beat_phases(monkeypatch):
    pytest.importorskip("numba")
    args = _case(time_order=16, axial_nodes=1)
    frequencies = [3051.7, 3010., 3051.7]
    fresh = reused = 0
    march = fast._march

    def count(*args):
        nonlocal fresh, reused
        if args[10].size:
            if args[17]:
                reused += 1
            else:
                fresh += 1
        return march(*args)

    with monkeypatch.context() as m:
        m.setattr(fast, "_march", count)
        scans = solve_global_beats(*args, frequencies)
    assert all(x.fixed_point_converged for x in scans)
    a, b, repeated = scans
    assert a.assembled_weak.basis is b.assembled_weak.basis
    assert a.diagnostics["integrated_paths"] < a.diagnostics["operator_paths"]
    # One march per selected translate, then one per chord in each
    # uncompressed pass. Beats can finish after different pass counts.
    checks = [x.diagnostics["direct_checks"] for x in scans]
    n = a.diagnostics["operator_paths"]
    integrated = a.diagnostics["integrated_paths"]
    assert fresh == integrated+n*max(checks)
    assert fresh+reused == len(scans)*integrated+n*sum(checks)
    assert reused > 0
    p = np.array([.0002, 0., .007])
    assert np.max(abs(a.setup.grating_phases(p)-b.setup.grating_phases(p))) > 1.e-4
    np.testing.assert_array_equal(a.receiver.whole_gain, repeated.receiver.whole_gain)
    _compare(args, scans, frequencies)

    # Reusing an accepted operator and field must retain the internal drive.
    _, grid, z, rays, c = args
    cached = solve_global(a.setup, grid, z, rays, c, initial=a)
    assert cached.weak_calls == 0
    np.testing.assert_array_equal(gain_influence(cached, c).flight, gain_influence(a, c).flight)

    # A rank-one approximation cannot certify its own residual at the cap.
    limited = replace(c, time_order=1, max_calls=2)
    capped = solve_global_beats(a.setup, grid, z, rays, limited, frequencies[:2], initial=a)
    for x in capped:
        assert x.pump_calls == 0 and x.weak_calls == 2
        assert x.diagnostics["direct_checks"] == 1
        assert x.weak_residual > LIMITS.residual and x.status == "UNCONVERGED"


@pytest.mark.parametrize("drive", ["slab_mean", "slab_linear"])
def test_direct_and_frozen_predictor(drive):
    pytest.importorskip("numba")
    args = _case(drive=drive, steps=3, chord_refinement=1, mesh_delta_rad_s=-2*np.pi*16.e6)
    frequencies = [3010., 3051.7]
    scans = solve_global_beats(*args, frequencies)
    assert all(x.fixed_point_converged for x in scans)
    _compare(args, scans, frequencies)


def test_scan_rejects_ambiguous_cuts_and_invalid_frequencies():
    *args, c = _case()
    for bad in ([], [0.], [-1.], [np.nan], [True]):
        with pytest.raises(ValueError, match="f_EOM"):
            solve_global_beats(*args, c, bad)
    with pytest.raises(ValueError, match="mesh_delta_rad_s"):
        solve_global_beats(*args, replace(c, chord_refinement=1), [3010., 3080.])
    with pytest.raises(ValueError, match="chord_refinement"):
        replace(c, mesh_delta_rad_s=0.)
    with pytest.raises(ValueError, match="cached radial"):
        solve_global_beats(*args, replace(c, drive="linear"), [3050.])


def test_failed_pump_has_no_weak_result_at_any_beat():
    pytest.importorskip("numba")
    scans = solve_global_beats(*_case(max_calls=1), [3010., 3050.])
    assert [x.pump_calls for x in scans] == [1, 0]
    assert all(x.status == "UNCONVERGED" and x.receiver is None for x in scans)
