"""A13: conditional thermal option of the beta readout at one point.

Checks: zero Doppler width reproduces the single-velocity A12 readout, vector
closure refuses noncollinear angles before any solve, independent velocity
classes add covariances, and refinement decides availability.
"""
import numpy as np
import pytest

from gabes.fwm_quantum import kinetic
from gabes.fwm_quantum import readout as fr
from gabes.fwm_quantum.inputs import ReducedPowerInputs
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes.quantum.traveling import sum_independent_classes

TWO_PI = 2 * np.pi
RF_HZ = (1e6, 2e6)
T_CELL = 393.0


def _inputs(**changes):
    values = dict(pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
                  uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=8e-6,
                  one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * 8e6,
                  transit_rate_s_inverse=TWO_PI * 100e3)
    values.update(changes)
    return ReducedPowerInputs(**values)


def _detector():
    axis = AnalysisFrequencyAxis.from_hz(RF_HZ)
    return DetectorResponse(axis, [1.0, 1.0], np.ones((2, 2), complex), 1.0, np.zeros(2), "test")


def test_zero_doppler_width_is_the_single_velocity_readout():
    thermal = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=0.0)
    single = fr.selected_point_detection(_inputs(), _detector())
    assert thermal["available"] and thermal["velocity_classes"] == 1
    assert thermal["convergence"]["passed"]
    for key in ("probe_power_gain", "conjugate_power_gain"):
        assert thermal[key] == pytest.approx(single[key], rel=1e-12)
    for key in ("quantum_psd_A2_Hz", "sql_psd_A2_Hz", "quantum_db"):
        np.testing.assert_allclose(thermal["detection"][key], single["detection"][key], rtol=1e-11)


def test_collinear_thermal_point_converges_and_reports_the_refined_grid():
    out = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                              order=16)
    assert out["available"] and out["status"] == fr.DETECTED_AT_SELECTED_POINT
    conv = out["convergence"]
    assert [g["order"] for g in conv["grids"]] == [16, 32] and out["velocity_classes"] == 32
    assert conv["max_gain_relative_change"] <= fr.THERMAL_GAIN_RTOL
    assert conv["max_quantum_db_change"] <= fr.THERMAL_DB_ATOL
    direct = kinetic.thermal_pump_cell(
        _inputs(), kinetic.CarrierGeometry.vacuum_beams(_inputs()),
        fr.longitudinal_maxwell_quadrature(T_CELL, 32), _detector())
    assert out["probe_power_gain"] == direct["probe_power_gain"]
    np.testing.assert_array_equal(out["detection"]["quantum_db"],
                                  direct["spectrum"].detection_record()["quantum_db"])
    single = fr.selected_point_detection(_inputs(), _detector())
    assert out["probe_power_gain"] != pytest.approx(single["probe_power_gain"], rel=1e-6)
    assert all(v < 0 for v in out["detection"]["quantum_db"])
    assert out["class_commutator_relative_residual"] < 1e-10
    assert out["minimum_channel_cp_eigenvalue"] > -1e-9
    assert out["selector"].startswith("none") and out["experimental_validation"] is False


@pytest.mark.parametrize("angles", [(np.radians(.32), np.radians(-.32)), (np.radians(.32), 0.0),
                                    (0.0, np.radians(.5))])
def test_noncollinear_angles_are_refused_before_any_solve(monkeypatch, angles):
    def forbidden(*args, **kwargs):
        raise AssertionError("no solve may run for an unclosed geometry")
    monkeypatch.setattr(kinetic, "thermal_pump_cell", forbidden)
    out = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                              probe_angle_rad=angles[0],
                                              conjugate_angle_rad=angles[1])
    assert not out["available"] and out["status"] == fr.GEOMETRY_NOT_CLOSED
    closure = out["geometry"]["closure"]
    assert not closure["passed"] and np.linalg.norm(closure["mismatch_rad_m"]) > 1.0
    assert closure["unresolved_loop_doppler_rms_rad_s"] > 0
    assert "detection" not in out


def test_contract_and_scalar_mismatch_refusals():
    rin = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                              unsupported=("seed_classical_rin",))
    assert rin["status"] == fr.UNSUPPORTED_INPUTS and rin["reasons"] == ["seed_classical_rin"]
    mismatch = fr.selected_point_thermal_detection(_inputs(phase_mismatch_rad_m=30.0), _detector(),
                                                   temperature_K=T_CELL)
    assert mismatch["status"] == fr.UNSUPPORTED_INPUTS
    assert mismatch["reasons"] == ["scalar_mismatch_with_explicit_wavevectors"]
    with pytest.raises(ValueError, match="temperature"):
        fr.longitudinal_maxwell_quadrature(-1.0, 8)


def test_refinement_beyond_tolerance_refuses_the_point():
    out = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                              order=2, refined_order=4, gain_rtol=1e-12,
                                              db_atol=1e-12)
    assert not out["available"] and out["status"] == fr.NOT_CONVERGED
    assert out["convergence"]["max_gain_relative_change"] > 1e-12
    assert "detection" not in out


def test_weak_seed_is_refused_after_the_solve():
    out = fr.selected_point_thermal_detection(_inputs(seed_power_W=1e-15), _detector(),
                                              temperature_K=T_CELL, order=8)
    assert not out["available"] and out["status"] == fr.SEED_NOT_BRIGHT
    assert min(out["seed_condition"]["ratio"]) < fr.SEED_BRIGHTNESS_MIN


def test_velocity_classes_add_covariances_and_densities():
    inputs = _inputs()
    geometry = kinetic.CarrierGeometry.vacuum_beams(inputs)
    quadrature = fr.longitudinal_maxwell_quadrature(T_CELL, 6)
    axis = AnalysisFrequencyAxis(TWO_PI * np.array([-1e6, 0.0, 1e6]))
    kept = kinetic.kinetic_local_field(inputs, geometry, quadrature, axis, retain_classes=True)
    streamed = kinetic.kinetic_local_field(inputs, geometry, quadrature, axis, retain_classes=False)
    classes = kept["class_generators"]
    assert len(classes) == 6
    total = sum_independent_classes(classes)
    for name in ("drift", "noise_greater", "noise_lesser"):
        explicit = sum(getattr(c, name) for c in classes)
        np.testing.assert_allclose(getattr(total, name), explicit, rtol=1e-13, atol=1e-30)
        np.testing.assert_allclose(getattr(streamed["generator"], name), explicit, rtol=1e-12,
                                   atol=1e-30)
    # Each class carries its own density share: doubling density doubles every class sum.
    double = kinetic.kinetic_local_field(_inputs(number_density_m3=2e18), geometry, quadrature,
                                         axis, retain_classes=False)
    np.testing.assert_allclose(double["generator"].drift, 2 * streamed["generator"].drift,
                               rtol=1e-12)
