"""A pump-seed angle in the four-level noise cell.

The axial mismatch goes to the Maxwell phase, the transverse Raman Doppler
shift stays in the atoms, and the split must not matter at the solved point.
"""
import numpy as np
import pytest

from gabes import constants as c
from gabes.fwm_quantum import kinetic, noncollinear
from gabes.fwm_quantum import readout as fr
from gabes.fwm_quantum.inputs import ReducedPowerInputs
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes.quantum.traveling import LocalNambuGenerator, with_axial_mismatch

TWO_PI = 2*np.pi
T_CELL = 394.15
ANGLE = np.radians(.32)


def _inputs(**changes):
    values = dict(pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
                  uniform_area_m2=np.pi*(330e-6)**2/2, length_m=.0125, seed_power_W=8e-6,
                  one_photon_rad_s=TWO_PI*.9e9, two_photon_rad_s=TWO_PI*8e6,
                  transit_rate_s_inverse=TWO_PI*100e3)
    values.update(changes)
    return ReducedPowerInputs(**values)


def _detector(rf=(1e6, 4e6)):
    return DetectorResponse(AnalysisFrequencyAxis.from_hz(rf), [.8694, .8694],
                            np.ones((len(rf), 2), complex), 1., np.zeros(len(rf)), "test")


def test_recoil_pair_leaves_only_an_axial_mismatch():
    inputs = _inputs()
    pair = noncollinear.vacuum_recoil_pair(inputs, probe_angle_rad=ANGLE)
    mismatch = pair.mismatch_rad_m
    assert np.max(np.abs(mismatch[:2])) < 1e-9
    k0 = pair.wavevectors_rad_m[0, 2]
    assert mismatch[2] == pytest.approx(2*k0*(1-np.cos(ANGLE)), rel=1e-4)
    assert mismatch[2] == pytest.approx(246.5, abs=.2)
    # Magnitudes stay the vacuum ones.
    vacuum = kinetic.CarrierGeometry.vacuum_beams(inputs)
    np.testing.assert_allclose(np.linalg.norm(pair.wavevectors_rad_m, axis=1),
                               np.linalg.norm(vacuum.wavevectors_rad_m, axis=1), rtol=1e-15)


@pytest.mark.parametrize("absorb", ["probe", "conjugate", "both"])
def test_axial_split_closes_the_atomic_frame(absorb):
    pair = noncollinear.vacuum_recoil_pair(_inputs(), probe_angle_rad=ANGLE)
    closed, axial = noncollinear.axial_split(pair, absorb=absorb)
    assert closed.closure_audit()["passed"] and not pair.closure_audit()["passed"]
    assert axial == pair.mismatch_rad_m[2]
    assert closed.wavevectors_rad_m[1, 0] == pytest.approx(pair.wavevectors_rad_m[1, 0], rel=1e-12)


def test_transverse_mismatch_and_unknown_share_are_refused():
    crossed = kinetic.CarrierGeometry.vacuum_beams(_inputs(), probe_angle_rad=ANGLE)
    with pytest.raises(ValueError, match="transverse"):
        noncollinear.axial_split(crossed)
    pair = noncollinear.vacuum_recoil_pair(_inputs(), probe_angle_rad=ANGLE)
    with pytest.raises(ValueError, match="absorb"):
        noncollinear.axial_split(pair, absorb="pump")


def test_axial_phase_is_reactive_and_signed():
    inputs = _inputs()
    geometry = kinetic.CarrierGeometry.vacuum_beams(inputs)
    axis = AnalysisFrequencyAxis(TWO_PI*np.array([-1e6, 0., 1e6]))
    local = kinetic.kinetic_local_field(inputs, geometry, fr.longitudinal_maxwell_quadrature(T_CELL, 4),
                                        axis, retain_classes=False)["generator"]
    shifted = with_axial_mismatch(local, 246.5)
    np.testing.assert_allclose(np.diagonal(shifted.drift-local.drift, axis1=1, axis2=2),
                               np.tile([-123.25j, -123.25j, 123.25j, 123.25j], (3, 1)), rtol=1e-12)
    np.testing.assert_array_equal(shifted.noise_greater, local.noise_greater)
    assert shifted.audit(rtol=1e-10)["passed"]


def test_mismatch_matches_the_mean_field_convention():
    """A vacuum cell only rotates the envelopes by exp(-+i Delta_k L/2)."""
    inputs = _inputs(number_density_m3=0.)
    pair = noncollinear.vacuum_recoil_pair(inputs, probe_angle_rad=ANGLE)
    closed, axial = noncollinear.axial_split(pair)
    out = noncollinear.crossed_pump_cell(inputs, closed, kinetic.VelocityQuadrature.maxwell_xz(
        T_CELL, longitudinal_order=2, transverse_order=2), _detector(), axial_mismatch_rad_m=axial)
    phase = np.exp(-.5j*axial*inputs.length_m)
    np.testing.assert_allclose(out["transfer"].transfer[0], np.diag([phase, 1/phase]),
                               atol=1e-12)
    np.testing.assert_allclose(out["spectrum"].quantum_ratio, 1., rtol=1e-12)


def test_default_still_refuses_the_angle():
    out = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                              probe_angle_rad=ANGLE, conjugate_angle_rad=-ANGLE)
    assert out["status"] == fr.GEOMETRY_NOT_CLOSED and "policy" not in out["geometry"]


def test_opt_in_point_is_split_independent_and_converged():
    out = fr.selected_point_thermal_detection(
        _inputs(), _detector(), temperature_K=T_CELL, probe_angle_rad=ANGLE, conjugate_angle_rad=-ANGLE,
        noncollinear="axial_split", order=32, refined_order=48, transverse_order=8)
    assert out["available"], (out["status"], out.get("reasons"), out.get("convergence"))
    geometry = out["geometry"]
    check = geometry["axial_split_check"]
    assert check["max_quantum_db_change"] < 1e-3 and check["max_gain_relative_change"] < 1e-3
    assert geometry["closure"]["unresolved_loop_doppler_rms_rad_s"]/TWO_PI == pytest.approx(7.7e3, rel=.02)
    assert geometry["transverse_raman_doppler_rms_rad_s"]/TWO_PI == pytest.approx(1.38e6, rel=.02)
    assert out["class_commutator_relative_residual"] < 1e-10
    collinear = fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL)
    assert out["probe_power_gain"] != pytest.approx(collinear["probe_power_gain"], rel=1e-2)


def test_zero_angle_split_is_the_collinear_point():
    options = dict(temperature_K=T_CELL, order=16)
    plain = fr.selected_point_thermal_detection(_inputs(), _detector(), **options)
    split = fr.selected_point_thermal_detection(_inputs(), _detector(), noncollinear="axial_split", **options)
    assert plain["detection"] == split["detection"]


def test_crossed_cell_is_the_collinear_cell_at_zero_angle():
    """The two-coordinate path reproduces the existing four-coordinate cell."""
    inputs = _inputs(seed_phase_rad=.7)
    geometry = kinetic.CarrierGeometry.vacuum_beams(inputs)
    quadrature = fr.longitudinal_maxwell_quadrature(T_CELL, 12)
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz((1e6, 4e6)), [.9, .7],
                                np.array([[1, 1j], [1, .8]], complex), 1.2, np.zeros(2), "test")
    old = kinetic.thermal_pump_cell(inputs, geometry, quadrature, detector)
    new = noncollinear.crossed_pump_cell(inputs, geometry, quadrature, detector, axial_mismatch_rad_m=0.)
    np.testing.assert_allclose(new["spectrum"].quantum_ratio, old["spectrum"].quantum_ratio, rtol=1e-11)
    np.testing.assert_allclose(new["output_carriers_sqrt_flux"], old["output_carriers_sqrt_flux"], rtol=1e-11)
    assert new["probe_power_gain"] == pytest.approx(old["probe_power_gain"], rel=1e-11)


def test_coupled_companion_sector_is_refused():
    axis = AnalysisFrequencyAxis([0.])
    from gabes.quantum.contracts import GeneratorFrequencyAxis
    drift = np.zeros((1, 4, 4), complex)
    drift[0, 0, 1], drift[0, 1, 0] = 1j, 1j
    local = LocalNambuGenerator(GeneratorFrequencyAxis(axis.omega_rad_s, "test"), (1, 1, -1, -1),
                                ("probe", "conjugate", "probe^dagger", "conjugate^dagger"), drift,
                                np.zeros((1, 1, 4, 4)), np.zeros((1, 1, 4, 4)), ("test",))
    with pytest.raises(ValueError, match="companion"):
        noncollinear.main_sector(local)


def test_inconsistent_conjugate_angle_and_policy_are_refused():
    out = fr.selected_point_thermal_detection(
        _inputs(), _detector(), temperature_K=T_CELL, probe_angle_rad=ANGLE, conjugate_angle_rad=0.,
        noncollinear="axial_split")
    assert out["status"] == fr.GEOMETRY_NOT_CLOSED and "transverse momentum" in out["reasons"][0]
    with pytest.raises(ValueError, match="noncollinear"):
        fr.selected_point_thermal_detection(_inputs(), _detector(), temperature_K=T_CELL,
                                            noncollinear="collinear")


def test_a_large_loop_doppler_shift_is_refused():
    """At several degrees the loop shift exceeds the ground-state width."""
    angle = np.radians(3.)
    out = fr.selected_point_thermal_detection(
        _inputs(number_density_m3=2e18), _detector(), temperature_K=T_CELL, probe_angle_rad=angle,
        conjugate_angle_rad=-angle, noncollinear="axial_split", order=8, transverse_order=4,
        gain_rtol=1e3, db_atol=1e-9)
    assert not out["available"] and out["status"] in (fr.AXIAL_SPLIT_UNRESOLVED, fr.NOT_CONVERGED)
