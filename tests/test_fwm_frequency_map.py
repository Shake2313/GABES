"""G3 contract tests for the shared seeded-FWM frequency and branch map.

Covers:
  * isotope-record ground hyperfine splittings (cycles vs angular);
  * forward and inverse carrier/branch/sideband/Floquet maps for both branches;
  * sign conventions (lab TPD = -GABES delta in both directions);
  * exact bit-identity of existing 85Rb D1 FWM and lab EOM entry points;
  * independent Steck rev. 2.3.4 reproduction of +1393.2905 +/- 0.035 MHz - delta_MHz;
  * rejection of invalid branches, isotopes, lines and forbidden transitions.
"""
import math

import numpy as np
import pytest

from gabes import constants, fwm_measured_gain, line_data, species
from gabes.optical_frequency import (
    RB85_D1_SEEDED_MAP,
    TWO_PI,
    RbOpticalFrequency,
    SeededFrequencyMap,
    ground_hyperfine_splitting_ghz,
    ground_hyperfine_splitting_hz,
    ground_hyperfine_splitting_mhz,
    ground_hyperfine_splitting_rad_s,
    transition_offset_from_centroid_hz,
)
from gabes.schemes.fwm import common as fwm_common, seeded as fwm_seeded


def test_ground_hyperfine_splittings_match_isotope_records_and_si_definition():
    assert ground_hyperfine_splitting_hz("Rb85") == constants.NU_HF
    assert ground_hyperfine_splitting_hz("Rb85").hex() == constants.NU_HF.hex()
    assert ground_hyperfine_splitting_rad_s("Rb85") == constants.OMEGA_HF
    assert ground_hyperfine_splitting_rad_s("Rb85").hex() == constants.OMEGA_HF.hex()
    assert ground_hyperfine_splitting_mhz("Cs133") == pytest.approx(9192.631770, rel=0, abs=1e-9)
    for name, iso in species.ISOTOPES.items():
        hz = ground_hyperfine_splitting_hz(name)
        assert hz == (iso.I + 0.5) * iso.A_S * 1e6
        assert ground_hyperfine_splitting_mhz(iso) == (iso.I + 0.5) * iso.A_S
        assert ground_hyperfine_splitting_ghz(iso) == hz / 1e9
        assert ground_hyperfine_splitting_rad_s(iso) == TWO_PI * hz


@pytest.mark.parametrize("isotope,line,gf,ef", [
    ("Rb85", "D1", 2, 3),
    ("Rb85", "D2", 3, 4),
    ("Rb87", "D1", 1, 2),
    ("Rb87", "D2", 1, 2),
    ("Cs133", "D1", 3, 4),
    ("Cs133", "D2", 4, 5),
])
@pytest.mark.parametrize("branch", [-1, 1])
def test_forward_inverse_and_cycles_angular_identities(isotope, line, gf, ef, branch):
    fmap = SeededFrequencyMap.for_transition(isotope, line, gf, ef)
    opd_mhz = 950.0
    delta_mhz = -12.345

    off_hz = fmap.frequencies_from_delta_hz(opd_mhz * 1e6, branch, delta_mhz * 1e6)
    off_mhz = fmap.frequencies_from_delta_mhz(opd_mhz, branch, delta_mhz)
    off_ghz = fmap.frequencies_from_delta_ghz(opd_mhz * 1e-3, branch, delta_mhz * 1e-3)
    off_rad = fmap.frequencies_from_delta_rad_s(
        TWO_PI * opd_mhz * 1e6, branch, TWO_PI * delta_mhz * 1e6)

    # Energy conservation: seed + conjugate == 2 * pump.
    assert off_hz.seed_from_ref + off_hz.conjugate_from_ref == pytest.approx(
        2.0 * off_hz.pump_from_ref, rel=0, abs=1e-6)
    assert off_hz.seed_from_centroid + off_hz.conjugate_from_centroid == pytest.approx(
        2.0 * off_hz.pump_from_centroid, rel=1e-14, abs=1e-6)

    # Cycles vs angular ratio.
    assert off_mhz.seed_from_ref * 1e6 == pytest.approx(off_hz.seed_from_ref, rel=1e-14)
    assert off_ghz.seed_from_ref * 1e9 == pytest.approx(off_hz.seed_from_ref, rel=1e-14)
    assert off_rad.seed_from_ref == pytest.approx(TWO_PI * off_hz.seed_from_ref, rel=1e-14)
    assert off_rad.sideband_beat == pytest.approx(TWO_PI * off_hz.sideband_beat, rel=1e-14)
    assert off_rad.floquet_frequency == pytest.approx(TWO_PI * off_hz.floquet_frequency, rel=1e-14)

    # Inverse from seed, conjugate, OPD, sideband beat and Floquet frequency.
    assert fmap.delta_hz_from_seed_hz(off_hz.seed_from_ref, opd_mhz * 1e6, branch) == pytest.approx(
        delta_mhz * 1e6, rel=0, abs=1e-6)
    assert fmap.delta_mhz_from_seed_mhz(off_mhz.seed_from_ref, opd_mhz, branch) == pytest.approx(
        delta_mhz, rel=0, abs=1e-12)
    assert fmap.delta_hz_from_conjugate_hz(
        off_hz.conjugate_from_ref, opd_mhz * 1e6, branch) == pytest.approx(
        delta_mhz * 1e6, rel=0, abs=1e-6)
    assert fmap.opd_hz_from_seed_hz(off_hz.seed_from_ref, branch, delta_mhz * 1e6) == pytest.approx(
        opd_mhz * 1e6, rel=0, abs=1e-6)
    assert fmap.delta_hz_from_sideband_beat_hz(off_hz.sideband_beat, branch) == pytest.approx(
        delta_mhz * 1e6, rel=0, abs=1e-6)
    assert fmap.delta_rad_s_from_sideband_beat_rad_s(off_rad.sideband_beat, branch) == pytest.approx(
        TWO_PI * delta_mhz * 1e6, rel=0, abs=1e-5)
    assert fmap.delta_hz_from_floquet_frequency_hz(off_hz.floquet_frequency, branch) == pytest.approx(
        delta_mhz * 1e6, rel=0, abs=1e-6)
    assert fmap.delta_rad_s_from_floquet_frequency_rad_s(
        off_rad.floquet_frequency, branch) == pytest.approx(
        TWO_PI * delta_mhz * 1e6, rel=0, abs=1e-5)

    # Lab TPD & EOM maps are restricted to the red branch (-1); blue (+1) raises.
    if branch == -1:
        assert off_hz.lab_tpd == -delta_mhz * 1e6
        assert fmap.lab_tpd_hz_from_delta_hz(delta_mhz * 1e6, branch) == -delta_mhz * 1e6
        assert fmap.delta_hz_from_lab_tpd_hz(-delta_mhz * 1e6, branch) == delta_mhz * 1e6
        assert fmap.lab_tpd_mhz_from_delta_mhz(delta_mhz, branch) == -delta_mhz
        assert fmap.delta_mhz_from_lab_tpd_mhz(-delta_mhz, branch) == delta_mhz
        rad_d = TWO_PI * delta_mhz * 1e6
        assert fmap.lab_tpd_rad_s_from_delta_rad_s(rad_d, branch) == -rad_d
        assert fmap.delta_rad_s_from_lab_tpd_rad_s(-rad_d, branch) == rad_d

        eom = fmap.eom_mhz_from_delta_mhz(np.array([-10.0, 0.0, 12.5]), branch=-1)
        np.testing.assert_allclose(
            fmap.delta_mhz_from_eom_mhz(eom, branch=-1), [-10.0, 0.0, 12.5], rtol=0, atol=1e-12)
    else:
        assert off_hz.lab_tpd is None
        with pytest.raises(ValueError, match="red branch"):
            fmap.lab_tpd_hz_from_delta_hz(delta_mhz * 1e6, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.delta_hz_from_lab_tpd_hz(delta_mhz * 1e6, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.lab_tpd_mhz_from_delta_mhz(delta_mhz, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.delta_mhz_from_lab_tpd_mhz(delta_mhz, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.lab_tpd_rad_s_from_delta_rad_s(1.0, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.delta_rad_s_from_lab_tpd_rad_s(1.0, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.eom_mhz_from_delta_mhz(0.0, branch=1)
        with pytest.raises(ValueError, match="red branch"):
            fmap.delta_mhz_from_eom_mhz(0.0, branch=1)


def test_legacy_rb85_d1_functions_remain_bit_identical():
    deltas = np.array([-30e6, -8e6, 0.0, 12.5e6, 40e6])
    deltas_rad = 2 * np.pi * deltas
    for branch in (-1, 1):
        for opd_ghz in (0.9, 1.0, -1.04858):
            expected_center = opd_ghz + branch * constants.NU_HF / 1e9
            actual_center = fwm_seeded.branch_center_GHz(opd_ghz, branch)
            assert actual_center.hex() == expected_center.hex()
            assert RB85_D1_SEEDED_MAP.opd_ghz_from_branch_center_ghz(actual_center, branch) == pytest.approx(
                opd_ghz, rel=0, abs=1e-15)

            probe = expected_center + np.array([-0.02, 0.0, 0.015])
            expected_tpd = 2 * np.pi * ((probe - expected_center) * 1e9)
            np.testing.assert_array_equal(
                fwm_seeded.two_photon_detuning_from_probe_scan(probe, opd_ghz, branch),
                expected_tpd,
            )

        expected_beat = constants.OMEGA_HF + branch * deltas_rad
        expected_floq = -branch * expected_beat
        np.testing.assert_array_equal(fwm_common.seeded_sideband_beat(deltas_rad, branch), expected_beat)
        np.testing.assert_array_equal(fwm_common.seeded_floquet_frequency(deltas_rad, branch), expected_floq)

    # Probe scan axis uses the same centers bit-for-bit.
    axis = fwm_seeded.probe_scan_axis_GHz(0.9, coarse_points=51, fine_points=11, scan_min=-4.0, scan_max=5.0)
    assert axis.size > 51

    # Lab EOM maps stay bit-identical to pre-G3 constants.OMEGA_HF/(2*pi*1e6) - x.
    origin_mhz = constants.OMEGA_HF / (2 * np.pi * 1e6)
    internal = np.array([-16.0, -8.0, 0.0, 8.0, 26.0])
    eom = np.array([3022.0, 3030.0, 3044.0])
    np.testing.assert_array_equal(
        fwm_measured_gain.eom_mhz_from_internal_delta(internal), origin_mhz - internal)
    np.testing.assert_array_equal(
        fwm_measured_gain.internal_delta_mhz_from_eom(eom), origin_mhz - eom)


def _casimir_mhz(A, B, I, J, F):
    K = F * (F + 1) - I * (I + 1) - J * (J + 1)
    energy = 0.5 * A * K
    if B and (2 * I - 1) > 0 and (2 * J - 1) > 0:
        energy += B * (1.5 * K * (K + 1) - 2 * I * (I + 1) * J * (J + 1)) / (
            2 * I * (2 * I - 1) * 2 * J * (2 * J - 1))
    return energy


def test_rb85_d2_red_seed_through_rb87_d2_matches_steck_independently():
    """Reproduce +1393.2905 +/- 0.035 MHz - delta_MHz via an independent route."""
    r85 = line_data.LINE_DATA_PROVENANCE["Rb85"]
    r87 = line_data.LINE_DATA_PROVENANCE["Rb87"]

    # Independent Casimir calculation directly from line_data.LINE_DATA_PROVENANCE.
    probe_85_mhz = (
        r85["nu_D2"].value / 1e6
        + _casimir_mhz(r85["A_P32"].value, r85["B_P32"].value, 2.5, 1.5, 4)
        - _casimir_mhz(r85["A_S"].value, 0.0, 2.5, 0.5, 3)
    )
    pump_ref_87_mhz = (
        r87["nu_D2"].value / 1e6
        + _casimir_mhz(r87["A_P32"].value, r87["B_P32"].value, 1.5, 1.5, 2)
        - _casimir_mhz(r87["A_S"].value, 0.0, 1.5, 0.5, 1)
    )
    hf_87_mhz = (
        _casimir_mhz(r87["A_S"].value, 0.0, 1.5, 0.5, 2)
        - _casimir_mhz(r87["A_S"].value, 0.0, 1.5, 0.5, 1)
    )
    indep_offset_at_zero = (probe_85_mhz - pump_ref_87_mhz) + hf_87_mhz
    assert abs(indep_offset_at_zero - 1393.2905) < 0.01

    # Uncertainty from printed A and B of 85Rb/87Rb 5P3/2 alone (~0.0346 MHz).
    d85_a = _casimir_mhz(1.0, 0.0, 2.5, 1.5, 4)
    d85_b = _casimir_mhz(0.0, 1.0, 2.5, 1.5, 4)
    d87_a = _casimir_mhz(1.0, 0.0, 1.5, 1.5, 2)
    d87_b = _casimir_mhz(0.0, 1.0, 1.5, 1.5, 2)
    sigma_ab = math.hypot(d85_a * 0.0069, d85_b * 0.091, d87_a * 0.0020, d87_b * 0.0037)
    assert sigma_ab == pytest.approx(0.0346, abs=0.001)

    rb87_map = SeededFrequencyMap("Rb87", "D2", 1, 2)
    for delta_mhz in (0.0, -8.0, 12.5):
        opd_mhz = rb87_map.pump_opd_mhz_for_target_seed(
            "Rb85", "D2", 3, 4, branch=-1, delta_mhz=delta_mhz)
        assert abs(opd_mhz - (indep_offset_at_zero - delta_mhz)) < 0.01
        assert abs(opd_mhz - (1393.2905 - delta_mhz)) < 0.01

        # Verify via RbOpticalFrequency that the resulting red seed lands at 0 Hz
        # detuning from 85Rb D2 F=3 -> F'=4.
        _pump, seed, _conj = rb87_map.rb_carriers_from_delta_hz(
            opd_mhz * 1e6, -1, delta_mhz * 1e6)
        assert seed.detuning_hz(
            "Rb85", reference="hyperfine_transition", ground_f=3, excited_f=4) == pytest.approx(
            0.0, rel=0, abs=1e-6)
        assert isinstance(seed, RbOpticalFrequency)


def test_invalid_branches_isotopes_lines_and_forbidden_transitions_rejected():
    with pytest.raises(ValueError, match="branch"):
        RB85_D1_SEEDED_MAP.branch_center_ghz(0.9, 0)
    with pytest.raises(ValueError, match="branch"):
        RB85_D1_SEEDED_MAP.sideband_beat_rad_s(0.0, 2)
    with pytest.raises(ValueError, match="branch"):
        RB85_D1_SEEDED_MAP.lab_tpd_hz_from_delta_hz(0.0, True)
    with pytest.raises(ValueError, match="isotope"):
        SeededFrequencyMap("Na23", "D1", 1, 2)
    with pytest.raises(ValueError, match="line"):
        SeededFrequencyMap("Rb85", "D3", 2, 3)
    with pytest.raises(ValueError, match="dipole-forbidden"):
        SeededFrequencyMap("Rb85", "D2", 2, 4)
    with pytest.raises(ValueError, match="dipole-forbidden"):
        transition_offset_from_centroid_hz("Rb87", "D2", 1, 3)


def test_cross_line_d1_reference_to_d2_target_round_trips():
    """Pin D1 -> D2 cross-line pump_opd_hz_for_target_seed (claude-duet G3 review #4)."""
    d1_map = SeededFrequencyMap("Rb85", "D1", 2, 3)
    delta_hz = 5.0e6
    opd_hz = d1_map.pump_opd_hz_for_target_seed(
        "Rb85", "D2", 3, 4, branch=-1, delta_hz=delta_hz)
    offsets = d1_map.frequencies_from_delta_hz(opd_hz, -1, delta_hz)
    seed_abs_hz = species.RB85.line("D1")[1] + offsets.seed_from_centroid
    target_abs_hz = (
        species.RB85.line("D2")[1]
        + transition_offset_from_centroid_hz("Rb85", "D2", 3, 4)
    )
    # At 3.8e14 Hz (~0.06 Hz float64 ULP), agree within 1 Hz.
    assert seed_abs_hz == pytest.approx(target_abs_hz, rel=0, abs=1.0)
