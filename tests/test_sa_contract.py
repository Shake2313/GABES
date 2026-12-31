"""SA01 contract tests: RF axis, units, planes, once-only ledger, payloads & legacy pin."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from gabes import spectrum_analyzer as sa
from gabes.quantum.contracts import (
    AnalysisFrequencyAxis,
    GeneratorFrequencyAxis,
    OpticalDetunings,
    rad_s_to_rf_frequency,
    rf_frequency_to_rad_s,
    validate_signed_rf_channel,
)
from sabes import bridge
from sabes.apparatus import default_apparatus
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings
from sabes.instruments import Photodiode, SpectrumAnalyzer
from sabes.presets import PAPER_PROFILE
from sabes.session_export import session_payload


# Independent reference table (not derived from module under test)
_INDEPENDENT_UNIT_TABLE = (
    ("Hz", 1.0),
    ("kHz", 1_000.0),
    ("MHz", 1_000_000.0),
    ("GHz", 1_000_000_000.0),
)


@pytest.mark.parametrize("unit,scale_hz", _INDEPENDENT_UNIT_TABLE)
def test_independent_unit_table_and_signed_dc_round_trip(unit, scale_hz):
    two_pi = 2.0 * math.pi
    sample_values = np.array([-2.5, -0.4, 0.0, 0.4, 2.5], dtype=float)
    omega = rf_frequency_to_rad_s(sample_values, unit=unit)
    expected_omega = sample_values * scale_hz * two_pi
    np.testing.assert_allclose(omega, expected_omega, rtol=1e-14, atol=0.0)

    round_tripped = rad_s_to_rf_frequency(omega, unit=unit)
    np.testing.assert_allclose(round_tripped, sample_values, rtol=1e-14, atol=0.0)

    if unit == "MHz":
        one_mhz = rf_frequency_to_rad_s([1.0], unit="MHz")[0]
        assert one_mhz == pytest.approx(2.0 * math.pi * 1e6, rel=1e-14)


def test_six_required_rejections():
    # 1. TPD / optical detuning or generator frame as RF
    tpd = OpticalDetunings(one_photon_rad_s=2.0 * math.pi * 1e9,
                           two_photon_rad_s=-2.0 * math.pi * 8e6)
    gen = GeneratorFrequencyAxis(omega_rad_s=np.array([-1e6, 0.0, 1e6]),
                                 frame="pump_frame")
    with pytest.raises(TypeError, match="optical/TPD"):
        sa.validate_rf_axis(tpd)
    with pytest.raises(TypeError, match="optical/TPD"):
        sa.validate_rf_axis(gen)
    with pytest.raises(TypeError, match="optical/TPD"):
        validate_signed_rf_channel(tpd)
    with pytest.raises(TypeError, match="optical/TPD"):
        validate_signed_rf_channel(gen)

    # 2. Duplicate RF
    with pytest.raises(ValueError, match="strictly increasing"):
        sa.validate_rf_axis([1e5, 1e5, 2e5], unit="Hz")

    # 3. Wrong plane
    with pytest.raises(ValueError, match="invalid measurement plane"):
        sa.validate_plane("imaginary_plane")
    with pytest.raises(ValueError, match="invalid measurement plane"):
        sa.ExplicitCurrentInput(probe_current_a=1e-3, plane="cell_exit")

    # 4. Unknown units
    with pytest.raises(ValueError, match="unknown RF frequency unit"):
        rf_frequency_to_rad_s([1.0], unit="THz_banana")
    with pytest.raises(ValueError, match="unknown unit"):
        sa.validate_unit("dB_magic", sa.DISPLAY_UNITS)
    with pytest.raises(ValueError, match="unknown unit"):
        sa.OperationRecord("op1", "gain", "photodiode_current",
                           "amplifier_output", unit="furlongs")

    # 5. Repeated QE (once-only operation)
    explicit = sa.ExplicitCurrentInput(probe_current_a=5e-4, conjugate_current_a=5e-4)
    with pytest.raises(ValueError, match="once-only operation repeated: quantum_efficiency"):
        explicit.initial_ledger.append(sa.OperationRecord(
            operation_id="second_qe",
            kind="quantum_efficiency",
            input_plane="photodiode_current",
            output_plane="photodiode_current",
        ))
    qe1 = sa.OperationRecord("qe1", "quantum_efficiency", "detector_incident",
                             "photodiode_current")
    qe2 = sa.OperationRecord("qe2", "quantum_efficiency", "photodiode_current",
                             "amplifier_output")
    with pytest.raises(ValueError, match="once-only operation repeated: quantum_efficiency"):
        sa.OperationLedger((qe1, qe2))

    # 6. Missing mirror in signed RF channel
    asymmetric = AnalysisFrequencyAxis.from_hz([-1e6, 0.0, 1e6, 2e6])
    with pytest.raises(ValueError, match="missing mirror frequency"):
        validate_signed_rf_channel(asymmetric, require_mirror=True)
    symmetric = AnalysisFrequencyAxis.from_hz([-2e6, -1e6, 0.0, 1e6, 2e6])
    assert validate_signed_rf_channel(symmetric, require_mirror=True, require_dc=True) is symmetric


def test_explicit_current_input_and_strict_trace_payload_without_bloch_solve():
    explicit = sa.ExplicitCurrentInput(
        probe_current_a=5e-4,
        conjugate_current_a=5e-4,
        probe_dark_current_a=0.0,
        conjugate_dark_current_a=0.0,
    )
    assert explicit.total_light_current_a == pytest.approx(1e-3, rel=1e-15)
    assert explicit.initial_ledger.has_kind("quantum_efficiency")

    rf = np.array([1e5, 5e5, 1e6])
    ev = sa.SAEvidence(evidence_id="ev1", capability=sa.CAPABILITY_INSTRUMENT_ONLY,
                       scope="explicit currents")
    rec = sa.SATraceRecord(
        rf_hz=rf,
        run_id="sa01-test",
        mode="reference",
        plane="sa_displayed",
        light_currents_a={"probe": 5e-4, "conjugate": 5e-4},
        ledger=explicit.initial_ledger,
        display_unit="dBm",
        component_psd_w_per_hz={
            "zero_exact": np.array([0.0, 0.0, 0.0]),
            "with_nan": np.array([1e-10, np.nan, np.inf]),
        },
        integrated_power_w={"shot": np.array([1e-9, 2e-9, 3e-9])},
        rbw_hz=3e4,
        enbw_hz=3e4,
        evidence=ev,
    )
    data = rec.to_json_dict()
    encoded = json.dumps(data, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == sa.SA_SCHEMA_VERSION
    assert decoded["component_psd_w_per_hz"]["zero_exact"] == [0.0, 0.0, 0.0]
    assert decoded["component_psd_w_per_hz"]["with_nan"][1] is None
    assert decoded["component_psd_w_per_hz"]["with_nan"][2] is None
    assert any("nonfinite" in r for r in decoded["reasons"])

    # Scalar NF must be rejected as an RF spectrum
    scalar_ev = sa.SAEvidence(evidence_id="nf1", capability=sa.CAPABILITY_SCALAR_NF)
    with pytest.raises(ValueError, match="scalar noise figure"):
        sa.SATraceRecord(
            rf_hz=rf,
            run_id="bad-nf",
            mode="balanced",
            plane="sa_displayed",
            light_currents_a={"probe": 5e-4},
            ledger=explicit.initial_ledger,
            display_unit="dB_rel_shot",
            evidence=scalar_ev,
        )


def test_sa02f_appendix_b_corrected_values_and_export_pin():
    """Verify SA02F corrected values at Appendix B settings (50 ohm / 5e4 V/A)."""
    from sabes.beamline import build_source_chain

    # Exact Appendix B settings: 0.5 A/W, 1e5 V/A high-Z (5e4 V/A at 50 ohm SA),
    # 4 MHz detector BW, 30 kHz RBW. electronic_noise_a_per_rthz sets D = 0.1 * W0.
    e_asd = 4.002719867789901e-12
    resp = 0.5
    pd = Photodiode(
        responsivity_a_per_w=resp,
        transimpedance_v_per_a=1e5,
        bandwidth_hz=4.0e6,
        nep_w_per_rthz=e_asd / resp,
        dark_corner_hz=None,     # Appendix B: a flat electronic noise set to 0.1 W0
    )
    chain = build_source_chain()
    sig = pd.convert(chain.seed)

    # Case 1: pump_leakage_dbm=0.0, no diagnostic (6.0206 dB below loaded 1e5)
    r1 = SpectrumAnalyzer().analyze(
        sig, None, total_power_w=0.001, pump_leakage_dbm=0.0)
    assert r1.quantity("Shot-noise level").value == pytest.approx(-63.1844, abs=0.001)
    assert r1.quantity("Noise floor").value == pytest.approx(-76.1947, abs=0.001)
    assert r1.quantity("Total clearance (all-light / dark)").value == pytest.approx(
        13.0103, abs=0.001)
    assert r1.quantity("Wanted / background contrast").value == pytest.approx(
        -0.4139, abs=0.001)

    # Case 2: leak absent, +6 dB gives 16 dB signed margin and NO warning
    r2 = SpectrumAnalyzer().analyze(
        sig, +6.0, total_power_w=0.001, pump_leakage_dbm=None)
    assert r2.quantity("Gain-diagnostic level").value == pytest.approx(
        -60.1947, abs=0.001)
    assert not r2.warnings

    # Case 3: leak absent, -6 dB gives 4 dB signed margin and warns
    r3 = SpectrumAnalyzer().analyze(
        sig, -6.0, total_power_w=0.001, pump_leakage_dbm=None)
    assert any("4.0 dB above the noise floor" in w for w in r3.warnings)

    # Export schema pin (solve=False -> no Bloch solve)
    cal = default_calibration()
    det = DetectionSettings()
    res = bridge.run(calibration=cal, detection=det, solve=False)
    payload = session_payload(res, det, cal, default_apparatus(), PAPER_PROFILE)
    assert payload["schema_version"] == "sabes-session-v1"
    assert {"operating_point", "selected_readout", "detection_geometry", "scope"} <= set(payload)
