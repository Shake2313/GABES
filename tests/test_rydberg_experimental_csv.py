import hashlib

import numpy as np
import pytest

from gabes.rydberg_experimental_csv import (
    RydbergCSVError,
    SweepAcquisition,
    load_eit_csv,
    load_psd_csv,
    load_rf_sweep_csv,
)


def test_eit_loader_finds_header_merges_duplicates_and_records_provenance():
    payload = (
        "Instrument,scope-1\n"
        "Operator,test\n"
        "Probe detuning [kHz],Photodiode voltage [V],ignored\n"
        "1000,1.0,a\n"
        "0,2.0,b\n"
        "0,4.0,c\n"
        "-1000,1.5,d\n"
        "bad,row,e\n"
        "2000,nan,f\n"
    ).encode("utf-8")
    trace = load_eit_csv(payload, source_name="heating_40C.csv")
    assert np.allclose(trace.detuning_mhz, [-1.0, 0.0, 1.0])
    assert np.allclose(trace.signal, [1.5, 3.0, 1.0])
    assert trace.provenance.source_name == "heating_40C.csv"
    assert trace.provenance.sha256 == hashlib.sha256(payload).hexdigest()
    assert trace.provenance.duplicate_rows_merged == 1
    assert trace.provenance.sweep_acquisition == SweepAcquisition(0, 0, 4, 0)
    assert trace.provenance.nonfinite_rows == 1
    assert trace.provenance.ignored_rows >= 4  # metadata, header, and bad row
    assert not trace.detuning_mhz.flags.writeable


@pytest.mark.parametrize("load_trace", [load_eit_csv, load_rf_sweep_csv])
def test_parameter_sweep_records_reversal_and_hysteresis_loss(load_trace):
    payload = b"-1,1\n0,2\n1,3\n1,4\n0,7\n-1,9\n"
    trace = load_trace(payload)
    result = (trace.detuning_mhz, trace.signal) if load_trace is load_eit_csv else (
        trace.drive, trace.response)
    np.testing.assert_array_equal(result[0], [-1, 0, 1])
    np.testing.assert_array_equal(result[1], [5, 4.5, 3.5])
    assert trace.provenance.sweep_acquisition == SweepAcquisition(1, 3, 3, 0)
    assert trace.provenance.sha256 == hashlib.sha256(payload).hexdigest()
    assert any("Hysteresis" in note for note in trace.provenance.assumptions)


def test_unordered_psd_uses_frequency_sort_without_sweep_diagnostics():
    trace = load_psd_csv(b"Frequency [Hz],Noise ASD [nV/sqrt(Hz)]\n1,2\n3,4\n2,3\n1,6\n")
    np.testing.assert_array_equal(trace.frequency_hz, [1, 2, 3])
    np.testing.assert_allclose(trace.asd, [4e-9, 3e-9, 4e-9])
    assert trace.provenance.duplicate_rows_merged == 1
    assert trace.provenance.sweep_acquisition is None
    assert not any("Hysteresis" in note for note in trace.provenance.assumptions)


def test_no_header_unit_assumption_is_explicit():
    trace = load_eit_csv(b"-1 0.2\n0 0.8\n1 0.2\n")
    assert np.allclose(trace.detuning_mhz, [-1.0, 0.0, 1.0])
    assert any("No header" in item for item in trace.provenance.assumptions)
    assert any("assumed MHz" in item for item in trace.provenance.assumptions)


def test_rf_field_loader_standardizes_nanovolts_per_centimeter():
    trace = load_rf_sweep_csv(
        b"SAM field [nV/cm],IF amplitude [V]\n1,0.1\n2,0.2\n3,0.3\n"
    )
    assert trace.drive_quantity == "field"
    assert trace.drive_unit == "V/m"
    assert np.allclose(trace.field_v_m, np.array([1.0, 2.0, 3.0]) * 1e-7)


def test_rf_source_power_loader_keeps_dbm_semantics():
    trace = load_rf_sweep_csv(
        b"Source power [dBm],Beat response\n-80,1\n-70,2\n-60,3\n",
        drive_quantity="source_power",
    )
    assert trace.drive_unit == "dBm"
    assert np.allclose(trace.drive, [-80.0, -70.0, -60.0])
    with pytest.raises(AttributeError):
        _ = trace.field_v_m


def test_asd_loader_converts_frequency_and_noise_units():
    trace = load_psd_csv(
        b"Frequency [kHz],Noise ASD [nV/sqrt(Hz)]\n1,2\n2,3\n3,4\n"
    )
    assert trace.input_spectrum_kind == "asd"
    assert trace.base_unit == "V"
    assert np.allclose(trace.frequency_hz, [1000.0, 2000.0, 3000.0])
    assert np.allclose(trace.asd, np.array([2.0, 3.0, 4.0]) * 1e-9)
    assert np.allclose(trace.psd, trace.asd**2)


def test_psd_loader_converts_squared_units_without_double_squaring():
    trace = load_psd_csv(
        b"Frequency [Hz],Voltage PSD [uV^2/Hz]\n1,4\n2,9\n3,16\n",
        spectrum_kind="psd",
        spectral_unit="uV^2/Hz",
    )
    assert np.allclose(trace.psd, np.array([4.0, 9.0, 16.0]) * 1e-12)
    assert np.allclose(trace.asd, np.array([2.0, 3.0, 4.0]) * 1e-6)


def test_path_source_and_named_columns(tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text(
        "time,detuning_mhz,detector\n0,-1,2\n1,0,3\n2,1,2\n",
        encoding="utf-8",
    )
    trace = load_eit_csv(
        path, x_column="detuning_mhz", signal_column="detector"
    )
    assert trace.provenance.source_name == str(path)
    assert np.allclose(trace.detuning_mhz, [-1.0, 0.0, 1.0])

    mixed_selector = load_eit_csv(
        b"custom_axis,custom_signal\n-1,2\n0,3\n1,2\n",
        x_column="custom_axis",
        signal_column=1,
    )
    assert np.allclose(mixed_selector.signal, [2.0, 3.0, 2.0])


def test_psd_rejects_negative_density():
    with pytest.raises(RydbergCSVError, match="non-negative"):
        load_psd_csv(
            b"Frequency [Hz],ASD [V/sqrt(Hz)]\n1,1\n2,-1\n3,1\n"
        )


# --- B5 · strict PSD/ASD unit parsing (product review DAG U0) ---------------
#
# Every spectrum below carries unit-valued samples, so the returned SI array
# equals the scale factor of the declared unit. Expected factors are written
# out from SI prefixes, independent of the parser under test.

def _unit_payload(frequency_header: str, spectrum_header: str) -> bytes:
    return (
        f"{frequency_header},{spectrum_header}\n1,1\n2,1\n3,1\n"
    ).encode("utf-8")


@pytest.mark.parametrize(
    ("header", "kind", "factor"),
    [
        ("Voltage PSD [nV^2/Hz]", "psd", 1e-18),
        ("Voltage PSD [uV^2/Hz]", "psd", 1e-12),
        ("Noise ASD [nV/sqrt(Hz)]", "asd", 1e-9),
        ("Noise ASD [uV/sqrt(Hz)]", "asd", 1e-6),
        ("Noise ASD [mV/sqrt(Hz)]", "asd", 1e-3),
        ("Noise ASD [V/sqrt(Hz)]", "asd", 1.0),
    ],
)
def test_ascii_spectral_units_scale_to_si(header, kind, factor):
    trace = load_psd_csv(_unit_payload("Frequency [Hz]", header))
    assert trace.input_spectrum_kind == kind
    assert trace.base_unit == "V"
    values = trace.psd if kind == "psd" else trace.asd
    np.testing.assert_allclose(values, factor, rtol=1e-12)
    if kind == "psd":
        np.testing.assert_allclose(trace.asd, np.sqrt(factor), rtol=1e-12)
    else:
        np.testing.assert_allclose(trace.psd, factor**2, rtol=1e-12)
    assert not any("not declared" in note for note in trace.provenance.assumptions)


@pytest.mark.parametrize(
    ("header", "factor"),
    [("Frequency [Hz]", 1.0), ("Frequency [kHz]", 1e3),
     ("Frequency [MHz]", 1e6), ("Frequency [GHz]", 1e9)],
)
def test_supported_frequency_prefixes_scale_to_hz(header, factor):
    trace = load_psd_csv(_unit_payload(header, "Noise ASD [V/sqrt(Hz)]"))
    np.testing.assert_allclose(trace.frequency_hz, np.array([1, 2, 3]) * factor)


def test_missing_spectral_and_frequency_units_are_explicit_assumptions():
    trace = load_psd_csv(_unit_payload("Frequency", "Noise"))
    np.testing.assert_allclose(trace.asd, 1.0)
    np.testing.assert_allclose(trace.frequency_hz, [1.0, 2.0, 3.0])
    notes = trace.provenance.assumptions
    assert any("frequency unit was not declared" in note for note in notes)
    assert any("Spectrum kind was not declared" in note for note in notes)
    assert any("Spectral-density unit was not declared" in note for note in notes)


# Counterexamples from track-b P1-6 that the retired substring matcher misread.
@pytest.mark.parametrize(
    ("header", "kind", "factor"),
    [
        ("Voltage PSD [nV\u00b2/Hz]", "psd", 1e-18),
        ("Noise ASD [nV/\u221aHz]", "asd", 1e-9),
        ("Noise ASD [nV/sqrtHz]", "asd", 1e-9),
        ("Noise ASD [uV/rtHz]", "asd", 1e-6),
        ("Noise ASD [\u00b5V/\u221aHz]", "asd", 1e-6),
        ("Noise ASD [pV/sqrt(Hz)]", "asd", 1e-12),
    ],
)
def test_unicode_and_alternate_spellings_scale_to_si(header, kind, factor):
    trace = load_psd_csv(_unit_payload("Frequency [Hz]", header))
    assert trace.input_spectrum_kind == kind
    values = trace.psd if kind == "psd" else trace.asd
    np.testing.assert_allclose(values, factor, rtol=1e-12)


def test_terahertz_axis_is_not_read_as_hertz():
    trace = load_psd_csv(_unit_payload("Frequency [THz]", "Noise ASD [V/sqrt(Hz)]"))
    np.testing.assert_allclose(trace.frequency_hz, np.array([1, 2, 3]) * 1e12)


@pytest.mark.parametrize(
    ("frequency_header", "spectrum_header", "options"),
    [
        # Case carries the SI prefix: millihertz and megavolt are not MHz and mV.
        ("Frequency [mHz]", "Noise ASD [V/sqrt(Hz)]", {}),
        ("Frequency [Hz]", "Noise ASD [MV/sqrt(Hz)]", {}),
        # Explicit but unknown or logarithmic units are not assumed to be volts.
        ("Frequency [Hz]", "Noise [dBm/Hz]", {}),
        ("Frequency [Hz]", "Noise ASD [A/sqrt(Hz)]", {}),
        # Kind and scale conflicts between header, label and arguments.
        ("Frequency [Hz]", "Noise ASD [V^2/Hz]", {}),
        ("Frequency [Hz]", "Noise [nV/sqrt(Hz)]", {"spectrum_kind": "psd"}),
        ("Frequency [Hz]", "Noise [nV/sqrt(Hz)]", {"spectral_unit": "uV/sqrt(Hz)"}),
        ("Frequency [kHz]", "Noise ASD [V/sqrt(Hz)]", {"frequency_unit": "Hz"}),
    ],
)
def test_unknown_unsupported_or_conflicting_explicit_units_are_rejected(
    frequency_header, spectrum_header, options
):
    with pytest.raises(RydbergCSVError):
        load_psd_csv(_unit_payload(frequency_header, spectrum_header), **options)


def test_rf_field_megavolt_prefix_is_not_folded_to_millivolt():
    with pytest.raises(RydbergCSVError):
        load_rf_sweep_csv(b"SAM field [MV/m],IF amplitude\n1,0.1\n2,0.2\n3,0.3\n")


def test_unit_declarations_distinguish_argument_header_and_assumed():
    trace = load_psd_csv(
        _unit_payload("Frequency [kHz]", "Noise"), spectral_unit="nV/sqrt(Hz)"
    )
    units = {item.axis: (item.unit, item.source) for item in trace.provenance.declared_units}
    assert units["frequency"] == ("kHz", "header")
    assert units["spectral-density"] == ("nV/\u221aHz", "argument")
    assumed = load_psd_csv(_unit_payload("Frequency", "Noise (ch1)"))
    sources = {item.axis: item.source for item in assumed.provenance.declared_units}
    assert sources == {"frequency": "assumed", "spectral-density": "assumed"}


def test_lower_case_spelling_is_read_in_family_and_recorded():
    trace = load_eit_csv(b"detuning_mhz,signal\n-1,2\n0,3\n1,2\n")
    np.testing.assert_allclose(trace.detuning_mhz, [-1.0, 0.0, 1.0])
    assert trace.provenance.declared_units[0].source == "header"
    assert any("'mhz' was read as MHz" in note for note in trace.provenance.assumptions)


@pytest.mark.parametrize(("header", "factor"), [("Frequency [KHz]", 1e3), ("Frequency [GHZ]", 1e9)])
def test_non_si_case_spelling_folds_only_to_a_unique_supported_unit(header, factor):
    trace = load_psd_csv(_unit_payload(header, "Noise ASD [V/sqrt(Hz)]"))
    np.testing.assert_allclose(trace.frequency_hz, np.array([1, 2, 3]) * factor)
    assert any("was read as" in note for note in trace.provenance.assumptions)


@pytest.mark.parametrize(
    ("header", "kind", "factor"),
    [
        ("Field ASD [uV/m/sqrt(Hz)]", "asd", 1e-6),
        ("Field ASD [(uV/cm)/\u221aHz]", "asd", 1e-4),
        ("Field PSD [(nV/m)^2/Hz]", "psd", 1e-18),
        ("Field PSD [V\u00b2/cm\u00b2/Hz]", "psd", 1e4),
    ],
)
def test_field_spectral_units_scale_to_volts_per_metre(header, kind, factor):
    trace = load_psd_csv(_unit_payload("Frequency [Hz]", header), quantity="field")
    assert trace.base_unit == "V/m"
    values = trace.psd if kind == "psd" else trace.asd
    np.testing.assert_allclose(values, factor, rtol=1e-12)


def test_unrecognized_header_unit_needs_and_accepts_an_explicit_argument():
    payload = _unit_payload("Frequency [Hz]", "Noise [Vrms/rtHz]")
    with pytest.raises(RydbergCSVError, match="not a recognized"):
        load_psd_csv(payload)
    trace = load_psd_csv(payload, spectral_unit="uV/sqrt(Hz)")
    np.testing.assert_allclose(trace.asd, 1e-6)
    assert any("was not recognized" in note for note in trace.provenance.assumptions)


def test_generic_quantity_keeps_arbitrary_units():
    trace = load_psd_csv(
        _unit_payload("Frequency [Hz]", "Noise ASD [counts/sqrt(Hz)]"),
        quantity="generic",
    )
    assert trace.base_unit == "arb."
    np.testing.assert_allclose(trace.asd, 1.0)


@pytest.mark.parametrize(
    ("header", "quantity"),
    [
        ("Voltage PSD [nV\u00b2/Hz]", "voltage"),
        ("Noise ASD [pV/rtHz]", "voltage"),
        ("Noise ASD [\u00b5V/sqrt(Hz)]", "voltage"),
        ("Field ASD [(uV/cm)/sqrt(Hz)]", "field"),
        ("Field PSD [(nV/m)^2/Hz]", "field"),
        ("Power ASD [mW/sqrt(Hz)]", "power"),
    ],
)
def test_header_to_si_to_display_round_trip(header, quantity):
    first = load_psd_csv(_unit_payload("Frequency [MHz]", header), quantity=quantity)
    shown = {item.axis: item.unit for item in first.provenance.declared_units}
    again = load_psd_csv(
        _unit_payload(f"Frequency [{shown['frequency']}]",
                      f"Spectrum [{shown['spectral-density']}]"),
        quantity=quantity,
    )
    assert again.input_spectrum_kind == first.input_spectrum_kind
    np.testing.assert_array_equal(again.frequency_hz, first.frequency_hz)
    np.testing.assert_array_equal(again.asd, first.asd)
    np.testing.assert_array_equal(again.psd, first.psd)


@pytest.mark.parametrize(
    ("loader", "payload", "options"),
    [
        (load_psd_csv, b"Frequency [Hz],Noise [dBV/sqrt(Hz)]\n1,-120\n2,-121\n3,-122\n", {}),
        (load_eit_csv, b"Detuning [mHz],Signal\n-1,1\n0,2\n1,1\n", {}),
        (load_rf_sweep_csv, b"Field [kV/m],Response\n1,1\n2,2\n3,3\n", {}),
        (load_rf_sweep_csv, b"Power,Response\n1,1\n2,2\n3,3\n",
         {"drive_quantity": "source_power", "drive_unit": "uW"}),
    ],
)
def test_conversion_failure_publishes_no_numbers(loader, payload, options):
    with pytest.raises(RydbergCSVError):
        loader(payload, **options)
