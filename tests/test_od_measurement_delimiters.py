"""Measurement CSV separators and explicit column choice (DAG R07c)."""
import codecs

import numpy as np
import pytest

from gabes.experimental_csv import ExperimentalCSVError
from gabes.od_measurement import MEASUREMENT_DELIMITERS, load_measurement, prepare_measurement_upload

ROWS = [(i + 1, .1 * i, .05 * i + .2) for i in range(40)]


def table(separator, header=("Index", "Frequency GHz", "Transmission")):
    lines = [separator.join(header)] + [separator.join(repr(float(v)) for v in row) for row in ROWS]
    return "\n".join(lines)


def loaded(upload):
    return load_measurement(upload, denoise=False)


@pytest.mark.parametrize("name", ["tab", "semicolon"])
def test_tab_and_semicolon_tables_load_like_comma(name):
    separator = MEASUREMENT_DELIMITERS[name]
    comma = loaded(prepare_measurement_upload(table(",").encode()))
    upload = prepare_measurement_upload(table(separator).encode(), delimiter=separator)
    other = loaded(upload)
    assert upload.columns == ("Frequency GHz", "Transmission")
    assert upload.metadata["delimiter"] == name
    np.testing.assert_array_equal(other.detuning, comma.detuning)
    np.testing.assert_array_equal(other.raw_signal, comma.raw_signal)
    np.testing.assert_allclose(other.detuning[:3], [0., .1, .2])


def test_without_a_separator_choice_a_tab_table_still_fails_as_before():
    with pytest.raises(ExperimentalCSVError):
        loaded(prepare_measurement_upload(table("\t").encode()))


def test_default_comma_import_is_byte_identical():
    data = table(",").encode()
    upload = prepare_measurement_upload(data)
    assert upload.metadata == {"encoding": "utf-8-sig"}
    assert prepare_measurement_upload(data, delimiter=",") == upload


def test_quoted_separator_inside_a_cell():
    text = '"Frequency, GHz",Transmission\n' + "\n".join(f"{.1 * i!r},{.05 * i + .2!r}" for i in range(40))
    upload = prepare_measurement_upload(text.encode())
    assert upload.columns == ("Frequency, GHz", "Transmission") and upload.x_unit == "GHz"
    text = '"Frequency; GHz";Transmission\n' + "\n".join(f"{.1 * i!r};{.05 * i + .2!r}" for i in range(40))
    upload = prepare_measurement_upload(text.encode(), delimiter=";")
    assert upload.columns == ("Frequency; GHz", "Transmission")
    np.testing.assert_allclose(loaded(upload).raw_signal[:2], [.2, .25])


@pytest.mark.parametrize("encoding, recorded", [("utf-8", "utf-8-sig"), ("cp949", "cp949")])
def test_korean_headers_keep_the_encoding_order(encoding, recorded):
    text = "인덱스;주파수 GHz;투과율\n" + "\n".join(";".join(repr(float(v)) for v in row) for row in ROWS)
    upload = prepare_measurement_upload(text.encode(encoding), delimiter=";",
                                        columns=("주파수 GHz", "투과율"))
    assert upload.metadata["encoding"] == recorded
    assert upload.columns == ("주파수 GHz", "투과율") and upload.x_unit == "GHz"
    np.testing.assert_allclose(loaded(upload).raw_signal[:2], [.2, .25])


def test_utf16_with_bom_still_decodes_first():
    text = table("\t")
    upload = prepare_measurement_upload(codecs.BOM_UTF16_LE + text.encode("utf-16-le"), delimiter="\t")
    assert upload.metadata["encoding"].startswith("utf-16")
    np.testing.assert_allclose(loaded(upload).detuning[:2], [0., .1])


def test_explicit_columns_by_index_or_label():
    data = table(",").encode()
    by_index = prepare_measurement_upload(data, columns=(0, 2))
    assert by_index.columns == ("Index", "Transmission")
    assert by_index.metadata["column_selection"] == [0, 2]
    np.testing.assert_allclose(loaded(by_index).detuning[:3], [1., 2., 3.])
    by_label = prepare_measurement_upload(data, columns=("Frequency GHz", "Transmission"))
    automatic = prepare_measurement_upload(data)
    np.testing.assert_array_equal(loaded(by_label).detuning, loaded(automatic).detuning)


@pytest.mark.parametrize("columns, message", [
    ((1, 1), "differ"), ((0, 5), "outside"), (("Missing", "Transmission"), "exactly one"), ((0,), "exactly one X")])
def test_invalid_column_choices_are_rejected(columns, message):
    with pytest.raises(ExperimentalCSVError, match=message):
        prepare_measurement_upload(table(",").encode(), columns=columns)


def test_unknown_separator_is_rejected():
    with pytest.raises(ExperimentalCSVError, match="separator"):
        prepare_measurement_upload(table("|").encode(), delimiter="|")
