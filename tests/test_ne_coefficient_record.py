"""Default and measured Ne coefficients are kept apart in display and records (DAG N0)."""
import pytest

from gabes import collisions
from gabes.schemes import get
from gabes.schemes.absorption import ODScheme

LEGACY, MEASURED = collisions.LEGACY_COLLISIONS, collisions.REFERENCE_COLLISIONS


@pytest.mark.parametrize("line,shift", [("D1", -22.0), ("D2", -42.0)])
def test_rb85_at_20_torr_and_393_k(line, shift):
    r = collisions.coefficient_record("Rb85", line, 20.0, 393.15)
    assert r["applied"] == LEGACY and r["applied_is_default"]
    assert r["default"]["fwhm_mhz"] == pytest.approx(78.2) and r["default"]["shift_mhz"] == 0.0
    assert r["measured"]["fwhm_mhz"] == pytest.approx(200.0)
    assert r["measured"]["shift_mhz"] == pytest.approx(shift)
    assert r["support"] == dict(coefficient_available=True, pressure_in_reference_range=True,
                                temperature_matches_reference=True, segmented_cell=False)


def test_zero_pressure_gives_zero_for_both():
    r = collisions.coefficient_record("Rb87", "D1", 0.0, 393.15, applied=MEASURED)
    assert r["default"]["fwhm_mhz"] == r["measured"]["fwhm_mhz"] == 0.0
    assert r["measured"]["shift_mhz"] == 0.0 and not r["applied_is_default"]


def test_support_range_temperature_and_segmented_cell():
    r = collisions.coefficient_record("Rb85", "D1", 25.0, 343.15, segmented=True)
    assert r["support"]["pressure_in_reference_range"] is False
    assert r["support"]["temperature_matches_reference"] is False
    scope = dict(collisions.coefficient_rows(r))["Measured Ne reference scope"]
    assert "pressure outside it" in scope and "temperature transfer unvalidated" in scope
    assert "segmented cell" in scope
    missing = collisions.coefficient_record("Rb85", "D1", 5.0, 393.15, gas="Ar")
    assert missing["measured"] is None and missing["default"]["supported"] is False
    assert dict(collisions.coefficient_rows(missing))["Measured Ne width / shift"].startswith("no reference")
    with pytest.raises(ValueError):
        collisions.coefficient_record("Rb85", "D1", 1.0, 300.0, applied="other")


def test_rows_name_both_coefficients_and_what_is_applied():
    rows = dict(collisions.coefficient_rows(collisions.coefficient_record("Rb85", "D1", 20.0, 393.15)))
    assert rows["Ne coefficients applied"] == "default (legacy) at 20 Torr"
    assert rows["Default Ne width / shift"].startswith("3.91 / +0.00 MHz/Torr")
    assert rows["Measured Ne width / shift"].startswith("10.00 / -1.10 MHz/Torr")
    none = collisions.coefficient_record("Rb85", "D1", 20.0, 393.15, legacy_applied=False)
    assert dict(collisions.coefficient_rows(none))["Default Ne width / shift"] == (
        "none: the default applies no Ne term")


@pytest.mark.parametrize("model", ["85Rb D1 hyperfine", "single 2-level"])
@pytest.mark.parametrize("mode", [LEGACY, MEASURED])
def test_od_scheme_records_and_shows_both(model, mode):
    scheme = ODScheme()
    params = dict(scheme.defaults(), model=model, ne_pressure_torr=20.0, optical_collision_model=mode)
    raw = scheme.compute(params)
    record = raw["ne_coefficients"]
    assert record["applied"] == mode and record["default"]["applies_ne"]
    view = scheme.observables(raw, params, include_figures=False)
    markdown = "".join(table["markdown"] for table in view["tables"])
    assert "| Default Ne width / shift |" in markdown and "| Measured Ne width / shift |" in markdown
    assert view["ne_coefficients"] == record
    zero = scheme.observables(scheme.compute(dict(params, ne_pressure_torr=0.0)), params,
                              include_figures=False)
    assert "Ne width" not in "".join(table["markdown"] for table in zero["tables"])


def test_lambda_default_applies_no_ne_term():
    scheme = get("eit")
    params = dict(scheme.defaults(), ne_pressure_torr=20.0)
    raw = scheme.compute(params)
    record = raw["ne_coefficients"]
    assert record["applied_is_default"] and not record["default"]["applies_ne"]
    view = scheme.observables(raw, params, include_figures=False)
    assert "none: the default applies no Ne term" in view["tables"][0]["markdown"]
    assert view["lambda_readout"]["ne_coefficients"] == record


@pytest.mark.parametrize("mode", [LEGACY, MEASURED])
def test_sas_records_every_isotope_and_shows_tables_only_with_buffer_gas(mode):
    scheme = get("sas")
    params = dict(scheme.defaults(), ne_pressure_torr=20.0, optical_collision_model=mode)
    raw = scheme.compute(params)
    assert set(raw["ne_coefficients"]) >= {"Rb85"}
    view = scheme.observables(raw, params, include_figures=False)
    titles = [table["title"] for table in view["tables"]]
    assert any(title.endswith("Ne coefficients") for title in titles)
    assert view["optical_readout"]["ne_coefficients"] == raw["ne_coefficients"]
    quiet = scheme.observables(scheme.compute(dict(params, ne_pressure_torr=0.0)), params,
                               include_figures=False)
    assert not any(t["title"].endswith("Ne coefficients") for t in quiet["tables"])
