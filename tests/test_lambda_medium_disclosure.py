"""Λ medium density, mass and transition target are disclosed (DAG I0)."""
import numpy as np
import pytest

from gabes import constants, species
from gabes.schemes import get
from gabes.schemes.absorption import LAMBDA_GENERIC, _medium_from_params, medium_disclosure_rows


def test_natural_rb_at_50c_shows_total_and_rb85_share():
    medium = _medium_from_params({"species": "Rb (natural)", "temp_c": 50.0, "line": "D1"})
    d = medium["disclosure"]
    assert d["density_m3"] == medium["N"] == pytest.approx(1.467501219e17, rel=1e-9)
    assert d["isotope_density_m3"]["⁸⁵Rb"] == pytest.approx(1.059095630e17, rel=1e-9)
    assert sum(d["isotope_density_m3"].values()) == pytest.approx(medium["N"], rel=1e-15)
    assert d["density_over_natural_rb85"] == pytest.approx(1.385617, abs=5e-7)
    assert d["mass_u"] == pytest.approx(medium["mass"] / constants.ATOMIC_MASS_UNIT)
    assert "abundance-weighted" in d["mass_basis"] and d["transition_isotope"] == "⁸⁵Rb"
    assert "not modelled separately" in d["transition_target"]


def test_generic_and_pure_cells_say_what_they_use():
    T = 50.0
    generic = _medium_from_params({"species": LAMBDA_GENERIC, "temp_c": T, "line": "D2"})["disclosure"]
    assert generic["density_m3"] == pytest.approx(species.rb85_natural_density(T + 273.15))
    assert generic["density_over_natural_rb85"] == 1.0
    assert "⁸⁷Rb atoms are not counted" in generic["density_basis"]
    assert "line selector does not change them" in generic["transition_target"]
    for key, label in (("⁸⁵Rb", "⁸⁵Rb"), ("⁸⁷Rb", "⁸⁷Rb"), ("¹³³Cs", "¹³³Cs")):
        d = _medium_from_params({"species": key, "temp_c": T, "line": "D1"})["disclosure"]
        assert list(d["isotope_density_m3"]) == [label] and "isotopically pure" in d["density_basis"]
        assert d["transition_isotope"] == label and d["mass_basis"] == f"{label} mass"


def test_disclosure_does_not_change_the_medium_values():
    # Values that enter the model are exactly the historical expressions.
    T = 50.0 + 273.15
    m = _medium_from_params({"species": "Rb (natural)", "temp_c": 50.0})
    comps = species.SPECIES["Rb (natural)"]
    assert m["N"] == sum(species.number_density(i, T) * w for i, w in comps)
    assert m["mass"] == sum(i.mass * w for i, w in comps) / sum(w for _, w in comps)
    g = _medium_from_params({"species": LAMBDA_GENERIC, "temp_c": 50.0})
    assert g["N"] == species.rb85_natural_density(T) and g["mass"] == constants.MASS_85RB


@pytest.mark.parametrize("name", ["eit", "at", "cpt"])
def test_eit_at_cpt_tables_and_readouts_carry_the_record(name):
    scheme = get(name)
    params = dict(scheme.defaults(), species="Rb (natural)", temp_c=50.0)
    raw = scheme.compute(params)
    view = scheme.observables(raw, params, include_figures=False)
    readout = view["lambda_readout"]["medium"]
    assert readout["density_m3"] == raw["N"]
    markdown = view["tables"][0]["markdown"]
    for label, value in medium_disclosure_rows(readout):
        assert f"| {label} | {value} |" in markdown
    assert "| Density by isotope | ⁸⁵Rb " in markdown and "⁸⁷Rb" in markdown
    assert medium_disclosure_rows(None) == []
