"""
Single-source guards for the atomic-data layer.

`species` holds the vapor pressure, densities and β; `hyperfine` is its ⁸⁵Rb D1
view; `angular` holds the Racah algebra. `constants` keeps legacy ⁸⁵Rb D1
values whose deviations from the species record are pinned here, so changing
either side is a visible decision (checklist
`atomic-data-legacy-value-unification`).

    python -m pytest -q tests/test_atomic_data.py
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from gabes import angular, atoms, constants, hyperfine, line_data, species, zeeman  # noqa: E402
from gabes.schemes import magneto  # noqa: E402

TEMPS = np.linspace(250.0, 480.0, 47)


def test_hyperfine_is_a_bitwise_view_of_species():
    assert hyperfine.BETA_SELF == species.BETA_SELF
    assert hyperfine.vapor_pressure_pa is species.rb_vapor_pressure_pa
    for T in TEMPS:
        assert hyperfine.number_density(T) == species.number_density(species.RB85, T)
    N = np.array([0.0, 1e15, 3.3e17, 2e19, 7e19])
    np.testing.assert_array_equal(
        hyperfine.self_broadened_gamma(N),
        constants.GAMMA + species.self_broadening(species.RB85, N))


def test_self_broadening_omits_unsupported_cesium_coefficient():
    densities = np.array([0., 1e15, 2e19, 1e22])
    np.testing.assert_array_equal(species.self_broadening(species.CS133, densities),
                                  np.zeros_like(densities))
    assert species.self_broadening(species.CS133, 1e22) == 0.0
    np.testing.assert_array_equal(species.self_broadening(species.RB85, densities),
                                  species.BETA_SELF * densities)


def test_data_layer_imports_without_level_schemes():
    probe = ("import sys, gabes.hyperfine; "
             "print(sorted(m for m in sys.modules if m.startswith('gabes')))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    # beam and line_data are leaves: species converts pump power with beam and
    # reads line constants from line_data.
    assert out.strip() == str(["gabes", "gabes.angular", "gabes.beam", "gabes.constants",
                               "gabes.hyperfine", "gabes.line_data", "gabes.species"])


def test_angular_algebra_has_one_home():
    assert zeeman.clebsch_gordan is angular.clebsch_gordan
    assert species.wigner6j is angular.wigner6j
    assert species.wigner3j is angular.wigner3j


def test_steck_density_is_the_second_convention():
    assert atoms.rb85_density is species.rb85_natural_density
    assert atoms.rb85_density(363.15) == (
        species.RB85.abundance * species.number_density(species.RB85, 363.15))
    ratio = [species.rb85_steck_density(T) / species.number_density(species.RB85, T)
             for T in np.linspace(313.15, 393.15, 9)]
    assert 0.50 < min(ratio) and max(ratio) < 0.60


def test_rubidium_ground_electronic_g_factors_match_steck():
    assert species.RB85.gJ_S == species.RB87.gJ_S == 2.002331070


@pytest.mark.parametrize("legacy, record, deviation", [
    (constants.GAMMA_2PI, species.RB85.gamma_D1_mhz * 1e6, 0.0),
    (constants.MASS_85RB, species.RB85.mass, 0.0),
    (constants.NU_EXCITED_HF_D1,
     3.0 * species.RB85.A_P12 * 1e6, 0.0),
    (constants.NU_GROUND_HF, 3.0 * species.RB85.A_S * 1e6, 0.0),
    (constants.NU_D1_85RB, species.RB85.nu_D1, 0.0),
    (constants.RB85_ABUNDANCE, species.RB85.abundance, 0.0),
])
def test_legacy_constants_deviate_only_as_documented(legacy, record, deviation):
    assert legacy / record - 1.0 == pytest.approx(deviation, rel=1e-6, abs=1e-15)


@pytest.mark.parametrize("iso", [species.RB85, species.RB87, species.CS133])
def test_lande_gf_matches_the_j_half_closed_form(iso):
    I, gJ, gI = iso.I, iso.gJ_S, iso.g_I
    upper = species.lande_gf(gJ, gI, I, 0.5, I + 0.5)
    lower = species.lande_gf(gJ, gI, I, 0.5, I - 0.5)
    assert upper == pytest.approx((gJ + 2 * I * gI) / (2 * I + 1), rel=1e-14)
    assert lower == pytest.approx((-gJ + (2 * I + 2) * gI) / (2 * I + 1), rel=1e-14)
    assert species.lande_gf(gJ, gI, I, 0.5, 0) == 0.0


CONSTANTS_FLOAT_HEX_PIN = {
    "ATOMIC_MASS_UNIT": "0x1.071f778ed6aafp-89",
    "A_P12_85RB_MHZ": "0x1.e21ba5e353f7dp+6",
    "C_LIGHT": "0x1.1de784a000000p+28",
    "DIPOLE_D1": "0x1.015a756cad23dp-95",
    "ELEMENTARY_CHARGE": "0x1.7a4da290c1653p-63",
    "EPS_0": "0x1.37876f1206634p-37",
    "GAMMA": "0x1.13a31dc2158c8p+25",
    "GAMMA_2PI": "0x1.5ef3c00000000p+22",
    "GAMMA_GG": "0x1.32cbd0fba43a7p+19",
    "GAMMA_GG_2PI": "0x1.86a0000000000p+16",
    "HBAR": "0x1.185a7057c690dp-113",
    "I_SAT": "0x1.67020c49ba5e3p+5",
    "KB": "0x1.0b0e6d55e647cp-76",
    "K_VEC": "0x1.e265897b49166p+22",
    "LINE_STRENGTH_FACTOR": "0x1.0000000000000p+0",
    "MASS_85RB": "0x1.5d18f399f31cep-83",
    "MU_B": "0x1.66c558e2727a4p-77",
    "NEON_BUFFER_BROADENING_MHZ_PER_TORR": "0x1.f47ae147ae148p+1",
    "NU_D1_85RB": "0x1.56fa27c427900p+48",
    "NU_EXCITED_HF_D1": "0x1.58d49c8000000p+28",
    "NU_GROUND_HF": "0x1.69e333ae00000p+31",
    "NU_HF": "0x1.69e333ae00000p+31",
    "OMEGA_D1": "0x1.0d5fa6cb947b3p+51",
    "OMEGA_EXCITED_HF": "0x1.0ed449d51c509p+31",
    "OMEGA_HF": "0x1.1c39ccf450354p+34",
    "PLANCK": "0x1.b860bde023111p-111",
    "RB85_ABUNDANCE": "0x1.7182a9930be0ep-1",
    "RB_GROUND_COHERENCE_XSECTION": "0x1.1863f87548d16p-59",
    "WAVELENGTH_D1_85RB": "0x1.aacd1576d8198p-21",
}


def test_g1a_line_data_is_a_leaf_module():
    source = (ROOT / "gabes" / "line_data.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in line_data.py: {node.module}"
            assert not (node.module or "").startswith("gabes"), node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("gabes"), alias.name
    assert line_data.LINE_DATA_PROVENANCE is species.LINE_DATA_PROVENANCE
    assert magneto.D1_ISAT_MW_CM2 == species.LINE_DATA_PROVENANCE["Rb87"]["I_sat_det_eff_D1_mw_cm2"].value


def test_g1a_constants_float_hex_pin():
    actual = {
        k: float(getattr(constants, k)).hex()
        for k in sorted(dir(constants))
        if k.isupper() and isinstance(getattr(constants, k), (int, float))
    }
    assert actual == CONSTANTS_FLOAT_HEX_PIN


@pytest.mark.parametrize("entry_module", [
    "gabes.line_data",
    "gabes.constants",
    "gabes.species",
    "gabes.beam",
    "gabes.hyperfine",
    "gabes.schemes.magneto",
])
def test_g1a_all_data_layer_import_orders_bind_identical_rb85_constants(entry_module):
    pin_repr = repr(CONSTANTS_FLOAT_HEX_PIN)
    probe = (
        f"import {entry_module}, gabes.constants as c, gabes.species as s; "
        f"pin = {pin_repr}; "
        "got = {k: float(getattr(c, k)).hex() for k in sorted(dir(c)) "
        "if k.isupper() and isinstance(getattr(c, k), (int, float))}; "
        "assert got == pin, set(got.items()) ^ set(pin.items()); "
        "assert c.MASS_85RB == s.RB85.mass; "
        "assert c.NU_D1_85RB == s.RB85.nu_D1; "
        "assert c.GAMMA_2PI == s.RB85.gamma_D1_mhz * 1e6; "
        "assert c.A_P12_85RB_MHZ == s.RB85.A_P12; "
        "assert c.NU_GROUND_HF == 3.0 * s.RB85.A_S * 1e6; "
        "assert c.DIPOLE_D1 == s.RB85.dipole_D1; "
        "assert c.RB85_ABUNDANCE == s.RB85.abundance; "
        "assert c.I_SAT == (s.LINE_DATA_PROVENANCE['Rb85']['fwm_I_sat_mw_cm2'].value * 1e-3) * 1e4; "
        "print('OK')"
    )
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    assert out.strip() == "OK"


@pytest.mark.parametrize("name", ["Rb85", "Rb87", "Cs133"])
def test_g1a_provenance_covers_every_isotope_and_pump_isat_entry(name):
    table = species.LINE_DATA_PROVENANCE[name]
    required = (
        "I", "mass_u", "abundance", "A_S", "A_P12", "A_P32", "B_P32",
        "nu_D1", "nu_D2", "gamma_D1_mhz", "gamma_D2_mhz",
        "gJ_S", "gJ_P12", "gJ_P32", "g_I",
        "dipole_D1_c_m", "dipole_D2_c_m",
        "I_sat_det_eff_D1_mw_cm2", "I_sat_det_eff_D2_mw_cm2",
    )
    if name == "Rb85":
        required += ("fwm_I_sat_mw_cm2",)
    assert set(required).issubset(table)
    for key in required:
        rec = table[key]
        assert rec.revision == species.STECK_REV_234, (name, key)
        assert rec.source.startswith("https://steck.us/alkalidata/"), (name, key)
        assert rec.table and rec.printed, (name, key)
    iso = species.ISOTOPES[name]
    assert iso.I == table["I"].value
    assert iso.mass == table["mass_u"].value * constants.ATOMIC_MASS_UNIT
    assert iso.abundance == table["abundance"].value
    for attr in ("A_S", "A_P12", "A_P32", "B_P32", "nu_D1", "nu_D2",
                 "gamma_D1_mhz", "gamma_D2_mhz", "gJ_S", "gJ_P12", "gJ_P32", "g_I"):
        assert getattr(iso, attr) == table[attr].value, (name, attr)
    assert iso.dipole_D1 == table["dipole_D1_c_m"].value
    assert iso.dipole_D2 == table["dipole_D2_c_m"].value
    for line in ("D1", "D2"):
        assert (species.pump_saturation_intensity(iso, line)
                == 10.0 * table[f"I_sat_det_eff_{line}_mw_cm2"].value)
    if name == "Rb85":
        assert (species.LINE_DATA_PROVENANCE["Rb85"]["fwm_I_sat_mw_cm2"]
                is species.LINE_DATA_PROVENANCE["Rb85"]["I_sat_det_eff_D1_mw_cm2"])
        assert constants.I_SAT == species.pump_saturation_intensity(iso, "D1")


@pytest.mark.parametrize("name", ["Rb85", "Rb87", "Cs133"])
@pytest.mark.parametrize("line", ["D1", "D2"])
def test_g1b_reduced_dipole_matches_linewidth_and_frequency_within_uncertainty(name, line):
    """Cross-table check linking Tables 3/4 (nu, Gamma) to Table 7 (dipole).

    |<J||er||J'>|^2 = (2J'+1)/(2J+1) * 3 pi eps0 hbar c^3 Gamma / omega^3.
    Under the pre-G1b Cs widths (4.5612, 5.2227 MHz) Cs D1 fails this bound;
    under Steck rev. 2.3.4 (4.575, 5.234 MHz) all six lines pass.
    """
    iso = species.ISOTOPES[name]
    Je, nu, gamma_mhz, _, _ = iso.line(line)
    gamma = 2.0 * np.pi * gamma_mhz * 1e6
    omega = 2.0 * np.pi * nu
    d_implied = np.sqrt(
        ((2 * Je + 1) / (2 * iso.Jg + 1))
        * 3.0 * np.pi * constants.EPS_0 * constants.HBAR * (constants.C_LIGHT ** 3)
        * gamma / (omega ** 3)
    )
    rec = species.LINE_DATA_PROVENANCE[name][f"dipole_{line}_c_m"]
    unc = float(rec.uncertainty.split()[0])
    assert abs(d_implied - rec.value) <= unc, (name, line, d_implied, rec.value, unc)


def test_g1a_printed_strings_match_recorded_values_and_uncertainties():
    units = {"THz": 1e12, "GHz": 1e9, "MHz": 1e6, "kHz": 1e3, "Hz": 1.0}
    norm = lambda s: re.sub(r"[\s\u2009\u202f]", "", s).replace("−", "-")
    checked = 0
    for iso_name, recs in species.LINE_DATA_PROVENANCE.items():
        for key, rec in recs.items():
            if rec.revision != species.STECK_REV_234:
                continue
            core = norm(re.split(r"e-29| THz| GHz| MHz| u$| mW|%", rec.printed)[0])
            match = re.search(r"^(-?[\d.]+)\((\d+)\)$", core)
            if not match or not rec.uncertainty or rec.uncertainty == "exact":
                continue
            decimals = len(match.group(1).split(".")[1])
            expected_unc = int(match.group(2)) * 10 ** (-decimals)
            expected_val = float(match.group(1))
            unit_match = re.search(r"(THz|GHz|MHz)", rec.printed)
            if "%" in rec.printed:
                expected_unc /= 100.0
                expected_val /= 100.0
            if "e-29" in rec.printed:
                expected_unc *= 1e-29
                expected_val *= 1e-29
            got_match = re.match(r"([\d.eE+-]+)\s*(\S*)", rec.uncertainty)
            assert got_match, (iso_name, key, rec.uncertainty)
            got_unc = float(got_match.group(1))
            if unit_match:
                expected_unc *= units[unit_match.group(1)]
                got_unc *= units.get(got_match.group(2), 1.0)
                expected_val *= units[unit_match.group(1)] / (1.0 if rec.unit == "Hz" else 1e6)
            assert abs(got_unc - expected_unc) <= 1e-6 * expected_unc, (
                iso_name, key, rec.printed, rec.uncertainty, expected_unc)
            assert abs(expected_val - rec.value) <= 4e-15 * abs(expected_val), (
                iso_name, key, rec.value, expected_val)
            checked += 1
    assert checked >= 30


@pytest.mark.parametrize("name", ["Rb85", "Rb87", "Cs133"])
@pytest.mark.parametrize("line", ["D1", "D2"])
def test_g1a_dipole_sum_rule_decay_sums_and_forbidden_transitions(name, line):
    iso = species.ISOTOPES[name]
    structure = species.level_structure(name, line)
    Je = iso.line(line)[0]
    ground_fs = species.f_values(iso.I, iso.Jg)
    excited_fs = species.f_values(iso.I, Je)

    # Dipole sum rule: sum_q C_q^T C_q == I_excited (rtol/atol 1e-12).
    closure = sum(c.T @ c for c in structure.dipoles.values())
    np.testing.assert_allclose(closure, np.eye(len(structure.excited)), rtol=1e-12, atol=1e-12)

    # Selection rule: m' - m != q entries strictly zero.
    for q, mat in structure.dipoles.items():
        for ig, (_, mg) in enumerate(structure.ground):
            for ie, (_, me) in enumerate(structure.excited):
                if abs((me - mg) - q) > 1e-9:
                    assert mat[ig, ie] == 0.0

    # Forbidden transitions (|Fg - Fe| > 1 or Fg == Fe == 0) are strictly zero.
    ground_f_arr = np.array([f for f, _ in structure.ground])
    excited_f_arr = np.array([f for f, _ in structure.excited])
    for fg in ground_fs:
        for fe in excited_fs:
            if abs(fg - fe) > 1 or (fg == 0 and fe == 0):
                assert species.line_strength(fg, fe, iso.I, iso.Jg, Je) == 0.0
                assert species.cf2(fg, fe, iso.I, iso.Jg, Je) == 0.0
                for mat in structure.dipoles.values():
                    block = mat[np.ix_(ground_f_arr == fg, excited_f_arr == fe)]
                    np.testing.assert_array_equal(block, 0.0)

    # Unnormalized squared dipole-block totals equal (2*Fe + 1) independently of
    # hyperfine_decay's normalization step, and branching ratios match the
    # Wigner-6j closed form (2*Fg + 1)*(2*Je + 1)*{Je Jg 1; Fg Fe I}^2.
    decay = species.hyperfine_decay(iso, line)
    decay_map = {(e_idx, g_idx): rate for e_idx, g_idx, rate in decay}
    for ie, fe in enumerate(excited_fs, start=len(ground_fs)):
        raw_total = sum(
            np.sum(c[np.ix_(ground_f_arr == fg, excited_f_arr == fe)] ** 2)
            for fg in ground_fs
            for c in structure.dipoles.values()
        )
        assert raw_total == pytest.approx(2 * fe + 1, rel=1e-12, abs=1e-12)
        total = sum(rate for e_idx, _g_idx, rate in decay if e_idx == ie)
        assert total == pytest.approx(structure.gamma, rel=1e-12, abs=0.0)
        for ig, fg in enumerate(ground_fs):
            sixj = angular.wigner6j(Je, iso.Jg, 1, fg, fe, iso.I)
            expected_branch = (2 * fg + 1) * (2 * Je + 1) * sixj * sixj
            actual_branch = decay_map.get((ie, ig), 0.0) / structure.gamma
            assert actual_branch == pytest.approx(expected_branch, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("name", ["Rb85", "Rb87", "Cs133"])
def test_g1a_centroid_weighted_hyperfine_energies_sum_to_zero(name):
    iso = species.ISOTOPES[name]
    for J, A, B in (
        (0.5, iso.A_S, 0.0),
        (0.5, iso.A_P12, 0.0),
        (1.5, iso.A_P32, iso.B_P32),
    ):
        fs = species.f_values(iso.I, J)
        energies = [species.hf_energy_mhz(A, B, iso.I, J, F) for F in fs]
        weighted = sum((2 * F + 1) * E for F, E in zip(fs, energies))
        scale = max(abs(E) for E in energies)
        assert abs(weighted) <= 1e-12 * scale


@pytest.mark.parametrize("name,line,expected", [
    ("Rb85", "D1", {(3, 3): 4 / 9, (2, 3): 7 / 9, (3, 2): 5 / 9, (2, 2): 2 / 9}),
    ("Rb85", "D2", {(3, 4): 9 / 14, (2, 3): 14 / 45, (3, 3): 5 / 18,
                    (2, 2): 7 / 18, (3, 2): 5 / 63, (2, 1): 3 / 10}),
    ("Rb87", "D1", {(2, 2): 1 / 2, (1, 2): 5 / 6, (2, 1): 1 / 2, (1, 1): 1 / 6}),
    ("Rb87", "D2", {(2, 3): 7 / 10, (1, 2): 5 / 12, (2, 2): 1 / 4,
                    (1, 1): 5 / 12, (2, 1): 1 / 20, (1, 0): 1 / 6}),
    ("Cs133", "D1", {(4, 4): 5 / 12, (3, 4): 3 / 4, (4, 3): 7 / 12, (3, 3): 1 / 4}),
    ("Cs133", "D2", {(4, 5): 11 / 18, (3, 4): 15 / 56, (4, 4): 7 / 24,
                     (3, 3): 3 / 8, (4, 3): 7 / 72, (3, 2): 5 / 14}),
])
def test_g1a_steck_table_8_relative_line_strengths(name, line, expected):
    iso = species.ISOTOPES[name]
    Je = iso.line(line)[0]
    for (fg, fe), fraction in expected.items():
        actual = species.line_strength(fg, fe, iso.I, iso.Jg, Je)
        assert actual == pytest.approx(fraction, rel=1e-12, abs=1e-12)
