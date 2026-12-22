"""
Single-source alkali D-line atomic data and per-value provenance.

This leaf module imports nothing from ``gabes`` so that ``constants``,
``species`` and scheme modules can read from it statically with no circular
import or runtime binding step.

G1a holds the exact ``60eee5b`` values (zero numerical change): each record
states whether its value already matches D. A. Steck, D Line Data, revision
2.3.4 (8 August 2025), or retains an older value from an unidentified prior
revision (with empty citation fields for those rows).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ConstantRecord:
    """Provenance metadata for a single atomic line-data constant."""
    value: float
    unit: str
    source: str
    revision: str
    table: str
    printed: str
    uncertainty: str | None = None


STECK_REV_234 = "rev. 2.3.4 (2025-08-08)"
OLDER_UNIDENTIFIED = "older value, revision not identified"
_STECK_RB85 = "https://steck.us/alkalidata/rubidium85numbers.pdf"
_STECK_RB87 = "https://steck.us/alkalidata/rubidium87numbers.pdf"
_STECK_CS133 = "https://steck.us/alkalidata/cesiumnumbers.pdf"

# Single source of truth for 85Rb, 87Rb and 133Cs line data (G1a: zero value
# change; records which values already match Steck rev. 2.3.4 PDFs and which
# retain older values from an unidentified prior revision).
LINE_DATA_PROVENANCE = {
    "Rb85": {
        "I": ConstantRecord(2.5, "1", _STECK_RB85, STECK_REV_234, "Table 2", "5/2", "exact"),
        "mass_u": ConstantRecord(84.911_789_738, "u", "", OLDER_UNIDENTIFIED, "", "", None),
        "abundance": ConstantRecord(0.7217, "1", _STECK_RB85, STECK_REV_234, "Table 2", "72.17(2)%", "0.0002"),
        "A_S": ConstantRecord(1011.910_813, "MHz", _STECK_RB85, STECK_REV_234, "Table 5", "1.011 910 813 0(20) GHz", "0.0000020 MHz"),
        "A_P12": ConstantRecord(120.527, "MHz", _STECK_RB85, STECK_REV_234, "Table 5", "120.527(56) MHz", "0.056 MHz"),
        "A_P32": ConstantRecord(25.0020, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "B_P32": ConstantRecord(25.790, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "nu_D1": ConstantRecord(377.107_385_690e12, "Hz", _STECK_RB85, STECK_REV_234, "Table 4", "377.107 385 690(46) THz", "46 kHz"),
        "nu_D2": ConstantRecord(384.230_406_373e12, "Hz", _STECK_RB85, STECK_REV_234, "Table 3", "384.230 406 373(14) THz", "14 kHz"),
        "gamma_D1_mhz": ConstantRecord(5.7500, "MHz", _STECK_RB85, STECK_REV_234, "Table 4", "5.7500(56) MHz", "0.0056 MHz"),
        "gamma_D2_mhz": ConstantRecord(6.0666, "MHz", _STECK_RB85, STECK_REV_234, "Table 3", "6.0666(18) MHz", "0.0018 MHz"),
        "gJ_S": ConstantRecord(2.002_331_13, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "gJ_P12": ConstantRecord(0.666, "1", _STECK_RB85, STECK_REV_234, "Table 6", "0.666", None),
        "gJ_P32": ConstantRecord(1.3362, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "g_I": ConstantRecord(-0.000_293_640_00, "1", _STECK_RB85, STECK_REV_234, "Table 6", "-0.000 293 640 00(60)", "0.00000000060"),
        "dipole_D1_c_m": ConstantRecord(2.5377e-29, "C*m", _STECK_RB85, STECK_REV_234, "Table 7", "2.5377(12)e-29 C*m", "0.0012e-29 C*m"),
        "dipole_D2_c_m": ConstantRecord(3.58425e-29, "C*m", _STECK_RB85, STECK_REV_234, "Table 7", "3.584 25(52)e-29 C*m", "0.00052e-29 C*m"),
        "I_sat_det_eff_D1_mw_cm2": ConstantRecord(4.4876, "mW/cm^2", _STECK_RB85, STECK_REV_234, "Table 7", "4.4876(43) mW/cm^2", "0.0043 mW/cm^2"),
        "I_sat_det_eff_D2_mw_cm2": ConstantRecord(2.50399, "mW/cm^2", _STECK_RB85, STECK_REV_234, "Table 7", "2.503 99(73) mW/cm^2", "0.00073 mW/cm^2"),
        "fwm_I_sat_mw_cm2": ConstantRecord(4.484, "mW/cm^2", "", OLDER_UNIDENTIFIED, "", "", None),
    },
    "Rb87": {
        "I": ConstantRecord(1.5, "1", _STECK_RB87, STECK_REV_234, "Table 2", "3/2", "exact"),
        "mass_u": ConstantRecord(86.909_180_527, "u", "", OLDER_UNIDENTIFIED, "", "", None),
        "abundance": ConstantRecord(0.2783, "1", _STECK_RB87, STECK_REV_234, "Table 2", "27.83(2)%", "0.0002"),
        "A_S": ConstantRecord(3417.341_306, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "A_P12": ConstantRecord(407.24, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "A_P32": ConstantRecord(84.7185, "MHz", _STECK_RB87, STECK_REV_234, "Table 5", "84.7185(20) MHz", "0.0020 MHz"),
        "B_P32": ConstantRecord(12.4965, "MHz", _STECK_RB87, STECK_REV_234, "Table 5", "12.4965(37) MHz", "0.0037 MHz"),
        "nu_D1": ConstantRecord(377.107_463_380e12, "Hz", _STECK_RB87, STECK_REV_234, "Table 4", "377.107 463 380(11) THz", "11 kHz"),
        "nu_D2": ConstantRecord(384.230_484_468e12, "Hz", "", OLDER_UNIDENTIFIED, "", "", None),
        "gamma_D1_mhz": ConstantRecord(5.7500, "MHz", _STECK_RB87, STECK_REV_234, "Table 4", "5.7500(56) MHz", "0.0056 MHz"),
        "gamma_D2_mhz": ConstantRecord(6.0666, "MHz", _STECK_RB87, STECK_REV_234, "Table 3", "6.0666(18) MHz", "0.0018 MHz"),
        "gJ_S": ConstantRecord(2.002_331_13, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "gJ_P12": ConstantRecord(0.666, "1", _STECK_RB87, STECK_REV_234, "Table 6", "0.666", None),
        "gJ_P32": ConstantRecord(1.3362, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "g_I": ConstantRecord(-0.000_995_141_4, "1", _STECK_RB87, STECK_REV_234, "Table 6", "-0.000 995 141 4(10)", "0.0000000010"),
        "dipole_D1_c_m": ConstantRecord(2.5377e-29, "C*m", _STECK_RB87, STECK_REV_234, "Table 7", "2.5377(12)e-29 C*m", "0.0012e-29 C*m"),
        "dipole_D2_c_m": ConstantRecord(3.58424e-29, "C*m", _STECK_RB87, STECK_REV_234, "Table 7", "3.584 24(52)e-29 C*m", "0.00052e-29 C*m"),
        "I_sat_det_eff_D1_mw_cm2": ConstantRecord(4.4876, "mW/cm^2", _STECK_RB87, STECK_REV_234, "Table 7", "4.4876(43) mW/cm^2", "0.0043 mW/cm^2"),
        "I_sat_det_eff_D2_mw_cm2": ConstantRecord(2.50399, "mW/cm^2", _STECK_RB87, STECK_REV_234, "Table 7", "2.503 99(73) mW/cm^2", "0.00073 mW/cm^2"),
    },
    "Cs133": {
        "I": ConstantRecord(3.5, "1", _STECK_CS133, STECK_REV_234, "Table 2", "7/2", "exact"),
        "mass_u": ConstantRecord(132.905_451_961, "u", "", OLDER_UNIDENTIFIED, "", "", None),
        "abundance": ConstantRecord(1.0, "1", _STECK_CS133, STECK_REV_234, "Table 2", "100%", "exact"),
        "A_S": ConstantRecord(2298.157_943, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "A_P12": ConstantRecord(291.9201, "MHz", _STECK_CS133, STECK_REV_234, "Table 5", "291.9201(75) MHz", "0.0075 MHz"),
        "A_P32": ConstantRecord(50.275, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "B_P32": ConstantRecord(-0.53, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "nu_D1": ConstantRecord(335.116_048_807e12, "Hz", _STECK_CS133, STECK_REV_234, "Table 4", "335.116 048 807(41) THz", "41 kHz"),
        "nu_D2": ConstantRecord(351.725_718_501e12, "Hz", "", OLDER_UNIDENTIFIED, "", "", None),
        "gamma_D1_mhz": ConstantRecord(4.5612, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "gamma_D2_mhz": ConstantRecord(5.2227, "MHz", "", OLDER_UNIDENTIFIED, "", "", None),
        "gJ_S": ConstantRecord(2.002_540_32, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "gJ_P12": ConstantRecord(0.665_90, "1", _STECK_CS133, STECK_REV_234, "Table 6", "0.665 900(90)", "0.000090"),
        "gJ_P32": ConstantRecord(1.334_00, "1", "", OLDER_UNIDENTIFIED, "", "", None),
        "g_I": ConstantRecord(-0.000_398_853_95, "1", _STECK_CS133, STECK_REV_234, "Table 6", "-0.000 398 853 95(52)", "0.00000000052"),
        "dipole_D1_c_m": ConstantRecord(2.7020e-29, "C*m", _STECK_CS133, STECK_REV_234, "Table 7", "2.7020(35)e-29 C*m", "0.0035e-29 C*m"),
        "dipole_D2_c_m": ConstantRecord(3.8014e-29, "C*m", _STECK_CS133, STECK_REV_234, "Table 7", "3.8014(48)e-29 C*m", "0.0048e-29 C*m"),
        "I_sat_det_eff_D1_mw_cm2": ConstantRecord(2.5055, "mW/cm^2", _STECK_CS133, STECK_REV_234, "Table 7", "2.5055(65) mW/cm^2", "0.0065 mW/cm^2"),
        "I_sat_det_eff_D2_mw_cm2": ConstantRecord(1.6573, "mW/cm^2", _STECK_CS133, STECK_REV_234, "Table 7", "1.6573(42) mW/cm^2", "0.0042 mW/cm^2"),
    },
}
