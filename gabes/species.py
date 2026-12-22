"""
Alkali species / D-line data and a saturated-absorption manifold builder.

This module contains atomic data and pure helpers. The OBE solve is in `core`;
the SAS model is in `schemes/sas.py`.

What it provides
  * Per-isotope hyperfine constants (magnetic-dipole A, electric-quadrupole B)
    for the 5S/6S ground and the nP_{1/2} (D1) / nP_{3/2} (D2) excited states,
    optical line-centre (centroid) frequencies, masses, natural linewidths,
    isotopic abundances and electronic/nuclear g-factors (`lande_gf` → g_F) —
    for ⁸⁵Rb, ⁸⁷Rb and ¹³³Cs.
  * The Casimir hyperfine-energy formula → every F level placed exactly from A, B
    (no per-line hard-coded tables; self-validating against the known Rb ground /
    excited splittings already in `constants`/`hyperfine`).
  * Relative hyperfine line strengths S(Fg→Fe) from a Wigner-6j (Racah formula,
    `angular`), which set (i) the weak-probe line weights, (ii) the relative pump
    Rabi frequencies and (iii) the spontaneous-emission branching ratios — the
    last being what drives hyperfine optical pumping (the inverted crossovers).
  * Vapor-pressure densities and the Rb self-broadening coefficient. This is the
    single source: `hyperfine` (the ⁸⁵Rb D1 AutoOD view) and `atoms` re-use it.
  * `level_structure(isotope, line)` → the Zeeman-resolved |F, m⟩ sublevels and
    signed dipoles C_q (Σ_q C_q†C_q = I_excited) that `magneto_multilevel`
    builds on.
  * `build_manifold(isotope, line)` → an `atoms.AtomModel` carrying the full
    {Fg}×{Fe} level scheme with CG-branched decay *and* a transit-time relaxation
    toward the thermal ground distribution (regularises the pumping), plus the
    transition table the scheme needs.

References
  [1] Daniel A. Steck, "Rubidium 85 / 87 D Line Data" and "Cesium D Line Data,"
      http://steck.us/alkalidata. (Hyperfine A/B, centroids, masses, linewidths.)
  [2] D. A. Smith and I. G. Hughes, "The role of hyperfine pumping in multilevel
      systems exhibiting saturated absorption," Am. J. Phys. 72, 631 (2004).
      (Multilevel SAS, hyperfine pumping → enhanced/inverted crossovers, transit.)
  [3] K. B. MacAdam, A. Steinbach, C. Wieman, Am. J. Phys. 60, 1098 (1992) and
      D. W. Preston, Am. J. Phys. 64, 1432 (1996). (Rb saturated-absorption,
      crossover bookkeeping.)
"""
import functools
import math
from dataclasses import dataclass, field

import numpy as np

from . import beam, constants
from .angular import clebsch_gordan, wigner3j, wigner6j
from .line_data import (ConstantRecord, LINE_DATA_PROVENANCE,
                        OLDER_UNIDENTIFIED, STECK_REV_234)

MHZ = 2 * np.pi * 1e6          # MHz → rad/s
_AMU = constants.ATOMIC_MASS_UNIT
_LG, _LE, _SE = 0, 1, 0.5      # alkali D line: nS → nP orbital, electron spin ½

# Self-broadening coefficient β/2π = 0.69e-7 Hz·cm³ (Rb; AutoOD).
BETA_SELF = 2 * np.pi * 0.69e-7 * 1e-6        # rad·s⁻¹·m³


# =====================================================================
# Hyperfine line strengths
# =====================================================================
def line_strength(Fg, Fe, I, Jg, Je):
    """
    Relative hyperfine transition strength S(Fg→Fe) (summed over m sublevels):
        S = (2Fe+1)(2Jg+1) { Jg Je 1 ; Fe Fg I }².
    Proportional to |⟨Fe‖er‖Fg⟩|²; sets line weights, Rabi² and decay branching.
    (Validated against the ⁸⁵Rb D1 Clebsch-Gordan factors in `hyperfine.CF2`.)
    """
    sixj = wigner6j(Jg, Je, 1, Fe, Fg, I)
    return (2 * Fe + 1) * (2 * Jg + 1) * sixj * sixj


# =====================================================================
# Hyperfine energies (Casimir formula) and F manifolds
# =====================================================================
def hf_energy_mhz(A, B, I, J, F):
    """Hyperfine shift of level F from the fine-structure centroid [MHz]."""
    K = F * (F + 1) - I * (I + 1) - J * (J + 1)
    E = 0.5 * A * K
    if B and (2 * I - 1) > 0 and (2 * J - 1) > 0:
        E += B * (1.5 * K * (K + 1) - 2 * I * (I + 1) * J * (J + 1)) \
            / (2 * I * (2 * I - 1) * 2 * J * (2 * J - 1))
    return E


def f_values(I, J):
    """Allowed F = |I−J| … I+J (integer steps)."""
    lo = abs(I - J)
    hi = I + J
    n = int(round(hi - lo))
    return [lo + k for k in range(n + 1)]


def lande_gf(g_J, g_I, I, J, F):
    """Low-field hyperfine Landé g_F in Bohr-magneton units (0 for F = 0)."""
    if not F:
        return 0.0
    ff = F * (F + 1)
    return (g_J * (ff + J * (J + 1) - I * (I + 1))
            + g_I * (ff + I * (I + 1) - J * (J + 1))) / (2 * ff)


# =====================================================================
# Isotope data (Steck D-line data sheets)
# =====================================================================
@dataclass(frozen=True)
class Isotope:
    name: str
    label: str            # display label
    I: float              # nuclear spin
    mass: float           # kg
    abundance: float      # natural fractional abundance
    A_S: float            # ground nS_{1/2}  magnetic-dipole A [MHz]
    A_P12: float          # nP_{1/2} (D1 excited) A [MHz]
    A_P32: float          # nP_{3/2} (D2 excited) A [MHz]
    B_P32: float          # nP_{3/2} electric-quadrupole B [MHz]
    nu_D1: float          # D1 line-centre (centroid) frequency [Hz]
    nu_D2: float          # D2 line-centre (centroid) frequency [Hz]
    gamma_D1_mhz: float   # natural linewidth Γ/2π on D1 [MHz]
    gamma_D2_mhz: float   # natural linewidth Γ/2π on D2 [MHz]
    gJ_S: float           # electronic g_J of nS_{1/2}
    gJ_P12: float         # electronic g_J of nP_{1/2}
    gJ_P32: float         # electronic g_J of nP_{3/2}
    g_I: float            # nuclear g_I (Bohr-magneton units, sign included)
    Jg: float = 0.5
    # Steck Table 7 reduced dipoles ⟨J‖er‖J′⟩ [C·m] (used by constants.DIPOLE_D1;
    # level_structure derives d0^2 from gamma).
    dipole_D1: float | None = None
    dipole_D2: float | None = None

    def line(self, which):
        """(Je, centroid ν [Hz], Γ/2π [MHz], A_excited, B_excited) for 'D1'/'D2'."""
        if which == "D1":
            return 0.5, self.nu_D1, self.gamma_D1_mhz, self.A_P12, 0.0
        return 1.5, self.nu_D2, self.gamma_D2_mhz, self.A_P32, self.B_P32


def _isotope_from_provenance(name, label):
    rec = LINE_DATA_PROVENANCE[name]
    return Isotope(
        name=name, label=label,
        I=rec["I"].value,
        mass=rec["mass_u"].value * _AMU,
        abundance=rec["abundance"].value,
        A_S=rec["A_S"].value,
        A_P12=rec["A_P12"].value,
        A_P32=rec["A_P32"].value,
        B_P32=rec["B_P32"].value,
        nu_D1=rec["nu_D1"].value,
        nu_D2=rec["nu_D2"].value,
        gamma_D1_mhz=rec["gamma_D1_mhz"].value,
        gamma_D2_mhz=rec["gamma_D2_mhz"].value,
        gJ_S=rec["gJ_S"].value,
        gJ_P12=rec["gJ_P12"].value,
        gJ_P32=rec["gJ_P32"].value,
        g_I=rec["g_I"].value,
        dipole_D1=rec["dipole_D1_c_m"].value,
        dipole_D2=rec["dipole_D2_c_m"].value,
    )


RB85 = _isotope_from_provenance("Rb85", "⁸⁵Rb")
RB87 = _isotope_from_provenance("Rb87", "⁸⁷Rb")
CS133 = _isotope_from_provenance("Cs133", "¹³³Cs")

ISOTOPES = {iso.name: iso for iso in (RB85, RB87, CS133)}

# Species menu → list of (isotope, weight). Natural Rb overlays both isotopes
# (weighted by abundance); single isotopes use weight 1 (their own density).
SPECIES = {
    "Rb (natural)": [(RB85, RB85.abundance), (RB87, RB87.abundance)],
    "⁸⁵Rb": [(RB85, 1.0)],
    "⁸⁷Rb": [(RB87, 1.0)],
    "¹³³Cs": [(CS133, 1.0)],
}
SPECIES_ORDER = ["Rb (natural)", "⁸⁵Rb", "⁸⁷Rb", "¹³³Cs"]


# =====================================================================
# Planned elements: Na and K (data only)
# =====================================================================
# 향후 추가 예정, 아직 아님 — planned, not yet supported (user decision
# 2026-11-06, checklist `od-sas-isotope-fraction-and-element-coverage`).
# These records stay out of ISOTOPES, SPECIES and SPECIES_ORDER, so no scheme
# or UI control can select them, and number_density() rejects them. Before
# offering an element: wire PLANNED_VAPOR_PRESSURE into number_density, source a
# self-broadening coefficient (BETA_SELF is the Rb value) and the collisional
# entries the checklist item lists, and validate a pump-off OD spectrum.
#
# Sources
#   Na: D. A. Steck, "Sodium D Line Data", rev. 2.3.4 (8 August 2025),
#       Tables 2-6 (mass, abundance, I, D1/D2 frequency and Γ, A/B, g_J, g_I).
#   K:  T. G. Tiecke, "Properties of Potassium", v1.0 (February 2010),
#       Tables 1, 3-10 (abundance, mass, I, per-isotope D1/D2 frequency, D2 Γ,
#       A/B, g_J(S), g_I). g_J of 4P1/2 and 4P3/2 are the Russell-Saunders
#       2/3 and 4/3: Tiecke lists no measurement. D1 Γ/2π = 5.956 MHz is from
#       R. K. Hanley et al., arXiv:1506.06651 (2015), §4.1; the Tiecke v1.0
#       D1 table repeats the D2 lifetime 26.37 ns.
NA23 = Isotope(
    name="Na23", label="²³Na", I=1.5, mass=22.989_769_280_7 * _AMU, abundance=1.0,
    A_S=885.813_064_40, A_P12=94.44, A_P32=18.534, B_P32=2.724,
    nu_D1=508.333_195_8e12, nu_D2=508.848_716_2e12,
    gamma_D1_mhz=9.765, gamma_D2_mhz=9.7946,
    gJ_S=2.002_296_00, gJ_P12=0.665_81, gJ_P32=1.334_20, g_I=-0.000_804_610_80)

K39 = Isotope(
    name="K39", label="³⁹K", I=1.5, mass=38.963_706_68 * _AMU, abundance=0.932_581,
    A_S=230.859_860_1, A_P12=27.775, A_P32=6.093, B_P32=2.786,
    nu_D1=389.286_058_716e12, nu_D2=391.016_170_03e12,
    gamma_D1_mhz=5.956, gamma_D2_mhz=6.035,
    gJ_S=2.002_294_21, gJ_P12=2.0 / 3.0, gJ_P32=4.0 / 3.0, g_I=-0.000_141_934_89)

K40 = Isotope(
    name="K40", label="⁴⁰K", I=4.0, mass=39.963_998_48 * _AMU, abundance=0.000_117,
    A_S=-285.730_8, A_P12=-34.523, A_P32=-7.585, B_P32=-3.445,
    nu_D1=389.286_184_353e12, nu_D2=391.016_296_050e12,
    gamma_D1_mhz=5.956, gamma_D2_mhz=6.035,
    gJ_S=2.002_294_21, gJ_P12=2.0 / 3.0, gJ_P32=4.0 / 3.0, g_I=0.000_176_490)

K41 = Isotope(
    name="K41", label="⁴¹K", I=1.5, mass=40.961_825_76 * _AMU, abundance=0.067_302,
    A_S=127.006_935_2, A_P12=15.245, A_P32=3.363, B_P32=3.351,
    nu_D1=389.286_294_205e12, nu_D2=391.016_406_21e12,
    gamma_D1_mhz=5.956, gamma_D2_mhz=6.035,
    gJ_S=2.002_294_21, gJ_P12=2.0 / 3.0, gJ_P32=4.0 / 3.0, g_I=-0.000_077_906_00)

PLANNED_ISOTOPES = {iso.name: iso for iso in (NA23, K39, K40, K41)}

# Vapor pressure log10 P = a - b/T [T in K], per phase, in the source's unit.
PLANNED_VAPOR_PRESSURE = {
    "Na": dict(unit="torr", solid=(2.881 + 5.298, 5603.0), liquid=(2.881 + 4.704, 5377.0),
               melting_k=273.15 + 97.80, valid_k=(298.0, 700.0),
               source="Steck, Sodium D Line Data rev. 2.3.4, eq. (1); ±5 % over 298-700 K"),
    "K": dict(unit="mbar", solid=(7.9667, 4646.0), liquid=(7.4077, 4453.0),
              melting_k=336.8, valid_k=(298.0, 600.0),
              source="Tiecke, Properties of Potassium v1.0, eq. (1)"),
}


# =====================================================================
# Number density (CRC / Steck vapor-pressure fits)
# =====================================================================
def _density_from_logP(log10_P_torr, T):
    P_pa = 10 ** log10_P_torr * 133.322_387_415
    return P_pa / (constants.KB * T)


def rb_vapor_pressure_pa(T):
    """Rb vapor pressure [Pa] (CRC): solid below 39.30 °C, liquid above (AutoOD)."""
    if T < 273.15 + 39.30:
        return 10 ** (9.863 - 4215.0 / T)
    return 10 ** (9.318 - 4040.0 / T)


def number_density(iso, T):
    """
    *Elemental* atomic number density [/m³] at cell temperature T [K]. Total
    (all-isotope) density; the per-isotope share is applied by the caller via the
    species weight (abundance for a natural cell, 1.0 for an isotopically pure one).

    Rb uses the CRC vapor pressure (solid below 39.30 °C, liquid above) — the same
    fit the AutoOD-validated OD scheme uses, so the pump-off limit matches the lab
    tool's absolute scale. Cs uses the Steck liquid-phase fit.
    """
    if iso.name in PLANNED_ISOTOPES:
        raise ValueError(f"{iso.name} is planned, not yet supported (no vapor-pressure fit wired).")
    if iso.name.startswith("Rb"):
        return rb_vapor_pressure_pa(T) / (constants.KB * T)
    logP = 8.22127 - 4006.048 / T - 0.00060194 * T - 0.19623 * np.log10(T)
    return _density_from_logP(logP, T)


# Isotope-resolved densities (DAG I1). "cell" is the current menu meaning: a
# natural key at natural abundance, a single-isotope key as an isotopically
# pure cell (full vapour density). "natural_share" selects an isotope inside
# natural vapour: only its natural fraction of the vapour density.
ISOTOPE_DENSITY_CELL = "cell"
ISOTOPE_DENSITY_NATURAL_SHARE = "natural_share"
ISOTOPE_DENSITY_MODES = (ISOTOPE_DENSITY_CELL, ISOTOPE_DENSITY_NATURAL_SHARE)


def isotope_densities(species_key, T, *, density=ISOTOPE_DENSITY_CELL):
    """((isotope, number density [/m³]), ...) of a species menu entry at T [K].

    The density terms are the same products the scalar Λ medium sums
    (``number_density(iso, T) * weight``), so their sum is that medium's N.
    """
    if density not in ISOTOPE_DENSITY_MODES:
        raise ValueError(f"isotope density must be one of {ISOTOPE_DENSITY_MODES}")
    if species_key not in SPECIES:
        raise ValueError(f"unknown species {species_key!r}")
    comps = SPECIES[species_key]
    if density == ISOTOPE_DENSITY_NATURAL_SHARE:
        comps = [(iso, iso.abundance) for iso, _ in comps]
    return tuple((iso, number_density(iso, T) * weight) for iso, weight in comps)


def isotope_key(iso):
    """Species menu key of a single isotope (its pure-cell entry)."""
    for key, comps in SPECIES.items():
        if len(comps) == 1 and comps[0][0] is iso:
            return key
    raise ValueError(f"no single-isotope species entry for {iso.name}")


def ground_splitting_hz(iso):
    """Ground hyperfine splitting (I+1/2)·A_S [Hz], as the scalar Λ medium uses it."""
    return (iso.I + 0.5) * iso.A_S * 1e6


def lambda_isotope_offsets_rad_s(iso, reference, line):
    """Resonance offsets of a centroid Λ of ``iso`` relative to ``reference`` [rad/s].

    Returns ``(probe, coupling)``: the probe resonance is the line centroid,
    the coupling resonance the centroid less the ground splitting (the probe
    addresses the lower ground level). A laser tuned for ``reference`` sees
    ``iso`` detuned by minus these offsets.
    """
    nu, nu_ref = iso.line(line)[1], reference.line(line)[1]
    probe = 2 * np.pi * (nu - nu_ref)
    coupling = probe - 2 * np.pi * (ground_splitting_hz(iso) - ground_splitting_hz(reference))
    return probe, coupling


def rb85_natural_density(T):
    """85Rb density in natural Rb vapor using the shared CRC pressure fit."""
    return RB85.abundance * number_density(RB85, T)


def rb85_steck_density(T):
    """
    ⁸⁵Rb number density [/m³] from the Steck Rb liquid-phase vapor-pressure fit
    (T > 312.46 K) times the natural ⁸⁵Rb abundance. A second, older convention:
    0.50–0.59 × `number_density(RB85, T)` over 313–393 K. Retained for historical
    calculations that explicitly request the Steck pressure fit.
    """
    logP = 15.88253 - 4529.635 / T + 0.00058663 * T - 2.99138 * np.log10(T)
    return RB85.abundance * _density_from_logP(logP, T)


def self_broadening(iso, N, line=None, *, per_line=False):
    """Modelled collisional self-broadening β·N added to Γ_nat [rad/s].

    ``per_line=False`` applies BETA_SELF, the Rb D1 measurement, to every Rb
    line; every OD/SAS model ID before 2026-11-24 does this. ``per_line=True``
    takes the D2 coefficient from collisions.SELF_BROADENING_COEFFICIENTS (user
    decision 2026-11-24, checklist rb-d2-self-broadening-default-value) and
    keeps BETA_SELF on D1. N is the density the caller passes (isotope density
    in the OD/SAS paths).

    Cs contributes zero in this default model. Its line-specific, opt-in
    coefficient and uncertainty are available in collisions.self_broadening_reference.
    """
    if iso.name == CS133.name:
        return np.zeros_like(N, dtype=float)[()]
    if per_line:
        if line not in ("D1", "D2"):
            raise ValueError("Per-line self-broadening needs line 'D1' or 'D2'.")
        if line == "D2":
            from .collisions import SELF_BROADENING_COEFFICIENTS

            coefficient = SELF_BROADENING_COEFFICIENTS[(iso.name, line)].primary.value
            return 2 * np.pi * coefficient * N
    return BETA_SELF * N


# =====================================================================
# Absolute line strengths (AutoOD convention) and the pump-power map
# =====================================================================
def cf2(Fg, Fe, I, Jg, Je):
    """
    Relative hyperfine line strength C_F² in the AutoOD convention (validated:
    reproduces hyperfine.CF2 for ⁸⁵Rb D1). Proportional to (2Fg+1)·line_strength
    but computed the lab tool's way for exact absolute-scale agreement.
    """
    m_max = int(min(Fg, Fe))
    cfsq = sum(wigner3j(Fe, 1, Fg, m, 0, -m) ** 2 for m in range(-m_max, m_max + 1))
    six1 = abs(wigner6j(Jg, Je, 1, Fe, Fg, I))
    six2 = abs(wigner6j(_LG, _LE, 1, Je, Jg, _SE))
    pref = (2 * Fg + 1) * (2 * Fe + 1) * (2 * Jg + 1) * (2 * Je + 1) * (2 * _LG + 1)
    return pref * cfsq * six1 ** 2 * six2 ** 2


def reduced_dipole_sq(gamma_nat, lam, Jg, Je):
    """|⟨J‖er‖J′⟩|² [C²m²] from the natural linewidth (AutoOD d_func). The six2
    L→J reduction here cancels the one inside C_F², so C_F²·d² is six2-free."""
    six2 = abs(wigner6j(_LG, _LE, 1, Je, Jg, _SE))
    num = 3 * constants.EPS_0 * constants.HBAR * lam ** 3 * gamma_nat
    den = 8 * np.pi ** 2 * six2 ** 2 * (2 * Jg + 1) * (2 * _LG + 1)
    return num / den


def line_integrated_alpha(iso, line, N):
    """
    Per-transition integrated weak-probe absorption ∫α dδ [rad·s⁻¹·m⁻¹] at line
    strength 1: ∫α_t = π·k·C_F²·|d|²·N/(ε₀ℏ)/(2(2I+1)).
    C_F² already sums magnetic sublevels. Their thermal population is
    p_F/(2F+1) = 1/[2(2I+1)]; multiplying by p_F again double-counts it.
    Returns a dict keyed by (Fg, Fe). Density N already carries the species weight.
    """
    Je, nu0, gamma_mhz, _, _ = iso.line(line)
    I, Jg = iso.I, iso.Jg
    lam = constants.C_LIGHT / nu0
    k = 2 * np.pi / lam
    gamma_nat = gamma_mhz * MHZ
    d2 = reduced_dipole_sq(gamma_nat, lam, Jg, Je)
    K = np.pi * k * d2 * N / (constants.HBAR * constants.EPS_0) / (2 * (2 * I + 1))
    out = {}
    for Fg in f_values(I, Jg):
        for Fe in f_values(I, Je):
            S = cf2(Fg, Fe, I, Jg, Je)
            if S > 1e-12:
                out[(Fg, Fe)] = K * S
    return out


# Effective far-detuned pi-polarized pump I_sat, Steck D-line data,
# revision 2.3.4 (8 August 2025), Table 7 for each species.
# https://steck.us/alkalidata/rubidium85numbers.pdf
# https://steck.us/alkalidata/rubidium87numbers.pdf
# https://steck.us/alkalidata/cesiumnumbers.pdf
_PUMP_I_SAT_MW_CM2 = {
    (iso, line): LINE_DATA_PROVENANCE[iso][f"I_sat_det_eff_{line}_mw_cm2"].value
    for iso in ("Rb85", "Rb87", "Cs133")
    for line in ("D1", "D2")
}


def pump_saturation_intensity(iso, line):
    """Steck effective far-detuned pi-polarized I_sat [W/m^2]."""
    try:
        return 10.0 * _PUMP_I_SAT_MW_CM2[iso.name, line]
    except KeyError as error:
        raise ValueError(f"Pump saturation intensity unsupported for {iso.name} {line}") from error


def pump_rabi_from_power(power_mw, waist_mm, gamma, *, iso=RB85, line="D1"):
    """
    Pump Rabi Ω [rad/s] from beam power and 1/e² waist: I = 2P/(πw²),
    Ω = Γ·√(I/2I_sat) with the line-specific pump saturation intensity.
    Zero pump power gives zero Rabi frequency and the linear OD limit.
    The conversion itself is `beam.peak_intensity` and `beam.two_level_rabi`.
    """
    if power_mw <= 0:
        return 0.0
    intensity = beam.peak_intensity(power_mw * 1e-3, waist_mm * 1e-3)
    return beam.two_level_rabi(intensity, gamma, pump_saturation_intensity(iso, line))


# Per-(species, line) recommended slider values for the "Default" button —
# tuned so the pump-off Doppler dips are clearly visible (peak OD ~0.4–1).
_RECOMMENDED = {
    ("Rb (natural)", "D1"): dict(temp_c=40.0, cell_mm=75.0, pump_power_mw=0.5),
    ("Rb (natural)", "D2"): dict(temp_c=25.0, cell_mm=75.0, pump_power_mw=0.5),
    ("⁸⁵Rb", "D1"): dict(temp_c=40.0, cell_mm=75.0, pump_power_mw=0.5),
    ("⁸⁵Rb", "D2"): dict(temp_c=25.0, cell_mm=75.0, pump_power_mw=0.5),
    ("⁸⁷Rb", "D1"): dict(temp_c=45.0, cell_mm=75.0, pump_power_mw=0.5),
    ("⁸⁷Rb", "D2"): dict(temp_c=30.0, cell_mm=75.0, pump_power_mw=0.5),
    ("¹³³Cs", "D1"): dict(temp_c=30.0, cell_mm=50.0, pump_power_mw=0.5),
    ("¹³³Cs", "D2"): dict(temp_c=22.0, cell_mm=30.0, pump_power_mw=0.5),
}


def recommended(species_key, line):
    """Recommended (temp_c, cell_mm, pump_power_mw) for a species/line, or a default."""
    return _RECOMMENDED.get((species_key, line),
                            dict(temp_c=30.0, cell_mm=50.0, pump_power_mw=0.5))


# =====================================================================
# Zeeman-resolved level structure (the one signed-dipole source)
# =====================================================================
def sublevels(fs):
    """|F, m⟩ labels in the given F order, with m = −F … F."""
    return tuple((f, m) for f in fs for m in _magnetic_numbers(f))


def _magnetic_numbers(f):
    if int(f) == f:
        return range(-int(f), int(f) + 1)
    twice_f = int(round(2 * f))
    return tuple(m / 2 for m in range(-twice_f, twice_f + 1, 2))


def signed_dipole_block(fg, fe, reduced=1.0):
    """Polarization-resolved signed dipoles for one Fg-to-Fe block.

    The default reduced amplitude leaves the closed-pair Clebsch-Gordan
    coefficients normalized over decay from each excited sublevel.
    """
    mg, me = _magnetic_numbers(fg), _magnetic_numbers(fe)
    block = {q: np.zeros((len(mg), len(me))) for q in (-1, 0, 1)}
    for g, m in enumerate(mg):
        for e, m_e in enumerate(me):
            q = m_e - m
            if q in block:
                block[q][g, e] = reduced * clebsch_gordan(fg, m, 1, q, fe, m_e)
    return block


def _read_only(array):
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class LevelStructure:
    """Zeeman-resolved hyperfine structure of one isotope's D line.

    `dipoles[q]` maps excited to ground sublevels with the signed Wigner–Eckart
    amplitudes and satisfies Σ_q C_q†C_q = I_excited, so √Γ·C_q are normalized
    emission jumps and d0·C_q physical dipoles, d0² = 3π ε₀ħc³Γ/ω³. Arrays are
    read-only: every caller of `level_structure` shares them.
    """
    isotope: str
    line: str
    ground: tuple                    # ((F, m), …) ground sublevels
    excited: tuple                   # ((F, m), …) excited sublevels
    dipoles: dict                    # q ∈ {−1, 0, 1} → (n_ground, n_excited) C_q
    ground_energy_mhz: np.ndarray    # per ground F level
    excited_energy_mhz: np.ndarray   # per excited sublevel
    gamma: float                     # Γ [rad/s]
    frequency_hz: float              # centroid ν [Hz]
    dipole_sq: float                 # d0² [C²m²]
    mass: float                      # kg


# Large enough for every supported and planned isotope/line pair, so a cached
# build_multilevel_atom never outlives the level structure it shares arrays with.
@functools.lru_cache(maxsize=32)
def level_structure(isotope, line):
    """Signed dipoles C_q, energies, Γ and d0² for a registry key or isotope record."""
    iso = isotope if isinstance(isotope, Isotope) else ISOTOPES[isotope]
    Je, nu, width, Ae, Be = iso.line(line)
    fs = tuple(int(f) if int(f) == f else f for f in f_values(iso.I, iso.Jg))
    fes = tuple(int(f) if int(f) == f else f for f in f_values(iso.I, Je))
    ground, excited = sublevels(fs), sublevels(fes)
    dipoles = {q: np.zeros((len(ground), len(excited))) for q in (-1, 0, 1)}
    g0 = 0
    for f in fs:
        g1 = g0 + int(2*f+1)
        e0 = 0
        for fe in fes:
            e1 = e0 + int(2*fe+1)
            reduced = ((-1)**int(round(Je+iso.I+f+1))
                       * math.sqrt((2*Je+1)*(2*f+1))
                       * wigner6j(Je, fe, iso.I, f, iso.Jg, 1))
            for q, block in signed_dipole_block(f, fe, reduced).items():
                dipoles[q][g0:g1, e0:e1] = block
            e0 = e1
        g0 = g1
    gamma = width * MHZ
    omega = 2*np.pi*nu
    d2 = 3*np.pi*constants.EPS_0*constants.HBAR*constants.C_LIGHT**3*gamma/omega**3
    return LevelStructure(
        iso.name, line, ground, excited,
        {q: _read_only(value) for q, value in dipoles.items()},
        _read_only(np.array([hf_energy_mhz(iso.A_S, 0, iso.I, iso.Jg, f) for f in fs])),
        _read_only(np.array([hf_energy_mhz(Ae, Be, iso.I, Je, f) for f, _ in excited])),
        gamma, nu, d2, iso.mass)


# =====================================================================
# Manifold builder
# =====================================================================
@dataclass
class Manifold:
    """A built (isotope, line) saturated-absorption level scheme + transition table."""
    iso: Isotope
    line: str
    atom: "AtomModel"
    Jg: float
    Je: float
    Fg: list                         # ground F values (index order)
    Fe: list                         # excited F values (index order)
    e_ground: np.ndarray             # ground F energies [rad/s], centroid-referenced
    e_excited: np.ndarray            # excited F energies [rad/s]
    p_ground: np.ndarray             # thermal ground populations (2F+1)/Σ
    omega: np.ndarray                # per-transition detuning δe−δg [rad/s]  (n_trans,)
    g_idx: np.ndarray                # ground level index per transition
    e_idx: np.ndarray                # excited level index per transition
    S_abs: np.ndarray                # absorption weight per transition (Σ S·p = 1)
    rabi_rel: np.ndarray             # pump Rabi scale per transition (√(S/Smax))
    gamma: float                     # Γ [rad/s] on this line
    k_vec: float                     # optical wavenumber [1/m]
    nu0: float                       # centroid frequency [Hz]
    H_couplings: list = field(default_factory=list)   # (g_idx, e_idx, rabi_rel)

    @property
    def n_levels(self):
        return self.atom.n_levels


@functools.lru_cache(maxsize=64)
def hyperfine_decay(iso, line):
    """F-resolved spontaneous rates from the squared signed dipole blocks.

    Returns (excited index, ground index, rate) for an F-resolved AtomModel whose
    levels are the ground F in `f_values` order followed by the excited F in
    `f_values` order, the layout `build_manifold` builds. A builder with another
    layout must remap the indices.
    """
    structure = level_structure(iso.name if ISOTOPES.get(iso.name) is iso else iso, line)
    ground_f = np.array([f for f, _ in structure.ground])
    excited_f = np.array([f for f, _ in structure.excited])
    ground_fs, excited_fs = f_values(iso.I, iso.Jg), f_values(iso.I, iso.line(line)[0])
    decay = []
    for ie, fe in enumerate(excited_fs, start=len(ground_fs)):
        weights = [sum(np.sum(c[np.ix_(ground_f == fg, excited_f == fe)]**2)
                       for c in structure.dipoles.values())
                   for fg in ground_fs]
        total = np.sum(weights)
        for ig, weight in enumerate(weights):
            if weight > 0:
                decay.append((ie, ig, structure.gamma * weight / total))
    return tuple(decay)


@functools.lru_cache(maxsize=64)
def build_manifold(iso, line, transit_rate=0.0):
    """
    Build the full {Fg}×{Fe} hyperfine manifold for `iso` on `line` ('D1'/'D2').

    Decay branches according to the summed squared dipoles for each Fg–Fe
    block, with total Γ for each Fe. An excited state preferentially decays
    toward the strongest ground link —
    the mechanism that pumps population into the *other* ground hyperfine state.
    A transit-time relaxation moves every state toward the thermal ground
    distribution at `transit_rate` [rad/s] (atoms leaving/entering the beam),
    which regularises the otherwise-runaway optical pumping.
    """
    # Imported here so the data layer stays a leaf: atoms → hyperfine → species.
    from .atoms import AtomModel

    Je, nu0, gamma_mhz, A_e, B_e = iso.line(line)
    I, Jg = iso.I, iso.Jg
    gamma = gamma_mhz * MHZ

    Fg = f_values(I, Jg)
    Fe = f_values(I, Je)
    ng, ne = len(Fg), len(Fe)
    n = ng + ne
    ground = tuple(range(ng))
    excited = tuple(range(ng, n))

    e_ground = np.array([hf_energy_mhz(iso.A_S, 0.0, I, Jg, F) for F in Fg]) * MHZ
    e_excited = np.array([hf_energy_mhz(A_e, B_e, I, Je, F) for F in Fe]) * MHZ

    deg = np.array([2 * F + 1 for F in Fg], dtype=float)
    p_ground = deg / deg.sum()

    # S is the absorption strength per atom in a ground manifold (row sum 1).
    # T=(2Fg+1)*S retains the effective pump-Rabi prescription sqrt(T/T_max).
    S = np.array([[line_strength(fg, fe, I, Jg, Je) for fe in Fe] for fg in Fg])
    T = deg[:, None] * S
    T_max = T.max()

    atom = AtomModel(
        name=f"sas_{iso.name}_{line}", n_levels=n,
        labels=tuple(f"g{F:g}" for F in Fg) + tuple(f"e{F:g}" for F in Fe),
        ground=ground, excited=excited,
        decay=hyperfine_decay(iso, line), dephasing=(), doppler_levels=excited,
    )
    # Transit-time relaxation toward the thermal ground distribution
    # (drives ρ → Σ_g p_g|g⟩⟨g| with the laser off).
    if transit_rate > 0:
        atom = atom.with_reset(transit_rate, p_ground)

    # Transition table (every allowed Fg→Fe).
    g_idx, e_idx, omega, S_abs, rabi_rel, H_couplings = [], [], [], [], [], []
    for ig, fg in enumerate(Fg):
        for ie, fe in enumerate(Fe):
            if T[ig, ie] <= 0:
                continue
            g_idx.append(ig)
            e_idx.append(ng + ie)
            omega.append(e_excited[ie] - e_ground[ig])
            S_abs.append(S[ig, ie])
            rr = math.sqrt(T[ig, ie] / T_max)
            rabi_rel.append(rr)
            H_couplings.append((ig, ng + ie, rr))

    return Manifold(
        iso=iso, line=line, atom=atom, Jg=Jg, Je=Je, Fg=Fg, Fe=Fe,
        e_ground=e_ground, e_excited=e_excited, p_ground=p_ground,
        omega=np.array(omega), g_idx=np.array(g_idx), e_idx=np.array(e_idx),
        S_abs=np.array(S_abs), rabi_rel=np.array(rabi_rel),
        gamma=gamma, k_vec=2 * np.pi * nu0 / constants.C_LIGHT, nu0=nu0,
        H_couplings=H_couplings)


def pump_hamiltonian(man, omega_pump):
    """Rotating-frame pump H₀ at Δ_eff=0: ground/excited HF on the diagonal,
    Ω_pump·√(S/Smax) on each allowed link (the scan enters later via Δ_eff·S_v)."""
    n = man.n_levels
    H = np.zeros((n, n), dtype=complex)
    for ig in range(len(man.Fg)):
        H[ig, ig] = man.e_ground[ig]
    for ie in range(len(man.Fe)):
        e = len(man.Fg) + ie
        H[e, e] = man.e_excited[ie]
    for (g, e, rr) in man.H_couplings:
        H[g, e] = H[e, g] = omega_pump * rr / 2
    return H
