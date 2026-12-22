"""
Physical constants, 85Rb D1 line data aliases, and basic field helpers.

Fundamental SI constants (CODATA 2018) live here. Per-isotope atomic line data
for 85Rb, 87Rb and 133Cs (with per-value source, revision, table and printed
uncertainty) live solely in the leaf module `gabes/line_data.py`
(`LINE_DATA_PROVENANCE`). The 85Rb D1 module names below are assigned statically
from it (values updated to Steck rev. 2.3.4 in G1b).

References
  [1] Daniel A. Steck, "Rubidium 85 D Line Data," http://steck.us/alkalidata
      (revision 2.3.4, 8 August 2025).
  [2] G. Sim, H. Kim, and H. S. Moon, Sci. Rep. 15, 7727 (2025),
      doi:10.1038/s41598-025-86479-w.
"""
import numpy as np

from .line_data import LINE_DATA_PROVENANCE as _LINE_DATA_PROVENANCE

__all__ = [
    # Fundamental constants (CODATA 2018)
    "PLANCK", "HBAR", "KB", "C_LIGHT", "EPS_0", "ELEMENTARY_CHARGE", "MU_B",
    "ATOMIC_MASS_UNIT",
    # 85Rb D1 aliases from gabes.line_data
    "NU_D1_85RB", "WAVELENGTH_D1_85RB", "GAMMA_2PI", "NU_GROUND_HF",
    "A_P12_85RB_MHZ", "NU_EXCITED_HF_D1", "NU_HF", "MASS_85RB", "I_SAT",
    "DIPOLE_D1", "RB85_ABUNDANCE", "GAMMA", "OMEGA_HF", "OMEGA_EXCITED_HF",
    "K_VEC", "OMEGA_D1",
    # FWM model / relaxation / buffer defaults and helpers
    "LINE_STRENGTH_FACTOR", "GAMMA_GG_2PI", "GAMMA_GG",
    "RB_GROUND_COHERENCE_XSECTION", "NEON_BUFFER_BROADENING_MHZ_PER_TORR",
    "thermal_speed", "mean_relative_speed", "ground_coherence_dephasing",
    "neon_buffer_broadening", "rabi_freq",
]

# ---- Fundamental constants (SI) ----
PLANCK = 6.62607015e-34  # exact SI definition [J s]
HBAR = PLANCK / (2.0 * np.pi)
KB = 1.380649e-23
C_LIGHT = 299792458.0
EPS_0 = 8.8541878128e-12  # F/m, CODATA 2018 (Steck Table 1 prints pre-2019 8.854 187 817...e-12)
ELEMENTARY_CHARGE = 1.602176634e-19
MU_B = 9.2740100783e-24
ATOMIC_MASS_UNIT = 1.660_539_066_60e-27  # kg, CODATA 2018

# ---- 85Rb D1 atomic data (single source: gabes.line_data) ----
_RB85 = _LINE_DATA_PROVENANCE["Rb85"]
NU_D1_85RB = _RB85["nu_D1"].value
WAVELENGTH_D1_85RB = C_LIGHT / NU_D1_85RB
GAMMA_2PI = _RB85["gamma_D1_mhz"].value * 1e6
NU_GROUND_HF = 3.0 * _RB85["A_S"].value * 1e6
A_P12_85RB_MHZ = _RB85["A_P12"].value
NU_EXCITED_HF_D1 = 3.0 * A_P12_85RB_MHZ * 1e6
NU_HF = NU_GROUND_HF
MASS_85RB = _RB85["mass_u"].value * ATOMIC_MASS_UNIT
I_SAT = (_RB85["fwm_I_sat_mw_cm2"].value * 1e-3) * 1e4
DIPOLE_D1 = _RB85["dipole_D1_c_m"].value  # ⟨J=1/2‖er‖J=1/2⟩ reduced matrix element [C·m]
RB85_ABUNDANCE = _RB85["abundance"].value

# Effective line-strength factor (Clebsch-Gordan lumping). Calibration knob that
# rescales the *effective* |d|² in Maxwell-Bloch propagation; leaves the OBE
# solve (Γ, Ω via I_sat) unchanged. See README "Traps". Tune to match experiment.
LINE_STRENGTH_FACTOR = 1.0

# ---- Derived angular quantities ----
GAMMA = 2 * np.pi * GAMMA_2PI
OMEGA_HF = 2 * np.pi * NU_HF
OMEGA_EXCITED_HF = 2 * np.pi * NU_EXCITED_HF_D1
K_VEC = 2 * np.pi / WAVELENGTH_D1_85RB
OMEGA_D1 = 2 * np.pi * NU_D1_85RB

# ---- Ground-coherence (Raman) relaxation ----
# GAMMA_GG is an inherited transit-time / residual floor (≈ v̄/w for the FWM
# beams); it has no independent fit or uncertainty estimate. On top of it, binary Rb–Rb
# collisions add a density-dependent term n·σ·v̄_rel (see
# `ground_coherence_dephasing`); it is subdominant to the transit floor in the
# pure-cell FWM temperature range but scales correctly with density.
GAMMA_GG_2PI = 100e3
GAMMA_GG = 2 * np.pi * GAMMA_GG_2PI
# Rb–Rb spin-exchange cross-section, 1.9e-14 cm² → m². Sets the binary-collision
# contribution to the ground Raman-coherence relaxation.
RB_GROUND_COHERENCE_XSECTION = 1.9e-18


def thermal_speed(T, mass, *, sqrt=np.sqrt):
    """One-dimensional Maxwell velocity standard deviation in m/s (T in K, mass in kg).

    NumPy handles arrays and NumPy scalars. Pass math.sqrt to retain Python
    scalar return and domain semantics in scalar-only calculations.
    """
    return sqrt(KB * T / mass)


def mean_relative_speed(T, mass=None):
    """Mean relative speed of like atoms, v̄ = √(8 kB T / π μ), μ = m/2 [m/s]."""
    mass = MASS_85RB if mass is None else mass
    return np.sqrt(8.0 * KB * T / (np.pi * (mass / 2.0)))


def ground_coherence_dephasing(T, density, *, floor=None,
                               xsection=RB_GROUND_COHERENCE_XSECTION, mass=None):
    """Density/temperature-dependent ground Raman-coherence relaxation [rad/s].

        γ_gg(T, N) = γ_floor + N · σ · v̄_rel(T)

    `floor` (default GAMMA_GG) is the inherited transit-time/residual rate; the
    collisional term is the Rb–Rb spin-exchange
    contribution. Reduces to GAMMA_GG as N → 0.
    """
    floor = GAMMA_GG if floor is None else floor
    coll = max(float(density), 0.0) * xsection * mean_relative_speed(T, mass)
    return floor + coll

# ---- Simple buffer-gas broadening ----
# Easy OD/SAS model: fixed Ne buffer gas adds homogeneous FWHM broadening only.
# TODO: promote this to a gas/species/line coefficient table if more buffer
# gases are exposed in the UI; pressure shifts can live in the same table.
NEON_BUFFER_BROADENING_MHZ_PER_TORR = 3.91


def neon_buffer_broadening(pressure_torr):
    """Ne pressure broadening contribution to optical FWHM [rad/s]."""
    pressure_torr = max(float(pressure_torr), 0.0)
    return 2 * np.pi * NEON_BUFFER_BROADENING_MHZ_PER_TORR * 1e6 * pressure_torr


def rabi_freq(power, waist):
    """I = 2P/(π w₀²),  Ω = Γ √(I / 2 I_sat).  rad/s.

    The fixed Rb-85 D1 values GAMMA and I_SAT of the FWM model, through the
    general conversion in `beam` (imported here because beam imports constants).
    """
    from .beam import peak_intensity, two_level_rabi
    return two_level_rabi(peak_intensity(power, waist), GAMMA, I_SAT)
