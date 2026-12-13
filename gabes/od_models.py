"""OD/SAS model IDs, solver capabilities and recorded collision conventions."""

from dataclasses import dataclass, replace


LEGACY_WEAK_PROBE = "Legacy velocity grid"
EXACT_WEAK_PROBE = "Exact Maxwell Voigt"
# OD model selection (decision D20). A model set chooses per regime; an explicit
# pump-free model ID fixes the pump-off solve and selects its set for the rest.
OD_MODEL_KEY = "od_model"
OD_MODELS_PRE_D20 = "pre_d20"
OD_MODELS_D20 = "d20"
# d20 with the measured Rb D2 self-broadening coefficient (user decision
# 2026-11-24, checklist rb-d2-self-broadening-default-value). Its model IDs
# carry a _v2 suffix; every older set and ID keeps BETA_SELF on D2 and replays.
OD_MODELS_D2SB = "d20_d2sb"
# User decision 2026-11-26: all Rb isotopes act as collision partners.
OD_MODELS_NTOTAL = "d20_ntotal"
OD_MODEL_SETS = (OD_MODELS_PRE_D20, OD_MODELS_D20, OD_MODELS_D2SB, OD_MODELS_NTOTAL)
OD_MODELS_DEFAULT = OD_MODELS_NTOTAL  # ParamSpec default; also an explicit None
LEGACY_MODEL = "weak_probe_legacy"
EXACT_MODEL = "weak_probe_exact_maxwell_voigt"
TRANSIT_WEAK_MODEL = "od_weak_exact_voigt_transit_v1"
TWO_LEVEL_MODEL = "finite_power_2level_gaussian_propagation"
RATE_MODEL = "od_finite_rb_mf_rate_v1"
PUMPED_MODEL = "weak_probe_maxwell_pumped_correction"
PUMPED_TRANSIT_MODEL = "sas_pumped_exact_voigt_transit_v1"
TRANSIT_WEAK_MODEL_V2 = "od_weak_exact_voigt_transit_v2"
TWO_LEVEL_MODEL_V2 = "finite_power_2level_gaussian_propagation_v2"
RATE_MODEL_V2 = "od_finite_rb_mf_rate_v2"
PUMPED_TRANSIT_MODEL_V2 = "sas_pumped_exact_voigt_transit_v2"
TRANSIT_WEAK_MODEL_V3 = "od_weak_exact_voigt_transit_v3"
TWO_LEVEL_MODEL_V3 = "finite_power_2level_gaussian_propagation_v3"
RATE_MODEL_V3 = "od_finite_rb_mf_rate_v3"
PUMPED_TRANSIT_MODEL_V3 = "sas_pumped_exact_voigt_transit_v3"
GRID_NTOTAL_MODEL = "weak_probe_grid_ntotal_v1"
TRANSIT_WEAK_MODELS = (TRANSIT_WEAK_MODEL, TRANSIT_WEAK_MODEL_V2, TRANSIT_WEAK_MODEL_V3)
TWO_LEVEL_MODELS = (TWO_LEVEL_MODEL, TWO_LEVEL_MODEL_V2, TWO_LEVEL_MODEL_V3)
GAUSSIAN_TRANSIT_MODEL = "od_finite_rb_mf_gaussian_transit_v1"
GAUSSIAN_TRANSIT_D20_MODEL = "od_finite_rb_mf_gaussian_transit_d20_v1"
GAUSSIAN_TRANSIT_NTOTAL_MODEL = "od_finite_rb_mf_gaussian_transit_v2"
GAUSSIAN_TRANSIT_MODELS = (GAUSSIAN_TRANSIT_MODEL, GAUSSIAN_TRANSIT_D20_MODEL, GAUSSIAN_TRANSIT_NTOTAL_MODEL)
# Versions of the same OD/SAS solvers that use total elemental Rb perturber density.
_NTOTAL_MODEL_IDS = {
    TRANSIT_WEAK_MODEL_V2: TRANSIT_WEAK_MODEL_V3,
    TWO_LEVEL_MODEL_V2: TWO_LEVEL_MODEL_V3,
    RATE_MODEL_V2: RATE_MODEL_V3,
    GAUSSIAN_TRANSIT_MODEL: GAUSSIAN_TRANSIT_NTOTAL_MODEL,
    LEGACY_MODEL: GRID_NTOTAL_MODEL,
}
BALLISTIC_REFERENCE = "od_rb85_d1_ballistic_history_v1"
BALLISTIC_TRANSIT = "ballistic_history"
BALLISTIC_FAST_V1 = "od_rb85_d1_ballistic_history_fast_v1"
BALLISTIC_FAST_V2 = "od_rb85_d1_ballistic_history_fast_v2"
BALLISTIC_FAST = "od_rb85_d1_ballistic_history_fast_v3"
BALLISTIC_FAST_TRANSIT = "ballistic_history_fast"
FIELD_HISTORY_REFERENCE = "od_rb_field_history_v1"
FIELD_HISTORY_TRANSIT = "ballistic_field_history"
FIELD_HISTORY_KEYS = ("od_field_x_ut", "od_field_y_ut", "od_field_z_ut",
                      "od_probe_azimuth_deg", "od_probe_ellipticity_deg")
BALLISTIC_MODELS = {BALLISTIC_TRANSIT: BALLISTIC_REFERENCE, BALLISTIC_FAST_TRANSIT: BALLISTIC_FAST,
                    FIELD_HISTORY_TRANSIT: FIELD_HISTORY_REFERENCE}
# Explicit prior Fast IDs replay their original single-waist / trajectory contracts.
BALLISTIC_FIDELITIES = {BALLISTIC_REFERENCE: "reference", BALLISTIC_FAST_V1: "fast_v1",
                        BALLISTIC_FAST_V2: "fast_v2", BALLISTIC_FAST: "fast"}
RB_HISTORY_REFERENCE = "od_rb_ballistic_history_v1"
RB_HISTORY_FAST_V1 = "od_rb_ballistic_history_fast_v1"
RB_HISTORY_FAST = "od_rb_ballistic_history_fast_v2"
RB_HISTORY_MODELS = (RB_HISTORY_REFERENCE, RB_HISTORY_FAST_V1, RB_HISTORY_FAST)
RB_MIXTURE_HISTORY_MODELS = (*RB_HISTORY_MODELS, FIELD_HISTORY_REFERENCE)
BALLISTIC_FIDELITIES.update({RB_HISTORY_REFERENCE: "reference", RB_HISTORY_FAST_V1: "rb_fast_v1",
                             RB_HISTORY_FAST: "fast", FIELD_HISTORY_REFERENCE: "reference"})
OD_TRANSIT_KEY = "od_transit_model"
AUTO_TRANSIT = "auto"
GAUSSIAN_TRANSIT = "gaussian_fwhm"


# User decision U2, 2026-11-20: keep the rate model and document its accuracy.
RATE_MODEL_ACCURACY = (
    "Rate equations drop coherences between optical links. Against the full "
    "optical Bloch model (local absorption at the beam centre and line centre, "
    "25 °C, transit 2π·100 kHz, 1 mm 1/e² radius) the rate model is higher by "
    "at most 0.59 % at 100 µW and 1.62 % up to 2 mW (⁸⁵Rb F=2 lines); ⁸⁷Rb stays "
    "within 0.87 % up to 2 mW. After Gaussian-beam averaging and propagation "
    "through 75 mm (pure isotopes, D2, line centres, OD0 1.1-1.8) the "
    "transmission differs by at most 1.85e-3 and the effective optical depth by "
    "at most 1.21 %; at 100 µW by at most 6.1e-4 and 0.20 %."
)


GAUSSIAN_TRANSIT_ACCURACY = (
    "The rate-equation comparison with the full optical Bloch model used a fixed "
    "γₜ/(2π) of 100 kHz. Its error bounds have not been established independently "
    "across the rates calculated from beam size and kinetic temperature."
)


BALLISTIC_ACCURACY = (
    "Thermal atoms enter a linearly polarized beam at zero magnetic field. "
    "The model integrates magnetic-sublevel populations along each crossing with intrinsic optical "
    "width and propagates the collected power through the cell. A Gaussian profile is assumed at each "
    "depth. At 99 °C and 100 µW, evolving the radial profile changed transmission by about "
    "0.6–0.8 percentage points at the two measured inner wings and 2.85 points at +2.275 GHz. "
    "Stray-field effects, radiation trapping and longitudinal atomic motion are omitted."
)


@dataclass(frozen=True)
class ODModel:
    model_id: str
    description: str
    status: str                       # implemented | scheme_only
    finite_power: bool
    weak_probe_profile: str | None = None
    engine: str = "sas"               # sas | rate | ballistic
    accuracy: str = ""                # documented accuracy, for readouts and exports
    # Measured Rb D2 self-broadening instead of the D1 value on D2 (_v2 IDs,
    # user decision 2026-11-24, checklist rb-d2-self-broadening-default-value).
    per_line_self_broadening: bool = False
    total_rb_perturbers: bool = False


MODELS = {model.model_id: model for model in (
    ODModel(LEGACY_MODEL, "Legacy 1 m/s velocity grid, zero probe power",
            "implemented", False, LEGACY_WEAK_PROBE),
    ODModel(EXACT_MODEL,
            "Exact Maxwell Voigt without a transit width, zero probe power",
            "implemented", False, EXACT_WEAK_PROBE),
    ODModel(TWO_LEVEL_MODEL,
            "Current SAS finite-probe path; needs a uniform scan axis", "scheme_only", True),
    ODModel(TRANSIT_WEAK_MODEL,
            "Legacy fixed-transit Exact Maxwell Voigt (user decision U1), zero probe power",
            "implemented", False, EXACT_WEAK_PROBE),
    ODModel(RATE_MODEL,
            "Legacy fixed-transit magnetic-sublevel rate model for a linearly polarized Rb probe",
            "implemented", True, engine="rate", accuracy=RATE_MODEL_ACCURACY),
    ODModel(TRANSIT_WEAK_MODEL_V2,
            "Legacy fixed-transit Exact Maxwell Voigt with the measured Rb D2 "
            "self-broadening, zero probe power",
            "implemented", False, EXACT_WEAK_PROBE, per_line_self_broadening=True),
    ODModel(TWO_LEVEL_MODEL_V2,
            "Current SAS finite-probe path with the measured Rb D2 self-broadening; "
            "needs a uniform scan axis", "scheme_only", True, per_line_self_broadening=True),
    ODModel(RATE_MODEL_V2,
            "Legacy fixed-transit magnetic-sublevel rate model for a linearly polarized Rb probe with the "
            "measured Rb D2 self-broadening, any probe power",
            "implemented", True, engine="rate", accuracy=RATE_MODEL_ACCURACY,
            per_line_self_broadening=True),
    ODModel(BALLISTIC_FAST_V1, "Recorded Fast beam-crossing history with the original trajectory grid",
            "implemented", True, engine="ballistic", accuracy=BALLISTIC_ACCURACY, per_line_self_broadening=True),
    ODModel(BALLISTIC_FAST_V2, "Recorded Fast beam-crossing history for pure ⁸⁵Rb D1 at 0.53 mm (reference trajectories)",
            "implemented", True, engine="ballistic", accuracy=BALLISTIC_ACCURACY, per_line_self_broadening=True),
    ODModel(BALLISTIC_FAST, "Fast beam-crossing history for pure ⁸⁵Rb D1 (multi-waist fluence reference trajectories)",
            "implemented", True, engine="ballistic", accuracy=BALLISTIC_ACCURACY, per_line_self_broadening=True),
    ODModel(BALLISTIC_REFERENCE, "Beam-crossing history for pure ⁸⁵Rb D1",
            "implemented", True, engine="ballistic", accuracy=BALLISTIC_ACCURACY, per_line_self_broadening=True),
    *(ODModel(model_id, label, "implemented", True, engine="ballistic",
              per_line_self_broadening=True, total_rb_perturbers=True,
              accuracy="Single-beam, zero-field Rb model with linear polarization. Isotope populations "
                       "are evolved along thermal flights; the combined absorption attenuates one Gaussian beam. "
                       "The local-plane approximation is most sensitive in thin cells and at strongly absorbing frequencies. "
                       "Radial reshaping, axial atomic motion, magnetic remixing and radiation trapping are omitted. "
                       "The D2 projection omits excited-hyperfine interference. At 99 °C, 100 µW and w = 0.53 mm, "
                       "sampled D2 steady cross sections differ from full OBE by up to 0.45% on inner wings "
                       "and 1.76% at a line core; individual flight photon counts can differ by 17.5%. "
                       "These comparisons do not bound exit transmission.")
      for model_id, label in zip(RB_HISTORY_MODELS, (
          "Rb isotope-resolved beam-crossing history",
          "Recorded Rb isotope-resolved beam-crossing history (direct trajectories with crossing-time reuse)",
          "Rb isotope-resolved beam-crossing history (Fast, multi-geometry fluence tables)"))),
    ODModel(FIELD_HISTORY_REFERENCE, "Rb beam-crossing history with a static field and Jones polarization",
            "implemented", True, engine="ballistic", per_line_self_broadening=True, total_rb_perturbers=True,
            accuracy="Uniform, uncoated, buffer-free Rb D1 or D2 with a static magnetic field and a fixed "
                     "probe polarization. Zeeman shifts are linear within each hyperfine F manifold; the "
                     "splittings should be small compared with the hyperfine separations. The readout gives "
                     "collected transmission for a fixed Gaussian profile and incident polarization. Longitudinal "
                     "velocities enter the Doppler average; each crossing is evaluated at one axial plane. "
                     "Radiation trapping is omitted."),
    ODModel(GAUSSIAN_TRANSIT_MODEL,
            "Rb magnetic-sublevel probe model with Gaussian transit and measured Rb D2 self-broadening",
            "implemented", True, engine="rate", accuracy=GAUSSIAN_TRANSIT_ACCURACY, per_line_self_broadening=True),
    ODModel(GAUSSIAN_TRANSIT_D20_MODEL,
            "Rb magnetic-sublevel probe model with Gaussian transit and historical D2 self-broadening",
            "implemented", True, engine="rate", accuracy=GAUSSIAN_TRANSIT_ACCURACY),
)}
# Each recorded model ID fixes both the beta coefficient and its density.
MODELS.update({
    new: replace(MODELS[old], model_id=new, total_rb_perturbers=True,
                 description=MODELS[old].description + ". Rb self-broadening uses total elemental density.")
    for old, new in _NTOTAL_MODEL_IDS.items()
})


def is_rate_model(model_id):
    """Whether ``model_id`` is a magnetic-sublevel rate model (any self-broadening)."""
    model = MODELS.get(model_id)
    return model is not None and model.engine == "rate"


def _model_set(model):
    """Recover the replay set from the solver's recorded collision convention."""
    if model.total_rb_perturbers:
        return OD_MODELS_NTOTAL
    if model.per_line_self_broadening:
        return OD_MODELS_D2SB
    if model.model_id in (LEGACY_MODEL, EXACT_MODEL, TWO_LEVEL_MODEL):
        return OD_MODELS_PRE_D20
    return OD_MODELS_D20


# Preserve the historical selector order: beam histories last, reference before
# Fast. The evaluator's registry has its own public iteration order.
_EXPLICIT_OD_MODELS = {
    key: _model_set(model) for key, model in MODELS.items() if model.engine != "ballistic"
}
_EXPLICIT_OD_MODELS.update({key: _model_set(MODELS[key]) for key in BALLISTIC_FIDELITIES})
OD_MODEL_CHOICES = (*OD_MODEL_SETS, *_EXPLICIT_OD_MODELS)
GEOMETRY_MODELS = (*GAUSSIAN_TRANSIT_MODELS, *BALLISTIC_FIDELITIES)
RATE_MODELS = tuple(sorted((key for key in MODELS if is_rate_model(key)),
                           key=GAUSSIAN_TRANSIT_MODELS.__contains__))
