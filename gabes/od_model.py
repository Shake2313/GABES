"""Pump-free single-beam OD contract for the theory plot, OD fitting and AutoOD.

Decision D20 (the gabes-ui-design skill): the OD-fit view computes with the
pump off, while the theory view keeps its pump settings. One evaluator returns
transmission at exactly the requested optical frequencies, so a plotted scan
and fit residuals sample the same function.

Frequencies are offsets in Hz from a named reference: the Rb85 fine-structure
centroid of the selected D line for every Rb medium, as in
``optical_frequency.RbOpticalFrequency``, and the Cs133 centroid for Cs. The
SAS scheme draws pure Rb87 against the Rb87 centroid; add
``display_reference_offset_hz`` to that axis to obtain contract offsets.

Implemented models (``MODELS``): the zero-probe SAS profiles (legacy velocity
grid and Exact Maxwell Voigt), the Exact profile with the transit HWHM (user
decision U1), and the magnetic-sublevel rate model for a linearly polarized Rb
probe ported from AutoOD 0.2.2. Single-beam Rb histories integrate the
transverse trajectories of each isotope on D1 or D2 in a uniform, uncoated,
buffer-free cell. A missing model setting replays the pre-D20 convention.
The current two-level finite-probe SAS path is not evaluable on arbitrary
offsets. Units follow the SAS controls (°C, mm, µW, kHz).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from hashlib import sha256
import math

import numpy as np

from . import constants, core, linear_hyperfine, observables, probe_saturation, species
from .transit import gaussian_transit_rate_s, rate_from_khz_over_2pi
from ._arrays import readonly_float_array
from .optical_frequency import reference_offset_hz
from .optical_pumping import MAGNETIC_PI, ProjectedProbe
from .od_models import (
    BALLISTIC_FAST, BALLISTIC_FAST_V1,
    BALLISTIC_FAST_TRANSIT, BALLISTIC_FIDELITIES, BALLISTIC_REFERENCE, BALLISTIC_TRANSIT,
    EXACT_WEAK_PROBE, FIELD_HISTORY_KEYS, FIELD_HISTORY_REFERENCE, FIELD_HISTORY_TRANSIT,
    GAUSSIAN_TRANSIT, GAUSSIAN_TRANSIT_D20_MODEL,
    GAUSSIAN_TRANSIT_MODEL, GAUSSIAN_TRANSIT_MODELS, LEGACY_WEAK_PROBE, MODELS,
    OD_MODEL_KEY, OD_TRANSIT_KEY, RATE_MODEL_ACCURACY, RB_HISTORY_MODELS,
    is_rate_model,
)
from .schemes.sas import (
    RB_COMPOSITION_CUSTOM, RB_COMPOSITION_NATURAL, SASScheme, _ballistic_scope_reason,
    _isotope_composition, _probe_power_mw, _pump_free_model_id, _pump_free_model_reason,
    _rate_scope_reason, _species_path_densities, _temperatures, _weak_probe_profile,
)


MODEL_KEY = OD_MODEL_KEY   # SAS parameter: a model set or an explicit model ID
PUMP_GROUP = "Pump"
TWO_PI = 2.0 * math.pi


class ODUnsupportedError(ValueError):
    """The requested conditions or model are outside the implemented contract."""


@dataclass(frozen=True)
class FrequencyReference:
    isotope: str
    line: str
    point: str = "fine_centroid"

    @property
    def label(self):
        return f"{self.isotope} {self.line} {self.point.replace('_', ' ')}"


@dataclass(frozen=True)
class ODConditions:
    """Every input of a pump-free OD solve; there are no pump fields.

    ``doppler_temp_c`` None ties the Doppler temperature to the cold spot.
    ``rb_composition`` and ``rb85_fraction`` apply to "Rb (natural)" only.
    ``line_strength`` scales absorption at propagation, as in the SAS readout.
    """

    species: str
    line: str
    temp_c: float
    cell_mm: float
    model_id: str
    doppler_temp_c: float | None = None
    rb_composition: str = RB_COMPOSITION_NATURAL
    rb85_fraction: float = species.RB85.abundance
    probe_power_uw: float = 0.0
    probe_waist_mm: float = 1.0
    transit_khz: float = 100.0
    line_strength: float = 1.0
    ne_pressure_torr: float = 0.0
    optical_collision_model: str | None = None
    paraffin_coated: bool = False
    cs_self_broadening_reference: bool = False
    extra_homogeneous_fwhm_hz: float = 0.0
    od_field_x_ut: float = 0.0
    od_field_y_ut: float = 0.0
    od_field_z_ut: float = 0.0
    od_probe_azimuth_deg: float = 0.0
    od_probe_ellipticity_deg: float = 0.0

    def __post_init__(self):
        if self.species not in species.SPECIES_ORDER:
            raise ODUnsupportedError("Choose a resolved Rb or Cs medium.")
        if self.line not in ("D1", "D2"):
            raise ODUnsupportedError("Choose the D1 or D2 line.")
        if self.model_id not in MODELS:
            raise ODUnsupportedError(f"Unknown OD model ID {self.model_id!r}.")
        if self.rb_composition not in (RB_COMPOSITION_NATURAL, RB_COMPOSITION_CUSTOM):
            raise ODUnsupportedError("Rb isotope composition must be Natural or Custom.")
        for name in FIELD_HISTORY_KEYS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ODUnsupportedError(f"{name} must be a finite number.")
            if self.model_id != FIELD_HISTORY_REFERENCE and value:
                raise ODUnsupportedError("Choose the static-field beam-crossing model to apply a field or polarization.")
        if abs(self.od_probe_ellipticity_deg) > 45.0:
            raise ODUnsupportedError("Probe ellipticity must lie between −45° and +45°.")
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, float) and not math.isfinite(value):
                raise ODUnsupportedError(f"{item.name} must be finite.")
        if self.probe_power_uw < 0 or self.extra_homogeneous_fwhm_hz < 0 or self.line_strength <= 0:
            raise ODUnsupportedError("Probe power and extra width must be nonnegative, line strength positive.")

    @classmethod
    def from_params(cls, params, *, extra_homogeneous_fwhm_hz=0.0):
        """Read SAS parameters; pump settings are ignored, as in the OD-fit view.

        ``od_model`` holds a model set ("pre_d20", "d20", "d20_d2sb", "d20_ntotal") or an explicit model
        ID; the SAS scheme resolves it, so the evaluator and the plot agree.
        Missing model and transit settings continue to replay the old SAS defaults.
        """
        missing = {MODEL_KEY, OD_TRANSIT_KEY} - params.keys()
        params = {**SASScheme().defaults(), **od_fit_conditions(params)}
        for key in missing:
            params.pop(key)
        if params.get("species") not in species.SPECIES_ORDER:
            raise ODUnsupportedError("Choose a resolved Rb or Cs medium.")
        if params.get("cell_propagation", "Uniform") != "Uniform":
            raise ODUnsupportedError("Choose the Uniform cell for OD fitting.")
        try:
            model_id = _pump_free_model_id(params)
        except ValueError as error:
            raise ODUnsupportedError(str(error)) from None
        tied = bool(params.get("constrain_doppler_temp", True))
        return cls(
            species=params["species"], line=params["line"], temp_c=float(params["temp_c"]),
            cell_mm=float(params["cell_mm"]), model_id=model_id,
            doppler_temp_c=None if tied else float(params.get("doppler_temp_c", params["temp_c"])),
            rb_composition=params.get("rb_composition", RB_COMPOSITION_NATURAL),
            rb85_fraction=float(params.get("rb85_fraction", species.RB85.abundance)),
            probe_power_uw=_probe_power_mw(params) * 1e3,
            probe_waist_mm=float(params.get("probe_waist_mm", 1.0)),
            transit_khz=float(params["transit_khz"]),
            line_strength=float(params.get("line_strength", 1.0)),
            ne_pressure_torr=float(params.get("ne_pressure_torr", 0.0)),
            optical_collision_model=params.get("optical_collision_model"),
            paraffin_coated=bool(params.get("paraffin_coated", False)),
            cs_self_broadening_reference=bool(params.get("cs_self_broadening_reference", False)),
            extra_homogeneous_fwhm_hz=float(extra_homogeneous_fwhm_hz),
            **({key: params[key] for key in FIELD_HISTORY_KEYS} if model_id == FIELD_HISTORY_REFERENCE else {}),
        )

    @property
    def field_ut(self):
        """Static field in the lab Jones frame (x, y, z along propagation), in µT."""
        return self.od_field_x_ut, self.od_field_y_ut, self.od_field_z_ut

    @property
    def probe_jones(self):
        """Unit transverse Jones vector. Positive ellipticity gives positive S₃."""
        from .psr_conventions import jones_from_angles
        return tuple(jones_from_angles(math.radians(self.od_probe_azimuth_deg),
                                       math.radians(self.od_probe_ellipticity_deg)))

    def recorded_conditions(self):
        """Save the input schema belonging to the recorded model ID."""
        record = asdict(self)
        if self.model_id != FIELD_HISTORY_REFERENCE:
            for key in FIELD_HISTORY_KEYS:
                record.pop(key)
        return record

    def to_params(self):
        """SAS parameters for this solve: pump off, uniform cell, profile from the model."""
        params = od_fit_conditions(SASScheme().defaults())
        params.update(
            species=self.species, line=self.line, temp_c=self.temp_c, cell_mm=self.cell_mm,
            constrain_doppler_temp=self.doppler_temp_c is None,
            doppler_temp_c=self.temp_c if self.doppler_temp_c is None else self.doppler_temp_c,
            rb_composition=self.rb_composition, rb85_fraction=self.rb85_fraction,
            probe_power_uw=self.probe_power_uw, probe_waist_mm=self.probe_waist_mm,
            transit_khz=self.transit_khz, line_strength=self.line_strength,
            ne_pressure_torr=self.ne_pressure_torr, paraffin_coated=self.paraffin_coated,
            cs_self_broadening_reference=self.cs_self_broadening_reference,
            cell_propagation="Uniform",
            od_transit_model="fixed",
        )
        if self.optical_collision_model is not None:
            params["optical_collision_model"] = self.optical_collision_model
        profile = MODELS[self.model_id].weak_probe_profile
        if profile is not None:
            params["weak_probe_profile"] = profile
        params[MODEL_KEY] = self.model_id
        if self.model_id in GAUSSIAN_TRANSIT_MODELS:
            params[OD_TRANSIT_KEY] = GAUSSIAN_TRANSIT
        if self.model_id == FIELD_HISTORY_REFERENCE:
            params[OD_TRANSIT_KEY] = FIELD_HISTORY_TRANSIT
            params.update({key: getattr(self, key) for key in FIELD_HISTORY_KEYS})
        elif self.model_id in BALLISTIC_FIDELITIES:
            params[OD_TRANSIT_KEY] = BALLISTIC_TRANSIT if BALLISTIC_FIDELITIES[self.model_id] == "reference" else BALLISTIC_FAST_TRANSIT
        return params

    def _transit_rate_s(self, isotope):
        if self.model_id in GAUSSIAN_TRANSIT_MODELS:
            kinetic_c = self.temp_c if self.doppler_temp_c is None else self.doppler_temp_c
            return gaussian_transit_rate_s(self.probe_waist_mm * 1e-3, kinetic_c + 273.15, isotope.mass)
        return rate_from_khz_over_2pi(self.transit_khz)

    def transit_rates_s(self):
        """Beam replacement rates in s⁻¹ for the isotopes present, keyed by isotope name."""
        if self.model_id in BALLISTIC_FIDELITIES:
            return {}
        components, *_ = _isotope_composition(self.to_params())
        return {isotope.name: self._transit_rate_s(isotope) for isotope, _ in components}

    def transit_metadata(self):
        """Beam conditions and per-isotope rates for a pump-free OD calculation."""
        kinetic_c = self.temp_c if self.doppler_temp_c is None else self.doppler_temp_c
        return dict(mode=self.to_params()[OD_TRANSIT_KEY],
                    kinetic_temperature_k=kinetic_c + 273.15, probe_waist_m=self.probe_waist_mm * 1e-3,
                    rate_s_inverse=self.transit_rates_s())


@dataclass(frozen=True)
class ODEvaluation:
    offsets_hz: np.ndarray
    transmission: np.ndarray
    optical_depth: np.ndarray
    od0: np.ndarray
    model_id: str
    frequency_reference: FrequencyReference
    conditions: ODConditions
    weak_probe_profile: dict | None = field(default=None, compare=False)
    diagnostics: dict | None = field(default=None, compare=False)


def od_fit_conditions(params):
    """Return a copy with the pump off and every other pump control at its default.

    Hidden pump settings then cannot change a pump-free solve or its cache key.
    The caller's mapping, for example Streamlit session state, is not modified.
    """
    result = dict(params)
    for spec in SASScheme().param_schema():
        if spec.group == PUMP_GROUP:
            result[spec.name] = 0.0 if spec.name == "pump_power_mw" else spec.default
    return result


def frequency_reference(conditions):
    if conditions.species == species.CS133.label:
        return FrequencyReference(species.CS133.name, conditions.line)
    return FrequencyReference(species.RB85.name, conditions.line)


def display_reference_offset_hz(conditions):
    """SAS display origin minus the contract reference, in Hz."""
    if conditions.species == species.RB87.label:
        return reference_offset_hz(species.RB87.name, conditions.line)
    return 0.0


def od_unavailable(conditions):
    """Reason the evaluator cannot run these conditions, or None."""
    model = MODELS[conditions.model_id]
    if model.status != "implemented":
        return (f"{model.description}. Use the magnetic-sublevel rate model "
                "(od_finite_rb_mf_rate_v1) for a finite probe on arbitrary frequencies.")
    if model.engine == "ballistic":
        return _ballistic_scope_reason(conditions.to_params(), model.model_id)
    if model.engine == "rate":
        return _rate_model_reason(conditions)
    if conditions.probe_power_uw > 0.0:
        return (f"{model.description}. Set the probe power to zero or choose the "
                "magnetic-sublevel rate model.")
    if _pump_free_model_reason(conditions.to_params(), model.model_id):
        return f"{model.description} does not apply to these conditions."
    return None


def evaluate_od(conditions, offsets_hz):
    """Transmission and optical depth at exactly the requested offsets in Hz.

    Offsets are from the contract reference (``frequency_reference``). Any
    order, repeated values and gaps are accepted; each value depends only on
    its own frequency. The result arrays are read-only.
    """
    offsets = np.asarray(offsets_hz, dtype=float)
    if offsets.ndim != 1 or not offsets.size or not np.isfinite(offsets).all():
        raise ValueError("Offsets must be a nonempty, finite 1-D array in Hz.")
    shift = display_reference_offset_hz(conditions)
    return _evaluate(conditions, offsets, (offsets - shift) * TWO_PI)


def evaluate_od_display(conditions, scan_rad_s):
    """The same evaluation on the SAS display axis, angular frequency in rad/s.

    This is the axis of the scheme's ``raw["scan"]`` and of the OD fit's MHz
    input: pure Rb87 is measured from the Rb87 centroid. ``offsets_hz`` in the
    result is converted to the contract reference.
    """
    scan = np.asarray(scan_rad_s, dtype=float)
    if scan.ndim != 1 or not scan.size or not np.isfinite(scan).all():
        raise ValueError("The scan must be a nonempty, finite 1-D array in rad/s.")
    return _evaluate(conditions, scan / TWO_PI + display_reference_offset_hz(conditions), scan)


@lru_cache(maxsize=3)
def native_od_spectrum(conditions):
    """Return the 2,001-point OD scan used by the desktop fit and its evaluator."""
    scan = rate_model_axis(conditions)
    scan.setflags(write=False)
    return scan, evaluate_od_display(conditions, scan)


class _SolvedOD(dict):
    """A normal SAS result with pickle-safe provenance outside its public keys.

    A caller may mutate the raw result. Check the samples and every numerical
    input before reuse. Older field-history records have a separate check.
    """

    def __init__(self, raw, conditions, history):
        super().__init__(raw)
        self._conditions = conditions
        self._history = (replace(history, diagnostics=deepcopy(history.diagnostics))
                         if history is not None else None)
        self._reference = raw["frequency_reference"]
        self._shift = display_reference_offset_hz(conditions)
        self._signature = self._sample_signature()

    def _sample_signature(self):
        signature = []
        keys = ("scan", "alpha_unit", "probe_intensity_log_grid", "probe_alpha_table_unit")
        if any(key not in self for key in keys):
            return None
        arrays = [self[key] for key in keys]
        if self._history is not None:
            history = self._history
            if ("ballistic_depth" not in self or history.diagnostics != self.get("ballistic_diagnostics")):
                return None
            if history.model_id == FIELD_HISTORY_REFERENCE:
                solved = self.get("field_history")
                if not isinstance(solved, dict):
                    return None
                arrays.extend((self["ballistic_depth"], solved.get("transmission"),
                               solved.get("od0"), solved.get("offsets_hz")))
            else:
                arrays.extend((self["ballistic_depth"], history.transmission, history.od0,
                               history.optical_depth, history.offsets_hz))
        for a in arrays:
            if a is None:
                signature.append(None)
            elif isinstance(a, np.ndarray):
                signature.append((a.shape, a.dtype.str, sha256(np.ascontiguousarray(a)).digest()))
            else:
                return None
        return tuple(signature)

    def matches(self, conditions):
        return (self._signature is not None and self._conditions == conditions
                and conditions.species == self.get("species") and conditions.line == self.get("line")
                and self._reference == self.get("frequency_reference")
                and self._shift == display_reference_offset_hz(conditions)
                and self._signature == self._sample_signature())


def _record_display_solve(raw, params, history):
    """Keep only eligible, uniform pump-free solves for the measurement workspace."""
    model = MODELS[raw["probe_model"]]
    if model.status != "implemented":
        return raw
    try:
        conditions = history.conditions if history is not None else ODConditions.from_params(params)
    except ODUnsupportedError:
        return raw
    return _SolvedOD(raw, conditions, history)


def _matches_field_history(conditions, raw, offsets):
    solved = raw.get("field_history")
    if not isinstance(solved, dict) or not isinstance(solved.get("conditions"), dict):
        return False
    # The fixed replacement rate is absent from the flight equations and cache key.
    recorded = dict(solved["conditions"], transit_khz=conditions.transit_khz)
    if (recorded != conditions.recorded_conditions()
            or not np.array_equal(solved.get("offsets_hz"), offsets)):
        return False
    if isinstance(raw, _SolvedOD):
        return raw.matches(replace(conditions, transit_khz=raw._conditions.transit_khz))

    # Older snapshots and plain dict copies have no private sample signature.
    # Check the relationships produced by the field solver on the recorded grid.
    diagnostics = raw.get("ballistic_diagnostics")
    if (raw.get("species") != conditions.species or raw.get("line") != conditions.line
            or raw.get("frequency_reference") != _isotope_composition(conditions.to_params())[1].name
            or not isinstance(diagnostics, dict) or diagnostics.get("fidelity_used") != "reference"
            or not np.array_equal(diagnostics.get("field_ut", conditions.field_ut), conditions.field_ut)):
        return False
    depth, alpha = raw.get("ballistic_depth"), raw.get("alpha_unit")
    transmission, od0 = solved.get("transmission"), solved.get("od0")
    for values in (depth, alpha, transmission, od0, solved["offsets_hz"]):
        if (not isinstance(values, np.ndarray) or values.dtype != float
                or values.shape != offsets.shape or not np.isfinite(values).all()):
            return False
    scale = conditions.cell_mm * 1e-3 * conditions.line_strength
    if not scale and od0.any():
        return False
    if (not scale or not conditions.probe_power_uw) and not np.array_equal(depth, od0):
        return False
    return (np.all(depth >= 0) and np.all(od0 >= 0)
            and np.array_equal(transmission, np.exp(-depth))
            and np.array_equal(alpha, od0/scale if scale else np.zeros_like(od0)))


def reuse_od_display(conditions, raw):
    """Recover a matching display evaluation, or None for an independent solve.

    Arbitrary fit coordinates never pass through this path. Propagate the
    original unit-strength tables using the same evaluator as a cold solve.
    """
    model = MODELS[conditions.model_id]
    same_model = raw.get("probe_model") == conditions.model_id
    if conditions.model_id == FIELD_HISTORY_REFERENCE:
        scan = raw.get("scan")
        if (same_model and isinstance(scan, np.ndarray) and scan.ndim == 1
                and scan.size and scan.dtype.kind in "fiu"):
            offsets = scan / TWO_PI + display_reference_offset_hz(conditions)
            if _matches_field_history(conditions, raw, offsets):
                solved = raw["field_history"]
                return _od_evaluation(conditions, offsets, solved["transmission"], raw["ballistic_depth"],
                                      solved["od0"], deepcopy(raw["ballistic_diagnostics"]))
        if conditions.probe_power_uw > 0.0 and conditions.cell_mm > 0.0:
            raise ODUnsupportedError("Calculate the field-history spectrum for the current conditions.")
        return None
    if not (same_model and isinstance(raw, _SolvedOD) and raw.matches(conditions)):
        return None
    offsets = np.asarray(raw["scan"]) / TWO_PI + display_reference_offset_hz(conditions)
    if model.engine == "ballistic":
        history = raw._history
        return _od_evaluation(conditions, offsets, history.transmission, history.optical_depth,
                              history.od0, deepcopy(history.diagnostics))
    if model.engine == "rate":
        values = _propagate(conditions, raw["alpha_unit"], raw["probe_intensity_log_grid"],
                            raw["probe_alpha_table_unit"])
        return _od_evaluation(conditions, offsets, *values)
    # Explicit evaluator replay records its own profile, even if the user
    # obtained the same solver through Automatic in the display.
    return _weak_evaluation(conditions, offsets, raw["alpha_unit"], _weak_probe_profile(conditions.to_params()))


def _od_evaluation(conditions, offsets, transmission, depth, od0, diagnostics=None):
    return ODEvaluation(
        offsets_hz=readonly_float_array(offsets),
        transmission=readonly_float_array(transmission),
        optical_depth=readonly_float_array(depth), od0=readonly_float_array(od0),
        model_id=conditions.model_id, frequency_reference=frequency_reference(conditions),
        conditions=conditions, diagnostics=diagnostics)


def _evaluate(conditions, offsets, scan):
    if reason := od_unavailable(conditions):
        raise ODUnsupportedError(reason)
    model = MODELS[conditions.model_id]
    if model.engine in ("rate", "ballistic"):
        diagnostics = None
        if model.engine == "ballistic":
            if model.model_id == FIELD_HISTORY_REFERENCE:
                from .field_spectrum import evaluate_field_ballistic_spectrum
                result = evaluate_field_ballistic_spectrum(conditions, scan)
            else:
                from .ballistic_spectrum import evaluate_ballistic_spectrum, evaluate_rb_ballistic_spectrum
                fidelity = BALLISTIC_FIDELITIES[model.model_id]
                evaluate = evaluate_rb_ballistic_spectrum if model.model_id in RB_HISTORY_MODELS else evaluate_ballistic_spectrum
                result = evaluate(conditions, scan, fidelity=fidelity)
            transmission, depth, od0 = result.transmission, result.optical_depth, result.od0
            diagnostics = result.diagnostics
        else:
            transmission, depth, od0 = _rate_model_evaluate(conditions, scan)
        return _od_evaluation(conditions, offsets, transmission, depth, od0, diagnostics)
    params = conditions.to_params()
    raw = SASScheme()._compute_species(
        params, scan_rad_s=scan, extra_homogeneous_fwhm_hz=conditions.extra_homogeneous_fwhm_hz)
    if raw["probe_model"] != model.model_id:
        raise ODUnsupportedError(f"The SAS solve applied {raw['probe_model']}, not {model.model_id}.")
    return _weak_evaluation(conditions, offsets, raw["alpha_unit"], raw.get("weak_probe_profile"))


def _weak_evaluation(conditions, offsets, alpha_unit, profile):
    alpha = alpha_unit * conditions.line_strength
    length = conditions.cell_mm * 1e-3
    depth = readonly_float_array(observables.optical_depth(alpha, length))
    return ODEvaluation(
        offsets_hz=readonly_float_array(offsets),
        transmission=readonly_float_array(observables.transmission(alpha, length)),
        optical_depth=depth, od0=depth, model_id=conditions.model_id,
        frequency_reference=frequency_reference(conditions), conditions=conditions,
        weak_probe_profile=profile,
    )


def with_extra_width(conditions, extra_homogeneous_fwhm_hz):
    return replace(conditions, extra_homogeneous_fwhm_hz=float(extra_homogeneous_fwhm_hz))


# ---------------------------------------------------------------------------
# Magnetic-sublevel rate model, ported from AutoOD 0.2.2 (tag baseline-0.2.2-src,
# autood/engine.py: _full_rb_scan, _population_response, calculate).
# Step 1 keeps AutoOD's algorithm: the nonlinear table is built on the
# requested uniform axis, so a value depends slightly on the axis sampling.
# It is the parity anchor for the sample-invariant evaluator.
# ---------------------------------------------------------------------------

def _rate_model_reason(conditions):
    return _rate_scope_reason(conditions.to_params(), geometry=conditions.model_id in GAUSSIAN_TRANSIT_MODELS)


def _rate_model_params(conditions):
    if reason := _rate_model_reason(conditions):
        raise ODUnsupportedError(reason)
    return conditions.to_params()


def rate_model_axis(conditions, points=2001):
    """AutoOD's native axis for these conditions, angular frequency in rad/s.

    Measured on the SAS display axis (the Rb85 centroid for "Rb (natural)")
    and spanning both Rb manifolds even at pure-isotope endpoints. Evaluating
    ``od_finite_rb_mf_rate_v1`` here with ``evaluate_od_display`` repeats
    AutoOD 0.2.2's calculation, so its own table nodes are sampled exactly.
    """
    return _rate_model_scan(conditions, points)


def _rate_model_scan(conditions, points=2001):
    """AutoOD's axis in rad/s: both Rb manifolds stay visible at pure endpoints."""
    params = _rate_model_params(conditions)
    components, reference, *_ = _isotope_composition(params)
    fractions = {isotope.name: fraction for isotope, fraction in components}
    line = params["line"]
    cold_k, temperature_k, _ = _temperatures(params)
    reference_hz = reference.line(line)[1]
    peak_intensity = probe_saturation.gaussian_peak_intensity(
        params["probe_power_uw"] * 1e-3, params["probe_waist_mm"])
    model = MODELS[conditions.model_id]
    centers = []
    doppler_fwhm_max = 0.0
    broadened_fwhm_max = 0.0
    for isotope in (species.RB85, species.RB87):
        manifold = species.build_manifold(isotope, line, transit_rate=conditions._transit_rate_s(isotope))
        offset = 2 * np.pi * (manifold.nu0 - reference_hz)
        centers.append(manifold.omega + offset)
        sigma_v = constants.thermal_speed(temperature_k, isotope.mass)
        doppler_fwhm_max = max(
            doppler_fwhm_max, np.sqrt(8 * np.log(2)) * manifold.k_vec * sigma_v)
        _, perturber_density = _species_path_densities(
            isotope, cold_k, temperature_k, fractions.get(isotope.name, 0.0), total_rb=model.total_rb_perturbers)
        gamma_effective = manifold.gamma + species.self_broadening(
            isotope, perturber_density, line, per_line=model.per_line_self_broadening)
        saturation_intensity = probe_saturation.closed_two_level_saturation_intensity(
            manifold.nu0, manifold.gamma)
        saturation = probe_saturation.peak_saturation_parameter(
            peak_intensity, saturation_intensity, manifold.gamma, gamma_effective)
        broadened_fwhm_max = max(
            broadened_fwhm_max, gamma_effective * np.sqrt(1.0 + saturation))
    centers = np.concatenate(centers)
    margin = max(3.5 * doppler_fwhm_max, 6.0 * broadened_fwhm_max)
    return np.linspace(centers.min() - margin, centers.max() + margin, int(points))


def _rate_model_optics(conditions):
    """Per-isotope manifold, density, offset, Doppler σ, optical HWHM and replacement rate."""
    params = _rate_model_params(conditions)
    isotope_fractions, reference, *_ = _isotope_composition(params)
    line = params["line"]
    cold_k, temperature, _ = _temperatures(params)
    extra_hwhm = np.pi * conditions.extra_homogeneous_fwhm_hz
    peak = probe_saturation.gaussian_peak_intensity(
        params["probe_power_uw"] * 1e-3, params["probe_waist_mm"])
    model = MODELS[conditions.model_id]
    optics = []
    for isotope, fraction in isotope_fractions:
        density, perturber_density = _species_path_densities(
            isotope, cold_k, temperature, fraction, total_rb=model.total_rb_perturbers)
        transit = conditions._transit_rate_s(isotope)
        manifold = species.build_manifold(isotope, line)
        offset = 2 * np.pi * (manifold.nu0 - reference.line(line)[1])
        sigma = manifold.k_vec * constants.thermal_speed(temperature, isotope.mass)
        gamma2 = 0.5 * (manifold.gamma + species.self_broadening(
            isotope, perturber_density, line, per_line=model.per_line_self_broadening)) + transit
        if extra_hwhm:
            gamma2 += extra_hwhm
        optics.append((manifold, density, offset, sigma, gamma2, transit))
    return optics, temperature, peak


def _rate_model_alpha0(optics, temperature, scan, *, chi_real=None):
    """Weak absorption in m^-1 with the transit HWHM; pointwise in frequency."""
    alpha0 = np.zeros_like(scan)
    for manifold, density, offset, _sigma, gamma2, _transit in optics:
        weak, dispersion = linear_hyperfine.species_complex_voigt(
            scan, manifold, density, temperature, 2 * gamma2, offset=offset)
        alpha0 += weak
        if chi_real is not None:
            chi_real += dispersion
    return alpha0


def _rate_model_ratio(optics, peak, scan, alpha0, *, log_step=0.25,
                      propagation_step=0.02, frequency_stride=4):
    """log(alpha(I, nu)/alpha0) on every frequency_stride-th sample of ``scan``."""
    components = []
    pumping_scale = 0.0
    for manifold, density, offset, sigma, gamma2, transit in optics:
        probe = ProjectedProbe(manifold, gamma2, transit, resolution=MAGNETIC_PI)
        components.append((probe, density, offset, sigma))
        pumping_scale = max(pumping_scale, float(probe.peak_saturation(peak))
                            * (manifold.gamma + transit) / transit)
    # The tail begins well below the optical-pumping / transit crossover.
    xmax = max(12.0, np.log1p(pumping_scale) + 14)
    log_intensity = np.linspace(0, xmax, 1 + math.ceil(xmax / log_step))
    propagation_grid = np.linspace(0, xmax, 1 + math.ceil(xmax / propagation_step))
    indices = np.unique(np.r_[np.arange(0, scan.size, frequency_stride), scan.size - 1])
    coarse_scan = scan[indices]
    intensities = peak * np.exp(-log_intensity)
    coarse_alpha = np.zeros((intensities.size, indices.size))
    for probe, density, offset, sigma in components:
        coarse_alpha += density * probe.absorption_cross_section(intensities, coarse_scan - offset, sigma)
    if not np.all(np.isfinite(coarse_alpha)) or np.any(coarse_alpha <= 0):
        raise ArithmeticError("Nonpositive or nonfinite absorption in the probe population solve.")
    ratio = np.log(coarse_alpha / alpha0[indices])
    if np.max(np.abs(ratio[-1])) > 3e-5:
        raise ArithmeticError("The nonlinear propagation table did not reach its analytical weak tail.")
    # The final boundary matches the analytical continuation used by GABES.
    ratio[-1] = 0.0
    return log_intensity, propagation_grid, coarse_scan, ratio


def _rate_model_table(log_intensity, propagation_grid, frequency_spline, scan, alpha0, inside):
    """alpha(x, nu) on the propagation lattice; unsaturated outside the table span."""
    from scipy.interpolate import CubicSpline

    ratio = frequency_spline(scan)
    if not np.all(inside):
        ratio[:, ~inside] = 0.0
    return alpha0 * np.exp(CubicSpline(log_intensity, ratio, axis=0)(propagation_grid))


def _rate_model_tables(conditions, scan, *, log_step=0.25, propagation_step=0.02,
                       frequency_stride=4):
    """Weak absorption and, when driven, a local alpha(I, nu) table in m^-1.

    Step-1 algorithm (AutoOD 0.2.2): the table is built on ``scan`` itself.
    Unit line strength. The optical HWHM is (Gamma + Gamma_self)/2 + gamma_t,
    plus half of any extra homogeneous FWHM.
    """
    from scipy.interpolate import CubicSpline

    optics, temperature, peak = _rate_model_optics(conditions)
    alpha0 = _rate_model_alpha0(optics, temperature, scan)
    if peak == 0:
        return alpha0, None, None
    log_intensity, propagation_grid, coarse_scan, ratio = _rate_model_ratio(
        optics, peak, scan, alpha0, log_step=log_step,
        propagation_step=propagation_step, frequency_stride=frequency_stride)
    spline = CubicSpline(coarse_scan, ratio, axis=1)
    table = _rate_model_table(log_intensity, propagation_grid, spline, scan, alpha0,
                              np.ones(scan.size, dtype=bool))
    return alpha0, propagation_grid, table


def _propagate(conditions, alpha0, grid, table):
    strength = conditions.line_strength
    if strength != 1.0:
        alpha0 = alpha0 * strength
        table = None if table is None else table * strength
    length = conditions.cell_mm * 1e-3
    od0 = alpha0 * length
    if grid is None:
        return np.exp(-od0), od0, od0
    with core.blas_single_thread():
        transmission, effective_alpha = probe_saturation.propagate_gaussian_spectrum(
            grid, table, alpha0, length, radial_order=96)
    return transmission, effective_alpha * length, od0


def _rate_model_on_axis(conditions, scan_rad_s):
    """(T, OD_eff, OD0) of the step-1 rate model on an increasing uniform axis in rad/s.

    The axis is relative to the medium's SAS reference (the Rb85 centroid for
    "Rb (natural)"). ``line_strength`` scales absorption at propagation.
    """
    scan = np.asarray(scan_rad_s, dtype=float)
    with core.blas_single_thread():
        alpha0, grid, table = _rate_model_tables(conditions, scan)
    return _propagate(conditions, alpha0, grid, table)


def _table_key(conditions):
    """Conditions that change the optical table; length and strength enter later."""
    return replace(conditions, cell_mm=1.0, line_strength=1.0,
                   transit_khz=0.0 if conditions.model_id in GAUSSIAN_TRANSIT_MODELS else conditions.transit_khz)


@lru_cache(maxsize=8)
def _rate_model_spline(key):
    """Nonlinear ratio table on the model's own axis, fixed by the conditions.

    The axis is AutoOD's (_rate_model_scan, 2,001 points), so evaluating the
    model there repeats the step-1 computation exactly.
    """
    from scipy.interpolate import CubicSpline

    optics, temperature, peak = _rate_model_optics(key)
    if peak == 0:
        return None
    grid_scan = _rate_model_scan(key)
    with core.blas_single_thread():
        alpha0 = _rate_model_alpha0(optics, temperature, grid_scan)
        log_intensity, propagation_grid, coarse_scan, ratio = _rate_model_ratio(
            optics, peak, grid_scan, alpha0)
    spline = CubicSpline(coarse_scan, ratio, axis=1)
    return log_intensity, propagation_grid, spline, float(coarse_scan[0]), float(coarse_scan[-1])


def _sample_rate_table(conditions, scan, alpha0):
    """Sample the common saturation ratio on the display or evaluator axis."""
    cached = _rate_model_spline(_table_key(conditions))
    if cached is None:
        return None, None
    log_intensity, propagation_grid, spline, lo, hi = cached
    # Offsets converted from Hz can round a few ulp past the table ends.
    tolerance = 1e-9 * (hi - lo)
    inside = (scan >= lo - tolerance) & (scan <= hi + tolerance)
    with core.blas_single_thread():
        table = _rate_model_table(log_intensity, propagation_grid, spline, scan, alpha0, inside)
    return propagation_grid, table


def rate_model_display_tables(conditions, scan):
    """(alpha0, Re chi, x grid, alpha(x, nu)) at unit line strength on a display scan.

    The SAS solve propagates these exactly as ``evaluate_od`` does (radial
    order 96), so the theory plot and the evaluator agree point for point.
    The dispersion is the weak-probe transit Voigt's.
    """
    if reason := _rate_model_reason(conditions):
        raise ODUnsupportedError(reason)
    scan = np.asarray(scan, dtype=float)
    optics, temperature, _peak = _rate_model_optics(conditions)
    chi_real = np.zeros_like(scan)
    with core.blas_single_thread():
        alpha0 = _rate_model_alpha0(optics, temperature, scan, chi_real=chi_real)
    return alpha0, chi_real, *_sample_rate_table(conditions, scan, alpha0)


def _rate_model_evaluate(conditions, scan):
    """Sample-invariant rate model at arbitrary scan values in rad/s.

    The ratio table comes from the model's own axis; weak absorption and
    propagation are evaluated at each requested frequency. Outside the
    table span the probe is treated as unsaturated.
    """
    optics, temperature, _peak = _rate_model_optics(conditions)
    with core.blas_single_thread():
        alpha0 = _rate_model_alpha0(optics, temperature, scan)
    return _propagate(conditions, alpha0, *_sample_rate_table(conditions, scan, alpha0))
