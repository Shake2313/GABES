"""Spectrum analyser contracts, planes, operation ledger and trace payloads.

SA01 establishes the shared, Bloch-solve-free data contracts for GABES and
SABES spectrum analyser calculations.  No legacy SpectrumAnalyzer output is
altered by this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import digamma

from gabes import decibel, detection as photodetection
from gabes.quantum.contracts import (
    AnalysisFrequencyAxis,
    GeneratorFrequencyAxis,
    OpticalDetunings,
    RF_ANGULAR_UNIT_SCALES_RAD_S,
    RF_FREQUENCY_UNIT_SCALES_HZ,
    rad_s_to_rf_frequency,
    readonly_array,
    rf_frequency_to_rad_s,
    validate_signed_rf_channel,
)

SA_SCHEMA_VERSION = "gabes-sa-trace-v1"

POWER_UNITS = ("W", "mW", "dBm")
PSD_POWER_UNITS = ("W/Hz", "dBm/Hz")
PSD_CURRENT_UNITS = ("A^2/Hz", "A/sqrt(Hz)")
DISPLAY_UNITS = ("dBm", "dBm/Hz", "W", "W/Hz", "dB_rel_shot")
RF_UNITS = tuple(RF_FREQUENCY_UNIT_SCALES_HZ) + tuple(RF_ANGULAR_UNIT_SCALES_RAD_S)

MEASUREMENT_PLANES = (
    "cell_exit",
    "post_cell_optics",
    "detector_incident",
    "photodiode_current",
    "amplifier_output",
    "sa_input",
    "sa_displayed",
    "bypass_reference",
    "local_tap",
)

ONCE_ONLY_OPERATION_KINDS = (
    "quantum_efficiency",
    "detector_loss",
    "voltage_divider",
    "amplifier_floor",
    "sa_floor",
    "if_filter",
    "common_mode_rejection",
)

CAPABILITY_INSTRUMENT_ONLY = "instrument_only"
CAPABILITY_MEASURED = "measured"
CAPABILITY_EMPIRICAL = "empirical"
CAPABILITY_MICROSCOPIC_BETA = "microscopic_beta"
CAPABILITY_TRANSFER_BOUND = "transfer_lower_bound"
CAPABILITY_SCALAR_NF = "scalar_nf_no_rf"

CAPABILITIES = (
    CAPABILITY_INSTRUMENT_ONLY,
    CAPABILITY_MEASURED,
    CAPABILITY_EMPIRICAL,
    CAPABILITY_MICROSCOPIC_BETA,
    CAPABILITY_TRANSFER_BOUND,
    CAPABILITY_SCALAR_NF,
)

_ALL_KNOWN_UNITS = (
    ("1",) + POWER_UNITS + PSD_POWER_UNITS + PSD_CURRENT_UNITS + DISPLAY_UNITS + RF_UNITS
)


def _finite_nonnegative(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return out


def validate_plane(plane: str, allowed: Sequence[str] = MEASUREMENT_PLANES) -> str:
    """Validate a measurement plane name against the allowed stage planes."""
    if not isinstance(plane, str) or plane not in allowed:
        raise ValueError(
            f"invalid measurement plane {plane!r}; expected one of {tuple(allowed)}")
    return plane


def validate_unit(unit: str, allowed: Sequence[str]) -> str:
    """Validate a unit string against an explicit allowed table."""
    if not isinstance(unit, str) or unit not in allowed:
        raise ValueError(f"unknown unit {unit!r}; expected one of {tuple(allowed)}")
    return unit


def validate_rf_axis(values, *, unit: str = "Hz", positive_only: bool = True,
                     allow_signed: bool = False,
                     require_mirror: bool = False,
                     require_dc: bool = False) -> AnalysisFrequencyAxis:
    """Validate an RF analysis frequency vector and return AnalysisFrequencyAxis.

    Rejects optical/TPD detunings, generator-frame axes, duplicate entries,
    non-monotonic vectors, unknown units, and (when required) nonpositive
    frequencies or missing negative mirrors.
    """
    if isinstance(values, AnalysisFrequencyAxis):
        axis = values
    else:
        omega = rf_frequency_to_rad_s(values, unit=unit)
        axis = AnalysisFrequencyAxis(omega)
    if require_mirror or require_dc:
        validate_signed_rf_channel(
            axis, require_mirror=require_mirror, require_dc=require_dc)
        return axis
    if positive_only and not allow_signed:
        if np.any(axis.omega_rad_s <= 0.0):
            raise ValueError("positive RF frequencies required (> 0 Hz)")
    return axis


def reject_scalar_nf_as_rf(capability_or_tag: str) -> None:
    """Reject any attempt to treat a scalar NF as an RF curve or squeezing width."""
    text = str(capability_or_tag or "").strip().lower()
    if text in (CAPABILITY_SCALAR_NF, "scalar_nf", "scalar", "nf_scalar"):
        raise ValueError(
            "scalar noise figure cannot be represented as an RF spectrum or squeezing width")


def _json_scalar_or_array(value: Any, *, key: str = "") -> tuple[Any, list[str]]:
    """Convert numbers/arrays to strict JSON while preserving linear 0.0."""
    reasons: list[str] = []
    if value is None or isinstance(value, (bool, str, int)):
        return value, reasons
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            reasons.append(f"{key or 'value'}: nonfinite value converted to null")
            return None, reasons
        if fval == 0.0:
            return 0.0, reasons
        return fval, reasons
    if isinstance(value, np.integer):
        return int(value), reasons
    if isinstance(value, np.bool_):
        return bool(value), reasons
    if isinstance(value, np.ndarray):
        out = []
        for idx, item in enumerate(value.tolist()):
            conv, sub = _json_scalar_or_array(item, key=f"{key}[{idx}]")
            out.append(conv)
            reasons.extend(sub)
        return out, reasons
    if isinstance(value, (list, tuple)):
        out = []
        for idx, item in enumerate(value):
            conv, sub = _json_scalar_or_array(item, key=f"{key}[{idx}]")
            out.append(conv)
            reasons.extend(sub)
        return out, reasons
    if isinstance(value, Mapping):
        out_map: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k)
            conv, sub = _json_scalar_or_array(v, key=f"{key}.{sk}" if key else sk)
            out_map[sk] = conv
            reasons.extend(sub)
        return out_map, reasons
    raise TypeError(f"unsupported SA JSON value type for {key!r}: {type(value).__name__}")


@dataclass(frozen=True)
class SAEvidence:
    """Evidence and capability metadata attached to a spectrum analyser trace."""

    evidence_id: str
    capability: str
    status: str = "computed"
    source_id: str = ""
    scope: str = ""
    applicability: str = ""
    reasons: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("evidence_id must be a non-empty string")
        validate_unit(self.capability, CAPABILITIES)
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("status must be a non-empty string")
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))

    @property
    def allows_rf_spectrum(self) -> bool:
        return self.capability not in (CAPABILITY_SCALAR_NF, CAPABILITY_TRANSFER_BOUND)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "capability": self.capability,
            "status": self.status,
            "source_id": self.source_id,
            "scope": self.scope,
            "applicability": self.applicability,
            "reasons": list(self.reasons),
            "allows_rf_spectrum": self.allows_rf_spectrum,
        }


@dataclass(frozen=True)
class OperationRecord:
    """One signal-chain operation with explicit planes and once-only kind."""

    operation_id: str
    kind: str
    input_plane: str
    output_plane: str
    modes: tuple[str, ...] = ("probe", "conjugate")
    unit: str = "1"
    evidence_id: str = ""
    correlation_group: str = ""

    def __post_init__(self):
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("operation_id must be a non-empty string")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("operation kind must be a non-empty string")
        validate_plane(self.input_plane)
        validate_plane(self.output_plane)
        validate_unit(self.unit, _ALL_KNOWN_UNITS)
        object.__setattr__(self, "modes", tuple(str(m) for m in self.modes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": self.kind,
            "input_plane": self.input_plane,
            "output_plane": self.output_plane,
            "modes": list(self.modes),
            "unit": self.unit,
            "evidence_id": self.evidence_id,
            "correlation_group": self.correlation_group,
        }


@dataclass(frozen=True)
class OperationLedger:
    """Immutable ledger preventing repeated once-only operations and plane breaks."""

    operations: tuple[OperationRecord, ...] = ()

    def __post_init__(self):
        ops = tuple(self.operations)
        seen_ids: set[str] = set()
        seen_once_only: set[str] = set()
        prev_out: str | None = None
        for op in ops:
            if not isinstance(op, OperationRecord):
                raise TypeError("ledger entries must be OperationRecord instances")
            if op.operation_id in seen_ids:
                raise ValueError(f"duplicate operation_id in ledger: {op.operation_id!r}")
            seen_ids.add(op.operation_id)
            if op.kind in ONCE_ONLY_OPERATION_KINDS:
                if op.kind in seen_once_only:
                    raise ValueError(f"once-only operation repeated: {op.kind}")
                seen_once_only.add(op.kind)
            if prev_out is not None and op.input_plane != prev_out:
                raise ValueError(
                    f"plane mismatch in ledger: {op.operation_id!r} expects "
                    f"{op.input_plane!r} after {prev_out!r}")
            prev_out = op.output_plane
        object.__setattr__(self, "operations", ops)

    def has_kind(self, kind: str) -> bool:
        return any(op.kind == kind for op in self.operations)

    def append(self, operation: OperationRecord) -> OperationLedger:
        return OperationLedger(self.operations + (operation,))

    def to_list(self) -> list[dict[str, Any]]:
        return [op.to_dict() for op in self.operations]


@dataclass(frozen=True)
class ExplicitCurrentInput:
    """Explicit photodiode currents requiring zero atomic/Bloch solve.

    Because explicit currents are already measured or declared at the
    ``photodiode_current`` plane, ``initial_ledger`` marks ``quantum_efficiency``
    as already applied so QE cannot be applied a second time downstream.
    """

    probe_current_a: float
    conjugate_current_a: float = 0.0
    probe_dark_current_a: float = 0.0
    conjugate_dark_current_a: float = 0.0
    plane: str = "photodiode_current"
    mode: str = "balanced"
    label: str = "explicit_currents"
    evidence_id: str = "explicit_input"

    def __post_init__(self):
        object.__setattr__(
            self, "probe_current_a",
            _finite_nonnegative("probe_current_a", self.probe_current_a))
        object.__setattr__(
            self, "conjugate_current_a",
            _finite_nonnegative("conjugate_current_a", self.conjugate_current_a))
        object.__setattr__(
            self, "probe_dark_current_a",
            _finite_nonnegative("probe_dark_current_a", self.probe_dark_current_a))
        object.__setattr__(
            self, "conjugate_dark_current_a",
            _finite_nonnegative("conjugate_dark_current_a", self.conjugate_dark_current_a))
        validate_plane(self.plane, allowed=("photodiode_current",))
        if self.mode not in ("balanced", "local_tap"):
            raise ValueError(
                f"invalid mode {self.mode!r}; expected 'balanced' or 'local_tap'")

    @property
    def total_light_current_a(self) -> float:
        return self.probe_current_a + self.conjugate_current_a

    @property
    def initial_ledger(self) -> OperationLedger:
        modes = ("probe", "conjugate") if self.mode == "balanced" else ("local_tap",)
        return OperationLedger((
            OperationRecord(
                operation_id="explicit_pd_qe",
                kind="quantum_efficiency",
                input_plane="detector_incident",
                output_plane="photodiode_current",
                modes=modes,
                unit="1",
                evidence_id=self.evidence_id,
            ),
        ))


@dataclass(frozen=True)
class SATraceRecord:
    """Immutable SA trace payload (Appendix D) with strict JSON serialization."""

    rf_hz: np.ndarray
    run_id: str
    mode: str
    plane: str
    light_currents_a: Mapping[str, float]
    ledger: OperationLedger
    display_unit: str
    component_psd_w_per_hz: Mapping[str, np.ndarray] = field(default_factory=dict)
    integrated_power_w: Mapping[str, np.ndarray] = field(default_factory=dict)
    kernel_kind: str = "rectangular"
    rbw_hz: float | None = None
    enbw_hz: float | None = None
    vbw_hz: float | None = None
    averages: int = 1
    averaging_method: str = "linear_power"
    reference_id: str = ""
    dark_id: str = ""
    valid_mask: np.ndarray | None = None
    evidence: SAEvidence | None = None
    reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SA_SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != SA_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported SA trace schema_version: {self.schema_version!r}")
        axis = validate_rf_axis(
            self.rf_hz, unit="Hz", positive_only=False, allow_signed=False)
        if np.any(axis.frequency_hz < 0.0):
            raise ValueError("RF frequencies must be non-negative (>= 0 Hz)")
        rf = axis.frequency_hz
        object.__setattr__(self, "rf_hz", readonly_array(rf, real=True))
        n = int(self.rf_hz.size)

        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if self.mode not in ("balanced", "local_tap", "reference", "dark", "bypass"):
            raise ValueError(f"invalid trace mode: {self.mode!r}")
        validate_plane(self.plane)
        validate_unit(self.display_unit, DISPLAY_UNITS)

        if not isinstance(self.ledger, OperationLedger):
            raise TypeError("ledger must be an OperationLedger")
        if self.evidence is not None and not self.evidence.allows_rf_spectrum:
            reject_scalar_nf_as_rf(self.evidence.capability)
            raise ValueError(
                f"evidence capability {self.evidence.capability!r} cannot produce an RF trace")

        currents = {str(k): _finite_nonnegative(f"light_currents_a[{k!r}]", v)
                    for k, v in dict(self.light_currents_a).items()}
        object.__setattr__(self, "light_currents_a", currents)

        def _own_series_map(mapping, name):
            out = {}
            for k, v in dict(mapping).items():
                arr = np.asarray(v, dtype=float)
                if arr.ndim != 1 or arr.size != n:
                    raise ValueError(
                        f"{name}[{k!r}] length {arr.size} does not match rf_hz length {n}")
                buf = np.array(arr, dtype=float, copy=True)
                buf.setflags(write=False)
                out[str(k)] = buf
            return out

        object.__setattr__(
            self, "component_psd_w_per_hz",
            _own_series_map(self.component_psd_w_per_hz, "component_psd_w_per_hz"))
        object.__setattr__(
            self, "integrated_power_w",
            _own_series_map(self.integrated_power_w, "integrated_power_w"))

        if self.valid_mask is None:
            mask = np.ones(n, dtype=bool)
        else:
            mask = np.array(self.valid_mask, dtype=bool, copy=True)
            if mask.ndim != 1 or mask.size != n:
                raise ValueError(
                    f"valid_mask length {mask.size} does not match rf_hz length {n}")
        mask.setflags(write=False)
        object.__setattr__(self, "valid_mask", mask)

        if self.rbw_hz is not None:
            rbw = float(self.rbw_hz)
            if not math.isfinite(rbw) or rbw <= 0.0:
                raise ValueError("rbw_hz must be finite and positive")
            object.__setattr__(self, "rbw_hz", rbw)
        if self.enbw_hz is not None:
            enbw = float(self.enbw_hz)
            if not math.isfinite(enbw) or enbw <= 0.0:
                raise ValueError("enbw_hz must be finite and positive")
            object.__setattr__(self, "enbw_hz", enbw)
        if self.vbw_hz is not None:
            vbw = float(self.vbw_hz)
            if not math.isfinite(vbw) or vbw <= 0.0:
                raise ValueError("vbw_hz must be finite and positive")
            object.__setattr__(self, "vbw_hz", vbw)
        if int(self.averages) < 1:
            raise ValueError("averages must be >= 1")
        object.__setattr__(self, "averages", int(self.averages))
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to strict JSON-safe dict; nonfinite -> null + reason, 0.0 kept."""
        all_reasons = list(self.reasons)

        def _conv(obj, key):
            val, sub = _json_scalar_or_array(obj, key=key)
            all_reasons.extend(sub)
            return val

        payload = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "mode": self.mode,
            "plane": self.plane,
            "display_unit": self.display_unit,
            "rf_hz": _conv(self.rf_hz, "rf_hz"),
            "light_currents_a": _conv(self.light_currents_a, "light_currents_a"),
            "ledger": self.ledger.to_list(),
            "component_psd_w_per_hz": _conv(
                self.component_psd_w_per_hz, "component_psd_w_per_hz"),
            "integrated_power_w": _conv(
                self.integrated_power_w, "integrated_power_w"),
            "kernel_kind": self.kernel_kind,
            "rbw_hz": _conv(self.rbw_hz, "rbw_hz"),
            "enbw_hz": _conv(self.enbw_hz, "enbw_hz"),
            "vbw_hz": _conv(self.vbw_hz, "vbw_hz"),
            "averages": self.averages,
            "averaging_method": self.averaging_method,
            "reference_id": self.reference_id,
            "dark_id": self.dark_id,
            "valid_mask": self.valid_mask.tolist(),
            "evidence": self.evidence.to_dict() if self.evidence is not None else None,
            "metadata": _conv(self.metadata, "metadata"),
        }
        payload["reasons"] = all_reasons
        return payload


__all__ = [
    "SA_SCHEMA_VERSION",
    "POWER_UNITS",
    "PSD_POWER_UNITS",
    "PSD_CURRENT_UNITS",
    "DISPLAY_UNITS",
    "RF_UNITS",
    "MEASUREMENT_PLANES",
    "ONCE_ONLY_OPERATION_KINDS",
    "CAPABILITIES",
    "CAPABILITY_INSTRUMENT_ONLY",
    "CAPABILITY_MEASURED",
    "CAPABILITY_EMPIRICAL",
    "CAPABILITY_MICROSCOPIC_BETA",
    "CAPABILITY_TRANSFER_BOUND",
    "CAPABILITY_SCALAR_NF",
    "AnalysisFrequencyAxis",
    "GeneratorFrequencyAxis",
    "OpticalDetunings",
    "validate_plane",
    "validate_unit",
    "validate_rf_axis",
    "reject_scalar_nf_as_rf",
    "rf_frequency_to_rad_s",
    "rad_s_to_rf_frequency",
    "validate_signed_rf_channel",
    "SAEvidence",
    "OperationRecord",
    "OperationLedger",
    "ExplicitCurrentInput",
    "SATraceRecord",
    "PDB450A_RF_MAX_SWING_LOW_GAIN_V",
    "PDB450A_RF_MAX_SWING_1E7_V",
    "PDB450A_MONITOR_CONVERSION_V_PER_W",
    "PDB450A_STOCK_PEAK_RESPONSIVITY_A_PER_W",
    "PDB450A_MONITOR_GAIN_V_PER_A",
    "PDB450A_MONITOR_MAX_V",
    "PDB450A_MONITOR_BANDWIDTH_HZ",
    "PDB450A_MONITOR_NOISE_RMS_V",
    "rf_output_max_swing_v",
    "rf_saturation_current_a",
    "monitor_voltage_v",
    "check_rf_saturation",
    "check_monitor_saturation",
    "BypassResult",
    "same_detector_bypass_attenuation",
    "ArmOperatingState",
    "OpticalBackgroundSpec",
    "SAReferenceBudget",
    "compute_reference_budget",
    "ThreePowerCase",
    "ThreePowerTestResult",
    "generate_three_power_cases",
    "three_power_integrated_pw",
    "SA03_SUPPORTED_IF_PROFILES",
    "SA03_SUPPORTED_AVERAGING",
    "SA03_SUPPORTED_DETECTOR_MODES",
    "DSA875_MIN_RF_HZ",
    "DSA875_RBW_STEPS_HZ",
    "DSA875_VBW_STEPS_HZ",
    "DSA875_TYPICAL_DANL_DBM_PER_HZ",
    "DSA875_DANL_BANDS_DBM_PER_HZ",
    "band_floor_psd_w_per_hz",
    "integrate_band_floor_rectangular",
    "SAInstrumentSettings",
    "current_psd_to_loaded_power_psd",
    "watts_to_dbm",
    "auto_sweep_time_s",
    "single_pole_power_response",
    "integrate_rectangular_if",
    "linear_power_averaging_stats",
    "one_pole_video_weights",
    "apply_one_pole_video_filter",
    "one_pole_vbw_relative_variance",
    "video_settling_time_s",
    "synthesize_bench_trace",
    "SABenchEvaluation",
    "evaluate_bench_spectrum",
    "marker_readout",
]


# ---------------------------------------------------------------------------
# SA02: Same-detector bypass, per-arm currents, overload, backgrounds, 3-power
# ---------------------------------------------------------------------------

def _finite_real_or_complex(name: str, value) -> complex:
    out = complex(value)
    if not (math.isfinite(out.real) and math.isfinite(out.imag)):
        raise ValueError(f"{name} must be finite")
    return out


def _ratio_db(numerator: float, denominator: float) -> float | None:
    if numerator <= 0.0 or denominator <= 0.0:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return None
    return decibel.power_db(numerator / denominator)


# ---------------------------------------------------------------------------
# PDB450A RF OUTPUT and MONITOR +/- shared limits (Manual pp. 5, 8, 13, 14, 19)
# ---------------------------------------------------------------------------

PDB450A_RF_MAX_SWING_LOW_GAIN_V = 4.6
PDB450A_RF_MAX_SWING_1E7_V = 10.0
PDB450A_MONITOR_CONVERSION_V_PER_W = 10000.0
PDB450A_STOCK_PEAK_RESPONSIVITY_A_PER_W = 0.53
PDB450A_MONITOR_GAIN_V_PER_A = (
    PDB450A_MONITOR_CONVERSION_V_PER_W / PDB450A_STOCK_PEAK_RESPONSIVITY_A_PER_W
)
PDB450A_MONITOR_MAX_V = 10.0
PDB450A_MONITOR_BANDWIDTH_HZ = 1.0e6
PDB450A_MONITOR_NOISE_RMS_V = 1.8e-4


def rf_output_max_swing_v(
    transimpedance_v_per_a: float,
    *,
    low_gain_swing_v: float = PDB450A_RF_MAX_SWING_LOW_GAIN_V,
    high_gain_swing_v: float = PDB450A_RF_MAX_SWING_1E7_V,
) -> float:
    """High-Z RF output max swing [V] for a PDB450A transimpedance gain [V/A].

    Gains 1e3..1e6 V/A swing +/-4.6 V; gain 1e7 V/A swings +/-10 V (Manual p. 14).
    """
    gain = float(transimpedance_v_per_a)
    if not (math.isfinite(gain) and gain > 0.0):
        raise ValueError("transimpedance_v_per_a must be finite and positive")
    return float(high_gain_swing_v if gain >= 5.0e6 else low_gain_swing_v)


def rf_saturation_current_a(
    transimpedance_v_per_a: float,
    *,
    max_swing_v: float | None = None,
    low_gain_swing_v: float = PDB450A_RF_MAX_SWING_LOW_GAIN_V,
    high_gain_swing_v: float = PDB450A_RF_MAX_SWING_1E7_V,
) -> float:
    """Load-invariant RF amplifier current limit I_max = swing / gain [A]."""
    gain = float(transimpedance_v_per_a)
    if not (math.isfinite(gain) and gain > 0.0):
        raise ValueError("transimpedance_v_per_a must be finite and positive")
    swing = (
        float(max_swing_v)
        if max_swing_v is not None
        else rf_output_max_swing_v(
            gain,
            low_gain_swing_v=low_gain_swing_v,
            high_gain_swing_v=high_gain_swing_v,
        )
    )
    if not (math.isfinite(swing) and swing > 0.0):
        raise ValueError("max_swing_v must be finite and positive")
    return swing / gain


def monitor_voltage_v(
    current_a: float,
    *,
    monitor_gain_v_per_a: float = PDB450A_MONITOR_GAIN_V_PER_A,
) -> float:
    """Unclipped high-Z Monitor output voltage [V] for one arm current [A]."""
    return float(current_a) * float(monitor_gain_v_per_a)


def check_rf_saturation(
    probe_current_a: float,
    conjugate_current_a: float | None = None,
    *,
    transimpedance_v_per_a: float,
    balanced: bool,
    max_swing_v: float | None = None,
) -> tuple[bool, float, float, str | None]:
    """Single shared RF saturation check (balanced difference vs single arm).

    Returns ``(saturated, i_eff_a, i_max_a, warning_or_none)``.
    """
    i_max = rf_saturation_current_a(transimpedance_v_per_a, max_swing_v=max_swing_v)
    if balanced and conjugate_current_a is not None:
        i_eff = abs(float(probe_current_a) - float(conjugate_current_a))
        kind = "balanced current difference"
    else:
        i_eff = abs(float(probe_current_a))
        kind = "single-arm current"
    if i_eff > i_max:
        swing = i_max * float(transimpedance_v_per_a)
        msg = (
            f"RF output saturation: {kind} {i_eff * 1e6:.3g} µA exceeds "
            f"{i_max * 1e6:.3g} µA limit (±{swing:.3g} V at "
            f"{float(transimpedance_v_per_a):.0e} V/A)"
        )
        return True, i_eff, i_max, msg
    return False, i_eff, i_max, None


def check_monitor_saturation(
    arm_name: str,
    current_a: float,
    *,
    monitor_gain_v_per_a: float = PDB450A_MONITOR_GAIN_V_PER_A,
    monitor_max_v: float = PDB450A_MONITOR_MAX_V,
) -> tuple[bool, float, str | None]:
    """Single shared Monitor output limit check for one arm (high-Z 10 V max)."""
    v_mon = abs(monitor_voltage_v(current_a, monitor_gain_v_per_a=monitor_gain_v_per_a))
    limit = float(monitor_max_v)
    if v_mon > limit:
        msg = (
            f"{arm_name}: Monitor output {v_mon:.3g} V exceeds "
            f"{limit:.3g} V saturation limit"
        )
        return True, v_mon, msg
    return False, v_mon, None


@dataclass(frozen=True)
class BypassResult:
    """Same-detector coherent bypass attenuation result."""

    valid: bool
    transmission: float | None
    attenuation_db: float | None
    target_power_w: float
    available_power_w: float
    reason: str = ""
    balanced: bool | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        att = self.attenuation_db
        att_json = att if (att is not None and math.isfinite(att)) else None
        return {
            "valid": self.valid,
            "transmission": self.transmission,
            "attenuation_db": att_json,
            "target_power_w": self.target_power_w,
            "available_power_w": self.available_power_w,
            "reason": self.reason,
            "balanced": self.balanced,
            "warnings": list(self.warnings),
        }


def same_detector_bypass_attenuation(target_power_w: float,
                                     available_power_w: float,
                                     *, strict: bool = False) -> BypassResult:
    """Attenuation factor T = P_target / P_available in [0, 1] for same-BPD bypass."""
    target = _finite_nonnegative("target_power_w", target_power_w)
    available = _finite_nonnegative("available_power_w", available_power_w)
    if target == 0.0:
        return BypassResult(
            valid=True,
            transmission=0.0,
            attenuation_db=math.inf,
            target_power_w=target,
            available_power_w=available,
            reason="zero target power (dark)",
        )
    if available <= 0.0:
        msg = "available bypass power must be positive for nonzero target power"
        if strict:
            raise ValueError(msg)
        return BypassResult(
            valid=False,
            transmission=None,
            attenuation_db=None,
            target_power_w=target,
            available_power_w=available,
            reason=msg,
        )
    if target > available:
        msg = (
            f"requested bypass power ({target * 1e3:.6g} mW) exceeds "
            f"available bypass power ({available * 1e3:.6g} mW)")
        if strict:
            raise ValueError(msg)
        return BypassResult(
            valid=False,
            transmission=None,
            attenuation_db=None,
            target_power_w=target,
            available_power_w=available,
            reason=msg,
        )
    transmission = target / available
    return BypassResult(
        valid=True,
        transmission=transmission,
        attenuation_db=-10.0 * math.log10(transmission),
        target_power_w=target,
        available_power_w=available,
        reason="",
    )


@dataclass(frozen=True)
class ArmOperatingState:
    """One photodiode arm's current, optical power, dark current and overload limits."""

    name: str
    light_current_a: float
    optical_power_w: float | None = None
    power_density_w_per_cm2: float | None = None
    cw_saturation_w: float | None = None
    max_power_density_w_per_cm2: float | None = None
    max_current_a: float | None = None
    dark_current_a: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("arm name must be a non-empty string")
        object.__setattr__(
            self, "light_current_a",
            _finite_nonnegative(f"{self.name}.light_current_a", self.light_current_a))
        object.__setattr__(
            self, "dark_current_a",
            _finite_nonnegative(f"{self.name}.dark_current_a", self.dark_current_a))
        for field_name in (
            "optical_power_w",
            "power_density_w_per_cm2",
            "cw_saturation_w",
            "max_power_density_w_per_cm2",
            "max_current_a",
        ):
            val = getattr(self, field_name)
            if val is not None:
                object.__setattr__(
                    self, field_name,
                    _finite_nonnegative(f"{self.name}.{field_name}", val))

    @property
    def overload_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if (self.optical_power_w is not None
                and self.cw_saturation_w is not None
                and self.optical_power_w > self.cw_saturation_w):
            reasons.append(
                f"{self.name}: optical power {self.optical_power_w * 1e3:.4g} mW "
                f"exceeds CW saturation {self.cw_saturation_w * 1e3:.4g} mW")
        if (self.power_density_w_per_cm2 is not None
                and self.max_power_density_w_per_cm2 is not None
                and self.power_density_w_per_cm2 > self.max_power_density_w_per_cm2):
            reasons.append(
                f"{self.name}: power density {self.power_density_w_per_cm2:.4g} W/cm^2 "
                f"exceeds linearity limit {self.max_power_density_w_per_cm2:.4g} W/cm^2")
        if (self.max_current_a is not None
                and (self.light_current_a + self.dark_current_a) > self.max_current_a):
            reasons.append(
                f"{self.name}: current {(self.light_current_a + self.dark_current_a) * 1e3:.4g} mA "
                f"exceeds limit {self.max_current_a * 1e3:.4g} mA")
        return tuple(reasons)

    @property
    def overloaded(self) -> bool:
        return bool(self.overload_reasons)


@dataclass(frozen=True)
class OpticalBackgroundSpec:
    """Optical backgrounds reaching the detector.

    ``aggregate_leakage_current_a`` is counted strictly ONCE for an independent
    incoherent leakage whose arm split is unknown (never copied per arm).
    Per-arm unpaired extras (such as unwanted EOM modes on the probe arm) are
    entered separately on their own arm.
    """

    aggregate_leakage_current_a: float = 0.0
    aggregate_leakage_rin_per_hz: float = 0.0
    probe_extra_current_a: float = 0.0
    conjugate_extra_current_a: float = 0.0
    extra_rin_psd_a2_per_hz: float = 0.0
    label: str = "optical_background"

    def __post_init__(self):
        for name in (
            "aggregate_leakage_current_a",
            "aggregate_leakage_rin_per_hz",
            "probe_extra_current_a",
            "conjugate_extra_current_a",
            "extra_rin_psd_a2_per_hz",
        ):
            object.__setattr__(self, name, _finite_nonnegative(name, getattr(self, name)))


@dataclass(frozen=True)
class SAReferenceBudget:
    """Current-domain shot, dark, background and headroom budget (SA02)."""

    mode: str
    plane: str
    probe_arm: ArmOperatingState
    conjugate_arm: ArmOperatingState | None
    weight: complex
    probe_response: complex
    conjugate_response: complex
    wanted_shot_psd_a2_per_hz: float
    probe_shot_psd_a2_per_hz: float
    conjugate_shot_psd_a2_per_hz: float
    extra_arm_shot_psd_a2_per_hz: float
    leakage_shot_psd_a2_per_hz: float
    all_light_shot_psd_a2_per_hz: float
    background_rin_psd_a2_per_hz: float
    dark_current_shot_psd_a2_per_hz: float
    electronic_dark_psd_a2_per_hz: float
    dark_total_psd_a2_per_hz: float
    clearance_db: float | None
    wanted_over_background_db: float | None
    overloaded: bool
    ratio_eligible: bool
    valid: bool
    reasons: tuple[str, ...] = ()
    bypass: BypassResult | None = None
    background: OpticalBackgroundSpec = field(default_factory=OpticalBackgroundSpec)
    ledger: OperationLedger = field(default_factory=OperationLedger)
    monitor_overloaded: bool = False
    #: ``B`` of an electronic noise ``A + B f^2``; the scalar fields hold ``A``, so the
    #: scalar clearance refers to low frequency. Spectra add ``B f^2`` before the response.
    electronic_dark_quadratic_a2_per_hz3: float = 0.0

    def dark_psd_at(self, frequency_hz):
        """Dark current noise ``A + B f^2`` before the detector response [A^2/Hz]."""
        return (self.dark_total_psd_a2_per_hz
                + self.electronic_dark_quadratic_a2_per_hz3 * frequency_hz ** 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "plane": self.plane,
            "probe_light_current_a": self.probe_arm.light_current_a,
            "conjugate_light_current_a": (
                self.conjugate_arm.light_current_a
                if self.conjugate_arm is not None else 0.0),
            "weight_abs": abs(self.weight),
            "wanted_shot_psd_a2_per_hz": self.wanted_shot_psd_a2_per_hz,
            "probe_shot_psd_a2_per_hz": self.probe_shot_psd_a2_per_hz,
            "conjugate_shot_psd_a2_per_hz": self.conjugate_shot_psd_a2_per_hz,
            "extra_arm_shot_psd_a2_per_hz": self.extra_arm_shot_psd_a2_per_hz,
            "leakage_shot_psd_a2_per_hz": self.leakage_shot_psd_a2_per_hz,
            "all_light_shot_psd_a2_per_hz": self.all_light_shot_psd_a2_per_hz,
            "background_rin_psd_a2_per_hz": self.background_rin_psd_a2_per_hz,
            "dark_current_shot_psd_a2_per_hz": self.dark_current_shot_psd_a2_per_hz,
            "electronic_dark_psd_a2_per_hz": self.electronic_dark_psd_a2_per_hz,
            "electronic_dark_quadratic_a2_per_hz3": self.electronic_dark_quadratic_a2_per_hz3,
            "dark_total_psd_a2_per_hz": self.dark_total_psd_a2_per_hz,
            "clearance_db": self.clearance_db,
            "wanted_over_background_db": self.wanted_over_background_db,
            "overloaded": self.overloaded,
            "monitor_overloaded": self.monitor_overloaded,
            "ratio_eligible": self.ratio_eligible,
            "valid": self.valid,
            "reasons": list(self.reasons),
            "bypass": self.bypass.to_dict() if self.bypass is not None else None,
            "ledger": self.ledger.to_list(),
        }


def compute_reference_budget(
    probe_arm: ArmOperatingState,
    conjugate_arm: ArmOperatingState | None = None,
    *,
    electronic_dark_psd_a2_per_hz: float = 0.0,
    electronic_dark_quadratic_a2_per_hz3: float = 0.0,
    weight: float | complex = 1.0,
    probe_response: float | complex = 1.0,
    conjugate_response: float | complex = 1.0,
    background: OpticalBackgroundSpec | None = None,
    mode: str = "balanced",
    plane: str = "photodiode_current",
    bypass_available_w: float | None = None,
    ledger: OperationLedger | None = None,
    rf_transimpedance_v_per_a: float | None = None,
    rf_max_swing_v: float | None = None,
    monitor_gain_v_per_a: float | None = None,
    monitor_max_v: float | None = None,
) -> SAReferenceBudget:
    """Compute exact per-arm current-domain shot, dark and background budget.

    Uses ``gabes.detection.weighted_shot_noise_current_psd`` as the single source
    of truth for ``2 e (|a|^2 I_p + |b|^2 I_c)``.  Aggregate leakage is counted
    strictly once and refused when arm response magnitudes differ.
    """
    if mode not in ("balanced", "local_tap", "reference", "dark", "bypass"):
        raise ValueError(f"invalid reference budget mode: {mode!r}")
    validate_plane(plane)
    bg = background if background is not None else OpticalBackgroundSpec()
    elec_psd = _finite_nonnegative(
        "electronic_dark_psd_a2_per_hz", electronic_dark_psd_a2_per_hz)
    elec_quadratic = _finite_nonnegative(
        "electronic_dark_quadratic_a2_per_hz3", electronic_dark_quadratic_a2_per_hz3)
    w = _finite_real_or_complex("weight", weight)
    h_p = _finite_real_or_complex("probe_response", probe_response)
    h_c = _finite_real_or_complex("conjugate_response", conjugate_response)

    if ledger is None:
        modes = ("probe", "conjugate") if conjugate_arm is not None else (probe_arm.name,)
        ledger = OperationLedger((
            OperationRecord(
                operation_id="pd_qe",
                kind="quantum_efficiency",
                input_plane="detector_incident",
                output_plane="photodiode_current",
                modes=modes,
                unit="1",
                evidence_id="sa02_reference",
            ),
        ))

    i_p = probe_arm.light_current_a
    i_c = 0.0 if conjugate_arm is None else conjugate_arm.light_current_a
    d_p = probe_arm.dark_current_a
    d_c = 0.0 if conjugate_arm is None else conjugate_arm.dark_current_a

    wanted_shot = float(photodetection.weighted_shot_noise_current_psd(
        i_p, i_c, weight=w, probe_response=h_p, conjugate_response=h_c))
    probe_shot = float(photodetection.weighted_shot_noise_current_psd(
        i_p + bg.probe_extra_current_a, 0.0,
        weight=w, probe_response=h_p, conjugate_response=h_c))
    conj_shot = float(photodetection.weighted_shot_noise_current_psd(
        0.0, i_c + bg.conjugate_extra_current_a,
        weight=w, probe_response=h_p, conjugate_response=h_c))
    extra_arm_shot = float(photodetection.weighted_shot_noise_current_psd(
        bg.probe_extra_current_a, bg.conjugate_extra_current_a,
        weight=w, probe_response=h_p, conjugate_response=h_c))

    reasons: list[str] = []
    valid = True

    leak_i = bg.aggregate_leakage_current_a
    leak_shot = 0.0
    leak_rin = 0.0
    mag_a = abs(h_p)
    mag_b = abs(w * h_c)
    if leak_i > 0.0:
        if conjugate_arm is None or abs(mag_a - mag_b) <= 1e-12 * max(1.0, mag_a, mag_b):
            # Count aggregate independent leakage strictly ONCE.
            leak_shot = float(photodetection.shot_noise_current_psd(
                (mag_a * mag_a) * leak_i))
            leak_rin = (mag_a * mag_a) * bg.aggregate_leakage_rin_per_hz * (leak_i * leak_i)
        else:
            valid = False
            reasons.append(
                "unknown leakage arm split with unequal arm weights/responses")

    bg_rin = leak_rin + (mag_a * mag_a) * bg.extra_rin_psd_a2_per_hz
    all_light_shot = wanted_shot + extra_arm_shot + leak_shot

    dark_i_shot = float(photodetection.weighted_shot_noise_current_psd(
        d_p, d_c, weight=w, probe_response=h_p, conjugate_response=h_c))
    dark_total = elec_psd + dark_i_shot

    overload_reasons = list(probe_arm.overload_reasons)
    if conjugate_arm is not None:
        overload_reasons.extend(conjugate_arm.overload_reasons)

    i_p_total = i_p + bg.probe_extra_current_a + d_p
    i_c_total = (
        i_c + bg.conjugate_extra_current_a + d_c
        if conjugate_arm is not None
        else None
    )
    is_balanced = (mode == "balanced") and (conjugate_arm is not None)
    if rf_transimpedance_v_per_a is not None:
        rf_sat, _, _, rf_msg = check_rf_saturation(
            i_p_total,
            i_c_total,
            transimpedance_v_per_a=rf_transimpedance_v_per_a,
            balanced=is_balanced,
            max_swing_v=rf_max_swing_v,
        )
        if rf_sat and rf_msg is not None:
            overload_reasons.append(rf_msg)

    monitor_overloaded = False
    monitor_reasons: list[str] = []
    if monitor_gain_v_per_a is not None and monitor_max_v is not None:
        m_sat_p, _, m_msg_p = check_monitor_saturation(
            probe_arm.name,
            i_p_total,
            monitor_gain_v_per_a=monitor_gain_v_per_a,
            monitor_max_v=monitor_max_v,
        )
        if m_sat_p and m_msg_p is not None:
            monitor_overloaded = True
            monitor_reasons.append(m_msg_p)
        if conjugate_arm is not None and i_c_total is not None:
            m_sat_c, _, m_msg_c = check_monitor_saturation(
                conjugate_arm.name,
                i_c_total,
                monitor_gain_v_per_a=monitor_gain_v_per_a,
                monitor_max_v=monitor_max_v,
            )
            if m_sat_c and m_msg_c is not None:
                monitor_overloaded = True
                monitor_reasons.append(m_msg_c)

    overloaded = bool(overload_reasons)
    if overloaded:
        valid = False
        reasons.extend(overload_reasons)
    if monitor_reasons:
        reasons.extend(monitor_reasons)

    bypass: BypassResult | None = None
    if bypass_available_w is not None:
        target_p = probe_arm.optical_power_w or 0.0
        if conjugate_arm is not None:
            target_p += conjugate_arm.optical_power_w or 0.0
        bypass = same_detector_bypass_attenuation(target_p, bypass_available_w)
        if not bypass.valid and bypass.reason:
            reasons.append(f"bypass unavailable: {bypass.reason}")
        elif bypass.valid:
            balanced_bypass = (
                is_balanced and i_p_total > 0.0 and (i_c_total or 0.0) > 0.0
            )
            target_i = i_p_total + (i_c_total or 0.0)
            bp_warnings: list[str] = []
            if rf_transimpedance_v_per_a is not None:
                if balanced_bypass:
                    bp_sat, _, _, bp_msg = check_rf_saturation(
                        0.5 * target_i,
                        0.5 * target_i,
                        transimpedance_v_per_a=rf_transimpedance_v_per_a,
                        balanced=True,
                        max_swing_v=rf_max_swing_v,
                    )
                else:
                    bp_sat, _, _, bp_msg = check_rf_saturation(
                        target_i,
                        None,
                        transimpedance_v_per_a=rf_transimpedance_v_per_a,
                        balanced=False,
                        max_swing_v=rf_max_swing_v,
                    )
                if bp_sat and bp_msg is not None:
                    bp_warnings.append(f"bypass: {bp_msg}")
            if monitor_gain_v_per_a is not None and monitor_max_v is not None:
                arm_i = 0.5 * target_i if balanced_bypass else target_i
                bm_sat, _, bm_msg = check_monitor_saturation(
                    "bypass arm",
                    arm_i,
                    monitor_gain_v_per_a=monitor_gain_v_per_a,
                    monitor_max_v=monitor_max_v,
                )
                if bm_sat and bm_msg is not None:
                    bp_warnings.append(bm_msg)
            bypass = BypassResult(
                valid=bypass.valid,
                transmission=bypass.transmission,
                attenuation_db=bypass.attenuation_db,
                target_power_w=bypass.target_power_w,
                available_power_w=bypass.available_power_w,
                reason=bypass.reason,
                balanced=balanced_bypass,
                warnings=tuple(bp_warnings),
            )
            if bp_warnings:
                reasons.extend(bp_warnings)

    ratio_eligible = valid and (all_light_shot > 0.0)
    clearance_db: float | None = None
    wanted_over_bg_db: float | None = None

    if all_light_shot <= 0.0:
        ratio_eligible = False
        reasons.append("no optical current (both arms dark); ratio withheld")
    else:
        # C1: Keep computed clearance visible even when an arm is overloaded
        # (overload still sets valid=False and ratio_eligible=False for
        # measured-trace gating in SA05, and appends overload warnings).
        if dark_total > 0.0:
            clearance_db = _ratio_db(all_light_shot, dark_total)
        else:
            reasons.append("zero dark floor; clearance ratio undefined")
        bg_total = dark_total + leak_shot + bg_rin
        if wanted_shot > 0.0 and bg_total > 0.0:
            wanted_over_bg_db = _ratio_db(wanted_shot, bg_total)
        elif wanted_shot <= 0.0:
            reasons.append("no wanted signal current; wanted/background ratio withheld")

    return SAReferenceBudget(
        mode=mode,
        plane=plane,
        probe_arm=probe_arm,
        conjugate_arm=conjugate_arm,
        weight=w,
        probe_response=h_p,
        conjugate_response=h_c,
        wanted_shot_psd_a2_per_hz=wanted_shot,
        probe_shot_psd_a2_per_hz=probe_shot,
        conjugate_shot_psd_a2_per_hz=conj_shot,
        extra_arm_shot_psd_a2_per_hz=extra_arm_shot,
        leakage_shot_psd_a2_per_hz=leak_shot,
        all_light_shot_psd_a2_per_hz=all_light_shot,
        background_rin_psd_a2_per_hz=bg_rin,
        dark_current_shot_psd_a2_per_hz=dark_i_shot,
        electronic_dark_psd_a2_per_hz=elec_psd,
        dark_total_psd_a2_per_hz=dark_total,
        clearance_db=clearance_db,
        wanted_over_background_db=wanted_over_bg_db,
        overloaded=overloaded,
        ratio_eligible=ratio_eligible,
        valid=valid,
        reasons=tuple(reasons),
        bypass=bypass,
        background=bg,
        ledger=ledger,
        monitor_overloaded=monitor_overloaded,
        electronic_dark_quadratic_a2_per_hz3=elec_quadratic,
    )


@dataclass(frozen=True)
class ThreePowerCase:
    """One operating point in the three-power linearity check (plus dark)."""

    label: str
    scale: float
    probe_current_a: float
    conjugate_current_a: float
    shot_psd_a2_per_hz: float
    rin_psd_a2_per_hz: float
    dark_psd_a2_per_hz: float
    total_psd_a2_per_hz: float
    shot_step_db: float | None = None
    rin_step_db: float | None = None
    total_step_db: float | None = None
    rf_saturated: bool = False
    monitor_saturated: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "scale": self.scale,
            "probe_current_a": self.probe_current_a,
            "conjugate_current_a": self.conjugate_current_a,
            "shot_psd_a2_per_hz": self.shot_psd_a2_per_hz,
            "rin_psd_a2_per_hz": self.rin_psd_a2_per_hz,
            "dark_psd_a2_per_hz": self.dark_psd_a2_per_hz,
            "total_psd_a2_per_hz": self.total_psd_a2_per_hz,
            "shot_step_db": self.shot_step_db,
            "rin_step_db": self.rin_step_db,
            "total_step_db": self.total_step_db,
            "rf_saturated": self.rf_saturated,
            "monitor_saturated": self.monitor_saturated,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ThreePowerTestResult:
    """Dark + three scaled power cases for shot (+3.0103 dB) vs RIN (+6.0206 dB)."""

    dark_case: ThreePowerCase
    power_cases: tuple[ThreePowerCase, ...]
    fractional_rin_per_hz: float
    rin_mode: str = "common_mode"
    balanced: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def all_cases(self) -> tuple[ThreePowerCase, ...]:
        return (self.dark_case,) + self.power_cases

    def to_dict(self) -> dict[str, Any]:
        return {
            "fractional_rin_per_hz": self.fractional_rin_per_hz,
            "rin_mode": self.rin_mode,
            "balanced": self.balanced,
            "warnings": list(self.warnings),
            "dark_case": self.dark_case.to_dict(),
            "power_cases": [c.to_dict() for c in self.power_cases],
        }


def generate_three_power_cases(
    base_probe_current_a: float,
    base_conjugate_current_a: float = 0.0,
    *,
    scales: Sequence[float] = (0.5, 1.0, 2.0),
    electronic_dark_psd_a2_per_hz: float = 0.0,
    fractional_rin_per_hz: float = 0.0,
    rin_mode: str = "common_mode",
    weight: float | complex = 1.0,
    probe_response: float | complex = 1.0,
    conjugate_response: float | complex = 1.0,
    rf_transimpedance_v_per_a: float | None = None,
    rf_max_swing_v: float | None = None,
    monitor_gain_v_per_a: float | None = None,
    monitor_max_v: float | None = None,
) -> ThreePowerTestResult:
    """Generate dark plus three fixed-split power cases for linearity checks.

    At fixed split and linear response, doubling optical power gives:
    - shot noise: +10*log10(2) = +3.01030 dB
    - fixed fractional intensity noise alone: +10*log10(4) = +6.02060 dB

    ``rin_mode="common_mode"`` subtracts the two arms with signed response
    (``|h_p I_p - w h_c I_c|^2``), so equal balanced arms cancel common RIN to
    exact zero.  ``rin_mode="single_arm"`` applies fractional RIN to the probe
    arm alone (``|h_p I_p|^2``).
    """
    if rin_mode not in ("common_mode", "single_arm"):
        raise ValueError(
            f"unknown rin_mode {rin_mode!r}; expected 'common_mode' or 'single_arm'")
    base_p = _finite_nonnegative("base_probe_current_a", base_probe_current_a)
    base_c = _finite_nonnegative("base_conjugate_current_a", base_conjugate_current_a)
    dark = _finite_nonnegative("electronic_dark_psd_a2_per_hz", electronic_dark_psd_a2_per_hz)
    rin = _finite_nonnegative("fractional_rin_per_hz", fractional_rin_per_hz)
    scale_vals = tuple(float(s) for s in scales)
    if len(scale_vals) != 3 or any(not math.isfinite(s) or s <= 0.0 for s in scale_vals):
        raise ValueError("scales must contain exactly 3 finite positive numbers")
    w = _finite_real_or_complex("weight", weight)
    h_p = _finite_real_or_complex("probe_response", probe_response)
    h_c = _finite_real_or_complex("conjugate_response", conjugate_response)

    dark_case = ThreePowerCase(
        label="dark (0x)",
        scale=0.0,
        probe_current_a=0.0,
        conjugate_current_a=0.0,
        shot_psd_a2_per_hz=0.0,
        rin_psd_a2_per_hz=0.0,
        dark_psd_a2_per_hz=dark,
        total_psd_a2_per_hz=dark,
    )

    cases: list[ThreePowerCase] = []
    prev: ThreePowerCase | None = None
    is_balanced = (base_p > 0.0) and (base_c > 0.0)
    all_warnings: list[str] = []
    if rin_mode == "common_mode":
        eff_rin_amp_base = abs(h_p * base_p - (w * h_c) * base_c)
    else:
        eff_rin_amp_base = abs(h_p) * base_p
    for s in scale_vals:
        i_p = s * base_p
        i_c = s * base_c
        shot_psd = float(photodetection.weighted_shot_noise_current_psd(
            i_p, i_c, weight=w, probe_response=h_p, conjugate_response=h_c))
        rin_psd = rin * ((s * eff_rin_amp_base) ** 2)
        total_psd = shot_psd + rin_psd + dark
        case_warnings: list[str] = []
        rf_sat = False
        mon_sat = False
        if rf_transimpedance_v_per_a is not None:
            rf_sat, _, _, rf_msg = check_rf_saturation(
                i_p if is_balanced else max(i_p, i_c),
                i_c if is_balanced else None,
                transimpedance_v_per_a=rf_transimpedance_v_per_a,
                balanced=is_balanced,
                max_swing_v=rf_max_swing_v,
            )
            if rf_sat and rf_msg is not None:
                msg = f"{s:g}x: {rf_msg}"
                case_warnings.append(msg)
                all_warnings.append(msg)
        if monitor_gain_v_per_a is not None and monitor_max_v is not None:
            for arm_lbl, arm_i in (("probe", i_p), ("conjugate", i_c)):
                if arm_i > 0.0:
                    m_sat, _, m_msg = check_monitor_saturation(
                        arm_lbl,
                        arm_i,
                        monitor_gain_v_per_a=monitor_gain_v_per_a,
                        monitor_max_v=monitor_max_v,
                    )
                    if m_sat and m_msg is not None:
                        mon_sat = True
                        msg = f"{s:g}x: {m_msg}"
                        case_warnings.append(msg)
                        all_warnings.append(msg)
        case = ThreePowerCase(
            label=f"{s:g}x",
            scale=s,
            probe_current_a=i_p,
            conjugate_current_a=i_c,
            shot_psd_a2_per_hz=shot_psd,
            rin_psd_a2_per_hz=rin_psd,
            dark_psd_a2_per_hz=dark,
            total_psd_a2_per_hz=total_psd,
            shot_step_db=(_ratio_db(shot_psd, prev.shot_psd_a2_per_hz)
                          if prev is not None else None),
            rin_step_db=(_ratio_db(rin_psd, prev.rin_psd_a2_per_hz)
                         if prev is not None else None),
            total_step_db=(_ratio_db(total_psd, prev.total_psd_a2_per_hz)
                           if prev is not None else None),
            rf_saturated=rf_sat,
            monitor_saturated=mon_sat,
            warnings=tuple(case_warnings),
        )
        cases.append(case)
        prev = case

    return ThreePowerTestResult(
        dark_case=dark_case,
        power_cases=tuple(cases),
        fractional_rin_per_hz=rin,
        rin_mode=rin_mode,
        balanced=is_balanced,
        warnings=tuple(all_warnings),
    )


def three_power_integrated_pw(
    three_power: ThreePowerTestResult,
    settings: "SAInstrumentSettings",
    marker_hz: float,
    responsivity_a_per_w: float,
) -> dict[str, Any]:
    """Compute Fig. 3(b)-style noise power [pW] vs optical power [uW] at marker.

    Uses the same loaded/open-circuit conversion, detector pole and RBW as the
    spectrum view.  Returns points plus a straight-line fit whose intercept
    equals the electronic noise power [pW] for pure shot noise.
    """
    resp_w = float(responsivity_a_per_w)
    if not (math.isfinite(resp_w) and resp_w > 0.0):
        raise ValueError("responsivity_a_per_w must be finite and positive")
    roll = float(single_pole_power_response(marker_hz, settings.detector_bandwidth_hz))
    opt_uw: list[float] = []
    noise_pw: list[float] = []
    shot_pw: list[float] = []
    rin_pw: list[float] = []
    for case in three_power.all_cases:
        total_i = case.probe_current_a + case.conjugate_current_a
        opt_uw.append((total_i / resp_w) * 1e6)
        p_tot_psd, _ = current_psd_to_loaded_power_psd(
            np.array([case.total_psd_a2_per_hz * roll]),
            settings.transimpedance_v_per_a,
            settings.load_ohm,
            gain_convention=settings.gain_convention,
            output_impedance_ohm=settings.output_impedance_ohm,
        )
        p_shot_psd, _ = current_psd_to_loaded_power_psd(
            np.array([case.shot_psd_a2_per_hz * roll]),
            settings.transimpedance_v_per_a,
            settings.load_ohm,
            gain_convention=settings.gain_convention,
            output_impedance_ohm=settings.output_impedance_ohm,
        )
        p_rin_psd, _ = current_psd_to_loaded_power_psd(
            np.array([case.rin_psd_a2_per_hz * roll]),
            settings.transimpedance_v_per_a,
            settings.load_ohm,
            gain_convention=settings.gain_convention,
            output_impedance_ohm=settings.output_impedance_ohm,
        )
        sa_floor_psd_marker = float(settings.sa_floor_psd_at(np.array([marker_hz]))[0])
        if not math.isfinite(sa_floor_psd_marker):
            sa_floor_psd_marker = 0.0
        sa_floor_w = sa_floor_psd_marker * settings.rbw_hz
        noise_pw.append((float(p_tot_psd[0]) * settings.rbw_hz + sa_floor_w) * 1e12)
        shot_pw.append((float(p_shot_psd[0]) * settings.rbw_hz) * 1e12)
        rin_pw.append((float(p_rin_psd[0]) * settings.rbw_hz) * 1e12)

    x = np.asarray(opt_uw, dtype=float)
    y = np.asarray(noise_pw, dtype=float)
    if np.ptp(x) > 0.0:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 0.0, float(y[0])
    return {
        "marker_hz": float(marker_hz),
        "optical_power_uw": opt_uw,
        "noise_power_pw": noise_pw,
        "shot_power_pw": shot_pw,
        "rin_power_pw": rin_pw,
        "fit_slope_pw_per_uw": float(slope),
        "fit_intercept_pw": float(intercept),
        "electronic_intercept_pw": float(noise_pw[0]),
    }


# ---------------------------------------------------------------------------
# SA03: Loaded gain, rectangular IF integration, flat floor, averaging & VBW
# ---------------------------------------------------------------------------

SA03_SUPPORTED_IF_PROFILES = ("rectangular",)
SA03_SUPPORTED_AVERAGING = ("linear_power",)
SA03_SUPPORTED_DETECTOR_MODES = ("rms_power", "sample")

# Rigol DSA875 1-3-10 sequence (datasheet: RBW 10 Hz-1 MHz, VBW 1 Hz-3 MHz, min RF 9 kHz).
DSA875_MIN_RF_HZ = 9.0e3
DSA875_RBW_STEPS_HZ = (
    10.0, 30.0, 100.0, 300.0,
    1e3, 3e3, 1e4, 3e4,
    1e5, 3e5, 1e6,
)
DSA875_VBW_STEPS_HZ = (
    1.0, 3.0, 10.0, 30.0, 100.0, 300.0,
    1e3, 3e3, 1e4, 3e4,
    1e5, 3e5, 1e6, 3e6,
)
DSA875_TYPICAL_DANL_DBM_PER_HZ = -138.0
# Rigol DSA800 datasheet p. 6, DSA875, preamp off, 0 dB atten., typical (per Hz).
# These are upper limits per band; the true instrument floor changes gradually.
DSA875_DANL_BANDS_DBM_PER_HZ = (
    (9.0e3, 1.0e5, -120.0),
    (1.0e5, 5.0e6, -138.0),
    (5.0e6, 1.5e9, -144.0),
)


def _validate_floor_bands(bands) -> tuple[tuple[float, float, float], ...]:
    out: list[tuple[float, float, float]] = []
    for item in bands:
        lo, hi, dbm_hz = float(item[0]), float(item[1]), float(item[2])
        if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(dbm_hz)):
            raise ValueError("floor band entries must be finite")
        if lo < 0.0 or hi <= lo:
            raise ValueError("floor band must satisfy 0 <= f_lo < f_hi")
        out.append((lo, hi, dbm_hz))
    out.sort(key=lambda b: b[0])
    if not out:
        raise ValueError("floor band table must be non-empty")
    for prev, nxt in zip(out, out[1:]):
        if nxt[0] < prev[1]:
            raise ValueError("floor bands must not overlap")
    return tuple(out)


def band_floor_psd_w_per_hz(frequency_hz, bands) -> np.ndarray:
    """Evaluate a piecewise-constant band floor [W/Hz] with no smoothing."""
    norm = _validate_floor_bands(bands)
    f = np.asarray(frequency_hz, dtype=float)
    scalar = f.ndim == 0
    f1 = np.atleast_1d(f)
    out = np.full(f1.shape, np.nan, dtype=float)
    last_idx = len(norm) - 1
    for idx, (lo, hi, dbm_hz) in enumerate(norm):
        w_hz = 1e-3 * (10.0 ** (dbm_hz / 10.0))
        mask = (f1 >= lo) & (f1 <= hi if idx == last_idx else f1 < hi)
        out[mask] = w_hz
    return out.reshape(()) if scalar else out


def integrate_band_floor_rectangular(center_hz, rbw_hz: float, bands) -> np.ndarray:
    """Exact unsmoothed overlap integral of piecewise-constant floor bands in RBW.

    Bins whose window ``[f_k - RBW/2, f_k + RBW/2]`` crosses DC or is only
    partly covered by ``bands`` are returned as ``NaN`` (never extrapolated or
    smoothed across steps).
    """
    norm = _validate_floor_bands(bands)
    centers = np.asarray(center_hz, dtype=float)
    rbw = float(rbw_hz)
    if not (math.isfinite(rbw) and rbw > 0.0):
        raise ValueError("rbw_hz must be finite and positive")
    half = 0.5 * rbw
    out = np.full(centers.shape, np.nan, dtype=float)
    for idx, fc in enumerate(centers):
        a = float(fc - half)
        b = float(fc + half)
        if a <= 0.0:
            continue
        total = 0.0
        covered_hz = 0.0
        for lo, hi, dbm_hz in norm:
            ov = min(b, hi) - max(a, lo)
            if ov > 0.0:
                covered_hz += ov
                total += ov * 1e-3 * (10.0 ** (dbm_hz / 10.0))
        if covered_hz >= rbw * (1.0 - 1e-12):
            out[idx] = total
    return out


@dataclass(frozen=True)
class SAInstrumentSettings:
    """SA03 analyser settings; unsupported SA10 features are explicitly rejected."""

    start_hz: float = 1.0e5
    stop_hz: float = 5.0e6
    points: int = 401
    rbw_hz: float = 3.0e4
    vbw_hz: float | None = None
    dwell_s: float | None = None
    sweep_time_s: float | None = None
    averages: int = 1
    if_profile: str = "rectangular"
    averaging_method: str = "linear_power"
    detector_mode: str = "rms_power"
    transimpedance_v_per_a: float = 1.0e5
    load_ohm: float = 50.0
    output_impedance_ohm: float = 50.0
    gain_convention: str = "loaded"
    detector_bandwidth_hz: float | None = 4.0e6
    sa_danl_dbm_per_hz: float | None = None
    sa_floor_bands: tuple[tuple[float, float, float], ...] | None = None
    min_valid_rf_hz: float = 0.0
    input_pad_db: float = 0.0
    preamp_gain_db: float = 0.0

    def __post_init__(self):
        start = float(self.start_hz)
        stop = float(self.stop_hz)
        rbw = float(self.rbw_hz)
        points = int(self.points)
        averages = int(self.averages)
        z = float(self.transimpedance_v_per_a)
        load = float(self.load_ohm)
        r_out = float(self.output_impedance_ohm)
        pad = float(self.input_pad_db)
        preamp = float(self.preamp_gain_db)

        if not (math.isfinite(start) and start >= 0.0):
            raise ValueError("start_hz must be finite and non-negative")
        if not (math.isfinite(stop) and stop > start):
            raise ValueError("stop_hz must be finite and greater than start_hz")
        if points < 2:
            raise ValueError("points must be >= 2")
        if not (math.isfinite(rbw) and rbw > 0.0):
            raise ValueError("rbw_hz must be finite and positive")
        if averages < 1:
            raise ValueError("averages must be >= 1")
        if not (math.isfinite(z) and z > 0.0):
            raise ValueError("transimpedance_v_per_a must be finite and positive")
        if not (math.isfinite(load) and load > 0.0):
            raise ValueError("load_ohm must be finite and positive")
        if not (math.isfinite(r_out) and r_out >= 0.0):
            raise ValueError("output_impedance_ohm must be finite and non-negative")
        if self.gain_convention not in ("loaded", "open_circuit"):
            raise ValueError(
                f"unknown gain_convention {self.gain_convention!r}; "
                "expected 'loaded' or 'open_circuit'")

        if self.if_profile not in SA03_SUPPORTED_IF_PROFILES:
            raise ValueError(
                f"IF profile {self.if_profile!r} is disabled until SA10 verification; "
                f"supported: {SA03_SUPPORTED_IF_PROFILES}")
        if self.averaging_method not in SA03_SUPPORTED_AVERAGING:
            raise ValueError(
                f"averaging method {self.averaging_method!r} is disabled until SA10 verification; "
                f"supported: {SA03_SUPPORTED_AVERAGING}")
        if self.detector_mode not in SA03_SUPPORTED_DETECTOR_MODES:
            raise ValueError(
                f"detector mode {self.detector_mode!r} is disabled until SA10 verification; "
                f"supported: {SA03_SUPPORTED_DETECTOR_MODES}")
        if not math.isfinite(pad) or pad != 0.0:
            raise ValueError("input_pad_db is disabled until SA10 verification (must be 0.0)")
        if not math.isfinite(preamp) or preamp != 0.0:
            raise ValueError("preamp_gain_db is disabled until SA10 verification (must be 0.0)")

        if self.vbw_hz is not None:
            vbw = float(self.vbw_hz)
            if not (math.isfinite(vbw) and vbw > 0.0):
                raise ValueError("vbw_hz must be finite and positive")
            object.__setattr__(self, "vbw_hz", vbw)
        if self.dwell_s is not None:
            dwell = float(self.dwell_s)
            if not (math.isfinite(dwell) and dwell > 0.0):
                raise ValueError("dwell_s must be finite and positive")
            object.__setattr__(self, "dwell_s", dwell)
        if self.sweep_time_s is not None:
            swt = float(self.sweep_time_s)
            if not (math.isfinite(swt) and swt > 0.0):
                raise ValueError("sweep_time_s must be finite and positive")
            object.__setattr__(self, "sweep_time_s", swt)
        if self.detector_bandwidth_hz is not None:
            bw = float(self.detector_bandwidth_hz)
            if not (math.isfinite(bw) and bw > 0.0):
                raise ValueError("detector_bandwidth_hz must be finite and positive")
            object.__setattr__(self, "detector_bandwidth_hz", bw)
        if self.sa_danl_dbm_per_hz is not None:
            danl = float(self.sa_danl_dbm_per_hz)
            if not math.isfinite(danl):
                raise ValueError("sa_danl_dbm_per_hz must be finite")
            object.__setattr__(self, "sa_danl_dbm_per_hz", danl)
        if self.sa_floor_bands is not None:
            object.__setattr__(
                self, "sa_floor_bands", _validate_floor_bands(self.sa_floor_bands))

        object.__setattr__(self, "start_hz", start)
        object.__setattr__(self, "stop_hz", stop)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "rbw_hz", rbw)
        object.__setattr__(self, "averages", averages)
        object.__setattr__(self, "transimpedance_v_per_a", z)
        object.__setattr__(self, "load_ohm", load)
        object.__setattr__(self, "output_impedance_ohm", r_out)
        object.__setattr__(self, "input_pad_db", pad)
        object.__setattr__(self, "preamp_gain_db", preamp)

    @property
    def sa_floor_w_per_hz(self) -> float:
        """Declared flat SA input-referred floor in W/Hz (0.0 when undeclared)."""
        if self.sa_danl_dbm_per_hz is None:
            return 0.0
        return 1e-3 * (10.0 ** (self.sa_danl_dbm_per_hz / 10.0))

    def sa_floor_psd_at(self, freq_hz) -> np.ndarray:
        """SA input-referred floor [W/Hz]: typed flat overrides band table."""
        f = np.asarray(freq_hz, dtype=float)
        if self.sa_danl_dbm_per_hz is not None:
            return np.full_like(f, self.sa_floor_w_per_hz, dtype=float)
        if self.sa_floor_bands is not None:
            return band_floor_psd_w_per_hz(f, self.sa_floor_bands)
        return np.zeros_like(f, dtype=float)

    @property
    def frequencies_hz(self) -> np.ndarray:
        return np.linspace(self.start_hz, self.stop_hz, self.points, dtype=float)


def current_psd_to_loaded_power_psd(
    current_psd_a2_per_hz,
    transimpedance_v_per_a: float,
    load_ohm: float = 50.0,
    *,
    gain_convention: str = "loaded",
    output_impedance_ohm: float = 50.0,
    ledger: OperationLedger | None = None,
) -> tuple[np.ndarray, OperationLedger | None]:
    """Convert one-sided current PSD [A^2/Hz] to loaded power PSD [W/Hz].

    For ``gain_convention="open_circuit"``, applies the divider
    ``R_L / (R_out + R_L)`` strictly once and records it in ``ledger`` if given.
    """
    psd = np.asarray(current_psd_a2_per_hz, dtype=float)
    if np.any(~np.isfinite(psd)) or np.any(psd < 0.0):
        raise ValueError("current_psd_a2_per_hz must be finite and non-negative")
    z = float(transimpedance_v_per_a)
    r_l = float(load_ohm)
    r_out = float(output_impedance_ohm)
    if not (math.isfinite(z) and z > 0.0):
        raise ValueError("transimpedance_v_per_a must be finite and positive")
    if not (math.isfinite(r_l) and r_l > 0.0):
        raise ValueError("load_ohm must be finite and positive")
    if not (math.isfinite(r_out) and r_out >= 0.0):
        raise ValueError("output_impedance_ohm must be finite and non-negative")

    next_ledger = ledger
    if gain_convention == "loaded":
        if next_ledger is not None:
            in_plane = (next_ledger.operations[-1].output_plane
                        if next_ledger.operations else "photodiode_current")
            if in_plane != "sa_input":
                next_ledger = next_ledger.append(OperationRecord(
                    operation_id="sa_loaded_tia",
                    kind="loaded_transimpedance",
                    input_plane=in_plane,
                    output_plane="sa_input",
                    modes=("difference",),
                    unit="W/Hz",
                    evidence_id="sa03_loaded_gain",
                ))
        z_eff = z
    elif gain_convention == "open_circuit":
        if next_ledger is not None:
            if next_ledger.has_kind("voltage_divider"):
                raise ValueError("once-only operation repeated: voltage_divider")
            in_plane = (next_ledger.operations[-1].output_plane
                        if next_ledger.operations else "amplifier_output")
            if in_plane == "photodiode_current":
                next_ledger = next_ledger.append(OperationRecord(
                    operation_id="sa_open_circuit_tia",
                    kind="transimpedance",
                    input_plane="photodiode_current",
                    output_plane="amplifier_output",
                    modes=("difference",),
                    unit="W/Hz",
                    evidence_id="sa03_open_circuit_gain",
                ))
                in_plane = "amplifier_output"
            next_ledger = next_ledger.append(OperationRecord(
                operation_id="sa_voltage_divider",
                kind="voltage_divider",
                input_plane=in_plane,
                output_plane="sa_input",
                modes=("difference",),
                unit="1",
                evidence_id="sa03_load_divider",
            ))
        z_eff = z * (r_l / (r_out + r_l))
    else:
        raise ValueError(f"unknown gain_convention: {gain_convention!r}")

    power_psd = ((z_eff * z_eff) * psd) / r_l
    return power_psd, next_ledger


def watts_to_dbm(power_w) -> np.ndarray:
    """Convert power [W] to dBm; preserve NaN for masked bins, -inf for exact <= 0."""
    arr = np.asarray(power_w, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    nonpos = np.isfinite(arr) & (arr <= 0.0)
    out[nonpos] = -np.inf
    pos = np.isfinite(arr) & (arr > 0.0)
    out[pos] = decibel.watt_to_dbm_array(arr[pos])
    return out


def auto_sweep_time_s(span_hz: float, rbw_hz: float,
                      vbw_hz: float | None = None) -> float:
    """Ordinary auto-coupling sweep time: ``2.5 * span / (RBW * VBW)``."""
    span = float(span_hz)
    rbw = float(rbw_hz)
    if not (math.isfinite(span) and span > 0.0):
        raise ValueError("span_hz must be finite and positive")
    if not (math.isfinite(rbw) and rbw > 0.0):
        raise ValueError("rbw_hz must be finite and positive")
    vbw = rbw if vbw_hz is None else float(vbw_hz)
    if not (math.isfinite(vbw) and vbw > 0.0):
        raise ValueError("vbw_hz must be finite and positive")
    return 2.5 * span / (rbw * vbw)


def single_pole_power_response(frequency_hz, bandwidth_hz: float | None) -> np.ndarray:
    """Single-pole detector power response ``1 / (1 + (f / f_bw)^2)``."""
    f = np.asarray(frequency_hz, dtype=float)
    if bandwidth_hz is None:
        return np.ones_like(f, dtype=float)
    bw = float(bandwidth_hz)
    if not (math.isfinite(bw) and bw > 0.0):
        raise ValueError("bandwidth_hz must be finite and positive")
    return 1.0 / (1.0 + (f / bw) ** 2)


def _piecewise_trapz_integral(x: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    """Exact integral of piecewise-linear interpolant of (x, y) over [a, b]."""
    if b <= a:
        return 0.0
    ya = float(np.interp(a, x, y))
    yb = float(np.interp(b, x, y))
    inner = (x > a) & (x < b)
    xs = np.concatenate(([a], x[inner], [b]))
    ys = np.concatenate(([ya], y[inner], [yb]))
    return float(np.trapezoid(ys, xs))


def integrate_rectangular_if(
    center_hz,
    rbw_hz: float,
    support_hz,
    psd_w_per_hz,
    *,
    tones: Sequence[tuple[float, float]] = (),
) -> tuple[np.ndarray, float, np.ndarray]:
    """Integrate a power PSD [W/Hz] through a rectangular IF filter of width RBW.

    Bins whose window ``[f_k - RBW/2, f_k + RBW/2]`` crosses DC or leaves the
    supplied ``support_hz`` interval are marked ``valid=False`` and are NEVER
    renormalized.  Coincident discrete tones ``(freq_hz, power_w)`` inside the
    window are summed into the integrated bin power.
    """
    centers = np.asarray(center_hz, dtype=float)
    if centers.ndim != 1 or centers.size == 0:
        raise ValueError("center_hz must be a non-empty 1D array")
    rbw = float(rbw_hz)
    if not (math.isfinite(rbw) and rbw > 0.0):
        raise ValueError("rbw_hz must be finite and positive")
    sup = np.asarray(support_hz, dtype=float)
    psd = np.asarray(psd_w_per_hz, dtype=float)
    if sup.ndim != 1 or sup.size < 2 or np.any(np.diff(sup) <= 0.0):
        raise ValueError("support_hz must be strictly increasing with >= 2 points")
    if psd.shape != sup.shape or np.any(~np.isfinite(psd)) or np.any(psd < 0.0):
        raise ValueError("psd_w_per_hz must match support_hz and be finite non-negative")

    half = 0.5 * rbw
    lo_sup = float(sup[0])
    hi_sup = float(sup[-1])
    power = np.full(centers.size, np.nan, dtype=float)
    valid = np.zeros(centers.size, dtype=bool)
    tone_list = [(float(tf), float(tp)) for tf, tp in tones]

    for idx, fc in enumerate(centers):
        a = float(fc - half)
        b = float(fc + half)
        if a <= 0.0 or a < lo_sup or b > hi_sup:
            continue
        p_val = _piecewise_trapz_integral(sup, psd, a, b)
        for tf, tp in tone_list:
            if a <= tf <= b:
                p_val += tp
        power[idx] = p_val
        valid[idx] = True

    return power, rbw, valid


def linear_power_averaging_stats(averages: int) -> dict[str, float]:
    """Exact settled statistics for ``m`` independent exponential power looks."""
    m = int(averages)
    if m < 1:
        raise ValueError("averages must be >= 1")
    rel_var = 1.0 / float(m)
    rel_std = math.sqrt(rel_var)
    log_bias_db = (10.0 / math.log(10.0)) * (float(digamma(m)) - math.log(float(m)))
    return {
        "averages": float(m),
        "relative_variance": rel_var,
        "relative_std": rel_std,
        "log_mean_bias_db": log_bias_db,
    }


def one_pole_video_weights(vbw_hz: float, dt_s: float, *, n_taus: float = 12.0) -> np.ndarray:
    """Unit-area discrete causal one-pole video filter weights."""
    vbw = float(vbw_hz)
    dt = float(dt_s)
    if not (math.isfinite(vbw) and vbw > 0.0):
        raise ValueError("vbw_hz must be finite and positive")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("dt_s must be finite and positive")
    tau_v = 1.0 / (2.0 * math.pi * vbw)
    count = max(1, int(math.ceil(float(n_taus) * tau_v / dt)) + 1)
    k = np.arange(count, dtype=float)
    w = np.exp(-k * dt / tau_v)
    return w / float(np.sum(w))


def apply_one_pole_video_filter(power_samples, vbw_hz: float, dt_s: float) -> np.ndarray:
    """Apply a unit-area causal one-pole video filter preserving constant means."""
    x = np.asarray(power_samples, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("power_samples must be a non-empty 1D array")
    vbw = float(vbw_hz)
    dt = float(dt_s)
    if not (math.isfinite(vbw) and vbw > 0.0):
        raise ValueError("vbw_hz must be finite and positive")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError("dt_s must be finite and positive")
    tau_v = 1.0 / (2.0 * math.pi * vbw)
    alpha = 1.0 - math.exp(-dt / tau_v)
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    one_minus_alpha = 1.0 - alpha
    for i in range(1, x.size):
        y[i] = one_minus_alpha * y[i - 1] + alpha * x[i]
    return y


def one_pole_vbw_relative_variance(rbw_hz: float, vbw_hz: float | None, *,
                                   sweeps: int = 1) -> float:
    """Exact relative power variance for rectangular IF + one-pole VBW filter.

    For stationary circular complex Gaussian IF noise passed through a
    rectangular brickwall filter of width ``RBW``, squared, and filtered by a
    causal one-pole video filter with ``tau_v = 1 / (2*pi*VBW)``:

        Var(P) / E[P]^2 = (2 / (n * r)) * [arctan(r) - ln(1 + r^2) / (2 * r)],
        where r = RBW / VBW.
    """
    rbw = float(rbw_hz)
    n = int(sweeps)
    if not (math.isfinite(rbw) and rbw > 0.0):
        raise ValueError("rbw_hz must be finite and positive")
    if n < 1:
        raise ValueError("sweeps must be >= 1")
    if vbw_hz is None:
        return 1.0 / float(n)
    vbw = float(vbw_hz)
    if not (math.isfinite(vbw) and vbw > 0.0):
        raise ValueError("vbw_hz must be finite and positive")
    r = rbw / vbw
    if r < 1e-4:
        single = 1.0 - (r * r) / 6.0
    else:
        single = (2.0 / r) * (math.atan(r) - math.log1p(r * r) / (2.0 * r))
    return max(0.0, single / float(n))


def video_settling_time_s(rbw_hz: float, vbw_hz: float | None) -> float:
    """Conservative dwell-time threshold: IF settling + 7 video time constants."""
    rbw = float(rbw_hz)
    if not (math.isfinite(rbw) and rbw > 0.0):
        raise ValueError("rbw_hz must be finite and positive")
    t_if = 1.0 / rbw
    if vbw_hz is None:
        return t_if
    vbw = float(vbw_hz)
    if not (math.isfinite(vbw) and vbw > 0.0):
        raise ValueError("vbw_hz must be finite and positive")
    return t_if + 7.0 / (2.0 * math.pi * vbw)


def synthesize_bench_trace(mean_power_w, *, relative_variance: float,
                           seed: int = 0) -> np.ndarray:
    """Generate a deterministic gamma-matched power trace from a known mean/variance.

    This is a SYNTHESISED re-expression of the model PSD, not new evidence.
    """
    mu = np.asarray(mean_power_w, dtype=float)
    rel_var = float(relative_variance)
    if not (math.isfinite(rel_var) and rel_var >= 0.0):
        raise ValueError("relative_variance must be finite and non-negative")
    if rel_var == 0.0:
        return np.array(mu, dtype=float, copy=True)
    rng = np.random.default_rng(int(seed))
    shape = 1.0 / rel_var
    out = np.full_like(mu, np.nan, dtype=float)
    pos = np.isfinite(mu) & (mu > 0.0)
    if np.any(pos):
        out[pos] = rng.gamma(shape=shape, scale=mu[pos] * rel_var)
    zero = np.isfinite(mu) & (mu == 0.0)
    out[zero] = 0.0
    return out


@dataclass(frozen=True)
class SABenchEvaluation:
    """Result of evaluating an SA03 bench view (no squeezing number)."""

    settings: SAInstrumentSettings
    budget: SAReferenceBudget
    rf_hz: np.ndarray
    shot_record: SATraceRecord
    dark_record: SATraceRecord
    probe_shot_record: SATraceRecord | None
    conjugate_shot_record: SATraceRecord | None
    sampled_shot_w: np.ndarray | None
    clearance_db: np.ndarray
    relative_power_variance: float
    relative_power_std: float
    single_look_log_bias_db: float
    unsettled_dwell: bool
    warnings: tuple[str, ...]
    display_unit: str
    provenance: str
    sampled_dark_w: np.ndarray | None = None
    pump_background_w: np.ndarray | None = None
    sampled_pump_w: np.ndarray | None = None
    sweep_time_s: float = 0.0
    rbw_dwell_s: float = 0.0

    def display_array(self, power_w: np.ndarray, *, unit: str | None = None) -> np.ndarray:
        """Convert integrated bin power [W] to ``dBm`` or ``dBm/Hz``."""
        target = unit or self.display_unit
        arr = np.asarray(power_w, dtype=float)
        if target == "dBm":
            return watts_to_dbm(arr)
        if target == "dBm/Hz":
            return watts_to_dbm(arr / self.settings.rbw_hz)
        if target == "W":
            return arr
        if target == "W/Hz":
            return arr / self.settings.rbw_hz
        raise ValueError(f"unsupported bench display unit: {target!r}")


def _build_analytical_support(rf_hz: np.ndarray, rbw_hz: float,
                              bandwidth_hz: float | None) -> np.ndarray:
    lo = max(1.0, float(rf_hz[0]) - rbw_hz)
    hi = float(rf_hz[-1]) + rbw_hz
    # Dense enough for smooth single-pole integration without wasting time.
    step = min(rbw_hz / 8.0, (hi - lo) / 400.0)
    if bandwidth_hz is not None:
        step = min(step, bandwidth_hz / 25.0)
    n_pts = max(801, int(math.ceil((hi - lo) / max(step, 1.0))) + 1)
    n_pts = min(n_pts, 4001)
    return np.linspace(lo, hi, n_pts, dtype=float)


def evaluate_bench_spectrum(
    reference_budget: SAReferenceBudget,
    settings: SAInstrumentSettings | None = None,
    *,
    display_unit: str = "dBm",
    include_single_arms: bool = True,
    include_sample: bool = False,
    seed: int = 0,
    run_id: str = "sa-bench",
) -> SABenchEvaluation:
    """Evaluate SA03 detector reference, dark floor, clearance and optional sample.

    Produces strictly instrument-level traces with NO squeezing number and NO
    scalar-NF RF curve.
    """
    if not isinstance(reference_budget, SAReferenceBudget):
        raise TypeError("reference_budget must be a SAReferenceBudget")
    cfg = settings if settings is not None else SAInstrumentSettings()
    validate_unit(display_unit, ("dBm", "dBm/Hz", "W", "W/Hz"))

    rf_hz = cfg.frequencies_hz
    support_hz = _build_analytical_support(rf_hz, cfg.rbw_hz, cfg.detector_bandwidth_hz)
    resp = single_pole_power_response(support_hz, cfg.detector_bandwidth_hz)

    ledger = reference_budget.ledger
    sa_floor_w_hz = cfg.sa_floor_w_per_hz

    def _to_power_psd(current_psd_scalar, *, record_ledger: bool = False):
        nonlocal ledger
        cur_arr = current_psd_scalar * resp
        use_ledger = ledger if record_ledger else None
        p_psd, updated = current_psd_to_loaded_power_psd(
            cur_arr,
            cfg.transimpedance_v_per_a,
            cfg.load_ohm,
            gain_convention=cfg.gain_convention,
            output_impedance_ohm=cfg.output_impedance_ohm,
            ledger=use_ledger,
        )
        if record_ledger and updated is not None:
            ledger = updated
        return p_psd

    shot_psd = _to_power_psd(reference_budget.all_light_shot_psd_a2_per_hz,
                             record_ledger=True)
    dark_det_psd = _to_power_psd(reference_budget.dark_psd_at(support_hz))
    use_flat_sa = cfg.sa_danl_dbm_per_hz is not None
    use_band_sa = (not use_flat_sa) and (cfg.sa_floor_bands is not None)
    sa_floor_arr = cfg.sa_floor_psd_at(support_hz)
    dark_total_psd = dark_det_psd + np.where(np.isfinite(sa_floor_arr), sa_floor_arr, 0.0)

    if (use_flat_sa or use_band_sa) and not ledger.has_kind("sa_floor"):
        ledger = ledger.append(OperationRecord(
            operation_id="sa_band_floor" if use_band_sa else "sa_flat_floor",
            kind="sa_floor",
            input_plane="sa_input",
            output_plane="sa_input",
            modes=("difference",),
            unit="W/Hz",
            evidence_id=("dsa875_band_floor" if use_band_sa else "sa03_declared_floor"),
        ))
    ledger = ledger.append(OperationRecord(
        operation_id="sa_if_rect",
        kind="if_filter",
        input_plane="sa_input",
        output_plane="sa_displayed",
        modes=("difference",),
        unit="W",
        evidence_id="sa03_rectangular_if",
    ))

    shot_w, enbw_hz, valid_mask = integrate_rectangular_if(
        rf_hz, cfg.rbw_hz, support_hz, shot_psd)
    dark_det_w, _, _ = integrate_rectangular_if(
        rf_hz, cfg.rbw_hz, support_hz, dark_det_psd)
    if use_flat_sa:
        sa_floor_w = np.where(valid_mask, sa_floor_w_hz * cfg.rbw_hz, np.nan)
    elif use_band_sa:
        sa_floor_w = integrate_band_floor_rectangular(
            rf_hz, cfg.rbw_hz, cfg.sa_floor_bands)
        valid_mask = valid_mask & np.isfinite(sa_floor_w)
        sa_floor_w = np.where(valid_mask, sa_floor_w, np.nan)
        shot_w = np.where(valid_mask, shot_w, np.nan)
    else:
        sa_floor_w = np.where(valid_mask, 0.0, np.nan)
    dark_w = dark_det_w + sa_floor_w
    if cfg.min_valid_rf_hz > 0.0:
        below_min = (rf_hz - 0.5 * cfg.rbw_hz) < float(cfg.min_valid_rf_hz)
        if np.any(below_min):
            valid_mask = valid_mask & (~below_min)
            shot_w = np.where(valid_mask, shot_w, np.nan)
            dark_w = np.where(valid_mask, dark_w, np.nan)
    # C2: Light-on analyser SQL trace carries shot + dark (linear watts sum).
    light_on_total_w = shot_w + dark_w
    pump_bg_w = None
    if reference_budget.leakage_shot_psd_a2_per_hz > 0.0:
        pump_psd = _to_power_psd(reference_budget.leakage_shot_psd_a2_per_hz)
        pump_only_w, _, _ = integrate_rectangular_if(
            rf_hz, cfg.rbw_hz, support_hz, pump_psd)
        pump_bg_w = pump_only_w + dark_w

    shot_on_grid = np.interp(rf_hz, support_hz, shot_psd)
    sa_floor_on_grid = cfg.sa_floor_psd_at(rf_hz)
    dark_on_grid = (
        np.interp(rf_hz, support_hz, dark_det_psd)
        + np.where(np.isfinite(sa_floor_on_grid), sa_floor_on_grid, 0.0)
    )

    ev = SAEvidence(
        evidence_id="sa03_bench",
        capability=CAPABILITY_INSTRUMENT_ONLY,
        status="synthesised" if include_sample else "computed",
        source_id=run_id,
        scope="Detector reference, dark floor and clearance only; no atomic RF squeezing.",
        reasons=reference_budget.reasons,
    )

    currents_map = {
        "probe": reference_budget.probe_arm.light_current_a,
        "conjugate": (reference_budget.conjugate_arm.light_current_a
                      if reference_budget.conjugate_arm is not None else 0.0),
    }

    shot_integrated = {
        "shot_reference": shot_w,
        "shot_only": shot_w,
        "light_on_total": light_on_total_w,
    }
    if pump_bg_w is not None:
        shot_integrated["pump_background_total"] = pump_bg_w

    shot_record = SATraceRecord(
        rf_hz=rf_hz,
        run_id=run_id,
        mode=reference_budget.mode,
        plane="sa_displayed",
        light_currents_a=currents_map,
        ledger=ledger,
        display_unit=display_unit,
        component_psd_w_per_hz={"all_light_shot": shot_on_grid},
        integrated_power_w=shot_integrated,
        kernel_kind=cfg.if_profile,
        rbw_hz=cfg.rbw_hz,
        enbw_hz=enbw_hz,
        vbw_hz=cfg.vbw_hz,
        averages=cfg.averages,
        averaging_method=cfg.averaging_method,
        reference_id=f"{run_id}:shot",
        dark_id=f"{run_id}:dark",
        valid_mask=valid_mask,
        evidence=ev,
        reasons=reference_budget.reasons,
        metadata={"gain_convention": cfg.gain_convention, "load_ohm": cfg.load_ohm},
    )

    dark_record = SATraceRecord(
        rf_hz=rf_hz,
        run_id=f"{run_id}:dark",
        mode="dark",
        plane="sa_displayed",
        light_currents_a={"probe": 0.0, "conjugate": 0.0},
        ledger=ledger,
        display_unit=display_unit,
        component_psd_w_per_hz={
            "detector_dark": np.interp(rf_hz, support_hz, dark_det_psd),
            "sa_floor": sa_floor_on_grid,
            "dark_total": dark_on_grid,
        },
        integrated_power_w={"dark_floor": dark_w},
        kernel_kind=cfg.if_profile,
        rbw_hz=cfg.rbw_hz,
        enbw_hz=enbw_hz,
        vbw_hz=cfg.vbw_hz,
        averages=cfg.averages,
        averaging_method=cfg.averaging_method,
        dark_id=f"{run_id}:dark",
        valid_mask=valid_mask,
        evidence=ev,
    )

    probe_rec = None
    conj_rec = None
    if include_single_arms:
        p_psd = _to_power_psd(reference_budget.probe_shot_psd_a2_per_hz)
        p_w, _, _ = integrate_rectangular_if(rf_hz, cfg.rbw_hz, support_hz, p_psd)
        p_w = np.where(valid_mask, p_w, np.nan)
        probe_rec = SATraceRecord(
            rf_hz=rf_hz,
            run_id=f"{run_id}:probe",
            mode="local_tap",
            plane="sa_displayed",
            light_currents_a={"probe": currents_map["probe"]},
            ledger=ledger,
            display_unit=display_unit,
            component_psd_w_per_hz={"probe_shot": np.interp(rf_hz, support_hz, p_psd)},
            integrated_power_w={"probe_shot": p_w},
            kernel_kind=cfg.if_profile,
            rbw_hz=cfg.rbw_hz,
            enbw_hz=enbw_hz,
            vbw_hz=cfg.vbw_hz,
            averages=cfg.averages,
            averaging_method=cfg.averaging_method,
            valid_mask=valid_mask,
            evidence=ev,
        )
        if reference_budget.conjugate_arm is not None:
            c_psd = _to_power_psd(reference_budget.conjugate_shot_psd_a2_per_hz)
            c_w, _, _ = integrate_rectangular_if(rf_hz, cfg.rbw_hz, support_hz, c_psd)
            c_w = np.where(valid_mask, c_w, np.nan)
            conj_rec = SATraceRecord(
                rf_hz=rf_hz,
                run_id=f"{run_id}:conjugate",
                mode="local_tap",
                plane="sa_displayed",
                light_currents_a={"conjugate": currents_map["conjugate"]},
                ledger=ledger,
                display_unit=display_unit,
                component_psd_w_per_hz={"conjugate_shot": np.interp(rf_hz, support_hz, c_psd)},
                integrated_power_w={"conjugate_shot": c_w},
                kernel_kind=cfg.if_profile,
                rbw_hz=cfg.rbw_hz,
                enbw_hz=enbw_hz,
                vbw_hz=cfg.vbw_hz,
                averages=cfg.averages,
                averaging_method=cfg.averaging_method,
                valid_mask=valid_mask,
                evidence=ev,
            )

    # C1: Keep computed clearance visible even when overloaded (warnings stay).
    clearance_db = np.full_like(rf_hz, np.nan, dtype=float)
    if reference_budget.all_light_shot_psd_a2_per_hz > 0.0:
        ok = valid_mask & np.isfinite(shot_w) & np.isfinite(dark_w) & (shot_w > 0.0) & (dark_w > 0.0)
        clearance_db[ok] = 10.0 * np.log10(shot_w[ok] / dark_w[ok])

    rel_var = one_pole_vbw_relative_variance(
        cfg.rbw_hz, cfg.vbw_hz, sweeps=cfg.averages)
    rel_std = math.sqrt(rel_var)
    log_bias = linear_power_averaging_stats(1)["log_mean_bias_db"]

    span_hz = cfg.stop_hz - cfg.start_hz
    swt_s = (cfg.sweep_time_s
             if cfg.sweep_time_s is not None
             else auto_sweep_time_s(span_hz, cfg.rbw_hz, cfg.vbw_hz))
    rbw_dwell_s = swt_s * (cfg.rbw_hz / span_hz)
    t_min = video_settling_time_s(cfg.rbw_hz, cfg.vbw_hz)

    unsettled = False
    warnings = list(reference_budget.reasons)
    if cfg.dwell_s is not None:
        if cfg.dwell_s < t_min:
            unsettled = True
            warnings.append(
                f"dwell {cfg.dwell_s * 1e3:.3g} ms is shorter than IF + 7 tau_v "
                f"settling ({t_min * 1e3:.3g} ms)")
    elif rbw_dwell_s < t_min:
        unsettled = True
        warnings.append(
            f"RBW dwell {rbw_dwell_s * 1e3:.3g} ms (SWT {swt_s:.3g} s) is shorter "
            f"than IF + 7 tau_v settling ({t_min * 1e3:.3g} ms)")

    # C3 / DSA875: Do not warn for expected masked DC-edge bins or windows starting below min_valid_rf_hz.
    expected_edge = (
        max(0.5 * cfg.rbw_hz, float(cfg.min_valid_rf_hz) + 0.5 * cfg.rbw_hz)
        if cfg.min_valid_rf_hz > 0.0
        else 0.5 * cfg.rbw_hz
    )
    non_dc_bad = (~valid_mask) & (rf_hz > expected_edge)
    if np.any(non_dc_bad):
        n_bad = int(np.sum(non_dc_bad))
        warnings.append(
            f"{n_bad} bin(s) masked because [f-RBW/2, f+RBW/2] exits support")

    sampled_w = None
    sampled_dark_w = None
    sampled_pump_w = None
    provenance = "computed"
    if include_sample:
        # C2: Simulated analyser traces reflect light-on total (shot + dark),
        # dark floor, and optional pump background (leakage + dark).
        sampled_w = synthesize_bench_trace(
            light_on_total_w, relative_variance=rel_var, seed=seed)
        sampled_dark_w = synthesize_bench_trace(
            dark_w, relative_variance=rel_var, seed=seed + 101)
        if pump_bg_w is not None:
            sampled_pump_w = synthesize_bench_trace(
                pump_bg_w, relative_variance=rel_var, seed=seed + 202)
        provenance = "synthesised"

    return SABenchEvaluation(
        settings=cfg,
        budget=reference_budget,
        rf_hz=rf_hz,
        shot_record=shot_record,
        dark_record=dark_record,
        probe_shot_record=probe_rec,
        conjugate_shot_record=conj_rec,
        sampled_shot_w=sampled_w,
        clearance_db=clearance_db,
        relative_power_variance=rel_var,
        relative_power_std=rel_std,
        single_look_log_bias_db=log_bias,
        unsettled_dwell=unsettled,
        warnings=tuple(warnings),
        display_unit=display_unit,
        provenance=provenance,
        sampled_dark_w=sampled_dark_w,
        pump_background_w=pump_bg_w,
        sampled_pump_w=sampled_pump_w,
        sweep_time_s=swt_s,
        rbw_dwell_s=rbw_dwell_s,
    )


def marker_readout(evaluation: SABenchEvaluation, freq_hz: float) -> dict[str, Any]:
    """Read native-bin marker expectation values (SQL total, shot, dark, clearance).

    Never returns a squeezing value or squeezing width.
    """
    idx = int(np.argmin(np.abs(evaluation.rf_hz - float(freq_hz))))
    valid = bool(evaluation.shot_record.valid_mask[idx])
    shot_w = float(evaluation.shot_record.integrated_power_w["shot_reference"][idx])
    dark_w = float(evaluation.dark_record.integrated_power_w["dark_floor"][idx])
    sql_total_w = float(evaluation.shot_record.integrated_power_w["light_on_total"][idx])
    clr = float(evaluation.clearance_db[idx])
    unit = evaluation.display_unit

    def _fmt(val_w: float) -> float | None:
        if not valid or not math.isfinite(val_w) or val_w <= 0.0:
            return None
        conv = float(evaluation.display_array(np.array([val_w]), unit=unit)[0])
        return conv if math.isfinite(conv) else None

    probe_val = None
    if evaluation.probe_shot_record is not None:
        pw = float(evaluation.probe_shot_record.integrated_power_w["probe_shot"][idx])
        probe_val = _fmt(pw)
    conj_val = None
    if evaluation.conjugate_shot_record is not None:
        cw = float(evaluation.conjugate_shot_record.integrated_power_w["conjugate_shot"][idx])
        conj_val = _fmt(cw)

    return {
        "index": idx,
        "rf_hz": float(evaluation.rf_hz[idx]),
        "enbw_hz": float(evaluation.settings.rbw_hz),
        "display_unit": unit,
        "valid": valid,
        "sql_total_level": _fmt(sql_total_w),
        "shot_level": _fmt(shot_w),
        "dark_level": _fmt(dark_w),
        "probe_shot_level": probe_val,
        "conjugate_shot_level": conj_val,
        "clearance_db": (clr if (valid and math.isfinite(clr)) else None),
        "relative_power_std": evaluation.relative_power_std,
        "overloaded": evaluation.budget.overloaded,
        "ratio_eligible": evaluation.budget.ratio_eligible and valid,
        "unsettled_dwell": evaluation.unsettled_dwell,
        "physical_squeezing_db": None,
        "reasons": list(evaluation.warnings),
    }
