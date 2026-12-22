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
        axis = validate_rf_axis(self.rf_hz, unit="Hz", positive_only=True)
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
]
