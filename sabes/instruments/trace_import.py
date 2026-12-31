"""Measured spectrum-analyser traces: import, settings and corrected ratios.

The lab measures four traces, named as in its papers: Pump (pump leakage, pump
on and seed off), Elec. (electronic noise), SQL (shot noise) and FWM (the
intensity-difference noise). A native export holds one trace as
``frequency_hz,power_dbm``, or a whole set as ``frequency_hz`` with any of
``Pump_dbm``, ``Elec._dbm``, ``SQL_dbm`` and ``FWM_dbm``. A missing or blank
column is absent, not an error. Each value is the power in one displayed bin,
already filtered by the analyser. The export does not record the analyser
settings, so whoever loads it states the resolution bandwidth (RBW), video
bandwidth (VBW) and input attenuation. A trace with any of the three missing can
be drawn, but takes part in no quantitative comparison. The bin at 0 Hz is drawn
and left out of every comparison.

Ownership (design Appendix D). Parsing and the trace record live here. The
record itself is the shared ``gabes.spectrum_analyzer.SATraceRecord`` and the
logarithms are ``gabes.decibel``. The import opens the operation ledger at the
analyser display: the measured bins already contain the IF filter and the
analyser floor, so neither may be applied again. A noise-marker correction is
recorded once; a second one is refused.

Captures stay with the caller. Nothing here writes a file or a cache.

Ratios are taken in watts on the same bins and settings::

    raw       = FWM / SQL
    corrected = (FWM - Pump) / (SQL - Elec.)

Pump is the measured pump-scatter spectrum and already holds Elec. SQL comes
from pump light taken before the cell, split 50:50 and sent to the same detector
(Sim et al. 2025, experimental schematic; ``sabes/apparatus_20261016.json``), so
it holds no pump scatter and loses Elec. only. Without a Pump trace FWM loses
Elec. instead, and the result says that the pump scatter is still in it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import csv
import hashlib
import io
import math

import numpy as np

from gabes import decibel
from gabes._csv_numeric import decode_csv_text
from gabes.spectrum_analyzer import (
    CAPABILITY_MEASURED, OperationLedger, OperationRecord, SAEvidence,
    SATraceRecord)

FREQUENCY_COLUMN = "frequency_hz"
POWER_COLUMN = "power_dbm"

#: The four measured traces, by the names the lab uses for them (user, 2026-12-31).
PUMP, ELEC, SQL, FWM = "Pump", "Elec.", "SQL", "FWM"
TRACE_NAMES = (PUMP, ELEC, SQL, FWM)
#: Roles in a comparison: FWM against SQL. FWM loses Pump (pump on, seed off,
#: which already holds Elec.); SQL loses Elec.
ROLE_MEASUREMENT, ROLE_REFERENCE, ROLE_DARK = FWM, SQL, ELEC
ROLES = TRACE_NAMES
BACKGROUNDS = (ELEC, PUMP)
_ROLE_MODE = {FWM: "balanced", SQL: "reference", ELEC: "dark", PUMP: "dark"}
#: Column of each trace in a file that holds a whole set.
SET_COLUMNS = {f"{name.lower()}_dbm": name for name in TRACE_NAMES}

#: The plane of a displayed analyser bin.
DISPLAY_PLANE = "sa_displayed"
NOISE_MARKER_KIND = "noise_marker_correction"

OVERLAY_ONLY = "overlay_only"
QUANTITATIVE = "quantitative"


class TraceImportError(ValueError):
    """The file is not a native analyser export that can be read safely."""


@dataclass(frozen=True)
class AnalyserSettings:
    """Settings stated at import. ``None`` means not stated."""

    rbw_hz: float | None = None
    vbw_hz: float | None = None
    attenuation_db: float | None = None

    def __post_init__(self):
        for name in ("rbw_hz", "vbw_hz"):
            value = getattr(self, name)
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.attenuation_db is not None:
            value = float(self.attenuation_db)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("attenuation_db must be finite and non-negative")
            object.__setattr__(self, "attenuation_db", value)

    @property
    def missing(self) -> tuple[str, ...]:
        names = {"rbw_hz": "RBW", "vbw_hz": "VBW", "attenuation_db": "attenuation"}
        return tuple(label for key, label in names.items()
                     if getattr(self, key) is None)

    @property
    def complete(self) -> bool:
        return not self.missing

    def key(self) -> tuple:
        return (self.rbw_hz, self.vbw_hz, self.attenuation_db)


@dataclass(frozen=True)
class MeasuredTrace:
    """One loaded capture: the rows as read and a validated, sorted record.

    ``raw_frequency_hz`` and ``raw_power_dbm`` keep the file's order and every
    bin, the 0 Hz bin too, for the overlay. ``order`` indexes the bins above
    0 Hz in ascending frequency, the bins of ``record.rf_hz``.
    """

    name: str
    role: str
    settings: AnalyserSettings
    raw_frequency_hz: np.ndarray
    raw_power_dbm: np.ndarray
    order: np.ndarray
    record: SATraceRecord
    reasons: tuple[str, ...] = ()

    @property
    def capture_id(self) -> str:
        return self.record.run_id

    @property
    def status(self) -> str:
        return QUANTITATIVE if self.settings.complete else OVERLAY_ONLY

    @property
    def quantitative(self) -> bool:
        return self.status == QUANTITATIVE

    @property
    def rf_hz(self) -> np.ndarray:
        """Native bin centres in ascending order, exactly as read.

        ``record.rf_hz`` passes through the shared RF-axis check, which may move
        a value by one rounding step; pairing uses these native values.
        """
        return self.raw_frequency_hz[self.order]

    @property
    def power_w(self) -> np.ndarray:
        return self.record.integrated_power_w["measured"]

    @property
    def power_dbm(self) -> np.ndarray:
        return decibel.watt_to_dbm_array(self.power_w)

    @property
    def marker_corrected(self) -> bool:
        return self.record.ledger.has_kind(NOISE_MARKER_KIND)

    def with_settings(self, settings: AnalyserSettings) -> "MeasuredTrace":
        """The same capture with settings stated afresh (same capture ID)."""
        record = replace(self.record, rbw_hz=settings.rbw_hz,
                         enbw_hz=settings.rbw_hz, vbw_hz=settings.vbw_hz,
                         metadata={**self.record.metadata,
                                   "attenuation_db": settings.attenuation_db,
                                   "status": QUANTITATIVE if settings.complete
                                   else OVERLAY_ONLY})
        return replace(self, settings=settings, record=record)

    def with_marker_correction(self, correction_db: float) -> "MeasuredTrace":
        """Add a noise-marker correction in dB to every bin, once.

        A trace that already carries one is refused: the correction would be
        counted twice.
        """
        if self.marker_corrected:
            raise ValueError(
                f"{self.name}: a noise-marker correction is already applied")
        value = float(correction_db)
        if not math.isfinite(value):
            raise ValueError("correction_db must be finite")
        ledger = self.record.ledger.append(OperationRecord(
            operation_id=f"{self.capture_id}:noise-marker",
            kind=NOISE_MARKER_KIND, input_plane=DISPLAY_PLANE,
            output_plane=DISPLAY_PLANE, unit="dBm",
            evidence_id=self.record.evidence.evidence_id))
        power = self.power_w * decibel.from_db(value)
        record = replace(self.record, ledger=ledger,
                         integrated_power_w={"measured": power},
                         metadata={**self.record.metadata,
                                   "noise_marker_correction_db": value})
        return replace(self, record=record)

    def with_references(self, *, reference_id: str = "", dark_id: str = "") -> "MeasuredTrace":
        return replace(self, record=replace(
            self.record, reference_id=reference_id, dark_id=dark_id))


def _capture_id(data: bytes) -> str:
    return "sa-csv:" + hashlib.sha256(data).hexdigest()[:16]


def _read_table(text: str) -> tuple[list[str], np.ndarray]:
    """Header (lower case) and a float table; a blank cell is NaN."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    header, rows = None, []
    for line_no, row in enumerate(reader, start=1):
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if header is None:
            header = [cell.lower() for cell in cells]
            if FREQUENCY_COLUMN not in header:
                raise TraceImportError(
                    f"expected a {FREQUENCY_COLUMN} column; found {','.join(cells)}")
            if len(set(header)) != len(header):
                raise TraceImportError("a column name appears twice")
            continue
        if len(cells) > len(header):
            raise TraceImportError(f"line {line_no}: more values than columns")
        cells += [""]*(len(header)-len(cells))
        try:
            rows.append([float(cell) if cell else math.nan for cell in cells])
        except ValueError as exc:
            raise TraceImportError(f"line {line_no}: not a number") from exc
    if header is None or not rows:
        raise TraceImportError("the file holds no trace rows")
    return header, np.asarray(rows, dtype=float)


def _columns(header):
    """{trace name or None: column index}; refuses columns it cannot name."""
    out = {}
    for index, name in enumerate(header):
        if name == FREQUENCY_COLUMN:
            continue
        if name == POWER_COLUMN:
            out[None] = index
        elif name in SET_COLUMNS:
            out[SET_COLUMNS[name]] = index
        else:
            known = ", ".join([POWER_COLUMN, *SET_COLUMNS])
            raise TraceImportError(f"unknown column {name!r}; expected {known}")
    if None in out and len(out) > 1:
        raise TraceImportError(f"{POWER_COLUMN} cannot stand beside named traces")
    if not out:
        raise TraceImportError("the file holds no power column")
    return out


def guess_role(name: str) -> str:
    """The trace a single-trace file most likely holds, from its name; else FWM."""
    stem = name.lower()
    for role, words in ((PUMP, ("pump",)), (ELEC, ("elec", "dark")),
                        (SQL, ("sql", "shot")), (FWM, ("fwm", "squeez", "diff"))):
        if any(word in stem for word in words):
            return role
    return FWM


def load_sa_csv(data: bytes, *, name: str = "trace",
                settings: AnalyserSettings | None = None,
                role: str | None = None) -> dict[str, "MeasuredTrace"]:
    """{trace name: MeasuredTrace} of one file.

    A file with ``frequency_hz,power_dbm`` holds one trace, ``role`` or the one
    its name suggests. A file with ``frequency_hz`` and any of ``Pump_dbm``,
    ``Elec._dbm``, ``SQL_dbm``, ``FWM_dbm`` holds a set; a missing or blank
    column is simply absent.
    """
    data = bytes(data)
    text, _encoding = decode_csv_text(data, error=TraceImportError)
    header, table = _read_table(text)
    columns = _columns(header)
    freq = table[:, header.index(FREQUENCY_COLUMN)]
    if None in columns:
        role = role or guess_role(name)
        wanted = {role: columns[None]}
    else:
        wanted = {trace: columns[trace] for trace in TRACE_NAMES if trace in columns}
    out = {}
    for trace, index in wanted.items():
        level = table[:, index]
        keep = ~np.isnan(level)
        if not np.any(keep):
            continue
        out[trace] = _make_trace(data, freq[keep], level[keep], name=name,
                                 settings=settings, role=trace)
    if not out:
        raise TraceImportError("every trace column is blank")
    return out


def load_sa_trace_csv(data: bytes, *, name: str = "trace",
                      settings: AnalyserSettings | None = None,
                      role: str = FWM) -> "MeasuredTrace":
    """One trace of a native export; for a set file, the trace named ``role``."""
    found = load_sa_csv(data, name=name, settings=settings, role=role)
    if role not in found:
        raise TraceImportError(f"the file holds no {role} trace")
    return found[role]


def _make_trace(data, freq, level, *, name, settings, role):
    """Validate one trace. Bins at or below 0 Hz stay in the overlay only."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    settings = settings or AnalyserSettings()
    if not (np.all(np.isfinite(freq)) and np.all(np.isfinite(level))):
        raise TraceImportError("non-finite frequency or power")
    order = np.argsort(freq, kind="stable")
    if np.any(np.diff(freq[order]) == 0.0):
        raise TraceImportError("duplicate frequency")
    positive = order[freq[order] > 0.0]
    if positive.size == 0:
        raise TraceImportError("no bin above 0 Hz")
    reasons = ()
    if positive.size < order.size:
        reasons = (f"{order.size - positive.size} bins at or below 0 Hz are drawn "
                   "but left out of every comparison",)
    capture = _capture_id(data) + ":" + role
    evidence = SAEvidence(
        evidence_id=capture, capability=CAPABILITY_MEASURED, status="measured",
        source_id=name, scope="analyser display")
    ledger = OperationLedger((
        OperationRecord(f"{capture}:if", "if_filter", "sa_input", DISPLAY_PLANE,
                        unit="dBm", evidence_id=capture),
        OperationRecord(f"{capture}:floor", "sa_floor", DISPLAY_PLANE,
                        DISPLAY_PLANE, unit="dBm", evidence_id=capture),
    ))
    record = SATraceRecord(
        rf_hz=freq[positive], run_id=capture, mode=_ROLE_MODE[role],
        plane=DISPLAY_PLANE, light_currents_a={}, ledger=ledger,
        display_unit="dBm",
        integrated_power_w={"measured": decibel.dbm_to_watt(level[positive])},
        kernel_kind="measured", rbw_hz=settings.rbw_hz, enbw_hz=settings.rbw_hz,
        vbw_hz=settings.vbw_hz, evidence=evidence, reasons=reasons,
        metadata={"name": name, "role": role,
                  "attenuation_db": settings.attenuation_db,
                  "status": QUANTITATIVE if settings.complete else OVERLAY_ONLY})
    frozen = []
    for array in (freq, level, positive):
        copy = np.array(array, copy=True)
        copy.setflags(write=False)
        frozen.append(copy)
    return MeasuredTrace(name=name, role=role, settings=settings,
                         raw_frequency_hz=frozen[0], raw_power_dbm=frozen[1],
                         order=frozen[2], record=record, reasons=reasons)


@dataclass(frozen=True)
class TraceComparison:
    """Raw and corrected ratios of FWM to SQL.

    ``dark_id`` is the background taken from FWM (Pump, else Elec.),
    ``reference_dark_id`` the one taken from SQL (Elec.); "" where none.
    ``pump_scatter_included`` is true when FWM lost Elec. for want of Pump.
    """

    rf_hz: np.ndarray
    raw: np.ndarray
    corrected: np.ndarray
    measurement_id: str
    reference_id: str
    dark_id: str
    reference_dark_id: str = ""
    pump_scatter_included: bool = False
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def raw_db(self) -> np.ndarray:
        return decibel.power_db_array(self.raw)

    @property
    def corrected_db(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return decibel.power_db_array(self.corrected)

    def at(self, rf_hz: float) -> int:
        """Index of the native bin nearest ``rf_hz``."""
        return int(np.argmin(np.abs(self.rf_hz - float(rf_hz))))


PUMP_SCATTER_KEPT = "no Pump trace: FWM loses Elec. only, so the pump scatter is still in it"


def comparison_refusal(measurement, reference, elec=None, *, pump=None) -> str:
    """Why these traces cannot be compared quantitatively, or ``""``."""
    if measurement.role != FWM or reference.role != SQL:
        return "FWM is compared with SQL"
    if elec is not None and elec.role != ELEC:
        return "the background of SQL is Elec."
    if pump is not None and pump.role != PUMP:
        return "the background of FWM is Pump"
    traces = [t for t in (measurement, reference, elec, pump) if t is not None]
    for trace in traces:
        if not trace.quantitative:
            return f"{trace.name}: {', '.join(trace.settings.missing)} not stated"
        if trace.marker_corrected != measurement.marker_corrected:
            return "a noise-marker correction is applied to only some traces"
    if len({t.settings.key() for t in traces}) != 1:
        return "the traces were taken with different settings"
    first = traces[0].rf_hz
    for trace in traces[1:]:
        if trace.rf_hz.shape != first.shape or np.any(trace.rf_hz != first):
            return "the traces do not share the same frequency bins"
    return ""


def compare_traces(measurement: MeasuredTrace, reference: MeasuredTrace,
                   elec: MeasuredTrace | None = None, *,
                   pump: MeasuredTrace | None = None) -> TraceComparison:
    """raw = FWM/SQL and corrected = (FWM - Pump)/(SQL - Elec.) per bin, in watts.

    Without ``pump`` FWM loses ``elec`` instead and the result says that the pump
    scatter is still in it. Without either background the corrected ratio is the
    raw one.
    """
    reason = comparison_refusal(measurement, reference, elec, pump=pump)
    if reason:
        raise ValueError(reason)
    fwm_bg = pump if pump is not None else elec
    p = measurement.power_w
    r = reference.power_w
    zero = np.zeros_like(p)
    net_p = p - (fwm_bg.power_w if fwm_bg is not None else zero)
    net_r = r - (elec.power_w if elec is not None else zero)
    raw = p / r
    ok = (net_p > 0.0) & (net_r > 0.0)
    corrected = np.full_like(raw, np.nan)
    corrected[ok] = net_p[ok] / net_r[ok]
    reasons = []
    scatter_kept = pump is None and elec is not None
    if scatter_kept:
        reasons.append(PUMP_SCATTER_KEPT)
    if fwm_bg is None and elec is None:
        reasons.append("no background subtracted")
    if not np.all(ok):
        reasons.append(f"corrected ratio withheld in {int(np.count_nonzero(~ok))} "
                       "bins where a net power is not positive")
    for array in (raw, corrected):
        array.setflags(write=False)
    return TraceComparison(
        rf_hz=measurement.rf_hz, raw=raw, corrected=corrected,
        measurement_id=measurement.capture_id,
        reference_id=reference.capture_id,
        dark_id=fwm_bg.capture_id if fwm_bg is not None else "",
        reference_dark_id=elec.capture_id if elec is not None else "",
        pump_scatter_included=scatter_kept,
        reasons=tuple(reasons))


__all__ = [
    "AnalyserSettings", "MeasuredTrace", "TraceComparison", "TraceImportError",
    "load_sa_csv", "load_sa_trace_csv", "compare_traces", "comparison_refusal",
    "guess_role", "TRACE_NAMES", "PUMP", "ELEC", "SQL", "FWM", "BACKGROUNDS",
    "ROLES", "ROLE_MEASUREMENT", "ROLE_REFERENCE", "ROLE_DARK",
    "OVERLAY_ONLY", "QUANTITATIVE", "PUMP_SCATTER_KEPT",
]
