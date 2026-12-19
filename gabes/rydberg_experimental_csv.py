"""Robust CSV import for Rydberg EIT, RF sweeps, and noise spectra.

The three public loaders standardize only the independent-axis units needed by
analysis.  Detector signals remain in their declared units; no hidden baseline,
normalization, or denoising is applied.  Every returned trace carries a SHA-256
digest and parsing diagnostics so a generated report can distinguish raw data,
unit assumptions, and later fitted quantities.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ._arrays import readonly_float_array as _readonly
from ._csv_numeric import decode_csv_text, sort_and_median_duplicates, sweep_structure


MAX_RYDBERG_CSV_BYTES = 25 * 1024 * 1024
MAX_RYDBERG_CSV_ROWS = 1_000_000
MIN_TRACE_POINTS = 3


class RydbergCSVError(ValueError):
    """Raised when a Rydberg experimental trace cannot be imported safely."""


@dataclass(frozen=True)
class SweepAcquisition:
    """Counts for finite source samples, in acquisition order before median merge."""

    reversal_count: int
    forward_sample_count: int
    reverse_sample_count: int
    stationary_sample_count: int


@dataclass(frozen=True)
class UnitDeclaration:
    """Unit of one imported axis and where it came from.

    ``source`` is ``"argument"`` (caller), ``"header"`` (parsed from the column
    label) or ``"assumed"`` (nothing declared; the loader default was used).
    A declared but unknown unit never reaches this record: the import fails.
    """

    axis: str
    unit: str
    source: str


@dataclass(frozen=True)
class TraceProvenance:
    """Source identity, parser choices, and row-level diagnostics."""

    source_name: str
    sha256: str
    file_size_bytes: int
    encoding: str
    delimiter: str
    header: tuple[str, ...] | None
    x_column: str
    y_column: str
    total_rows: int
    valid_rows: int
    ignored_rows: int
    nonfinite_rows: int
    duplicate_rows_merged: int
    assumptions: tuple[str, ...]
    sweep_acquisition: SweepAcquisition | None = None
    declared_units: tuple[UnitDeclaration, ...] = ()


@dataclass(frozen=True)
class EITTrace:
    """Probe detuning in MHz and an unmodified detector signal."""

    detuning_mhz: np.ndarray
    signal: np.ndarray
    signal_unit: str
    provenance: TraceProvenance


@dataclass(frozen=True)
class RFSweepTrace:
    """RF drive and measured response.

    Field drives are standardized to V/m, Rabi-frequency drives to MHz, source
    powers to dBm or W, and generic drives are left in the requested unit.
    """

    drive: np.ndarray
    response: np.ndarray
    drive_quantity: str
    drive_unit: str
    response_unit: str
    provenance: TraceProvenance

    @property
    def field_v_m(self) -> np.ndarray:
        if self.drive_quantity != "field":
            raise AttributeError("This RF sweep is not field-calibrated.")
        return self.drive


@dataclass(frozen=True)
class PSDTrace:
    """Frequency axis plus both ASD and PSD in standardized base units."""

    frequency_hz: np.ndarray
    asd: np.ndarray
    psd: np.ndarray
    quantity: str
    base_unit: str
    input_spectrum_kind: str
    provenance: TraceProvenance


@dataclass(frozen=True)
class _ParsedColumns:
    x: np.ndarray
    y: np.ndarray
    provenance: TraceProvenance
    x_label: str
    y_label: str


def _read_source(
    source: bytes | bytearray | memoryview | str | Path,
    source_name: str | None,
) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        name = source_name or "uploaded.csv"
    elif isinstance(source, (str, Path)):
        path = Path(source)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise RydbergCSVError(f"Could not read CSV source: {exc}") from exc
        name = source_name or str(path)
    else:
        raise TypeError("source must be CSV bytes or a filesystem path.")
    if not data:
        raise RydbergCSVError("CSV source is empty.")
    if len(data) > MAX_RYDBERG_CSV_BYTES:
        raise RydbergCSVError(
            f"CSV exceeds the {MAX_RYDBERG_CSV_BYTES // (1024 * 1024)} MiB limit."
        )
    return data, str(name)


def _delimiter(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()][:50]
    if not lines:
        raise RydbergCSVError("CSV contains no non-blank lines.")
    candidates = (",", "\t", ";")
    scores = {
        candidate: sum(line.count(candidate) for line in lines)
        for candidate in candidates
    }
    chosen = max(candidates, key=lambda candidate: scores[candidate])
    if scores[chosen] == 0:
        # Whitespace-only numeric files are common spectrum-analyzer exports.
        return "whitespace"
    return chosen


def _rows(text: str, delimiter: str) -> list[list[str]]:
    try:
        if delimiter == "whitespace":
            result = [re.split(r"\s+", line.strip()) for line in text.splitlines()]
        else:
            result = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    except csv.Error as exc:
        raise RydbergCSVError(f"Malformed CSV: {exc}") from exc
    if len(result) > MAX_RYDBERG_CSV_ROWS:
        raise RydbergCSVError(
            f"CSV exceeds the {MAX_RYDBERG_CSV_ROWS:,}-row limit."
        )
    return result


def _normal_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def _header_matches(value: str, aliases: Sequence[str]) -> bool:
    normalized = _normal_header(value)
    return any(_normal_header(alias) in normalized for alias in aliases)


def _find_named_column(header: Sequence[str], selector: str) -> int:
    target = _normal_header(selector)
    exact = [index for index, value in enumerate(header) if _normal_header(value) == target]
    if len(exact) == 1:
        return exact[0]
    partial = [index for index, value in enumerate(header) if target in _normal_header(value)]
    if len(partial) == 1:
        return partial[0]
    raise RydbergCSVError(f"Column name {selector!r} was not found unambiguously.")


def _as_float(value: str) -> float:
    # Strip ordinary thousands separators only when they cannot be the active
    # CSV delimiter (a quoted "1,234" reaches this function intact).
    cleaned = value.strip().replace("\u2212", "-")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?([eE][+-]?\d+)?", cleaned):
        cleaned = cleaned.replace(",", "")
    return float(cleaned)


def _parse_columns(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    source_name: str | None,
    x_aliases: Sequence[str],
    y_aliases: Sequence[str],
    x_column: int | str | None,
    y_column: int | str | None,
    is_parameter_sweep: bool = False,
) -> _ParsedColumns:
    data, name = _read_source(source, source_name)
    text, encoding = decode_csv_text(data, RydbergCSVError)
    delimiter = _delimiter(text)
    rows = _rows(text, delimiter)

    header_index = None
    inferred_x = None
    inferred_y = None
    if isinstance(x_column, str) or isinstance(y_column, str):
        # An explicitly named column is itself enough to identify a header; the
        # other column may legitimately be selected by a numeric index.
        for index, row in enumerate(rows[:100]):
            if isinstance(x_column, str):
                target = _normal_header(x_column)
                x_candidates = [
                    position for position, value in enumerate(row)
                    if target in _normal_header(value)
                ]
            elif x_column is None:
                x_candidates = [
                    position for position, value in enumerate(row)
                    if _header_matches(value, x_aliases)
                ] or ([0] if row else [])
            else:
                x_candidates = [int(x_column)] if int(x_column) < len(row) else []
            if isinstance(y_column, str):
                target = _normal_header(y_column)
                y_candidates = [
                    position for position, value in enumerate(row)
                    if target in _normal_header(value)
                ]
            elif y_column is None:
                y_candidates = [
                    position for position, value in enumerate(row)
                    if _header_matches(value, y_aliases)
                ] or ([1] if len(row) > 1 else [])
            else:
                y_candidates = [int(y_column)] if int(y_column) < len(row) else []
            distinct = [
                (x, y) for x in x_candidates for y in y_candidates if x != y
            ]
            if distinct:
                header_index = index
                inferred_x, inferred_y = distinct[0]
                break
    else:
        for index, row in enumerate(rows[:100]):
            x_candidates = [
                position for position, value in enumerate(row)
                if _header_matches(value, x_aliases)
            ]
            y_candidates = [
                position for position, value in enumerate(row)
                if _header_matches(value, y_aliases)
            ]
            distinct = [
                (x, y) for x in x_candidates for y in y_candidates if x != y
            ]
            if distinct:
                header_index = index
                inferred_x, inferred_y = distinct[0]
                break

    header = tuple(rows[header_index]) if header_index is not None else None
    if isinstance(x_column, str) or isinstance(y_column, str):
        if header is None:
            raise RydbergCSVError("Named columns require a recognizable header row.")
    if isinstance(x_column, str):
        x_index = _find_named_column(header or (), x_column)
    elif x_column is None:
        x_index = inferred_x if inferred_x is not None else 0
    else:
        x_index = int(x_column)
    if isinstance(y_column, str):
        y_index = _find_named_column(header or (), y_column)
    elif y_column is None:
        y_index = inferred_y if inferred_y is not None else 1
    else:
        y_index = int(y_column)
    if x_index < 0 or y_index < 0 or x_index == y_index:
        raise RydbergCSVError("CSV column indices must be distinct and non-negative.")

    start = header_index + 1 if header_index is not None else 0
    x_values: list[float] = []
    y_values: list[float] = []
    # Rows before/including a recognized header are deliberately not data and
    # therefore count as ignored in the provenance accounting.
    ignored = start
    nonfinite = 0
    for row in rows[start:]:
        if not row or all(not value.strip() for value in row):
            ignored += 1
            continue
        if max(x_index, y_index) >= len(row):
            ignored += 1
            continue
        try:
            x_value = _as_float(row[x_index])
            y_value = _as_float(row[y_index])
        except (ValueError, OverflowError):
            ignored += 1
            continue
        if not np.isfinite(x_value) or not np.isfinite(y_value):
            nonfinite += 1
            continue
        x_values.append(x_value)
        y_values.append(y_value)

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.size == 0:
        raise RydbergCSVError("CSV contains no finite numeric data in selected columns.")
    acquisition = None
    if is_parameter_sweep:
        _, directions, reversals = sweep_structure(x)
        acquisition = SweepAcquisition(
            reversal_count=reversals,
            forward_sample_count=int(np.count_nonzero(directions > 0)),
            reverse_sample_count=int(np.count_nonzero(directions < 0)),
            stationary_sample_count=int(np.count_nonzero(directions == 0)),
        )
    unique_x, merged_y = sort_and_median_duplicates(x, y)
    duplicates = int(x.size - unique_x.size)
    if unique_x.size < MIN_TRACE_POINTS:
        raise RydbergCSVError(
            f"Trace requires at least {MIN_TRACE_POINTS} unique x values; "
            f"found {unique_x.size}."
        )

    x_label = (
        header[x_index]
        if header is not None and x_index < len(header)
        else f"column {x_index}"
    )
    y_label = (
        header[y_index]
        if header is not None and y_index < len(header)
        else f"column {y_index}"
    )
    assumptions = []
    if header is None:
        assumptions.append("No header recognized; selected columns by index.")
    if acquisition is not None and acquisition.reversal_count:
        assumptions.append(
            "Acquisition reversals were detected. The returned trace is sorted by x; "
            "duplicate x values are median-merged across directions. Hysteresis "
            "cannot be recovered from this trace; use the original CSV for branch analysis."
        )
    provenance = TraceProvenance(
        source_name=name,
        sha256=hashlib.sha256(data).hexdigest(),
        file_size_bytes=len(data),
        encoding=encoding,
        delimiter=delimiter,
        header=header,
        x_column=x_label,
        y_column=y_label,
        total_rows=len(rows),
        valid_rows=int(x.size),
        ignored_rows=int(ignored),
        nonfinite_rows=int(nonfinite),
        duplicate_rows_merged=duplicates,
        assumptions=tuple(assumptions),
        sweep_acquisition=acquisition,
    )
    return _ParsedColumns(
        x=_readonly(unique_x),
        y=_readonly(merged_y),
        provenance=provenance,
        x_label=x_label,
        y_label=y_label,
    )


def _canonical_unit(unit: str) -> str:
    return (
        str(unit)
        .strip()
        .lower()
        .replace("\u03bc", "u")
        .replace("\u00b5", "u")
        .replace("\u221a", "sqrt")
        .replace("\u00b2", "2")
        .replace("**", "^")
        .replace(" ", "")
    )


def _unit_from_label(label: str, choices: Sequence[str]) -> str | None:
    normalized_label = _canonical_unit(label)
    # Longest first avoids finding V/m inside nV/m.
    for choice in sorted(choices, key=lambda item: len(_canonical_unit(item)), reverse=True):
        if _canonical_unit(choice) in normalized_label:
            return choice
    return None


def _with_assumption(
    provenance: TraceProvenance, assumption: str
) -> TraceProvenance:
    return TraceProvenance(
        **{
            **provenance.__dict__,
            "assumptions": provenance.assumptions + (assumption,),
        }
    )


_FREQUENCY_TO_HZ = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
}


def _frequency_factor(unit: str, target_unit: str) -> float:
    canonical = _canonical_unit(unit)
    if canonical not in _FREQUENCY_TO_HZ:
        raise RydbergCSVError(f"Unsupported frequency unit: {unit!r}.")
    return _FREQUENCY_TO_HZ[canonical] / _FREQUENCY_TO_HZ[target_unit]


_FIELD_TO_V_M = {
    "v/m": 1.0,
    "mv/m": 1.0e-3,
    "uv/m": 1.0e-6,
    "nv/m": 1.0e-9,
    "v/cm": 1.0e2,
    "mv/cm": 1.0e-1,
    "uv/cm": 1.0e-4,
    "nv/cm": 1.0e-7,
}


# --- Strict unit parsing (product review B5 U1) ---------------------------
#
# One parser serves header inference and explicit arguments for every loader.
# Rules:
#   * Units are matched as complete tokens, case-sensitively, so the SI prefix
#     keeps its meaning (MHz != mHz, MV != mV, THz != Hz).
#   * A valid SI token outside the supported family (mHz, MV, kV) is rejected;
#     it is never folded onto a supported unit.
#   * Any other spelling whose case-folded form names exactly one supported
#     unit (``mhz``, ``KHz``, ``nv``) is read as that unit and the reading is
#     recorded as an assumption.
#   * An explicit header or argument unit that is not a unit of the requested
#     quantity is rejected.  Nothing is silently assumed to be volts.
#   * A missing unit keeps the documented default and records the assumption.

_SUPPORTED_PREFIXES = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1.0}
_SI_PREFIX_PATTERN = r"(?:da|[yzafpnumcdhkMGTPE])?"
_HZ_TABLE = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}
_SOURCE_POWER_TABLE = {"dBm": None, "W": 1.0, "mW": 1e-3}


class _UnknownUnit(Exception):
    """Text is not a unit of the requested quantity."""


class _UnsupportedUnit(Exception):
    """Text is a recognizable SI unit outside the supported family."""


@dataclass(frozen=True)
class _ParsedUnit:
    scale: float | None
    display: str
    kind: str | None = None
    note: str | None = None


def _normalize_unit_text(text: str) -> str:
    cleaned = str(text).strip()
    for old, new in (
        ("\u00b5", "u"),   # micro sign
        ("\u03bc", "u"),   # Greek mu
        ("\u221a", "sqrt"),
        ("\u00b2", "^2"),
        ("**", "^"),
        ("\u2212", "-"),
        ("\u00b7", ""),
        (" ", ""),
    ):
        cleaned = cleaned.replace(old, new)
    return cleaned


def _strip_wrapping_parens(text: str) -> str:
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for index, char in enumerate(text):
            depth += char == "("
            depth -= char == ")"
            if depth == 0 and index < len(text) - 1:
                return text
        text = text[1:-1]
    return text


def _lookup(text: str, table: dict[str, float | None], what: str) -> _ParsedUnit:
    if text in table:
        return _ParsedUnit(table[text], text)
    _raise_if_si_outside_family(text)
    folded = [key for key in table if key.lower() == text.lower()]
    if text and len(folded) == 1:
        key = folded[0]
        return _ParsedUnit(
            table[key],
            key,
            note=f"The {what} unit {text!r} was read as {key}.",
        )
    raise _UnknownUnit(text)


def _amplitude_table(quantity: str) -> dict[str, float]:
    if quantity == "voltage":
        return {prefix + "V": scale for prefix, scale in _SUPPORTED_PREFIXES.items()}
    if quantity == "power":
        return {prefix + "W": scale for prefix, scale in _SUPPORTED_PREFIXES.items()}
    if quantity == "field":
        table = {}
        for prefix, scale in _SUPPORTED_PREFIXES.items():
            table[prefix + "V/m"] = scale
            table[prefix + "V/cm"] = scale * 1e2
        return table
    raise RydbergCSVError(
        "PSD quantity must be 'voltage', 'field', 'power', or 'generic'."
    )


def _raise_if_si_outside_family(text: str) -> None:
    if re.fullmatch(_SI_PREFIX_PATTERN + r"(?:Hz|V(?:/c?m)?|W)", text):
        raise _UnsupportedUnit(text)


def _parse_frequency_unit(text: str) -> _ParsedUnit:
    normalized = _normalize_unit_text(text)
    return _lookup(normalized, _HZ_TABLE, "frequency")


def _parse_field_unit(text: str) -> _ParsedUnit:
    normalized = _strip_wrapping_parens(_normalize_unit_text(text))
    return _lookup(normalized, _amplitude_table("field"), "field")


def _parse_source_power_unit(text: str) -> _ParsedUnit:
    normalized = _normalize_unit_text(text)
    return _lookup(normalized, _SOURCE_POWER_TABLE, "source-power")


_ASD_SUFFIX = re.compile(
    r"/(?:sqrt\(hz\)|sqrthz|rt\(hz\)|rthz|hz\^\(?0\.5\)?|hz\^\(?1/2\)?)$",
    re.IGNORECASE,
)
_PSD_SUFFIX = re.compile(r"\^2/hz$", re.IGNORECASE)
_PSD_FIELD_SUFFIX = re.compile(r"\^2/(c?m)\^2/hz$", re.IGNORECASE)


def _parse_spectral_unit(text: str, quantity: str) -> _ParsedUnit:
    """Parse an ASD (``X/sqrt(Hz)``) or PSD (``X^2/Hz``) unit to an SI scale."""

    normalized = _strip_wrapping_parens(_normalize_unit_text(text))
    kind = None
    amplitude = None
    field_psd = _PSD_FIELD_SUFFIX.search(normalized)
    if field_psd:
        kind = "psd"
        amplitude = normalized[: field_psd.start()] + "/" + field_psd.group(1)
    elif _PSD_SUFFIX.search(normalized):
        kind = "psd"
        amplitude = normalized[: _PSD_SUFFIX.search(normalized).start()]
    elif _ASD_SUFFIX.search(normalized):
        kind = "asd"
        amplitude = normalized[: _ASD_SUFFIX.search(normalized).start()]
    if quantity == "generic":
        display = str(text).strip()
        return _ParsedUnit(1.0, display, kind=kind)
    if amplitude is None:
        raise _UnknownUnit(normalized)
    amplitude = _strip_wrapping_parens(amplitude)
    table = _amplitude_table(quantity)
    amp = _lookup(amplitude, table, f"{quantity} spectral")
    root = "\u221aHz"
    if kind == "asd":
        display = f"{amp.display}/{root}" if "/" not in amp.display else f"({amp.display})/{root}"
        scale = float(amp.scale)
    else:
        display = f"{amp.display}\u00b2/Hz" if "/" not in amp.display else f"({amp.display})\u00b2/Hz"
        scale = float(amp.scale) ** 2
    return _ParsedUnit(scale, display, kind=kind, note=amp.note)


def _top_level_groups(label: str) -> list[str]:
    pairs = {"[": "]", "(": ")"}
    groups: list[str] = []
    stack: list[tuple[str, int]] = []
    for index, char in enumerate(label):
        if char in pairs:
            stack.append((char, index))
        elif char in ("]", ")"):
            if not stack or pairs[stack[-1][0]] != char:
                return []  # unbalanced; treat as no declaration
            _, start = stack.pop()
            if not stack:
                groups.append(label[start + 1 : index])
    return groups if not stack else []


_UNIT_LIKE = re.compile(r"(?i:hz|sqrt)|V|W|dB|/|\^|\u00b2|\u221a")


def _declared_unit_text(label: str | None) -> tuple[str | None, bool]:
    """Return the unit text a column label declares and whether it is explicit.

    A bracketed group that looks like a unit is an explicit declaration.  Without
    one, the trailing identifier token (``detuning_mhz``) is a candidate that only
    counts when it parses.
    """

    if not label:
        return None, False
    for group in reversed(_top_level_groups(label)):
        if _UNIT_LIKE.search(group):
            return group.strip(), True
    tokens = [token for token in re.split(r"[\s_]+", label.strip()) if token]
    return (tokens[-1], False) if tokens else (None, False)


def _resolve_unit(
    *,
    axis: str,
    argument: str | None,
    label: str | None,
    parse,
    default: str,
    missing_note: str,
    notes: list[str],
    conflicts=None,
) -> tuple[_ParsedUnit, UnitDeclaration]:
    """Choose the unit of one axis from argument, header, or documented default."""

    header_text, explicit = _declared_unit_text(label)
    header_unit = None
    if header_text is not None:
        try:
            header_unit = parse(header_text)
        except _UnsupportedUnit as exc:
            raise RydbergCSVError(
                f"Unsupported {axis} unit {exc.args[0]!r} in column {label!r}."
            ) from None
        except _UnknownUnit:
            if explicit and argument is None:
                raise RydbergCSVError(
                    f"Column {label!r} declares {header_text!r}, which is not a "
                    f"recognized {axis} unit. Pass the unit explicitly or correct "
                    "the header; it is not assumed."
                ) from None
            if explicit:
                notes.append(
                    f"Header unit {header_text!r} of {label!r} was not recognized; "
                    "used the explicit argument."
                )
    if argument is not None:
        try:
            unit = parse(argument)
        except (_UnknownUnit, _UnsupportedUnit):
            raise RydbergCSVError(f"Unsupported {axis} unit: {argument!r}.") from None
        if header_unit is not None:
            same_scale = (
                unit.scale == header_unit.scale
                if unit.scale is None or header_unit.scale is None
                else np.isclose(unit.scale, header_unit.scale, rtol=1e-12, atol=0.0)
            )
            if not same_scale or unit.kind != header_unit.kind:
                raise RydbergCSVError(
                    f"{axis.capitalize()} unit argument {argument!r} conflicts with "
                    f"{header_unit.display!r} declared by column {label!r}."
                )
        source = "argument"
    elif header_unit is not None:
        unit = header_unit
        source = "header"
    else:
        unit = parse(default)
        notes.append(missing_note)
        source = "assumed"
    if unit.note:
        notes.append(unit.note)
    return unit, UnitDeclaration(axis=axis, unit=unit.display, source=source)


_KIND_WORD = re.compile(r"(?<![A-Za-z])(ASD|PSD)(?![A-Za-z])", re.IGNORECASE)


def _label_spectrum_kind(label: str | None) -> str | None:
    if not label:
        return None
    outside = label
    for group in _top_level_groups(label):
        outside = outside.replace(group, "")
    kinds = {match.lower() for match in _KIND_WORD.findall(outside)}
    if len(kinds) > 1:
        raise RydbergCSVError(f"Column {label!r} names both ASD and PSD.")
    return kinds.pop() if kinds else None


def _finish_provenance(
    provenance: TraceProvenance,
    notes: Sequence[str],
    declarations: Sequence[UnitDeclaration],
) -> TraceProvenance:
    return TraceProvenance(
        **{
            **provenance.__dict__,
            "assumptions": provenance.assumptions + tuple(notes),
            "declared_units": provenance.declared_units + tuple(declarations),
        }
    )


def load_eit_csv(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    source_name: str | None = None,
    x_column: int | str | None = None,
    signal_column: int | str | None = None,
    detuning_unit: str | None = None,
    signal_unit: str = "arb.",
) -> EITTrace:
    """Load an EIT spectrum and standardize probe detuning to MHz."""

    parsed = _parse_columns(
        source,
        source_name=source_name,
        x_aliases=("detuning", "probe frequency", "frequency", "freq"),
        y_aliases=("transmission", "eit signal", "photodiode", "voltage", "signal"),
        x_column=x_column,
        y_column=signal_column,
        is_parameter_sweep=True,
    )
    notes: list[str] = []
    unit, declaration = _resolve_unit(
        axis="detuning",
        argument=detuning_unit,
        label=parsed.x_label,
        parse=_parse_frequency_unit,
        default="MHz",
        missing_note="Detuning unit was not declared; assumed MHz.",
        notes=notes,
    )
    provenance = _finish_provenance(parsed.provenance, notes, (declaration,))
    factor = float(unit.scale) / 1e6
    return EITTrace(
        detuning_mhz=_readonly(parsed.x * factor),
        signal=parsed.y,
        signal_unit=str(signal_unit),
        provenance=provenance,
    )


def load_rf_sweep_csv(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    source_name: str | None = None,
    drive_column: int | str | None = None,
    response_column: int | str | None = None,
    drive_quantity: str = "field",
    drive_unit: str | None = None,
    response_unit: str = "arb.",
) -> RFSweepTrace:
    """Load a weak-SIG/AT RF sweep with an explicit drive quantity."""

    parsed = _parse_columns(
        source,
        source_name=source_name,
        x_aliases=("electric field", "field", "e sig", "sam", "rabi", "power", "drive"),
        y_aliases=("response", "beat", "amplitude", "voltage", "signal", "splitting"),
        x_column=drive_column,
        y_column=response_column,
        is_parameter_sweep=True,
    )
    quantity = str(drive_quantity).strip().lower().replace(" ", "_")
    notes: list[str] = []
    declarations: list[UnitDeclaration] = []
    if quantity == "field":
        unit, declaration = _resolve_unit(
            axis="RF field",
            argument=drive_unit,
            label=parsed.x_label,
            parse=_parse_field_unit,
            default="V/m",
            missing_note="RF field unit was not declared; assumed V/m.",
            notes=notes,
        )
        declarations.append(declaration)
        drive = parsed.x * float(unit.scale)
        output_unit = "V/m"
    elif quantity == "rabi_frequency":
        unit, declaration = _resolve_unit(
            axis="RF Rabi-frequency",
            argument=drive_unit,
            label=parsed.x_label,
            parse=_parse_frequency_unit,
            default="MHz",
            missing_note="RF Rabi-frequency unit was not declared; assumed MHz.",
            notes=notes,
        )
        declarations.append(declaration)
        drive = parsed.x * (float(unit.scale) / 1e6)
        output_unit = "MHz"
    elif quantity == "source_power":
        unit, declaration = _resolve_unit(
            axis="RF source-power",
            argument=drive_unit,
            label=parsed.x_label,
            parse=_parse_source_power_unit,
            default="dBm",
            missing_note="RF source-power unit was not declared; assumed dBm.",
            notes=notes,
        )
        declarations.append(declaration)
        if unit.scale is None:
            drive = parsed.x
            output_unit = "dBm"
        else:
            drive = parsed.x * float(unit.scale)
            output_unit = "W"
    elif quantity == "generic":
        drive = parsed.x
        output_unit = str(drive_unit or "arb.")
        if drive_unit is None:
            notes.append("Generic RF drive has arbitrary units.")
        declarations.append(UnitDeclaration(
            axis="RF drive", unit=output_unit,
            source="argument" if drive_unit is not None else "assumed",
        ))
    else:
        raise RydbergCSVError(
            "drive_quantity must be 'field', 'rabi_frequency', "
            "'source_power', or 'generic'."
        )
    provenance = _finish_provenance(parsed.provenance, notes, declarations)
    return RFSweepTrace(
        drive=_readonly(drive),
        response=parsed.y,
        drive_quantity=quantity,
        drive_unit=output_unit,
        response_unit=str(response_unit),
        provenance=provenance,
    )


def _spectral_scale(unit: str, quantity: str, spectrum_kind: str) -> tuple[float, str]:
    canonical = _canonical_unit(unit).replace("(", "").replace(")", "")
    kind = spectrum_kind
    if kind == "asd":
        suffixes = ("/sqrthz", "/hz^0.5", "/hz0.5")
    else:
        suffixes = ("^2/hz", "2/hz")
    numerator = canonical
    for suffix in suffixes:
        if numerator.endswith(suffix):
            numerator = numerator[: -len(suffix)]
            break

    if quantity == "voltage":
        base_unit = "V"
        amplitude_scales = {"v": 1.0, "mv": 1e-3, "uv": 1e-6, "nv": 1e-9}
    elif quantity == "field":
        base_unit = "V/m"
        amplitude_scales = _FIELD_TO_V_M
    elif quantity == "power":
        base_unit = "W"
        amplitude_scales = {"w": 1.0, "mw": 1e-3, "uw": 1e-6, "nw": 1e-9}
    elif quantity == "generic":
        return 1.0, "arb."
    else:
        raise RydbergCSVError(
            "PSD quantity must be 'voltage', 'field', 'power', or 'generic'."
        )
    if numerator not in amplitude_scales:
        raise RydbergCSVError(f"Unsupported {quantity} spectral unit: {unit!r}.")
    amplitude_scale = amplitude_scales[numerator]
    return (
        amplitude_scale if kind == "asd" else amplitude_scale**2,
        base_unit,
    )


def _infer_spectrum_kind(label: str) -> str | None:
    canonical = _canonical_unit(label)
    if "asd" in canonical or "sqrthz" in canonical or "hz^0.5" in canonical:
        return "asd"
    if "psd" in canonical or "2/hz" in canonical or "^2/hz" in canonical:
        return "psd"
    return None


def _default_spectral_unit(quantity: str, kind: str) -> str:
    numerator = {"voltage": "V", "field": "V/m", "power": "W", "generic": "arb."}[quantity]
    return f"{numerator}/sqrt(Hz)" if kind == "asd" else f"{numerator}^2/Hz"


def load_psd_csv(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    source_name: str | None = None,
    frequency_column: int | str | None = None,
    spectrum_column: int | str | None = None,
    frequency_unit: str | None = None,
    spectrum_kind: str | None = None,
    spectral_unit: str | None = None,
    quantity: str = "voltage",
) -> PSDTrace:
    """Load PSD/ASD data and return both representations in base SI units."""

    parsed = _parse_columns(
        source,
        source_name=source_name,
        x_aliases=("frequency", "freq", "offset"),
        y_aliases=("spectral density", "psd", "asd", "noise", "spectrum"),
        x_column=frequency_column,
        y_column=spectrum_column,
    )
    notes: list[str] = []
    frequency, frequency_declaration = _resolve_unit(
        axis="frequency",
        argument=frequency_unit,
        label=parsed.x_label,
        parse=_parse_frequency_unit,
        default="Hz",
        missing_note="Spectrum frequency unit was not declared; assumed Hz.",
        notes=notes,
    )

    quantity_name = str(quantity).strip().lower()
    if quantity_name not in {"voltage", "field", "power", "generic"}:
        raise RydbergCSVError(
            "quantity must be 'voltage', 'field', 'power', or 'generic'."
        )
    argument_kind = None
    if spectrum_kind is not None:
        argument_kind = str(spectrum_kind).strip().lower()
        if argument_kind not in {"asd", "psd"}:
            raise RydbergCSVError("spectrum_kind must be 'asd' or 'psd'.")

    def parse_spectral(text: str) -> _ParsedUnit:
        return _parse_spectral_unit(text, quantity_name)

    # The default only applies when nothing is declared, so its kind follows
    # the declared kind (argument or label word) or ASD.
    label_kind = _label_spectrum_kind(parsed.y_label)
    provisional_kind = argument_kind or label_kind or "asd"
    spectral, spectral_declaration = _resolve_unit(
        axis="spectral-density",
        argument=spectral_unit,
        label=parsed.y_label,
        parse=parse_spectral,
        default=_default_spectral_unit(quantity_name, provisional_kind),
        missing_note=(
            "Spectral-density unit was not declared; assumed "
            f"{_default_spectral_unit(quantity_name, provisional_kind)}."
        ),
        notes=notes,
    )
    unit_kind = None if spectral_declaration.source == "assumed" else spectral.kind
    declared_kinds = {
        source: value
        for source, value in (
            ("spectrum_kind argument", argument_kind),
            (f"column label {parsed.y_label!r}", label_kind),
            (f"unit {spectral.display!r}", unit_kind),
        )
        if value is not None
    }
    if len(set(declared_kinds.values())) > 1:
        detail = ", ".join(f"{name}: {value.upper()}" for name, value in declared_kinds.items())
        raise RydbergCSVError(f"Conflicting spectrum kinds ({detail}).")
    if declared_kinds:
        kind = next(iter(declared_kinds.values()))
    else:
        kind = "asd"
        notes.insert(0, "Spectrum kind was not declared; assumed ASD.")
    base_unit = "arb." if quantity_name == "generic" else {
        "voltage": "V", "field": "V/m", "power": "W"
    }[quantity_name]
    provenance = _finish_provenance(
        parsed.provenance, notes, (frequency_declaration, spectral_declaration)
    )
    values = parsed.y * float(spectral.scale)
    if np.any(values < 0.0):
        raise RydbergCSVError("PSD/ASD values must be non-negative.")
    if kind == "asd":
        asd = values
        psd = values**2
    else:
        psd = values
        asd = np.sqrt(values)
    return PSDTrace(
        frequency_hz=_readonly(parsed.x * float(frequency.scale)),
        asd=_readonly(asd),
        psd=_readonly(psd),
        quantity=quantity_name,
        base_unit=base_unit,
        input_spectrum_kind=kind,
        provenance=provenance,
    )


__all__ = [
    "EITTrace",
    "MAX_RYDBERG_CSV_BYTES",
    "MAX_RYDBERG_CSV_ROWS",
    "MIN_TRACE_POINTS",
    "PSDTrace",
    "RFSweepTrace",
    "RydbergCSVError",
    "TraceProvenance",
    "UnitDeclaration",
    "SweepAcquisition",
    "load_eit_csv",
    "load_psd_csv",
    "load_rf_sweep_csv",
]
