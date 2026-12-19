"""Import and robustly correct two-column oscilloscope CSV traces.

Only the first two columns are meaningful: column A is detuning and column B
is the detector signal, both in arbitrary units. The helpers here depend on
the Python standard library and NumPy only. Extrema scaling is explicitly a
*relative* normalization; absolute transmission is produced only from a
declared dark/reference or gain/offset calibration.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from functools import partial

import math

import numpy as np

from ._arrays import readonly_float_array
from ._csv_numeric import decode_csv_text, sort_and_median_duplicates, sweep_structure


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 500_000
MIN_UNIQUE_POINTS = 5
HAMPEL_THRESHOLD_MAD = 4.5

CALIBRATION_RELATIVE_EXTREMA = "relative_extrema"
CALIBRATION_ABSOLUTE_DARK_REFERENCE = "absolute_dark_reference"
CALIBRATION_ABSOLUTE_GAIN_OFFSET = "absolute_gain_offset"

RELATIVE_TRANSMISSION_LABEL = "Relative normalized transmission"
# What ``ExperimentalCSV.transmission`` was computed from.
TRACE_SOURCE_DENOISED = "display_denoised"
TRACE_SOURCE_RAW = "raw_merged"
RAW_BRANCH_SOURCE = "raw_branch"
# Fit inputs chosen apart from the display toggle (DAG R07b). "display" is the
# merged display trace (``transmission``, the historical fit input and the
# default); "raw" and "raw_denoised" are computed from ``raw_signal`` and do
# not change when display smoothing is switched on or off.
FIT_INPUT_DISPLAY = "display"
FIT_INPUT_RAW = "raw"
FIT_INPUT_RAW_DENOISED = "raw_denoised"
FIT_INPUTS = (FIT_INPUT_DISPLAY, FIT_INPUT_RAW, FIT_INPUT_RAW_DENOISED)
DEFAULT_FIT_INPUT = FIT_INPUT_DISPLAY
FIT_SOURCE_RAW = "fit_raw_merged"
FIT_SOURCE_DENOISED = "fit_denoised"
ABSOLUTE_TRANSMISSION_LABEL = "Absolute transmission"


class ExperimentalCSVError(ValueError):
    """Raised when an experimental CSV cannot be imported safely."""


@dataclass(frozen=True)
class CSVImportDiagnostics:
    """Counts and structural information collected while importing a CSV."""

    encoding: str
    file_size_bytes: int
    total_rows: int
    valid_rows: int
    blank_rows: int
    nonnumeric_rows: int
    nonfinite_rows: int
    extra_column_rows: int
    unique_points: int
    duplicate_rows_merged: int
    segment_count: int
    typical_x_spacing: float
    largest_x_gap: float
    gap_threshold: float
    sweep_reversal_count: int = 0
    forward_sample_count: int = 0
    reverse_sample_count: int = 0
    stationary_sample_count: int = 0
    sweep_branch_count: int = 0
    directional_merge_warning: str | None = None

    @property
    def ignored_rows(self) -> int:
        return self.blank_rows + self.nonnumeric_rows + self.nonfinite_rows

    @property
    def direction_reversals(self) -> int:
        return self.sweep_reversal_count

    @property
    def branches_merged(self) -> bool:
        return self.directional_merge_warning is not None


@dataclass(frozen=True)
class CorrectionDiagnostics:
    """Numerical choices and quality warnings from signal correction."""

    denoise_enabled: bool
    noise_sigma: float
    hampel_replacements: int
    smoothing_windows: tuple[int, ...]
    floor: float
    ceiling: float
    contrast: float
    contrast_to_noise: float
    relative_contrast: float
    floor_support: int
    ceiling_support: int
    sparse_extrema: bool
    low_contrast: bool
    warning: str | None
    calibration_mode: str = CALIBRATION_RELATIVE_EXTREMA
    calibration_source: str = "trace extrema"
    transmission_label: str = RELATIVE_TRANSMISSION_LABEL
    calibration_gain: float = 1.0
    calibration_offset: float = 0.0
    out_of_range_samples: int = 0

    @property
    def smoothing_window(self) -> int:
        return max(self.smoothing_windows, default=1)

    @property
    def is_absolute(self) -> bool:
        return self.calibration_mode != CALIBRATION_RELATIVE_EXTREMA

    def apply_calibration(
        self, signal: np.ndarray, *, clip_relative: bool = True
    ) -> np.ndarray:
        """Apply this trace's declared signal-to-transmission calibration."""

        values = (
            np.asarray(signal, dtype=float) - float(self.calibration_offset)
        ) / float(self.calibration_gain)
        if clip_relative and not self.is_absolute:
            values = np.clip(values, 0.0, 1.0)
        return values


@dataclass(frozen=True)
class SweepBranch:
    """One acquisition-order monotonic sweep branch before sorting or merging."""

    direction: str
    detuning: np.ndarray
    raw_signal: np.ndarray
    transmission: np.ndarray
    start_index: int
    stop_index: int

    @property
    def sample_count(self) -> int:
        return int(self.detuning.size)

    @property
    def source_sample_count(self) -> int:
        return self.sample_count


@dataclass(frozen=True)
class ExperimentalCSV:
    """A compatibility merged trace plus preserved acquisition-order branches."""

    detuning: np.ndarray
    raw_signal: np.ndarray
    denoised_signal: np.ndarray
    transmission: np.ndarray
    import_diagnostics: CSVImportDiagnostics
    correction_diagnostics: CorrectionDiagnostics
    sweep_branches: tuple[SweepBranch, ...] = ()
    # Native sample indices survive conversion to the display frequency unit.
    gap_starts: tuple[int, ...] | None = None

    @property
    def x(self) -> np.ndarray:
        return self.detuning

    @property
    def raw(self) -> np.ndarray:
        return self.raw_signal

    @property
    def denoised(self) -> np.ndarray:
        return self.denoised_signal

    @property
    def normalized(self) -> np.ndarray:
        return self.transmission

    @property
    def branches(self) -> tuple[SweepBranch, ...]:
        return self.sweep_branches

    @property
    def transmission_label(self) -> str:
        return self.correction_diagnostics.transmission_label

    @property
    def is_absolute_transmission(self) -> bool:
        return self.correction_diagnostics.is_absolute

    def calibrate_signal(
        self, signal: np.ndarray, *, clip_relative: bool = True
    ) -> np.ndarray:
        return self.correction_diagnostics.apply_calibration(
            signal, clip_relative=clip_relative
        )

    @property
    def transmission_provenance(self) -> dict:
        """Where the merged ``transmission`` array came from, as plain data.

        The merged trace is the display trace: with automatic noise correction
        on, it is the Hampel-filtered, adaptive local-quadratic smoothed signal;
        otherwise the raw samples, median-merged at repeated X. Either way
        ``raw_signal`` and every acquisition branch keep the unsmoothed samples.
        A fit that consumes ``transmission`` inherits exactly this record.
        """
        correction = self.correction_diagnostics
        denoised = bool(correction.denoise_enabled)
        return dict(
            source=TRACE_SOURCE_DENOISED if denoised else TRACE_SOURCE_RAW,
            denoise_enabled=denoised,
            filter=("4.5-MAD Hampel, then adaptive x-aware local quadratic regression"
                    if denoised else None),
            smoothing_window_max=int(correction.smoothing_window) if denoised else 1,
            smoothing_windows=[int(w) for w in correction.smoothing_windows] if denoised else [],
            hampel_replacements=int(correction.hampel_replacements) if denoised else 0,
            branches_median_merged=bool(self.import_diagnostics.sweep_reversal_count),
            calibration_mode=correction.calibration_mode,
            calibration_source=correction.calibration_source,
            raw_samples_preserved=True,
            raw_branch_count=len(self.sweep_branches),
        )

    @property
    def diagnostics(self) -> CSVImportDiagnostics:
        return self.import_diagnostics

    @property
    def correction(self) -> CorrectionDiagnostics:
        return self.correction_diagnostics

    def transformed_detuning(
        self,
        *,
        scale: float = 1.0,
        shift: float = 0.0,
        reverse: bool = False,
        pivot: float | None = None,
    ) -> np.ndarray:
        return transform_x(
            self.detuning,
            scale=scale,
            shift=shift,
            reverse=reverse,
            pivot=pivot,
        )


def load_experimental_csv(
    data: bytes | bytearray | memoryview,
    *,
    denoise: bool = True,
    calibration_mode: str = CALIBRATION_RELATIVE_EXTREMA,
    dark_signal: float | None = None,
    reference_signal: float | None = None,
    gain: float | None = None,
    offset: float | None = None,
) -> ExperimentalCSV:
    """Parse and correct an oscilloscope CSV supplied as bytes.

    Text is decoded as BOM-marked UTF-16, UTF-8, or CP949, with a byte-preserving
    fallback so unsupported metadata in ignored columns cannot reject valid A/B
    data. Only columns A and B are inspected. Blank, textual, NaN, and infinite
    rows are counted and ignored. Sweep reversals and acquisition-order branches
    are recorded before the compatibility trace sorts A and median-merges equal
    values.

    Denoising uses a 4.5-MAD Hampel filter followed by adaptive, x-aware local
    quadratic regression. Large gaps split the trace before correction. The
    default extrema map produces relative normalized transmission in [0, 1].
    Absolute transmission requires either dark/reference levels or an explicit
    detector ``signal = offset + gain * transmission`` calibration.
    """

    return _load_measured_pairs(
        data, denoise=denoise, calibration_mode=calibration_mode,
        dark_signal=dark_signal, reference_signal=reference_signal, gain=gain, offset=offset,
        min_unique_points=MIN_UNIQUE_POINTS,
    )


def _load_measured_pairs(data, *, denoise, calibration_mode, dark_signal, reference_signal,
                         gain, offset, min_unique_points, sparse_manual_overlay=False):
    raw_bytes = _coerce_bytes(data)
    text, encoding = decode_csv_text(raw_bytes, ExperimentalCSVError)
    source_x, source_y, counts = _parse_first_two_columns(text)
    branch_slices, direction_labels, reversal_count = sweep_structure(source_x)
    detuning, raw_signal = _sort_and_merge(source_x, source_y)
    if detuning.size < min_unique_points:
        raise ExperimentalCSVError(
            f"CSV must contain at least {min_unique_points} unique finite "
            f"detuning values; found {detuning.size}."
        )

    denoise = denoise and detuning.size >= MIN_UNIQUE_POINTS
    if sparse_manual_overlay and detuning.size < MIN_UNIQUE_POINTS:
        # Historical desktop manual overlays use the extrema of every sample,
        # without estimating a noise band or inferring gaps from 2–4 points.
        spacing = np.diff(detuning)
        segments = [slice(0, len(detuning))]
        typical_spacing, largest_gap, gap_threshold = float(np.median(spacing)), float(np.max(spacing)), math.inf
        denoised_signal, noise_sigma, replacements, windows = raw_signal, 0., 0, ()
    else:
        segments, typical_spacing, largest_gap, gap_threshold = _find_segments(detuning)
        denoised_signal, noise_sigma, replacements, windows = _denoise_signal(
            detuning, raw_signal, segments, enabled=bool(denoise)
        )
    transmission, correction = _calibrate_transmission(
        denoised_signal,
        denoise_enabled=bool(denoise),
        noise_sigma=noise_sigma,
        hampel_replacements=replacements,
        smoothing_windows=windows,
        calibration_mode=calibration_mode,
        dark_signal=dark_signal,
        reference_signal=reference_signal,
        gain=gain,
        offset=offset,
    )
    sweep_branches = tuple(
        SweepBranch(
            direction=_direction_name(int(direction_labels[part.start])),
            detuning=_readonly(source_x[part]),
            raw_signal=_readonly(source_y[part]),
            transmission=_readonly(
                correction.apply_calibration(source_y[part])
            ),
            start_index=int(part.start),
            stop_index=int(part.stop),
        )
        for part in branch_slices
    )
    forward_count = int(np.count_nonzero(direction_labels > 0))
    reverse_count = int(np.count_nonzero(direction_labels < 0))
    stationary_count = int(np.count_nonzero(direction_labels == 0))
    directional_warning = None
    if reversal_count:
        directional_warning = (
            f"Detected {reversal_count} sweep-direction reversal(s) before "
            "sorting. The compatibility trace sorts and median-merges forward "
            "and reverse samples, so it cannot retain hysteresis; the original "
            "branches remain available in sweep_branches."
        )
    imported = CSVImportDiagnostics(
        encoding=encoding,
        file_size_bytes=len(raw_bytes),
        total_rows=counts["total"],
        valid_rows=counts["valid"],
        blank_rows=counts["blank"],
        nonnumeric_rows=counts["nonnumeric"],
        nonfinite_rows=counts["nonfinite"],
        extra_column_rows=counts["extra"],
        unique_points=int(detuning.size),
        duplicate_rows_merged=int(source_x.size - detuning.size),
        segment_count=len(segments),
        typical_x_spacing=typical_spacing,
        largest_x_gap=largest_gap,
        gap_threshold=gap_threshold,
        sweep_reversal_count=reversal_count,
        forward_sample_count=forward_count,
        reverse_sample_count=reverse_count,
        stationary_sample_count=stationary_count,
        sweep_branch_count=len(sweep_branches),
        directional_merge_warning=directional_warning,
    )
    return ExperimentalCSV(
        detuning=_readonly(detuning),
        raw_signal=_readonly(raw_signal),
        denoised_signal=_readonly(denoised_signal),
        transmission=_readonly(transmission),
        import_diagnostics=imported,
        correction_diagnostics=correction,
        sweep_branches=sweep_branches,
        gap_starts=tuple(part.start for part in segments[1:]),
    )


def fit_input_signal(trace: ExperimentalCSV, fit_input: str = DEFAULT_FIT_INPUT):
    """The merged signal a fit consumes and its provenance (DAG R07b).

    ``"display"`` returns ``trace.transmission`` and
    ``trace.transmission_provenance`` unchanged: what the display toggle made.
    ``"raw"`` maps the median-merged ``raw_signal`` and ``"raw_denoised"`` maps
    the same raw samples after the import's Hampel and local-quadratic filter,
    applied here for the fit whatever the display toggle says. Both use the
    trace's own calibration without clipping, so an absolute trace keeps its
    dark/reference or gain/offset map and a relative trace differs from it
    only by the positive affine that the fitted detector map absorbs. The raw
    samples and acquisition branches are not modified.
    """
    if fit_input not in FIT_INPUTS:
        raise ValueError(f"Unknown fit input {fit_input!r}; choose one of {', '.join(FIT_INPUTS)}.")
    if fit_input == FIT_INPUT_DISPLAY:
        return trace.transmission, trace.transmission_provenance
    correction = trace.correction_diagnostics
    signal = np.asarray(trace.raw_signal, dtype=float)
    windows, replacements = [], 0
    if fit_input == FIT_INPUT_RAW_DENOISED:
        if signal.size < MIN_UNIQUE_POINTS:
            raise ValueError(f"Fit preprocessing needs at least {MIN_UNIQUE_POINTS} unique points.")
        bounds = (0, *trace.gap_starts, signal.size)
        segments = [slice(start, stop) for start, stop in zip(bounds[:-1], bounds[1:])]
        signal, _sigma, replacements, windows = _denoise_signal(
            trace.detuning, signal, segments, enabled=True)
    values = _readonly(correction.apply_calibration(signal, clip_relative=False))
    denoised = fit_input == FIT_INPUT_RAW_DENOISED
    provenance = dict(
        source=FIT_SOURCE_DENOISED if denoised else FIT_SOURCE_RAW,
        fit_input=fit_input,
        display_independent=True,
        denoise_enabled=denoised,
        filter=("4.5-MAD Hampel, then adaptive x-aware local quadratic regression"
                if denoised else None),
        smoothing_window_max=max(windows, default=1),
        smoothing_windows=[int(w) for w in windows],
        hampel_replacements=int(replacements),
        branches_median_merged=bool(trace.import_diagnostics.sweep_reversal_count),
        calibration_mode=correction.calibration_mode,
        calibration_source=correction.calibration_source,
        clipped=False,
        display_denoise_enabled=bool(correction.denoise_enabled),
        raw_samples_preserved=True,
        raw_branch_count=len(trace.sweep_branches),
    )
    return values, provenance


def fit_input_caption(provenance) -> str:
    """One sentence naming the signal a fit consumes, for the fit panels."""
    if provenance.get("source") == FIT_SOURCE_RAW:
        return ("Fit input: the raw samples, median-merged at repeated X, chosen for the fit; "
                "display smoothing is not used.")
    if provenance.get("source") == FIT_SOURCE_DENOISED:
        return (f"Fit input: the raw samples with fit preprocessing (local window up to "
                f"{provenance['smoothing_window_max']} samples, {provenance['hampel_replacements']} "
                "outliers replaced), independent of display smoothing.")
    if provenance.get("source") == RAW_BRANCH_SOURCE:
        return "Fit input: raw samples of one acquisition branch; display smoothing is not used."
    if provenance.get("source") == TRACE_SOURCE_DENOISED:
        return (f"Fit input: the noise-corrected display trace (local window up to "
                f"{provenance['smoothing_window_max']} samples, {provenance['hampel_replacements']} "
                "outliers replaced). Raw samples are kept unchanged.")
    return "Fit input: the raw samples, median-merged at repeated X. Raw samples are kept unchanged."


def transform_x(
    x: np.ndarray,
    *,
    scale: float = 1.0,
    shift: float = 0.0,
    reverse: bool = False,
    pivot: float | None = None,
) -> np.ndarray:
    """Apply ``pivot + sign*scale*(x-pivot) + shift`` to an x axis."""

    values = np.asarray(x, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("x must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("x must contain only finite values.")
    scale = float(scale)
    shift = float(shift)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a finite positive number.")
    if not np.isfinite(shift):
        raise ValueError("shift must be finite.")
    if pivot is None:
        pivot_value = (
            0.5 * float(np.min(values)) + 0.5 * float(np.max(values))
        )
    else:
        pivot_value = float(pivot)
        if not np.isfinite(pivot_value):
            raise ValueError("pivot must be finite.")
    signed_scale = -scale if reverse else scale
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = pivot_value + signed_scale * (values - pivot_value) + shift
    if not np.all(np.isfinite(transformed)):
        raise ValueError("transformed x values must remain finite.")
    return transformed


def _coerce_bytes(data: bytes | bytearray | memoryview) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("CSV input must be bytes.")
    result = bytes(data)
    if len(result) > MAX_FILE_BYTES:
        raise ExperimentalCSVError(
            f"CSV is larger than the {MAX_FILE_BYTES // (1024 * 1024)} MiB "
            "import limit."
        )
    return result


def _parse_first_two_columns(
    text: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    xs: list[float] = []
    ys: list[float] = []
    counts = {
        "total": 0,
        "valid": 0,
        "blank": 0,
        "nonnumeric": 0,
        "nonfinite": 0,
        "extra": 0,
    }
    try:
        reader = csv.reader(io.StringIO(text, newline=""))
        for row in reader:
            counts["total"] += 1
            if counts["total"] > MAX_CSV_ROWS:
                raise ExperimentalCSVError(
                    f"CSV exceeds the {MAX_CSV_ROWS:,}-row import limit."
                )
            if len(row) > 2:
                counts["extra"] += 1
            if not row or all(not cell.strip() for cell in row):
                counts["blank"] += 1
                continue
            if len(row) < 2:
                counts["nonnumeric"] += 1
                continue
            a, b = row[0].strip(), row[1].strip()
            if not a or not b:
                counts["blank"] += 1
                continue
            try:
                x_value = float(a)
                y_value = float(b)
            except ValueError:
                counts["nonnumeric"] += 1
                continue
            if not np.isfinite(x_value) or not np.isfinite(y_value):
                counts["nonfinite"] += 1
                continue
            xs.append(x_value)
            ys.append(y_value)
            counts["valid"] += 1
    except csv.Error as exc:
        raise ExperimentalCSVError(f"Malformed CSV: {exc}") from exc
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), counts


def _direction_name(direction: int) -> str:
    if direction > 0:
        return "forward"
    if direction < 0:
        return "reverse"
    return "stationary"


def _sort_and_merge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return sort_and_median_duplicates(x, y)


def _find_segments(
    x: np.ndarray,
) -> tuple[list[slice], float, float, float]:
    spacing = np.diff(x)
    typical = float(np.median(spacing))
    largest = float(np.max(spacing))
    q1, q3 = np.quantile(spacing, (0.25, 0.75))
    iqr = float(q3 - q1)
    threshold = float(max(8.0 * typical, q3 + 6.0 * iqr))
    candidates = np.flatnonzero(spacing > threshold)
    # Rounded coordinates can change cadence within one continuous scan.
    # Reject a candidate if three consecutive steps on one side match it.
    regular = np.zeros(candidates.size, dtype=bool)
    offsets = np.arange(1, 4)
    for direction in (-1, 1):
        neighbors = candidates[:, None] + direction * offsets
        valid = (neighbors[:, -1] >= 0) & (neighbors[:, -1] < spacing.size)
        regular[valid] |= np.all(np.isclose(
            spacing[neighbors[valid]], spacing[candidates[valid], None], rtol=0.2, atol=0.0,
        ), axis=1)
    boundaries = candidates[~regular] + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [x.size]))
    return (
        [slice(int(start), int(stop)) for start, stop in zip(starts, stops)],
        typical,
        largest,
        threshold,
    )


def _denoise_signal(
    x: np.ndarray,
    y: np.ndarray,
    segments: list[slice],
    *,
    enabled: bool,
) -> tuple[np.ndarray, float, int, tuple[int, ...]]:
    segment_noise = [_estimate_noise(y[part]) for part in segments]
    segment_sizes = np.asarray([part.stop - part.start for part in segments])
    noise_sigma = float(
        np.average(np.asarray(segment_noise), weights=segment_sizes)
    )
    if not enabled:
        return y.copy(), noise_sigma, 0, tuple(1 for _ in segments)

    result = y.copy()
    replacements = 0
    windows: list[int] = []
    for part, segment_sigma in zip(segments, segment_noise):
        segment_y, replaced = _hampel_filter(result[part])
        replacements += replaced
        smoothed, window = _adaptive_local_quadratic(
            x[part], segment_y, noise_hint=segment_sigma
        )
        result[part] = smoothed
        windows.append(window)
    return result, noise_sigma, replacements, tuple(windows)


def _estimate_noise(y: np.ndarray) -> float:
    if y.size >= 5:
        differences = np.diff(y, n=2)
        divisor = np.sqrt(6.0)
    elif y.size >= 2:
        differences = np.diff(y)
        divisor = np.sqrt(2.0)
    else:
        return 0.0
    centered = differences - np.median(differences)
    return float(1.4826 * np.median(np.abs(centered)) / divisor)


def _hampel_filter(y: np.ndarray, half_window: int = 5) -> tuple[np.ndarray, int]:
    if y.size < 5:
        return y.copy(), 0
    half_window = min(half_window, max(2, (y.size - 1) // 2))
    width = 2 * half_window + 1
    padded = np.pad(y, (half_window, half_window), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    local_median = np.median(windows, axis=1)
    local_mad = np.median(np.abs(windows - local_median[:, None]), axis=1)
    local_sigma = 1.4826 * local_mad
    signal_scale = max(
        float(np.max(np.abs(y))), float(np.ptp(y)), np.finfo(float).tiny
    )
    sigma_floor = max(
        0.2 * _estimate_noise(y), 32.0 * np.finfo(float).eps * signal_scale
    )
    threshold = HAMPEL_THRESHOLD_MAD * np.maximum(local_sigma, sigma_floor)
    candidate_mask = np.abs(y - local_median) > threshold
    if not np.any(candidate_mask):
        return y.copy(), 0

    # Be deliberately conservative around narrow spectral lines. Preserve a
    # multi-sample candidate run when its depth/height is resolved well above
    # both the measured noise and the full-trace scale. Weak adjacent candidates
    # are still corrected because quantized scope noise often arrives in pairs.
    mask = candidate_mask.copy()
    candidate_indices = np.flatnonzero(candidate_mask)
    candidate_runs = np.split(
        candidate_indices,
        np.flatnonzero(np.diff(candidate_indices) > 1) + 1,
    )
    feature_threshold = max(
        8.0 * _estimate_noise(y),
        0.05 * float(np.ptp(y)),
        sigma_floor,
    )
    deviations = np.abs(y - local_median)
    singleton_feature_threshold = max(
        8.0 * _estimate_noise(y),
        0.50 * float(np.ptp(y)),
        sigma_floor,
    )
    for run in candidate_runs:
        run_deviation = float(np.max(deviations[run]))
        is_resolved_run = run.size > 1 and run_deviation >= feature_threshold
        is_span_defining_singleton = (
            run.size == 1 and run_deviation >= singleton_feature_threshold
        )
        if is_resolved_run or is_span_defining_singleton:
            mask[run] = False
    if not np.any(mask):
        return y.copy(), 0

    result = y.copy()
    result[mask] = local_median[mask]

    # A single sampled Lamb dip can be mathematically indistinguishable from an
    # impulse.  If filtering would erase essentially all measured contrast,
    # preserve it and let the low-contrast diagnostic guide the user instead.
    original_span = float(np.ptp(y))
    filtered_span = float(np.ptp(result))
    span_tolerance = 64.0 * np.finfo(float).eps * signal_scale
    if (
        original_span > span_tolerance
        and filtered_span < 0.10 * original_span
    ):
        return y.copy(), 0
    return result, int(np.count_nonzero(mask))


def _adaptive_local_quadratic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    noise_hint: float = 0.0,
) -> tuple[np.ndarray, int]:
    if y.size < 5:
        return y.copy(), 1
    # Hampel replacement can make quantized scope plateaus locally noiseless.
    # Keep the pre-Hampel estimate so quantization noise still receives a light,
    # feature-preserving smoothing pass.
    noise = max(_estimate_noise(y), float(noise_hint))
    low, high = np.quantile(y, (0.05, 0.95))
    dynamic_range = max(
        float(high - low), float(np.ptp(y)), np.finfo(float).tiny
    )
    ratio = noise / dynamic_range
    scale = max(
        float(np.max(np.abs(y))), dynamic_range, np.finfo(float).tiny
    )
    if noise <= 32.0 * np.finfo(float).eps * scale or ratio < 2e-5:
        return y.copy(), 1
    half_width = int(np.clip(np.ceil(2.0 + 60.0 * ratio), 2, 12))
    largest_odd_window = y.size if y.size % 2 else y.size - 1
    window = min(2 * half_width + 1, largest_odd_window)
    if window < 5:
        return y.copy(), 1
    return _local_quadratic(x, y, window), int(window)


def _local_quadratic(
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    *,
    batch_size: int = 20_000,
) -> np.ndarray:
    """Unweighted local quadratic regression using actual x coordinates."""

    n_points = x.size
    starts = np.clip(
        np.arange(n_points, dtype=np.int64) - window // 2,
        0,
        n_points - window,
    )
    offsets = np.arange(window, dtype=np.int64)
    result = np.empty_like(y)
    for batch_start in range(0, n_points, batch_size):
        batch_stop = min(batch_start + batch_size, n_points)
        centers = np.arange(batch_start, batch_stop, dtype=np.int64)
        indices = starts[centers, None] + offsets[None, :]
        local_x = x[indices] - x[centers, None]
        radius = np.max(np.abs(local_x), axis=1)
        scaled_x = local_x / radius[:, None]
        local_y = y[indices]

        s0 = np.full(centers.size, float(window))
        s1 = np.sum(scaled_x, axis=1)
        s2 = np.sum(scaled_x**2, axis=1)
        s3 = np.sum(scaled_x**3, axis=1)
        s4 = np.sum(scaled_x**4, axis=1)
        b0 = np.sum(local_y, axis=1)
        b1 = np.sum(local_y * scaled_x, axis=1)
        b2 = np.sum(local_y * scaled_x**2, axis=1)

        normal = np.empty((centers.size, 3, 3), dtype=float)
        normal[:, 0, :] = np.column_stack((s0, s1, s2))
        normal[:, 1, :] = np.column_stack((s1, s2, s3))
        normal[:, 2, :] = np.column_stack((s2, s3, s4))
        rhs = np.column_stack((b0, b1, b2))
        try:
            coefficients = np.linalg.solve(normal, rhs[..., None])[..., 0]
            fitted = coefficients[:, 0]
            # Quadratic edge ringing can invent a new voltage floor/ceiling
            # around a very narrow resonance. Keep every fitted point within
            # the actual signal range of its local window.
            result[centers] = np.clip(
                fitted,
                np.min(local_y, axis=1),
                np.max(local_y, axis=1),
            )
        except np.linalg.LinAlgError:
            for output_index, t_values, signal_values in zip(
                centers, scaled_x, local_y
            ):
                design = np.column_stack(
                    (np.ones(t_values.size), t_values, t_values**2)
                )
                fitted = np.linalg.lstsq(
                    design, signal_values, rcond=None
                )[0][0]
                result[output_index] = np.clip(
                    fitted,
                    np.min(signal_values),
                    np.max(signal_values),
                )
    return result


def _calibrate_transmission(
    signal: np.ndarray,
    *,
    denoise_enabled: bool,
    noise_sigma: float,
    hampel_replacements: int,
    smoothing_windows: tuple[int, ...],
    calibration_mode: str,
    dark_signal: float | None,
    reference_signal: float | None,
    gain: float | None,
    offset: float | None,
) -> tuple[np.ndarray, CorrectionDiagnostics]:
    aliases = {
        "relative": CALIBRATION_RELATIVE_EXTREMA,
        "dark_reference": CALIBRATION_ABSOLUTE_DARK_REFERENCE,
        "gain_offset": CALIBRATION_ABSOLUTE_GAIN_OFFSET,
    }
    mode = aliases.get(str(calibration_mode), str(calibration_mode))
    supported = {
        CALIBRATION_RELATIVE_EXTREMA,
        CALIBRATION_ABSOLUTE_DARK_REFERENCE,
        CALIBRATION_ABSOLUTE_GAIN_OFFSET,
    }
    if mode not in supported:
        raise ExperimentalCSVError(
            f"Unknown transmission calibration mode {calibration_mode!r}."
        )

    supplied_dark_reference = dark_signal is not None or reference_signal is not None
    supplied_gain_offset = gain is not None or offset is not None
    if mode == CALIBRATION_RELATIVE_EXTREMA:
        if supplied_dark_reference or supplied_gain_offset:
            raise ExperimentalCSVError(
                "Absolute calibration values require an absolute calibration mode."
            )
        return _normalize_transmission(
            signal,
            denoise_enabled=denoise_enabled,
            noise_sigma=noise_sigma,
            hampel_replacements=hampel_replacements,
            smoothing_windows=smoothing_windows,
        )

    if mode == CALIBRATION_ABSOLUTE_DARK_REFERENCE:
        if dark_signal is None or reference_signal is None:
            raise ExperimentalCSVError(
                "Absolute dark/reference calibration requires both dark_signal "
                "and reference_signal."
            )
        if supplied_gain_offset:
            raise ExperimentalCSVError(
                "Choose either dark/reference or gain/offset calibration, not both."
            )
        calibration_offset = _finite_calibration_value("dark_signal", dark_signal)
        reference = _finite_calibration_value(
            "reference_signal", reference_signal
        )
        calibration_gain = reference - calibration_offset
        calibration_source = "dark/reference levels"
    else:
        if gain is None or offset is None:
            raise ExperimentalCSVError(
                "Absolute gain/offset calibration requires both gain and offset."
            )
        if supplied_dark_reference:
            raise ExperimentalCSVError(
                "Choose either dark/reference or gain/offset calibration, not both."
            )
        calibration_gain = _finite_calibration_value("gain", gain)
        calibration_offset = _finite_calibration_value("offset", offset)
        calibration_source = "explicit gain/offset"

    calibration_scale = max(
        abs(calibration_offset),
        abs(calibration_offset + calibration_gain),
        1.0,
    )
    tolerance = 64.0 * np.finfo(float).eps * calibration_scale
    if abs(calibration_gain) <= tolerance:
        raise ExperimentalCSVError(
            "Absolute transmission calibration gain must be finite and non-zero."
        )

    transmission = (
        np.asarray(signal, dtype=float) - calibration_offset
    ) / calibration_gain
    out_of_range = int(
        np.count_nonzero((transmission < 0.0) | (transmission > 1.0))
    )
    contrast_to_noise = (
        float(abs(calibration_gain) / noise_sigma)
        if noise_sigma > tolerance
        else float("inf")
    )
    relative_contrast = float(
        abs(calibration_gain)
        / max(
            abs(float(np.median(signal))),
            abs(calibration_gain),
            np.finfo(float).tiny,
        )
    )
    low_contrast = contrast_to_noise < 8.0
    warnings = []
    if low_contrast:
        warnings.append(
            "Low detector contrast relative to noise; inspect the calibrated "
            "trace before fitting."
        )
    if out_of_range:
        warnings.append(
            f"Absolute calibration leaves {out_of_range} sample(s) outside "
            "physical transmission 0-1; values were preserved rather than clipped."
        )
    diagnostics = CorrectionDiagnostics(
        denoise_enabled=denoise_enabled,
        noise_sigma=float(noise_sigma),
        hampel_replacements=int(hampel_replacements),
        smoothing_windows=smoothing_windows,
        floor=float(calibration_offset),
        ceiling=float(calibration_offset + calibration_gain),
        contrast=float(calibration_gain),
        contrast_to_noise=contrast_to_noise,
        relative_contrast=relative_contrast,
        floor_support=0,
        ceiling_support=0,
        sparse_extrema=False,
        low_contrast=bool(low_contrast),
        warning=" ".join(warnings) or None,
        calibration_mode=mode,
        calibration_source=calibration_source,
        transmission_label=ABSOLUTE_TRANSMISSION_LABEL,
        calibration_gain=float(calibration_gain),
        calibration_offset=float(calibration_offset),
        out_of_range_samples=out_of_range,
    )
    return transmission, diagnostics


def _finite_calibration_value(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ExperimentalCSVError(f"{name} must be finite.")
    return result


def _normalize_transmission(
    signal: np.ndarray,
    *,
    denoise_enabled: bool,
    noise_sigma: float,
    hampel_replacements: int,
    smoothing_windows: tuple[int, ...],
) -> tuple[np.ndarray, CorrectionDiagnostics]:
    magnitude = max(float(np.max(np.abs(signal))), np.finfo(float).tiny)
    tolerance = 64.0 * np.finfo(float).eps * magnitude
    minimum = float(np.min(signal))
    maximum = float(np.max(signal))
    full_span = maximum - minimum
    if not np.isfinite(full_span) or full_span <= tolerance:
        raise ExperimentalCSVError(
            "Detector signal has no usable floor-to-ceiling contrast; "
            "check the CSV columns or acquire a wider scan."
        )

    # Estimate plateaus from neighbourhoods of the extrema instead of fixed
    # population quantiles.  A fixed 5th/95th-percentile calibration loses a
    # legitimate Lamb dip when it occupies only a few samples.  The noise-aware
    # band remains robust after Hampel/smoothing while retaining such features.
    extrema_band = min(
        max(2.0 * float(noise_sigma), 0.02 * full_span, tolerance),
        0.25 * full_span,
    )
    floor_values = signal[signal <= minimum + extrema_band]
    ceiling_values = signal[signal >= maximum - extrema_band]
    floor = float(np.median(floor_values))
    ceiling = float(np.median(ceiling_values))
    contrast = ceiling - floor
    if not np.isfinite(contrast) or contrast <= tolerance:
        raise ExperimentalCSVError(
            "Detector signal has no usable floor-to-ceiling contrast; "
            "check the CSV columns or acquire a wider scan."
        )

    unbounded = (signal - floor) / contrast
    out_of_range = int(np.count_nonzero((unbounded < 0.0) | (unbounded > 1.0)))
    normalized = np.clip(unbounded, 0.0, 1.0)
    if noise_sigma > tolerance:
        contrast_to_noise = float(contrast / noise_sigma)
    else:
        contrast_to_noise = float("inf")
    relative_contrast = float(
        contrast
        / max(abs(float(np.median(signal))), contrast, np.finfo(float).tiny)
    )
    floor_support = int(floor_values.size)
    ceiling_support = int(ceiling_values.size)
    minimum_support = max(3, int(np.ceil(0.005 * signal.size)))
    sparse_extrema = (
        floor_support < minimum_support or ceiling_support < minimum_support
    )
    low_contrast = contrast_to_noise < 8.0 or relative_contrast < 1e-4
    warnings = []
    if low_contrast:
        warnings.append(
            "Low detector contrast: relative extrema normalization may amplify "
            "noise; verify the relative floor and ceiling before fitting."
        )
    if sparse_extrema:
        warnings.append(
            "Sparse calibration level: the estimated floor/ceiling is supported "
            f"by only {floor_support}/{ceiling_support} samples; inspect the "
            "unfiltered trace for an under-resolved line or remaining impulse."
        )
    warning = " ".join(warnings) or None
    diagnostics = CorrectionDiagnostics(
        denoise_enabled=denoise_enabled,
        noise_sigma=float(noise_sigma),
        hampel_replacements=int(hampel_replacements),
        smoothing_windows=smoothing_windows,
        floor=floor,
        ceiling=ceiling,
        contrast=float(contrast),
        contrast_to_noise=contrast_to_noise,
        relative_contrast=relative_contrast,
        floor_support=floor_support,
        ceiling_support=ceiling_support,
        sparse_extrema=bool(sparse_extrema),
        low_contrast=bool(low_contrast),
        warning=warning,
        calibration_mode=CALIBRATION_RELATIVE_EXTREMA,
        calibration_source="trace extrema (relative only)",
        transmission_label=RELATIVE_TRANSMISSION_LABEL,
        calibration_gain=float(contrast),
        calibration_offset=float(floor),
        out_of_range_samples=out_of_range,
    )
    return normalized, diagnostics


# Freezes the freshly computed float arrays in place rather than copying them.
_readonly = partial(readonly_float_array, copy=False)


__all__ = [
    "ABSOLUTE_TRANSMISSION_LABEL",
    "CALIBRATION_ABSOLUTE_DARK_REFERENCE",
    "CALIBRATION_ABSOLUTE_GAIN_OFFSET",
    "CALIBRATION_RELATIVE_EXTREMA",
    "CSVImportDiagnostics",
    "CorrectionDiagnostics",
    "ExperimentalCSV",
    "ExperimentalCSVError",
    "HAMPEL_THRESHOLD_MAD",
    "MAX_CSV_ROWS",
    "MAX_FILE_BYTES",
    "MIN_UNIQUE_POINTS",
    "RELATIVE_TRANSMISSION_LABEL",
    "SweepBranch",
    "load_experimental_csv",
    "transform_x",
]
