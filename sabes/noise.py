"""EOM-sideband noise at the balanced detector.

The source/etalon chain determines how much power is present in every optical
frequency mode. This module applies an effective relative-intensity-noise PSD
(RIN) to the unwanted EOM modes.

For each post-etalon mode the small-signal field convention is
``E_n(t) = sqrt(P_n) [1 + epsilon_n(t)/2] exp(-i omega_n t)`` with
``PSD(epsilon_n) = RIN``.  Thus ``epsilon`` is the fractional-power fluctuation
and its field-amplitude fluctuation is one half as large.

This is not an atomic or microscopic EOM model. The wanted -1
sideband is the seeded twin-beam input; every other mode is treated as unpaired
light in the probe detector.  Its Poisson shot noise and a positive classical
``I^2 RIN`` term enter the balanced difference channel.
"""
from dataclasses import dataclass, replace
from typing import Tuple

import math

from gabes import constants, decibel, detection, electro_optic, optical_amplifier
from gabes.spectrum_analyzer import current_psd_to_loaded_power_psd, watts_to_dbm

from .amplifier_stage import ase_state


ELEMENTARY_CHARGE_C = constants.ELEMENTARY_CHARGE   # kept for importers
_MATCH_TOLERANCE_HZ = 1.0


def _db_to_linear(value_db):
    return decibel.from_db(float(value_db))


def _linear_to_db(value):
    return decibel.power_db(max(float(value), 1.0e-300))


@dataclass(frozen=True)
class EOMModeNoise:
    """One unwanted EOM mode's detector-plane noise contribution."""
    order: int
    label: str
    offset_hz: float
    cell_power_w: float
    detector_power_w: float
    photocurrent_a: float
    shot_psd_a2_per_hz: float
    classical_rin_psd_a2_per_hz: float

    @property
    def thermal_like_psd_a2_per_hz(self):
        """Compatibility alias for :attr:`classical_rin_psd_a2_per_hz`."""
        return self.classical_rin_psd_a2_per_hz

    @property
    def fano_factor(self):
        """Mode noise divided by its Poisson shot-noise PSD."""
        if self.shot_psd_a2_per_hz <= 0.0:
            return 1.0
        return 1.0 + self.classical_rin_psd_a2_per_hz / self.shot_psd_a2_per_hz


@dataclass(frozen=True)
class EOMNoiseBudget:
    """Balanced-detector noise terms for unwanted post-etalon EOM modes.

    The normalization is the same-condition SQL: shot noise from the desired
    twins plus the unpaired unwanted light.  For a sub-SQL baseline ``R0``,

        R = (R0 S_twin + S_unwanted + S_RIN)
            / (S_twin + S_unwanted)

    Unwanted-mode shot noise moves a sub-SQL result toward one. Positive RIN
    raises it further. This is the shared readout law read against a reference
    that already holds the unwanted shot noise (``detection.referenced_ratio``).
    """
    modes: Tuple[EOMModeNoise, ...]
    desired_twin_detector_power_w: float
    unwanted_detector_power_w: float
    rin_db_per_hz: float
    rin_per_hz: float
    analysis_bandwidth_hz: float
    twin_shot_psd_a2_per_hz: float
    unwanted_shot_psd_a2_per_hz: float
    classical_rin_psd_a2_per_hz: float

    @property
    def thermal_like_psd_a2_per_hz(self):
        """Compatibility alias for :attr:`classical_rin_psd_a2_per_hz`."""
        return self.classical_rin_psd_a2_per_hz

    @property
    def sql_psd_a2_per_hz(self):
        return self.twin_shot_psd_a2_per_hz + self.unwanted_shot_psd_a2_per_hz

    @property
    def fractional_intensity_rms(self):
        """Declared unwanted-mode fractional-power RMS over analysis bandwidth."""
        return math.sqrt(self.rin_per_hz * self.analysis_bandwidth_hz)

    @property
    def fractional_field_amplitude_rms(self):
        """Small-signal field-amplitude RMS (half the fractional-power RMS)."""
        return 0.5 * self.fractional_intensity_rms

    @property
    def classical_rin_excess_sql(self):
        sql = self.sql_psd_a2_per_hz
        return self.classical_rin_psd_a2_per_hz / sql if sql > 0.0 else 0.0

    @property
    def thermal_like_excess_sql(self):
        """Compatibility alias for :attr:`classical_rin_excess_sql`."""
        return self.classical_rin_excess_sql

    def shot_noise_only_linear(self, baseline_db):
        """Poissonian unwanted-light penalty, normalized to same-condition SQL."""
        baseline = _db_to_linear(baseline_db)
        if self.sql_psd_a2_per_hz <= 0.0:
            return baseline
        return detection.referenced_ratio(
            baseline, self.twin_shot_psd_a2_per_hz,
            in_reference_psd=self.unwanted_shot_psd_a2_per_hz)

    def rin_loaded_linear(self, baseline_db):
        """Shot-noise-only result plus classical EOM RIN excess."""
        if self.sql_psd_a2_per_hz <= 0.0:
            return _db_to_linear(baseline_db)
        return detection.referenced_ratio(
            _db_to_linear(baseline_db), self.twin_shot_psd_a2_per_hz,
            in_reference_psd=self.unwanted_shot_psd_a2_per_hz,
            outside_psd=self.classical_rin_psd_a2_per_hz)

    def shot_noise_only_db(self, baseline_db):
        return _linear_to_db(self.shot_noise_only_linear(baseline_db))

    def rin_loaded_db(self, baseline_db):
        return _linear_to_db(self.rin_loaded_linear(baseline_db))

    def rin_penalty_db(self, baseline_db):
        """Positive degradation relative to a sub-SQL baseline.

        Above SQL the same-condition normalization can move a ratio downward
        even though both unwanted shot noise and the classical RIN PSD
        are positive.  Calling that normalized shift a ``penalty`` would be
        misleading, so this convenience method is intentionally sub-SQL-only.
        """
        if float(baseline_db) > 0.0:
            raise ValueError("rin_penalty_db is defined only for sub-SQL baselines")
        return self.rin_loaded_db(baseline_db) - float(baseline_db)

    # Compatibility names retained for saved notebooks and downstream callers.
    def coherent_mixture_linear(self, baseline_db):
        return self.shot_noise_only_linear(baseline_db)

    def loaded_linear(self, baseline_db):
        return self.rin_loaded_linear(baseline_db)

    def coherent_mixture_db(self, baseline_db):
        return self.shot_noise_only_db(baseline_db)

    def loaded_db(self, baseline_db):
        return self.rin_loaded_db(baseline_db)

    def penalty_db(self, baseline_db):
        return self.rin_penalty_db(baseline_db)


def build_eom_noise_budget(chain, gains, optics_transmission,
                           responsivity_a_per_w, rin_db_per_hz,
                           analysis_bandwidth_hz, *, probe_transmission=None,
                           conjugate_transmission=None):
    """Build an independent-mode EOM noise budget at the photodiodes.

    One effective RIN is applied independently to each unwanted mode. The
    reduced atomic solver has no transfer law for those modes, so their powers
    pass through the probe arm without gain or a conjugate partner.
    """
    transmission = float(optics_transmission)
    probe_transmission = (transmission if probe_transmission is None else
                          float(probe_transmission))
    conjugate_transmission = (
        transmission if conjugate_transmission is None else
        float(conjugate_transmission))
    responsivity = float(responsivity_a_per_w)
    bandwidth = float(analysis_bandwidth_hz)
    if not 0.0 <= transmission <= 1.0:
        raise ValueError("optics_transmission must lie between zero and one")
    if not 0.0 <= probe_transmission <= 1.0:
        raise ValueError("probe_transmission must lie between zero and one")
    if not 0.0 <= conjugate_transmission <= 1.0:
        raise ValueError("conjugate_transmission must lie between zero and one")
    if responsivity <= 0.0 or bandwidth <= 0.0:
        raise ValueError("responsivity and analysis bandwidth must be positive")

    rin_db = float(rin_db_per_hz)
    if math.isnan(rin_db):
        raise ValueError("rin_db_per_hz cannot be NaN")
    rin = 0.0 if rin_db == -math.inf else _db_to_linear(rin_db)

    gain_s, gain_c = (max(float(value), 0.0) for value in gains)
    desired_detector_power = (
        chain.wanted_seed_sideband_power_w
        * (gain_s * probe_transmission + gain_c * conjugate_transmission))
    twin_current = responsivity * desired_detector_power
    twin_shot = detection.shot_noise_current_psd(twin_current)

    eom_frequency_hz = abs(chain.seed_offset_hz)
    modes = []
    for line in chain.seed.lines:
        if abs(line.offset_hz - chain.seed_offset_hz) <= _MATCH_TOLERANCE_HZ:
            continue
        detector_power = max(float(line.power_w), 0.0) * probe_transmission
        if detector_power <= 0.0:
            continue
        current = responsivity * detector_power
        shot_psd = detection.shot_noise_current_psd(current)
        classical_rin_psd = current ** 2 * rin
        order = (int(round(line.offset_hz / eom_frequency_hz))
                 if eom_frequency_hz > 0.0 else 0)
        modes.append(EOMModeNoise(
            order=order,
            label=line.label,
            offset_hz=line.offset_hz,
            cell_power_w=line.power_w,
            detector_power_w=detector_power,
            photocurrent_a=current,
            shot_psd_a2_per_hz=shot_psd,
            classical_rin_psd_a2_per_hz=classical_rin_psd,
        ))

    return EOMNoiseBudget(
        modes=tuple(modes),
        desired_twin_detector_power_w=desired_detector_power,
        unwanted_detector_power_w=sum(mode.detector_power_w for mode in modes),
        rin_db_per_hz=rin_db,
        rin_per_hz=rin,
        analysis_bandwidth_hz=bandwidth,
        twin_shot_psd_a2_per_hz=twin_shot,
        unwanted_shot_psd_a2_per_hz=sum(
            mode.shot_psd_a2_per_hz for mode in modes),
        classical_rin_psd_a2_per_hz=sum(
            mode.classical_rin_psd_a2_per_hz for mode in modes),
    )


# ---------------------------------------------------------------------------
# Noise of the modulator drive. Opt-in, never called by the default route.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriveNoise:
    """Noise of the RF drive at the modulator, at one analysis frequency.

    ``amplitude_db_per_hz`` is the one-sided density of the relative voltage noise
    delta V / V. A data sheet that gives AM noise as a single sideband in dBc/Hz is 3 dB
    below it. ``phase_ssb_dbc_per_hz`` is that single-sideband value for phase noise.
    ``source`` says where the numbers come from. There is no default for either.
    """
    amplitude_db_per_hz: float
    analysis_frequency_hz: float
    source: str
    phase_ssb_dbc_per_hz: float | None = None

    def __post_init__(self):
        if not self.source:
            raise ValueError("drive noise needs its source")
        if math.isnan(self.amplitude_db_per_hz) or self.amplitude_db_per_hz == math.inf:
            raise ValueError("amplitude_db_per_hz must be a number or -inf")
        if not 0.0 < self.analysis_frequency_hz < math.inf:
            raise ValueError("the analysis frequency must be positive")


@dataclass(frozen=True)
class DriveNoiseLine:
    """One line at the detector. ``log_sensitivity`` is d ln P / d ln beta."""
    order: int
    detector_power_w: float
    log_sensitivity: float
    rin_per_hz: float


@dataclass(frozen=True)
class DriveNoiseResult:
    """Intensity noise that one drive puts on the seed and on the unwanted light.

    All lines follow the same drive, so the unwanted ones add with sign before the
    square: ``unwanted_rin_per_hz`` belongs to their summed power.

    ``per_mode_rin_per_hz`` is the same noise in the form that `EOMNoiseBudget` takes.
    The budget gives every mode one RIN and adds the modes as independent, so this
    number is chosen to return the same current noise.

    ``cross_term_w2_per_hz`` is the covariance of seed and unwanted light, twice and
    with its sign, in power units at the detector for unit seed gain. The budget treats
    both as independent and leaves it out.

    ``seed_rin_from_phase_per_hz`` is a bound: the etalon flank turns the frequency
    noise of the seed line into power, all stages taken with the same sign.

    The seed and the unwanted part are those before the noise eater, whose servo this
    model does not have.
    """
    noise: DriveNoise
    lines: Tuple[DriveNoiseLine, ...]
    seed_rin_per_hz: float
    unwanted_factor: float
    unwanted_rin_per_hz: float
    per_mode_rin_per_hz: float
    cross_term_w2_per_hz: float
    seed_rin_from_phase_per_hz: float | None

    def detection_settings(self, detection, *, measured_behind_eom):
        """``detection`` with the unwanted-mode RIN raised by the drive part.

        ``measured_behind_eom`` says whether the RIN that is there was measured on the
        lines behind the modulator. It then holds the drive noise already and stays as it
        is. All light together, in front of the etalons, does not show the drive noise.
        """
        if measured_behind_eom:
            return detection
        total = _db_to_linear(detection.eom_unwanted_rin_db_per_hz) + self.per_mode_rin_per_hz
        return replace(detection, eom_unwanted_rin_db_per_hz=_linear_to_db(total))

    def solver_parameters(self, *, seed_rin_scaled=0.0, measured_behind_eom):
        """The seed part as the solver input ``seed_classical_rin_scaled`` [1e-14 / Hz]."""
        added = 0.0 if measured_behind_eom else self.seed_rin_per_hz * 1e14
        return dict(seed_classical_rin_scaled=seed_rin_scaled + added)

    def as_record(self):
        """Plain values for a session export, one row per line."""
        return dict(
            source=self.noise.source, analysis_frequency_hz=self.noise.analysis_frequency_hz,
            rf_amplitude_noise_db_per_hz=self.noise.amplitude_db_per_hz,
            rf_phase_noise_ssb_dbc_per_hz=self.noise.phase_ssb_dbc_per_hz,
            lines=self.lines, seed_rin_per_hz=self.seed_rin_per_hz,
            unwanted_rin_per_hz=self.unwanted_rin_per_hz,
            unwanted_factor=self.unwanted_factor,
            per_mode_rin_per_hz=self.per_mode_rin_per_hz,
            omitted_cross_term_w2_per_hz=self.cross_term_w2_per_hz,
            seed_rin_from_phase_bound_per_hz=self.seed_rin_from_phase_per_hz)


def drive_noise(chain, noise, *, probe_transmission=1.0):
    """Drive noise of either EOM route at the detector plane.

    ``probe_transmission`` scales the powers and the cross term. The RINs do not depend
    on it. Gain of the seed line is not applied: a RIN of the seed at the cell belongs
    to the solver, not to this budget.
    """
    if not 0.0 < probe_transmission <= 1.0:
        raise ValueError("probe_transmission must lie between zero and one")
    amplitude = (0.0 if noise.amplitude_db_per_hz == -math.inf
                 else _db_to_linear(noise.amplitude_db_per_hz))
    lines, rows = chain.modulator.lines, []
    for line in chain.seed.lines:
        order = round(line.offset_hz / chain.modulator.frequency_hz)
        # A line without power has no slope either, at the detector as at the EOM.
        sensitivity = lines.log_sensitivity(order) if line.power_w > 0.0 else 0.0
        rows.append(DriveNoiseLine(order, line.power_w * probe_transmission, sensitivity,
                                   sensitivity ** 2 * amplitude))
    seed = next(row for row in rows if row.order == -1)
    unwanted = [row for row in rows if row.order != -1]
    change = math.fsum(row.log_sensitivity * row.detector_power_w for row in unwanted)
    power = math.fsum(row.detector_power_w for row in unwanted)
    squares = math.fsum(row.detector_power_w ** 2 for row in unwanted)
    factor = change / power if power > 0.0 else 0.0

    from_phase = None
    if noise.phase_ssb_dbc_per_hz is not None:
        flank = sum(abs(stage.log_slope(chain.seed_offset_hz))
                    for stage in chain.etalon_filters)
        from_phase = flank ** 2 * electro_optic.line_frequency_noise(
            noise.phase_ssb_dbc_per_hz, noise.analysis_frequency_hz)
    return DriveNoiseResult(
        noise=noise, lines=tuple(rows), seed_rin_per_hz=seed.rin_per_hz,
        unwanted_factor=factor, unwanted_rin_per_hz=factor ** 2 * amplitude,
        per_mode_rin_per_hz=change ** 2 / squares * amplitude if squares > 0.0 else 0.0,
        cross_term_w2_per_hz=2.0 * seed.log_sensitivity * seed.detector_power_w * change
        * amplitude,
        seed_rin_from_phase_per_hz=from_phase)


# ---------------------------------------------------------------------------
# Intensity noise from the amplifier and the laser. Opt-in, never called by the
# default route.
# ---------------------------------------------------------------------------

#: Planes where a RIN can be measured, along the seed path. Noise that arises at or
#: before a plane is inside a RIN measured there.
#:
#: The third one is the seed line alone, behind the etalons. A phase modulator leaves the
#: total power as it was, so a photodiode between it and the etalons sees neither its
#: drive noise nor the ASE of the other lines. Such a reading belongs to "after TA".
RIN_PLANES = ("laser", "after TA", "seed line behind EOM", "at the cell")
_SEED_LINE = RIN_PLANES[2]


@dataclass(frozen=True)
class MeasuredRin:
    """A relative intensity noise [dB/Hz], one-sided, that was measured at a plane.

    ``plane`` is one of `RIN_PLANES`. All light behind the modulator, in front of the
    etalons, counts as "after TA".
    """
    db_per_hz: float
    plane: str
    source: str

    def __post_init__(self):
        if self.plane not in RIN_PLANES:
            raise ValueError(f"unknown plane of a RIN: {self.plane!r}")
        if not self.source:
            raise ValueError("a measured RIN needs its source")
        if math.isnan(self.db_per_hz) or self.db_per_hz == math.inf:
            raise ValueError("db_per_hz must be a number or -inf")

    @property
    def per_hz(self):
        return 0.0 if self.db_per_hz == -math.inf else _db_to_linear(self.db_per_hz)


def _last(measured):
    return max(measured, key=lambda rin: RIN_PLANES.index(rin.plane), default=None)


@dataclass(frozen=True)
class AmplifierNoise:
    """What is known about the noise of the amplified light, at one analysis frequency.

    ``current_asd_a_per_rthz`` is the one-sided noise of the amplifier current. The
    analysis frequency must lie far below the carrier lifetime of the chip, some 100 MHz.
    ``measured`` holds any number of `MeasuredRin`. The one at the last plane counts.
    ``kappa`` is the part of the ASE beat that a saturated amplifier leaves, None if it
    is not known. There is no default for any of these numbers.
    """
    analysis_frequency_hz: float
    source: str
    current_asd_a_per_rthz: float | None = None
    measured: Tuple[MeasuredRin, ...] = ()
    kappa: float | None = None

    def __post_init__(self):
        if not self.source:
            raise ValueError("amplifier noise needs its source")
        if not 0.0 < self.analysis_frequency_hz < math.inf:
            raise ValueError("the analysis frequency must be positive")
        if self.current_asd_a_per_rthz is not None and not (
                0.0 <= self.current_asd_a_per_rthz < math.inf):
            raise ValueError("the current noise must be finite and not negative")
        object.__setattr__(self, "measured", tuple(self.measured))

    @property
    def last_measured(self):
        """The `MeasuredRin` that counts for the seed, None without any."""
        return _last(self.measured)


@dataclass(frozen=True)
class RinPart:
    """One cause of intensity noise.

    ``arises`` is its plane. ``rin_per_hz`` is what it puts on the beam at the cell, None
    if the input for it was not given. ``counted`` is False where a measured RIN already
    holds it. ``from_lower_estimate`` is explained at `gabes.optical_amplifier.Density`.
    """
    name: str
    arises: str
    rin_per_hz: float | None
    counted: bool
    origin: str
    is_bound: bool = False
    from_lower_estimate: bool = False


@dataclass(frozen=True)
class AmplifierNoiseResult:
    """Intensity noise of the seed and of the pump at the cell, one-sided.

    Both are those before the noise eater, whose servo this model does not have. Parts
    are independent and add. The beat of the ASE with itself is not in the sum, its size
    over the beat with the line is ``self_beat_over_beat``.
    """
    noise: AmplifierNoise
    seed_parts: Tuple[RinPart, ...]
    pump_parts: Tuple[RinPart, ...]
    self_beat_over_beat: float | None

    @staticmethod
    def _sum(parts):
        return math.fsum(p.rin_per_hz for p in parts if p.counted and p.rin_per_hz)

    @property
    def seed_rin_per_hz(self):
        return self._sum(self.seed_parts)

    @property
    def pump_rin_per_hz(self):
        return self._sum(self.pump_parts)

    @property
    def common_rin_per_hz(self):
        """The part that pump and seed share, with the same sign.

        It arises before the splitter: laser, amplifier current and the ASE beat of the
        amplifier. None if the seed RIN was measured later, because that holds both parts.
        """
        return None if self.measured_behind_eom else self.pump_rin_per_hz

    @property
    def seed_only_rin_per_hz(self):
        """The part that the modulator creates on the seed line, None as above."""
        if self.measured_behind_eom:
            return None
        return self._sum([p for p in self.seed_parts if p.arises == _SEED_LINE])

    @property
    def seed_is_bound(self):
        """Whether the sum is an upper bound. One part that may be too small undoes it."""
        parts = [p for p in self.seed_parts if p.counted and p.rin_per_hz]
        return (any(p.is_bound for p in parts)
                and not any(p.from_lower_estimate for p in parts))

    @property
    def measured_behind_eom(self):
        """The argument of this name that the functions of `DriveNoiseResult` take."""
        last = self.noise.last_measured
        return last is not None and RIN_PLANES.index(last.plane) >= RIN_PLANES.index(_SEED_LINE)

    def solver_parameters(self, *, seed_rin_scaled=0.0):
        """The seed noise as the solver input ``seed_classical_rin_scaled`` [1e-14 / Hz].

        It holds the drive noise of the modulator if that was given to `amplifier_noise`.
        `DriveNoiseResult.solver_parameters` must then not be used as well.
        """
        return dict(seed_classical_rin_scaled=seed_rin_scaled + self.seed_rin_per_hz * 1e14)

    def as_record(self):
        """Plain values for a session export."""
        return dict(
            source=self.noise.source, analysis_frequency_hz=self.noise.analysis_frequency_hz,
            current_asd_a_per_rthz=self.noise.current_asd_a_per_rthz,
            measured=self.noise.measured, kappa=self.noise.kappa,
            seed_parts=self.seed_parts, seed_rin_per_hz=self.seed_rin_per_hz,
            seed_is_upper_bound=self.seed_is_bound,
            pump_parts=self.pump_parts, pump_rin_per_hz=self.pump_rin_per_hz,
            common_rin_per_hz=self.common_rin_per_hz,
            seed_only_rin_per_hz=self.seed_only_rin_per_hz,
            self_beat_over_beat=self.self_beat_over_beat)


def amplifier_noise(chain, noise, *, drive=None):
    """Intensity noise of pump and seed at the cell from laser, amplifier and modulator.

    ``drive`` is the `DriveNoiseResult` of the modulator, if its seed part is to be in
    the same sum. A measured RIN takes the place of all that arises at or before its
    plane, and what arises later is added to it.
    """
    stage, input_w = chain.amplifier, chain.amplifier_input_w
    law, current = ((stage.source, stage.current_a) if chain.ta_model == "physical"
                    else (stage.law, stage.current_a))
    if input_w <= 0.0:
        raise ValueError("no light enters the amplifier")

    def transfer(kind):
        value = getattr(law, kind + "_sensitivity")(current, input_w)
        if value is None:
            raise ValueError(f"the measured table does not say how the output follows the {kind}")
        return value

    ase = ase_state(chain)
    line = chain.eom_output.power_at(chain.seed_offset_hz, tolerance_hz=1.0)
    share = line / chain.eom_output.total_power_w if line > 0.0 else None
    beat = extra = None
    if ase.density is not None:
        beat = optical_amplifier.beat_rin(ase.density, noise.kappa)
        extra = None if share is None else optical_amplifier.beat_rin(ase.density, 0.0, share)

    def parts(planes, behind_modulator):
        """Rows of one beam. ``planes`` are those of its path at which a RIN counts."""
        last = _last(rin for rin in noise.measured if rin.plane in planes)
        level = -1 if last is None else RIN_PLANES.index(last.plane)
        rows = []

        def add(name, arises, value, origin):
            """``value`` is a number, a `Density` or None."""
            known = isinstance(value, optical_amplifier.Density)
            rows.append(RinPart(
                name, arises, value.per_hz if known else value,
                RIN_PLANES.index(arises) > level, origin,
                known and value.is_bound, known and value.from_lower_estimate))

        if last is not None:
            # Only a RIN measured before the amplifier still changes on its way.
            factor = transfer("input") ** 2 if last.plane == "laser" else 1.0
            rows.append(RinPart("measured", last.plane, last.per_hz * factor, True, last.source))
        add("laser", "laser", None, "not given" if last is None else "inside the measured RIN")
        asd = noise.current_asd_a_per_rthz
        add("amplifier current", "after TA",
            None if asd is None else (asd * transfer("current")) ** 2,
            "not given" if asd is None else noise.source)
        ase_origin = "not given" if ase.density is None else ase.density.origin
        add("ASE beat", "after TA", beat, ase_origin)
        if behind_modulator:
            add("ASE of the other lines", _SEED_LINE, extra, ase_origin)
            add("modulator drive", _SEED_LINE,
                None if drive is None else drive.seed_rin_per_hz,
                "not given" if drive is None else drive.noise.source)
        return tuple(rows)

    return AmplifierNoiseResult(
        noise=noise, seed_parts=parts(RIN_PLANES, True),
        pump_parts=parts(RIN_PLANES[:2], False),
        self_beat_over_beat=None if ase.guided is None else 0.5 * ase.guided)


@dataclass(frozen=True)
class PumpNoiseEstimate:
    """What the power noise of the pump may add to the twin difference. An estimate.

    ``added`` is in units of the shot noise of both arms and is never part of a squeezing
    result: no solver input exists for it. It takes the gains as following the pump at
    the analysis frequency, which the atoms do only far below their response rate, and
    the efficiencies as fixed.

    Noise from before the splitter is on pump and seed with the same sign. Its two
    effects then add before the square, which can give up to twice their separate sum or
    far less. With ``on_seed`` the estimate holds both, and that noise must not be in the
    seed RIN as well. Only `AmplifierNoiseResult.seed_only_rin_per_hz` is independent.
    A delay between the two paths and the noise eater, which acts on the seed alone, are
    left out.
    """
    added: float
    pump_rin_per_hz: float
    slopes: Tuple[float, float]
    on_seed: bool = False


def pump_noise_estimate(pump_rin_per_hz, seed_power_w, frequency_hz, gains, efficiencies,
                        slopes, *, on_seed=False):
    """`PumpNoiseEstimate` for a pump RIN at the cell.

    ``slopes`` are d ln G/d ln P of probe and conjugate, see `pump_gain_slopes`. The
    noise cancels where η·G·slope is equal in both arms, not where the slopes are.
    ``on_seed`` says that the same noise is on the seed, see `PumpNoiseEstimate`. An arm
    then follows it with 1 + slope.
    """
    excess = optical_amplifier.excess_over_shot(pump_rin_per_hz, seed_power_w, frequency_hz)
    follows = [slope + 1.0 if on_seed else slope for slope in slopes]
    return PumpNoiseEstimate(
        optical_amplifier.excess_in_difference(excess, gains, efficiencies, follows),
        pump_rin_per_hz, tuple(slopes), on_seed)


def pump_gain_slopes(gains_at, pump_power_w, step=0.02):
    """d ln G/d ln P of both arms from two solves.

    ``gains_at`` returns (G_probe, G_conjugate) at a pump power. It is called at the
    powers a fraction ``step`` below and above ``pump_power_w``.
    """
    if not 0.0 < step < 0.5:
        raise ValueError("the step is a fraction of the pump power")
    low, high = (gains_at(pump_power_w * factor) for factor in (1.0 - step, 1.0 + step))
    if min(*low, *high) <= 0.0:
        raise ValueError("a slope needs gains above zero")
    span = math.log((1.0 + step) / (1.0 - step))
    return tuple(math.log(after / before) / span for before, after in zip(low, high))


# ---------------------------------------------------------------------------
# Bench test for power noise: the same light on one photodiode and split over both.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OneEyeTest:
    """A balanced detector with one beam, all on one photodiode or split over both.

    Split evenly, the power noise of the beam cancels and its shot noise is left. All on
    one photodiode, both are there. The difference of the two levels is the power noise.

    ``power_w`` is all the light, ``quantum_efficiency`` that of both photodiodes.
    ``split_error`` is (P₁ − P₂)/(P₁ + P₂) of the split beam. ``electronic_psd_a2_per_hz``
    is the noise of the detector without light and ``analyser_w_per_hz`` that of the
    analyser, both in either reading. ``rbw_hz`` is the noise bandwidth.
    """
    power_w: float
    quantum_efficiency: float
    wavelength_m: float
    transimpedance_v_per_a: float
    rbw_hz: float
    split_error: float = 0.0
    electronic_psd_a2_per_hz: float = 0.0
    analyser_w_per_hz: float = 0.0
    load_ohm: float = 50.0

    def __post_init__(self):
        if not self.power_w > 0.0 or not 0.0 < self.quantum_efficiency <= 1.0:
            raise ValueError("the test needs light and a quantum efficiency up to 1")
        if not -1.0 < self.split_error < 1.0:
            raise ValueError("the split error lies between -1 and 1")
        if min(self.electronic_psd_a2_per_hz, self.analyser_w_per_hz) < 0.0:
            raise ValueError("noise densities must not be negative")
        if not self.rbw_hz > 0.0:
            raise ValueError("the bandwidth must be positive")

    @property
    def current_a(self):
        """Photocurrent of all the light."""
        return self.power_w * detection.photodiode_responsivity_a_per_w(
            self.quantum_efficiency, self.wavelength_m)

    def _level_dbm(self, first_a, second_a, rin_per_hz):
        total = detection.balanced_current_noise_asd(
            first_a, second_a, 1.0, math.sqrt(rin_per_hz), 1.0,
            math.sqrt(self.electronic_psd_a2_per_hz))[3]
        return float(watts_to_dbm(self.rbw_hz * (
            self._loaded(total ** 2) + self.analyser_w_per_hz)))

    def _loaded(self, current_psd):
        return float(current_psd_to_loaded_power_psd(
            current_psd, self.transimpedance_v_per_a, self.load_ohm)[0])

    def one_photodiode_dbm(self, rin_per_hz=0.0):
        """Reading with all light on one photodiode."""
        return self._level_dbm(self.current_a, 0.0, rin_per_hz)

    def split_dbm(self, rin_per_hz=0.0):
        """Reading with the same light split over both."""
        return self._level_dbm(0.5 * (1.0 + self.split_error) * self.current_a,
                               0.5 * (1.0 - self.split_error) * self.current_a, rin_per_hz)

    def rin_from_levels(self, one_dbm, split_dbm, reading_error_db):
        """`OneEyeResult` from the two readings.

        ``reading_error_db`` is how far two readings of the same level may lie apart.
        """
        if not reading_error_db > 0.0:
            raise ValueError("the reading error must be positive")
        # What one unit of RIN adds to the first reading more than to the second [W].
        gain = self.rbw_hz * self._loaded(self.current_a ** 2) * (1.0 - self.split_error ** 2)
        watts = lambda dbm: 1e-3 * _db_to_linear(dbm)
        rin = (watts(one_dbm) - watts(split_dbm)) / gain
        limit = (watts(split_dbm + reading_error_db) - watts(split_dbm)) / gain
        if one_dbm - split_dbm < reading_error_db:
            return OneEyeResult("not resolved", None, limit)
        return OneEyeResult("resolved", rin, limit)


@dataclass(frozen=True)
class OneEyeResult:
    """``rin_per_hz`` is None if the readings do not differ. ``limit_per_hz`` is the
    smallest power noise that would have shown."""
    verdict: str
    rin_per_hz: float | None
    limit_per_hz: float
