"""Physical etalon stages for the SABES seed path. Opt-in.

The default source chain uses `devices.EtalonFilter`, whose width, peak and floor are
calibration numbers. This module builds the same stages from what they are made of,
so that temperature, tilt, beam size and light returning between stages can be asked
about. The optics are in `gabes.etalon`; this module holds the apparatus inputs.

Nothing about the installed etalons is known here: material, thickness and mirrors
are inputs and have no default. Thickness and material cannot place a peak, so every
stage needs one `ReferencePeak` that was seen on the instrument. Without it a stage
gives its width, spacing and tuning rates and refuses a transmission.
"""
from dataclasses import dataclass

import math

from gabes import etalon

from .devices import EtalonFilter

MATERIALS = {"fused silica": etalon.FUSED_SILICA, "N-BK7": etalon.N_BK7}
AIR_GAP = "air gap"
TILT_LIMIT_DEG = 30.0
THICKNESS_MIN_MM = 0.01  # tens of orders, so that a peak lies near every line


class ReferencePeakMissing(ValueError):
    """An absolute transmission was asked of a stage whose peak was never located."""


@dataclass(frozen=True)
class ReferencePeak:
    """A transmission maximum that was seen on the instrument.

    ``detuning_ghz`` is optical, from Rb85 D1 F=2 to F'=3 like the pump detuning.
    It is taken as the peak of the central ray. A real beam of 0.3 to 0.5 mm radius
    passes most power 6 to 23 MHz above it.
    """
    detuning_ghz: float
    temperature_c: float
    tilt_deg: float = 0.0

    @classmethod
    def at_seed(cls, settings, temperature_c, tilt_deg=0.0):
        """The stage was tuned for most seed power at these source settings."""
        return cls(settings.opd_ghz - settings.eom_frequency_hz * 1e-9,
                   temperature_c, tilt_deg)


@dataclass(frozen=True)
class StageSetting:
    """What one stage is set to, and where its peak was seen."""
    temperature_c: float | None = None
    tilt_deg: float = 0.0
    reference: ReferencePeak | None = None


@dataclass(frozen=True)
class PhysicalEtalons:
    """Inputs of the physical route. All stages are of one make.

    beam_radius_mm           1/e² intensity radius at the etalons, None for a plane wave
    figure_rms_rad           random figure error as single-pass phase
    measured_rate_ghz_per_k  replaces the calculated temperature rate
    cascade                  one of `gabes.etalon.CASCADE_RULES[:3]`
    fibre_mode_loss          also apply what the delivery fibre rejects because of beam
                             walk-off and figure error. Choose it only if the calibrated
                             seed-fibre efficiency was measured without the etalons, or
                             the loss counts twice
    """
    material: str
    thickness_mm: float
    reflectivity_1: float
    reflectivity_2: float
    loss_1: float = 0.0
    loss_2: float = 0.0
    spacer_transmission: float = 1.0
    gap_expansion_per_k: float | None = None
    beam_radius_mm: float | None = None
    figure_rms_rad: float = 0.0
    measured_rate_ghz_per_k: float | None = None
    cascade: str = "isolated"
    fibre_mode_loss: bool = False
    stages: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "stages", tuple(self.stages))
        if self.material not in (*MATERIALS, AIR_GAP):
            raise ValueError(f"unknown etalon material: {self.material!r}")
        if self.material == AIR_GAP and self.gap_expansion_per_k is None:
            raise ValueError("an air gap needs the expansion of its spacer")
        if self.cascade not in etalon.CASCADE_RULES[:3]:
            raise ValueError(f"unknown cascade rule: {self.cascade!r}")
        if self.figure_rms_rad < 0.0:
            raise ValueError("figure_rms_rad must not be negative")
        if self.cascade == "phase_averaged" and (
                self.beam_radius_mm is not None or self.figure_rms_rad > 0.0):
            raise ValueError(
                "phase_averaged needs plane waves and perfect surfaces: with a beam "
                "radius or figure error use isolated or incoherent_power")
        if self.beam_radius_mm is not None and self.beam_radius_mm <= 0.0:
            raise ValueError("the beam radius must be positive")
        if self.measured_rate_ghz_per_k == 0.0:
            raise ValueError("a measured rate of zero cannot be used")
        tilts = [setting.tilt_deg for setting in self.stages] + [
            setting.reference.tilt_deg for setting in self.stages if setting.reference]
        if any(abs(tilt) > TILT_LIMIT_DEG for tilt in tilts):
            raise ValueError(f"the tilt must stay within {TILT_LIMIT_DEG:g} degrees")
        # Impossible mirrors and thicknesses are refused here rather than in the chain.
        if self.mirrors.peak_transmission < 1e-12:
            raise ValueError("both mirrors must let some light through")
        if self.thickness_mm < THICKNESS_MIN_MM:
            raise ValueError(f"the thickness must be at least {THICKNESS_MIN_MM:g} mm")
        if self.beam_radius_mm is not None or self.figure_rms_rad > 0.0:
            etalon.PhaseSpread(sigma=1.0).harmonics(self.mirrors)

    @property
    def etalon_material(self):
        if self.material == AIR_GAP:
            return etalon.air_gap(self.gap_expansion_per_k)
        return MATERIALS[self.material]

    @property
    def mirrors(self):
        return etalon.MirrorPair(self.reflectivity_1, self.reflectivity_2, self.loss_1,
                                 self.loss_2, self.spacer_transmission)

    @classmethod
    def matching(cls, stage, material, frequency_hz, **inputs):
        """Equal mirrors that give the spacing, width and peak of an `EtalonFilter`.

        All loss is put into the mirrors. The floor of the filter has no counterpart.
        """
        rho = etalon.reflectivity_from_coefficient(stage.coefficient_of_finesse)
        loss = (1.0 - rho) * (1.0 - math.sqrt(stage.peak_transmission))
        spacer = etalon.Spacer.from_free_spectral_range(
            MATERIALS[material], stage.fsr_hz, frequency_hz)
        return cls(material, spacer.thickness_m * 1e3, rho, rho, loss, loss, **inputs)

    def build(self, carrier_hz, reference_hz, count):
        """`PhysicalStage` objects for a chain with this many stages.

        ``carrier_hz`` is the pump frequency, from which offsets are counted, and
        ``reference_hz`` the frequency from which reference peaks are counted.
        """
        settings = self.stages + (StageSetting(),) * (count - len(self.stages))
        spacer = etalon.Spacer(self.etalon_material, self.thickness_mm * 1e-3)
        measured = (None if self.measured_rate_ghz_per_k is None
                    else self.measured_rate_ghz_per_k * 1e9)
        rate = spacer.temperature_rate(carrier_hz, measured)
        return tuple(
            _build_stage(self, setting, spacer, rate, carrier_hz, reference_hz)
            for setting in settings[:count])


def _tilt_shift(spacer, frequency_hz, before, after):
    """Shift of one order between two tilts, exact beyond the small-angle rate."""
    if before == after:
        return 0.0
    start, order = spacer.peak(frequency_hz, angle_rad=before)
    return spacer.peak(frequency_hz, order, angle_rad=after)[0] - start


def _build_stage(inputs, setting, spacer, rate, carrier_hz, reference_hz):
    tilt = math.radians(setting.tilt_deg)
    spread = etalon.PhaseSpread(sigma=inputs.figure_rms_rad)
    if inputs.beam_radius_mm is not None:
        spread = etalon.PhaseSpread.gaussian_beam(
            spacer, carrier_hz, inputs.beam_radius_mm * 1e-3, tilt,
            sigma=inputs.figure_rms_rad)
    centre = None
    if setting.reference is not None:
        seen = setting.reference
        temperature = (seen.temperature_c if setting.temperature_c is None
                       else setting.temperature_c)
        centre = (reference_hz + seen.detuning_ghz * 1e9 - carrier_hz
                  + rate.value * (temperature - seen.temperature_c)
                  + _tilt_shift(spacer, carrier_hz, math.radians(seen.tilt_deg), tilt))
    return PhysicalStage(
        mirrors=inputs.mirrors, spread=spread,
        fsr_hz=spacer.free_spectral_range(carrier_hz), center_offset_hz=centre,
        temperature_rate=rate,
        angle_rate_hz_per_rad2=spacer.angle_rate(carrier_hz))


@dataclass(frozen=True)
class PhysicalStage:
    """One etalon at one setting. Offsets are from the pump, as in `EtalonFilter`.

    Its transmission is that of all the power, whatever a later fibre accepts.
    """
    mirrors: etalon.MirrorPair
    spread: etalon.PhaseSpread
    fsr_hz: float
    center_offset_hz: float | None
    temperature_rate: etalon.TuningRate
    angle_rate_hz_per_rad2: float

    @property
    def is_plane_wave(self):
        return self.spread == etalon.PhaseSpread()

    @property
    def fwhm_hz(self):
        """Width of the bare mirrors, None where no half maximum exists.

        Phase spread makes the line wider.
        """
        if self.mirrors.rho < etalon.FWHM_MIN_REFLECTIVITY:
            return None
        return self.fsr_hz / self.mirrors.finesse

    @property
    def peak_transmission(self):
        """Best transmission this stage can reach."""
        if self.is_plane_wave:
            return self.mirrors.peak_transmission
        best, _ = self.spread.peak(self.mirrors)
        return float(best.total)

    def _phase(self, offset_hz):
        if self.center_offset_hz is None:
            raise ReferencePeakMissing(
                "no reference peak: the position of the transmission peak is unknown")
        return math.pi * (float(offset_hz) - self.center_offset_hz) / self.fsr_hz

    def beam_transmission(self, offset_hz):
        """Total and fibre-mode transmission."""
        return self.spread.transmission(self.mirrors, self._phase(offset_hz))

    def transmission(self, offset_hz):
        return float(self.beam_transmission(offset_hz).total)

    def power_split(self, offset_hz):
        """Transmitted, reflected and absorbed fractions of all the power."""
        return self.mirrors.split(float(self.beam_transmission(offset_hz).total))

    def log_slope(self, offset_hz):
        """d ln T/dν [1/Hz]."""
        step = 2e-5 * (self.fwhm_hz or self.fsr_hz)
        return ((math.log(self.transmission(offset_hz + step))
                 - math.log(self.transmission(offset_hz - step))) / (2.0 * step))

    def cascade_stage(self, offset_hz):
        """This stage as a member of `gabes.etalon.cascade`.

        Complex fields exist only for a plane wave on perfect surfaces. A rule that
        needs them refuses any other stage instead of dropping the spread.
        """
        if self.is_plane_wave:
            return self.mirrors.stage(self._phase(offset_hz))
        total = self.transmission(offset_hz)
        return etalon.CascadeStage(
            total, float(self.mirrors.split(total).reflected),
            float(self.mirrors.reversed().split(total).reflected))


def calibrated_stage(calibration):
    """The calibrated spacing, width and peak as a filter centred on the pump."""
    return EtalonFilter(calibration.value("etalon_fsr_hz"),
                        calibration.value("etalon_fwhm_hz"),
                        calibration.value("etalon_peak_transmission"))


def row_transmission(stages, offset_hz, rule):
    """Transmission of stages in a row at one frequency."""
    members = [stage.cascade_stage(offset_hz) for stage in stages]
    return float(etalon.cascade(members, rule).transmission)


def fibre_mode_fraction(stages, offset_hz):
    """Part of the transmitted light that the delivery fibre still accepts.

    The product over the stages is an approximation: the walk-off of several stages
    in the same beam adds in amplitude and in direction, not as independent losses.
    """
    parts = [stage.beam_transmission(offset_hz) for stage in stages]
    return math.prod(float(part.fibre / part.total) for part in parts)


def temperature_equivalent_k(detuning_hz, material, frequency_hz):
    """Temperature change that moves a peak by a detuning, calculated for a material."""
    # The rate does not depend on the thickness.
    rate = etalon.Spacer(MATERIALS[material], 1e-3).temperature_rate(frequency_hz)
    return detuning_hz / rate.value


def stage_rows(chain, material=None):
    """What each stage does at the seed, for either route.

    ``temperature_equivalent_k`` is the temperature change that would move the peak by
    the detuning, None where no temperature does. The physical route uses its own rate,
    the default route that of ``material``. ``rate_origin`` says which kind it is.
    """
    seed, rows = chain.seed_offset_hz, []
    for stage in chain.etalon_filters:
        detuning = stage.center_offset_hz - seed
        row = dict(
            detuning_ghz=detuning / 1e9, transmission=stage.transmission(seed),
            log_slope_percent_per_mhz=stage.log_slope(seed) * 1e8)
        if isinstance(stage, PhysicalStage):
            split, rate = stage.power_split(seed), stage.temperature_rate.value
            row.update(
                temperature_equivalent_k=detuning / rate if rate else None,
                rate_origin=stage.temperature_rate.origin,
                reflected=float(split.reflected), absorbed=float(split.absorbed),
                fibre=float(stage.beam_transmission(seed).fibre))
        else:
            row.update(
                temperature_equivalent_k=None if material is None
                else temperature_equivalent_k(detuning, material, chain.pump.carrier_hz),
                rate_origin="calculated")
        rows.append(row)
    return rows


def median_carrier_ratio(chain):
    """Carrier over seed with the carrier at its median over the gap phases.

    None for every rule but phase_averaged, whose mean is carried by rare resonances.
    """
    if chain.etalon_cascade != "phase_averaged":
        return None
    members = [stage.cascade_stage(0.0) for stage in chain.etalon_filters]
    carrier = etalon.cascade(members, "phase_averaged", with_median=True)
    return chain.carrier_ratio * carrier.median / carrier.transmission


def etalon_record(settings, chain):
    """The etalon route of a chain as plain values, for a session export."""
    rows = []
    for index, stage in enumerate(chain.etalon_filters):
        row = dict(
            center_offset_hz=stage.center_offset_hz, fsr_hz=stage.fsr_hz,
            fwhm_hz=stage.fwhm_hz, peak_transmission=stage.peak_transmission,
            seed_transmission=stage.transmission(chain.seed_offset_hz),
            seed_log_slope_per_ghz=stage.log_slope(chain.seed_offset_hz) * 1e9)
        if chain.etalon_model == "physical":
            inputs = settings.etalon_physical.stages[index]
            rate = stage.temperature_rate
            row.update(
                temperature_c=inputs.temperature_c, tilt_deg=inputs.tilt_deg,
                reference_peak=inputs.reference,
                temperature_rate_ghz_per_k=dict(
                    value=rate.value / 1e9, origin=rate.origin,
                    low=rate.low / 1e9, high=rate.high / 1e9))
        else:
            row.update(fitted_floor=stage.leak,
                       detuning_ghz=settings.etalon_detune_ghz[index]
                       if index < len(settings.etalon_detune_ghz) else 0.0)
        rows.append(row)
    return dict(model=chain.etalon_model, cascade_rule=chain.etalon_cascade,
                carrier_ratio=chain.carrier_ratio, stages=rows)


def stage_warnings(inputs, stages, lines, wanted_offset_hz, *, fwhm_hz, fsr_hz,
                   peak_transmission):
    """Inconsistencies a user should see. The last three are the calibrated values."""
    found = []
    low, high = etalon.reflectivity_range(fwhm_hz, fsr_hz, peak_transmission)
    reflectivity = math.sqrt(inputs.reflectivity_1 * inputs.reflectivity_2)
    if not low - 1e-6 <= reflectivity <= high + 1e-6:
        found.append(
            f"mirror reflectivity {reflectivity:.3f} does not fit the calibrated etalon "
            f"width and peak, which need {low:.3f} to {high:.3f}")
    if stages[0].fwhm_hz is None:
        return tuple(found)
    for line in lines:
        if abs(line.offset_hz - wanted_offset_hz) < 1.0 or line.power_w <= 0.0:
            continue
        if all(etalon.Passband(stage.center_offset_hz, stage.fsr_hz, stage.fwhm_hz)
               .distance(line.offset_hz) <= stage.fwhm_hz for stage in stages):
            found.append(f"every etalon is open for the unwanted line {line.label}")
    return tuple(found)
