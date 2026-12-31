"""Balanced detector at the end of the table: a PDB450A amplifier with S3883 photodiodes.

The module starts at the light on the two photodiode windows and ends at the voltage of
the RF output. Post-cell optics and the spectrum analyser keep their own modules. The
operations are those of `gabes.detection`; this module holds what is known about the
apparatus and chooses, for each quantity, the most specific source that was given:

    measured    tables from the bench (`sabes.bpd_calibration`)
    declared    component values, delays, an own responsivity
    datasheet   the gain table of the amplifier and the diode of the calibration

There is no route selector. `routes` names the source of every quantity. A table answers
inside its own band only; outside it the result is NaN, and a readout is refused.

Planes: every power here is taken at the face of the photodiode window. A loss counts in
the efficiency and adds vacuum noise. A difference of response between the two arms is an
electronic weight and adds none.
"""
from dataclasses import dataclass, replace

import math

import numpy as np

from gabes import beam, decibel, detection as photodetection
from gabes import spectrum_analyzer as sa
from gabes.quantum.readout import DetectorResponse

from .beamstate import GaussianMode
from .calibration import default_calibration

#: Damage threshold per photodiode, PDB4xx manual p. 5.
DAMAGE_POWER_W = 20e-3
WAVELENGTH_M = 795e-9
ROUTES = ("measured", "declared", "datasheet")
#: Where one clearance stands for the whole band: the first screen and the power window.
ANALYSIS_FREQUENCY_HZ = 1.0e6


class NotAvailable(ValueError):
    """A detector quantity was asked where no source holds."""


@dataclass(frozen=True)
class GainSetting:
    """One position of the gain switch. Swing and gain into a high impedance."""
    gain_v_per_a: float
    bandwidth_hz: float
    nep_w_per_rthz: float
    rf_swing_v: float
    output_noise_rms_v: float | None = None
    dark_corner_hz: float | None = None     # where the e_n C noise equals the white noise


#: PDB450A: manual v2.0 sec. 5.1 and 5.1.5 (gain, bandwidth, output noise, swing) and the
#: Thorlabs web table (NEP). Records in references/balanced_detectors.
GAIN_SETTINGS = {row.gain_v_per_a: row for row in (
    GainSetting(1e3, 150e6, 123e-12, sa.PDB450A_RF_MAX_SWING_LOW_GAIN_V, 0.5e-3),
    GainSetting(1e4, 45e6, 28.9e-12, sa.PDB450A_RF_MAX_SWING_LOW_GAIN_V, 0.8e-3),
    GainSetting(1e5, 4e6, 3.3e-12, sa.PDB450A_RF_MAX_SWING_LOW_GAIN_V, 1.0e-3),
    GainSetting(1e6, 0.3e6, 1.1e-12, sa.PDB450A_RF_MAX_SWING_LOW_GAIN_V, 1.1e-3),
    GainSetting(1e7, 0.1e6, 1.4e-12, sa.PDB450A_RF_MAX_SWING_1E7_V, 2.0e-3),
)}


def gain_setting(gain_v_per_a, calibration=None):
    """The setting of the gain switch, from the calibration at the gain it describes."""
    calibration = calibration or default_calibration()
    c = calibration.value
    gain = float(gain_v_per_a)
    row = GAIN_SETTINGS.get(gain)
    if gain == c("bpd_transimpedance_v_per_a"):
        return GainSetting(
            gain, c("bpd_bandwidth_hz"), c("bpd_nep_w_per_rthz"),
            sa.rf_output_max_swing_v(gain, low_gain_swing_v=c("bpd_rf_max_swing_v"),
                                     high_gain_swing_v=c("bpd_rf_max_swing_1e7_v")),
            row.output_noise_rms_v if row else None,
            c("bpd_dark_noise_corner_hz") if "bpd_dark_noise_corner_hz" in calibration else None)
    if row is None:
        raise ValueError("the PDB450A has gains of 1e3, 1e4, 1e5, 1e6 and 1e7 V/A")
    return row


def band_noise_coefficients(band_a2_per_hz, bandwidth_hz, corner_hz=None):
    """``(A, B)`` of the input noise ``A + B f^2`` behind a figure for a whole band.

    A data-sheet NEP of an amplified detector is one number for DC to the -3 dB frequency.
    It is kept as the integrated output noise of that band through the one-pole response:
    ``A (1 + (BW/f_c)^2 (1 - pi/4)/(pi/4)) = band``. Without a corner the noise is flat.
    """
    band = float(band_a2_per_hz)
    if corner_hz is None:
        return band, 0.0
    bandwidth, corner = float(bandwidth_hz), float(corner_hz)
    _positive("bandwidth_hz", bandwidth)
    _positive("corner_hz", corner)
    white = band / (1.0 + (bandwidth / corner) ** 2 * (1.0 - math.pi / 4.0) / (math.pi / 4.0))
    return white, white / corner ** 2


def _positive(name, value):
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class DiodeArm:
    """What is known about one photodiode beyond the data sheet.

    A responsivity already contains the reflection of window and chip. A reflectance
    therefore needs an internal quantum efficiency and never goes with a responsivity.
    """
    responsivity_a_per_w: float | None = None
    internal_quantum_efficiency: float | None = None
    reflectance: float = 0.0
    spot_radius_m: float | None = None
    spot_offset_m: float = 0.0
    delay_s: float = 0.0
    time_constant_s: float = 0.0        # series resistance times junction capacitance

    def __post_init__(self):
        if self.responsivity_a_per_w is not None and self.internal_quantum_efficiency is not None:
            raise ValueError("give a responsivity or an internal quantum efficiency, not both")
        if not 0.0 <= self.reflectance < 1.0:
            raise ValueError("reflectance must be at least 0 and below 1")
        if self.reflectance and self.internal_quantum_efficiency is None:
            raise ValueError("a responsivity already contains the reflection")
        if self.spot_radius_m is not None:
            _positive("spot_radius_m", self.spot_radius_m)

    def own_responsivity(self, wavelength_m):
        """The declared responsivity [A/W], None without one."""
        if self.internal_quantum_efficiency is not None:
            return photodetection.photodiode_responsivity_a_per_w(
                self.internal_quantum_efficiency * (1.0 - self.reflectance), wavelength_m)
        return self.responsivity_a_per_w

    def collected(self, active_radius_m):
        """Part of the light that falls on the active area."""
        if self.spot_radius_m is None:
            return 1.0
        return GaussianMode(self.spot_radius_m, WAVELENGTH_M).clipping_transmission(
            active_radius_m, self.spot_offset_m)


@dataclass(frozen=True)
class AmplifierStage:
    """Declared second-order stage; the noise coefficients stay open when not given."""
    natural_frequency_hz: float
    damping: float
    white_a2_per_hz: float | None = None
    quadratic_a2_per_hz3: float = 0.0

    @classmethod
    def from_components(cls, feedback_ohm, gain_bandwidth_hz, input_capacitance_f,
                        feedback_capacitance_f, *, current_noise_a_per_rthz=None,
                        voltage_noise_v_per_rthz=None, temperature_k=296.0):
        natural, damping = photodetection.transimpedance_parameters(
            feedback_ohm, gain_bandwidth_hz, input_capacitance_f, feedback_capacitance_f)
        if current_noise_a_per_rthz is None or voltage_noise_v_per_rthz is None:
            return cls(natural, damping)
        return cls(natural, damping, *photodetection.transimpedance_noise_coefficients(
            feedback_ohm, temperature_k, current_noise_a_per_rthz=current_noise_a_per_rthz,
            voltage_noise_v_per_rthz=voltage_noise_v_per_rthz,
            input_capacitance_f=input_capacitance_f, feedback_capacitance_f=feedback_capacitance_f))


@dataclass(frozen=True)
class Compression:
    """Declared law ``I = R P (1 - (P/P_s)^n)`` and the signal loss that is still accepted."""
    saturation_power_w: float
    exponent: float = 1.0
    signal_loss_limit: float = 0.01

    def __post_init__(self):
        for name in ("saturation_power_w", "exponent", "signal_loss_limit"):
            _positive(name, getattr(self, name))

    def signal_loss(self, power_w):
        return float(photodetection.photodiode_compression(
            power_w, self.saturation_power_w, self.exponent)[1])

    @property
    def power_limit_w(self):
        return self.saturation_power_w * (
            self.signal_loss_limit / (self.exponent + 1.0)) ** (1.0 / self.exponent)


@dataclass(frozen=True)
class SpectrumTable:
    """Measured values on a rising frequency axis, linear between points, NaN outside."""
    frequency_hz: tuple
    values: tuple

    def __post_init__(self):
        for name in ("frequency_hz", "values"):
            object.__setattr__(self, name, tuple(np.asarray(getattr(self, name), dtype=float).tolist()))
        axis = np.asarray(self.frequency_hz)
        if len(axis) < 2 or len(axis) != len(self.values) or np.any(np.diff(axis) <= 0.0) or not (
                np.isfinite(axis).all() and np.isfinite(self.values).all()):
            raise ValueError("a table needs two or more finite points on a rising frequency axis")

    def at(self, frequency_hz):
        return np.interp(np.asarray(frequency_hz, dtype=float), self.frequency_hz, self.values,
                         left=np.nan, right=np.nan)

    def integral(self):
        return float(np.trapezoid(self.values, self.frequency_hz))


@dataclass(frozen=True)
class MeasuredDetector:
    """Bench tables of one gain setting; every entry may stay open.

    The bench gives the product of the amplifier transfer and the arm response. It is
    kept as such: the probe arm carries the transfer and has the response 1.
    """
    gain_v_per_a: float
    source: str
    dark_v2_per_hz: SpectrumTable | None = None
    probe_v2_per_a2: SpectrumTable | None = None
    conjugate_v2_per_a2: SpectrumTable | None = None
    phase_rad: SpectrumTable | None = None      # conjugate minus probe, signed
    responsivities_a_per_w: tuple | None = None

    def __post_init__(self):
        if not self.source:
            raise ValueError("measured tables need their source")
        if (self.probe_v2_per_a2 is None) != (self.conjugate_v2_per_a2 is None):
            raise ValueError("the transfer of both arms is needed")
        for name in ("dark_v2_per_hz", "probe_v2_per_a2", "conjugate_v2_per_a2"):
            table = getattr(self, name)
            if table is not None and min(table.values) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class Limit:
    """One limit. ``scale`` times the given powers meets it."""
    name: str
    value: float
    maximum: float
    unit: str
    scale: float

    @property
    def exceeded(self):
        return self.scale < 1.0


@dataclass(frozen=True)
class PowerWindow:
    """Total power between the clearance floor and the first limit, at a fixed power split."""
    gain_v_per_a: float
    floor_w: float
    ceiling_w: float
    first_limit: Limit
    limits: tuple
    in_band: bool           # the analysis frequency lies below the -3 dB point

    @property
    def is_open(self):
        return self.in_band and self.floor_w < self.ceiling_w


@dataclass(frozen=True)
class BalancedPhotodetector:
    """Two photodiodes, their difference current and one transimpedance stage."""
    setting: GainSetting
    responsivity_a_per_w: float
    noise_responsivity_a_per_w: float
    active_radius_m: float
    density_limit_w_per_cm2: float
    monitor_gain_v_per_a: float = sa.PDB450A_MONITOR_GAIN_V_PER_A
    monitor_max_v: float = sa.PDB450A_MONITOR_MAX_V
    probe: DiodeArm = DiodeArm()
    conjugate: DiodeArm = DiodeArm()
    stage: AmplifierStage | None = None
    compression: Compression | None = None
    measured: MeasuredDetector | None = None
    responsivity_is_declared: bool = False
    dc_coupled: bool = True
    slew_rate_v_per_s: float | None = None

    def __post_init__(self):
        if self.measured is not None and self.measured.gain_v_per_a != self.setting.gain_v_per_a:
            raise ValueError("the measured tables belong to another gain setting")

    @classmethod
    def from_calibration(cls, calibration=None, detection=None, geometry=None, *,
                         data_sheet_noise=False, probe=DiodeArm(), conjugate=DiodeArm(), **changes):
        """The detector of the calibration with the gain of the detection settings.

        ``data_sheet_noise`` multiplies the NEP by the responsivity of the stock diode it
        was stated with. The default keeps the responsivity of the installed diode, as
        every caller has done so far. ``geometry`` supplies the spot of each arm.
        """
        calibration = calibration or default_calibration()
        c = calibration.value
        gain = c("bpd_transimpedance_v_per_a") if detection is None else detection.bpd_gain_v_per_a
        responsivity = (c("pd_responsivity_a_per_w") if geometry is None
                        else geometry.responsivity_a_per_w)
        if geometry is not None:
            spots = {arm.name: arm.spot_radius_m for arm in geometry.arms}
            probe, conjugate = (
                replace(arm, spot_radius_m=spots[name]) if arm.spot_radius_m is None else arm
                for name, arm in (("probe", probe), ("conjugate", conjugate)))
        stock = c("bpd_stock_peak_responsivity_a_per_w")
        return cls(
            setting=gain_setting(gain, calibration),
            responsivity_a_per_w=responsivity,
            noise_responsivity_a_per_w=stock if data_sheet_noise else responsivity,
            active_radius_m=0.5 * c("pd_active_diameter_mm") * 1e-3,
            density_limit_w_per_cm2=c("pd_max_power_density_w_per_cm2"),
            monitor_gain_v_per_a=c("bpd_monitor_conversion_v_per_w") / stock,
            monitor_max_v=c("bpd_monitor_max_v"),
            responsivity_is_declared=bool(
                detection is not None and geometry is not None
                and detection.qe_pct_override is not None),
            probe=probe, conjugate=conjugate, **changes)

    # ---- where each quantity comes from ----
    @property
    def arms(self):
        return self.probe, self.conjugate

    @property
    def routes(self):
        """Source of every quantity, one of ROUTES."""
        m, own = self.measured, [arm.own_responsivity(WAVELENGTH_M) for arm in self.arms]
        timing = any(arm.delay_s or arm.time_constant_s for arm in self.arms)
        stage = self.stage is not None

        def first(measured, declared):
            return "measured" if measured else "declared" if declared else "datasheet"

        return {
            "responsivity": first(m and m.responsivities_a_per_w,
                                  self.responsivity_is_declared or any(v is not None for v in own)),
            "transfer": first(m and m.probe_v2_per_a2, stage),
            "electronics": first(m and m.dark_v2_per_hz,
                                 stage and self.stage.white_a2_per_hz is not None),
            "arm magnitude": first(m and m.probe_v2_per_a2, timing),
            "arm phase": first(m and m.phase_rad, timing),
        }

    @property
    def route_label(self):
        used = set(self.routes.values())
        return " + ".join(name for name in ROUTES if name in used)

    # ---- light to current ----
    @property
    def responsivities_a_per_w(self):
        """External responsivity of each arm for the light at its window.

        A measured one was found with the light on the diode, so nothing is taken off again.
        """
        if self.measured is not None and self.measured.responsivities_a_per_w is not None:
            return tuple(self.measured.responsivities_a_per_w)
        values = []
        for arm in self.arms:
            own = arm.own_responsivity(WAVELENGTH_M)
            values.append((self.responsivity_a_per_w if own is None else own)
                          * arm.collected(self.active_radius_m))
        return tuple(values)

    @property
    def efficiencies(self):
        """Detected photoelectrons per photon at the window, each arm."""
        return tuple(photodetection.photodiode_quantum_efficiency(r, WAVELENGTH_M)
                     for r in self.responsivities_a_per_w)

    def currents_a(self, powers_w):
        return tuple(r * float(p) for r, p in zip(self.responsivities_a_per_w, powers_w, strict=True))

    # ---- frequency dependence ----
    def power_gain(self, frequency_hz):
        """``|Z(f)|^2`` [V^2/A^2] from the difference current to the RF output, high impedance."""
        frequency = np.asarray(frequency_hz, dtype=float)
        if self.measured is not None and self.measured.probe_v2_per_a2 is not None:
            return self.measured.probe_v2_per_a2.at(frequency)
        gain2 = self.setting.gain_v_per_a ** 2
        if self.stage is not None:
            return gain2 * np.abs(photodetection.transimpedance_shape(
                frequency, self.stage.natural_frequency_hz, self.stage.damping)) ** 2
        return gain2 * sa.single_pole_power_response(frequency, self.setting.bandwidth_hz)

    @property
    def corner_hz(self):
        """-3 dB frequency; of a measured transfer, the first point below half of its start."""
        if self.measured is not None and self.measured.probe_v2_per_a2 is not None:
            table = self.measured.probe_v2_per_a2
            below = np.flatnonzero(np.asarray(table.values) < 0.5 * table.values[0])
            return table.frequency_hz[below[0]] if below.size else table.frequency_hz[-1]
        if self.stage is not None:
            return photodetection.transimpedance_figures(
                self.stage.natural_frequency_hz, self.stage.damping)[0]
        return self.setting.bandwidth_hz

    def arm_response(self, frequency_hz):
        """Complex response of the two arms, shape ``(frequency, 2)``."""
        h = photodetection.photodiode_arm_response(
            frequency_hz, [arm.delay_s for arm in self.arms],
            [arm.time_constant_s for arm in self.arms])
        m = self.measured
        if m is None or (m.probe_v2_per_a2 is None and m.phase_rad is None):
            return h
        frequency = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
        ratio = h[:, 1] / h[:, 0]
        magnitude, phase = np.abs(ratio), np.angle(ratio)
        if m.probe_v2_per_a2 is not None:
            magnitude = np.sqrt(m.conjugate_v2_per_a2.at(frequency) / m.probe_v2_per_a2.at(frequency))
        if m.phase_rad is not None:
            phase = m.phase_rad.at(frequency)
        return np.stack([np.ones_like(ratio), magnitude * np.exp(1j * phase)], axis=-1)

    @property
    def amplifier_noise_a_per_rthz(self):
        """Current noise of the amplifier from its data-sheet NEP, a figure for the whole band."""
        return photodetection.noise_equivalent_current(
            self.setting.nep_w_per_rthz, self.noise_responsivity_a_per_w)

    @property
    def amplifier_noise_coefficients(self):
        """``(A, B)`` of the data-sheet route, ``A + B f^2`` [A^2/Hz, A^2/Hz^3].

        The band figure is spread by the noise corner of the setting; a setting without a
        corner keeps it flat.
        """
        return band_noise_coefficients(self.amplifier_noise_a_per_rthz ** 2,
                                       self.setting.bandwidth_hz, self.setting.dark_corner_hz)

    def dark_psd(self, frequency_hz):
        """Electronic noise referred to the difference current [A^2/Hz], one-sided.

        On the data-sheet route ``A + B f^2`` with the NEP as the band figure, flat at a
        gain without a noise corner.
        """
        frequency = np.asarray(frequency_hz, dtype=float)
        if self.measured is not None and self.measured.dark_v2_per_hz is not None:
            return self.measured.dark_v2_per_hz.at(frequency) / self.power_gain(frequency)
        if self.stage is not None and self.stage.white_a2_per_hz is not None:
            return photodetection.amplifier_noise_psd(
                frequency, self.stage.white_a2_per_hz, self.stage.quadratic_a2_per_hz3)
        return photodetection.amplifier_noise_psd(frequency, *self.amplifier_noise_coefficients)

    def electronic_noise_a_per_rthz(self, frequency_hz=ANALYSIS_FREQUENCY_HZ):
        """Electronic current noise at one frequency [A/sqrt(Hz)]."""
        return math.sqrt(float(np.atleast_1d(self.dark_psd(frequency_hz))[0]))

    def shot_psd(self, frequency_hz, powers_w):
        """Shot noise of the light on both diodes in the difference current [A^2/Hz]."""
        weights = np.abs(self.arm_response(frequency_hz)) ** 2
        return photodetection.shot_noise_current_psd(weights @ np.asarray(self.currents_a(powers_w)))

    def clearance_db(self, frequency_hz, powers_w):
        """Shot noise over electronic noise, per frequency."""
        ratio = self.shot_psd(frequency_hz, powers_w) / np.atleast_1d(self.dark_psd(frequency_hz))
        with np.errstate(divide="ignore"):
            return decibel.power_db_array(ratio)

    def compressed(self, powers_w):
        """Whether the declared law loses more of the signal than accepted."""
        return self.compression is not None and any(
            self.compression.signal_loss(p) > self.compression.signal_loss_limit for p in powers_w)

    def detector_response(self, rf_hz, *, powers_w=None, upstream_transmissions=(1.0, 1.0)):
        """The detector as the readout law takes it.

        ``upstream_transmissions`` is the optical transmission of each arm from the plane
        of the light in the readout to the diode windows, applied here once.
        """
        if self.compression is not None:
            if powers_w is None:
                raise NotAvailable("a declared compression needs the power on each diode")
            if self.compressed(powers_w):
                raise NotAvailable("the photodiode is compressed beyond the accepted signal loss")
        frequency = np.atleast_1d(np.asarray(rf_hz, dtype=float))
        response, dark = self.arm_response(frequency), self.dark_psd(frequency)
        if not (np.isfinite(response).all() and np.isfinite(dark).all()):
            raise NotAvailable("the frequency lies outside a measured table")
        return DetectorResponse(
            sa.validate_rf_axis(frequency),
            [eta * float(t) for eta, t in zip(self.efficiencies, upstream_transmissions, strict=True)],
            response, 1.0, dark, "SABES balanced detector: " + self.route_label)

    # ---- limits ----
    def output_noise_rms_v(self, powers_w):
        """Noise voltage of the RF output over its whole band, or over a measured one."""
        currents = np.asarray(self.currents_a(powers_w))
        shot = float(photodetection.shot_noise_current_psd(currents.sum()))
        return math.sqrt(self._dark_v2 + shot * self._band_v2_hz)

    @property
    def _band_v2_hz(self):
        m = self.measured
        if m is not None and m.probe_v2_per_a2 is not None:
            return m.probe_v2_per_a2.integral()
        gain2 = self.setting.gain_v_per_a ** 2
        if self.stage is not None:
            return gain2 * photodetection.transimpedance_band_integrals(
                self.stage.natural_frequency_hz, self.stage.damping)[0]
        return gain2 * 0.5 * math.pi * self.setting.bandwidth_hz

    @property
    def _dark_v2(self):
        m, stage = self.measured, self.stage
        if m is not None and m.dark_v2_per_hz is not None:
            return m.dark_v2_per_hz.integral()
        if stage is not None and stage.white_a2_per_hz is not None:
            flat, quadratic = photodetection.transimpedance_band_integrals(
                stage.natural_frequency_hz, stage.damping)
            return self.setting.gain_v_per_a ** 2 * (
                stage.white_a2_per_hz * flat + stage.quadratic_a2_per_hz3 * quadratic)
        if self.setting.output_noise_rms_v is not None:
            return self.setting.output_noise_rms_v ** 2
        return self.amplifier_noise_a_per_rthz ** 2 * self._band_v2_hz

    def limits(self, powers_w, *, noise_peak_factor=5.0):
        """Every limit at the given window powers, the one met first in front."""
        powers = [float(p) for p in powers_w]
        if len(powers) != 2 or not all(math.isfinite(p) and p >= 0.0 for p in powers) or not any(powers):
            raise ValueError("two finite non-negative powers required, one above zero")
        currents, found = self.currents_a(powers), []

        def linear(name, value, maximum, unit):
            found.append(Limit(name, value, maximum, unit,
                               maximum / value if value > 0.0 else math.inf))

        gain, swing = self.setting.gain_v_per_a, self.setting.rf_swing_v
        i_max = sa.rf_saturation_current_a(gain, max_swing_v=swing)
        steady = abs(currents[0] - currents[1]) * gain if self.dc_coupled else 0.0
        noise = float(noise_peak_factor) * self.output_noise_rms_v(powers)
        found.append(Limit("RF output swing", steady + noise, i_max * gain, "V",
                           self._swing_scale(steady, sum(currents), i_max * gain, noise_peak_factor)))
        for name, power, current, arm in zip(("probe", "conjugate"), powers, currents, self.arms):
            linear(f"{name} Monitor output", sa.monitor_voltage_v(
                current, monitor_gain_v_per_a=self.monitor_gain_v_per_a), self.monitor_max_v, "V")
            linear(f"{name} damage", power, DAMAGE_POWER_W, "W")
            if arm.spot_radius_m is not None:
                linear(f"{name} power density", beam.peak_intensity(power, arm.spot_radius_m) / 1e4,
                       self.density_limit_w_per_cm2, "W/cm²")
            if self.compression is not None:
                linear(f"{name} compression", power, self.compression.power_limit_w, "W")
        if self.slew_rate_v_per_s is not None:
            # The noise at the corner frequency, as if all of it moved there.
            linear("slew rate", 2.0 * math.pi * self.corner_hz * noise, self.slew_rate_v_per_s, "V/s")
        return tuple(sorted(found, key=lambda limit: limit.scale))

    def _swing_scale(self, steady_v, current_a, swing_v, peak_factor):
        """Factor on both powers at which ``a s + k sqrt(n + b s)`` reaches the swing."""
        k2 = float(peak_factor) ** 2
        n = k2 * self._dark_v2
        b = k2 * float(photodetection.shot_noise_current_psd(current_a)) * self._band_v2_hz
        room = swing_v ** 2 - n
        if room <= 0.0:
            return 0.0
        half = steady_v * swing_v + 0.5 * b
        # Smaller root of a^2 s^2 - 2 half s + room = 0, with half^2 - a^2 room written out
        # so that nothing cancels.
        root = half + math.sqrt(b * (steady_v * swing_v + 0.25 * b) + steady_v ** 2 * n)
        return room / root if root > 0.0 else math.inf

    def power_window(self, powers_w, *, analysis_frequency_hz=ANALYSIS_FREQUENCY_HZ, clearance_db=10.0,
                     noise_peak_factor=5.0):
        """The usable range of total power at the power split of ``powers_w``."""
        limits = self.limits(powers_w, noise_peak_factor=noise_peak_factor)
        total = float(sum(powers_w))
        have = float(self.clearance_db([analysis_frequency_hz], powers_w)[0])
        return PowerWindow(
            gain_v_per_a=self.setting.gain_v_per_a,
            floor_w=total * decibel.from_db(float(clearance_db) - have),
            ceiling_w=total * limits[0].scale, first_limit=limits[0], limits=limits,
            in_band=float(analysis_frequency_hz) <= self.corner_hz)

    def at_gain(self, gain_v_per_a, calibration=None):
        """The same diodes at another gain. A stage and tables belong to one gain only."""
        if float(gain_v_per_a) == self.setting.gain_v_per_a:
            return self
        return replace(self, setting=gain_setting(gain_v_per_a, calibration), stage=None, measured=None)


def gain_map(detector, powers_w, calibration=None, **options):
    """One power window for every position of the gain switch."""
    return tuple(detector.at_gain(gain, calibration).power_window(powers_w, **options)
                 for gain in GAIN_SETTINGS)
