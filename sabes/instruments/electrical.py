"""Photodiode, oscilloscope, and spectrum-analyser models.

Scan traces use the steady-state sweep. Time traces sample an input PSD. The
spectrum-analyser trace combines detector noise and supplied source PSDs; it is
synthetic because the atomic model has no frequency-dependent covariance.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import lfilter

from gabes import decibel
from gabes.detection import noise_equivalent_current
from gabes.spectrum_analyzer import (
    DSA875_DANL_BANDS_DBM_PER_HZ,
    PDB450A_MONITOR_BANDWIDTH_HZ,
    PDB450A_MONITOR_GAIN_V_PER_A,
    PDB450A_MONITOR_MAX_V,
    PDB450A_MONITOR_NOISE_RMS_V,
    check_monitor_saturation,
    check_rf_saturation,
    rf_output_max_swing_v,
)

from ..balanced_detector import ANALYSIS_FREQUENCY_HZ, BalancedPhotodetector, band_noise_coefficients
from .base import (COMPUTED, HEAD_OPTICAL, HEAD_PHOTOCURRENT,
                   PhotocurrentSignal, Quantity, Reading, SYNTHESISED,
                   Trace, shot_noise_a_per_rthz)

#: The detector of the default calibration. The photodiode's defaults are its values.
_DEFAULT_DETECTOR = BalancedPhotodetector.from_calibration()


@dataclass(frozen=True)
class Photodiode:
    """Beam in, photocurrent out. The head the electrical instruments need.

    The defaults are those of the balanced detector of the default calibration;
    ``from_detector`` copies another detector. The RF swing stays unset unless given.
    """
    head = HEAD_OPTICAL
    name: str = "Photodiode"
    responsivity_a_per_w: float = _DEFAULT_DETECTOR.responsivity_a_per_w
    transimpedance_v_per_a: float = _DEFAULT_DETECTOR.setting.gain_v_per_a
    bandwidth_hz: float = _DEFAULT_DETECTOR.setting.bandwidth_hz
    nep_w_per_rthz: float = _DEFAULT_DETECTOR.setting.nep_w_per_rthz
    dark_corner_hz: float | None = _DEFAULT_DETECTOR.setting.dark_corner_hz
    rf_max_swing_v: float | None = None
    monitor_gain_v_per_a: float = PDB450A_MONITOR_GAIN_V_PER_A
    monitor_max_v: float = PDB450A_MONITOR_MAX_V
    monitor_bandwidth_hz: float = PDB450A_MONITOR_BANDWIDTH_HZ
    monitor_noise_rms_v: float = PDB450A_MONITOR_NOISE_RMS_V

    @classmethod
    def from_detector(cls, detector, *, monitor_bandwidth_hz=PDB450A_MONITOR_BANDWIDTH_HZ,
                      monitor_noise_rms_v=PDB450A_MONITOR_NOISE_RMS_V, **changes):
        """The photodiode with the responsivity, gain setting and monitor of a
        ``BalancedPhotodetector``. The monitor's bandwidth and noise are not part of it."""
        setting = detector.setting
        return cls(responsivity_a_per_w=detector.responsivity_a_per_w,
                   transimpedance_v_per_a=setting.gain_v_per_a,
                   bandwidth_hz=setting.bandwidth_hz,
                   nep_w_per_rthz=setting.nep_w_per_rthz,
                   dark_corner_hz=setting.dark_corner_hz,
                   rf_max_swing_v=setting.rf_swing_v,
                   monitor_gain_v_per_a=detector.monitor_gain_v_per_a,
                   monitor_max_v=detector.monitor_max_v,
                   monitor_bandwidth_hz=monitor_bandwidth_hz,
                   monitor_noise_rms_v=monitor_noise_rms_v, **changes)

    @property
    def electronic_noise_coefficients(self):
        """``(A, B)`` of ``A + B f^2``: the NEP as the band figure, spread by the noise corner."""
        return band_noise_coefficients(
            noise_equivalent_current(self.nep_w_per_rthz, self.responsivity_a_per_w) ** 2,
            self.bandwidth_hz, self.dark_corner_hz)

    @property
    def electronic_noise_a_per_rthz(self):
        """Electronic current noise at the analysis frequency."""
        white, quadratic = self.electronic_noise_coefficients
        return math.sqrt(white + quadratic * ANALYSIS_FREQUENCY_HZ ** 2)

    def convert(self, beam) -> PhotocurrentSignal:
        power = beam.total_power_w
        current = self.responsivity_a_per_w * power
        return PhotocurrentSignal(
            optical_power_w=power,
            responsivity_a_per_w=self.responsivity_a_per_w,
            dc_current_a=current,
            shot_noise_a_per_rthz=shot_noise_a_per_rthz(
                self.responsivity_a_per_w, power),
            electronic_noise_a_per_rthz=self.electronic_noise_a_per_rthz,
            electronic_noise_coefficients=self.electronic_noise_coefficients,
            transimpedance_v_per_a=self.transimpedance_v_per_a,
            bandwidth_hz=self.bandwidth_hz,
            label=self.name,
            rf_max_swing_v=self.rf_max_swing_v,
            monitor_gain_v_per_a=self.monitor_gain_v_per_a,
            monitor_max_v=self.monitor_max_v,
            monitor_bandwidth_hz=self.monitor_bandwidth_hz,
            monitor_noise_rms_v=self.monitor_noise_rms_v,
        )

    def measure(self, beam, *, reference_current_a=None) -> Reading:
        signal = self.convert(beam)
        warnings = []
        rf_swing = (
            float(self.rf_max_swing_v)
            if self.rf_max_swing_v is not None
            else rf_output_max_swing_v(self.transimpedance_v_per_a)
        )
        balanced = reference_current_a is not None
        rf_sat, _, _, rf_msg = check_rf_saturation(
            signal.dc_current_a,
            float(reference_current_a) if balanced else None,
            transimpedance_v_per_a=self.transimpedance_v_per_a,
            balanced=balanced,
            max_swing_v=rf_swing,
        )
        if rf_sat and rf_msg is not None:
            warnings.append(rf_msg)
        mon_sat, _, mon_msg = check_monitor_saturation(
            self.name,
            signal.dc_current_a,
            monitor_gain_v_per_a=self.monitor_gain_v_per_a,
            monitor_max_v=self.monitor_max_v,
        )
        if mon_sat and mon_msg is not None:
            warnings.append(mon_msg)

        i_rf = (
            signal.dc_current_a - float(reference_current_a)
            if balanced
            else signal.dc_current_a
        )
        rf_voltage_v = float(np.clip(i_rf * self.transimpedance_v_per_a, -rf_swing, rf_swing))
        monitor_voltage_v = float(
            np.clip(signal.dc_current_a * self.monitor_gain_v_per_a, 0.0, self.monitor_max_v)
        )
        quantities = (
            Quantity("Optical power", signal.optical_power_w * 1e6, "µW"),
            Quantity("Photocurrent", signal.dc_current_a * 1e6, "µA"),
            Quantity("Monitor output", monitor_voltage_v, "V"),
            Quantity("RF output", rf_voltage_v, "V"),
            Quantity("Shot noise", signal.shot_noise_a_per_rthz * 1e12,
                     "pA/√Hz"),
            Quantity("Amplifier noise",
                     signal.electronic_noise_a_per_rthz * 1e12, "pA/√Hz"),
            Quantity("Clearance", signal.clearance_db, "dB",
                     "Shot noise above the amplifier floor; detector headroom "
                     "only, independent of any atomic squeezing claim."),
        )
        return Reading(self.name, quantities, None, tuple(warnings), COMPUTED)


@dataclass(frozen=True)
class Oscilloscope:
    """Two modes, and they are not equally trustworthy -- see the module note."""
    head = HEAD_PHOTOCURRENT
    name: str = "Oscilloscope"

    def scan(self, signal, x, optical_power_w, *, x_label="Probe detuning",
             x_unit="GHz") -> Reading:
        """A swept-laser trace: what a scope actually shows in this experiment.

        `optical_power_w` is the power reaching the diode at each sweep point,
        which the Bloch solve supplies. Nothing here is reconstructed.
        """
        x = np.asarray(x, dtype=float)
        power = np.asarray(optical_power_w, dtype=float)
        volts_raw = power * signal.responsivity_a_per_w * signal.monitor_gain_v_per_a
        mon_max = float(signal.monitor_max_v)
        volts = np.minimum(volts_raw, mon_max)
        warnings = ()
        if np.any(volts_raw > mon_max):
            warnings = (
                f"Monitor output clipped at {mon_max:.3g} V "
                f"(peak unclipped {float(np.max(volts_raw)):.3g} V)",
            )
        quantities = (
            Quantity("Sweep span", float(x.max() - x.min()), x_unit),
            Quantity("Peak", float(volts.max()), "V"),
            Quantity("Trough", float(volts.min()), "V"),
            Quantity("Contrast", float(volts.max() - volts.min()), "V"),
        )
        trace = Trace(x=x, series={"signal": volts}, x_label=x_label,
                      x_unit=x_unit, y_label="Monitor output", y_unit="V")
        return Reading(self.name, quantities, trace, warnings, COMPUTED,
                       note="Swept-laser trace, computed from the Bloch solve.")

    def timeseries(self, signal, *, duration_s=2e-5, sample_rate_hz=5e7,
                   excess_a_per_rthz=0.0, seed=0) -> Reading:
        """Stationary single-pole noise trace at the Monitor +/- output (high-Z).

        Uses shot noise converted through the Monitor gain plus the Monitor
        electronic voltage noise (never the RF amplifier NEP), shaped by a
        stationary Ornstein-Uhlenbeck process with corner ``monitor_bandwidth_hz``.
        """
        count = max(int(duration_s * sample_rate_hz), 16)
        rng = np.random.default_rng(seed)
        g_mon = float(signal.monitor_gain_v_per_a)
        f_c = float(signal.monitor_bandwidth_hz)
        mon_max = float(signal.monitor_max_v)
        enbw_hz = 0.5 * math.pi * f_c

        s_shot_v0 = (
            (signal.shot_noise_a_per_rthz * g_mon) ** 2
            + (float(excess_a_per_rthz) * g_mon) ** 2
        )
        s_elec_v0 = (float(signal.monitor_noise_rms_v) ** 2) / enbw_hz
        s_v0 = s_shot_v0 + s_elec_v0
        sigma_v = math.sqrt(s_v0 * enbw_hz)

        dt = 1.0 / float(sample_rate_hz)
        phi = math.exp(-2.0 * math.pi * f_c * dt)
        eps = rng.standard_normal(count)
        inputs = np.empty(count, dtype=float)
        inputs[0] = sigma_v * eps[0]
        if count > 1:
            inputs[1:] = sigma_v * math.sqrt(max(1.0 - phi * phi, 0.0)) * eps[1:]
        noise_v = lfilter([1.0], [1.0, -phi], inputs)

        dc_raw = signal.dc_current_a * g_mon
        volts_raw = dc_raw + noise_v
        volts = np.minimum(volts_raw, mon_max)
        warnings = ()
        if np.any(volts_raw > mon_max):
            warnings = (
                f"Monitor output clipped at {mon_max:.3g} V "
                f"(peak unclipped {float(np.max(volts_raw)):.3g} V)",
            )
        time = np.arange(count) / float(sample_rate_hz)

        quantities = (
            Quantity("DC level", float(np.clip(dc_raw, 0.0, mon_max)), "V"),
            Quantity("RMS noise", sigma_v * 1e3, "mV"),
            Quantity("Noise density", math.sqrt(s_v0) * 1e9, "nV/√Hz"),
            Quantity("Bandwidth", f_c / 1e6, "MHz"),
        )
        trace = Trace(x=time * 1e6, series={"signal": volts},
                      x_label="Time", x_unit="µs",
                      y_label="Monitor output", y_unit="V")
        return Reading(
            self.name, quantities, trace, warnings, SYNTHESISED,
            note="Samples drawn from the modelled noise PSD — statistically "
                 "correct, but it says nothing the PSD did not already.")


@dataclass(frozen=True)
class SpectrumAnalyzer:
    """Detector-headroom view against RF frequency.

    Shot-noise and electronics traces apply to any photodiode signal. Twin-beam
    diagnostic traces are added only when ``gain_referred_noise_db`` is supplied.
    No atomic covariance is present, so this is not a squeezing spectrum.
    """
    head = HEAD_PHOTOCURRENT
    name: str = "Spectrum analyser"
    start_hz: float = 1.0e5
    stop_hz: float = 5.0e6
    points: int = 401
    resolution_bandwidth_hz: float = 3.0e4
    #: Optional illustrative low-frequency transfer corner; never evidence for
    #: atomic noise. Zero by default.
    technical_corner_hz: float = 0.0

    def analyze(self, signal, gain_referred_noise_db=None, *, total_power_w=None,
                noise_model=None, pump_leakage_dbm=None, pump_rin_db_per_hz=None,
                eom_noise=None) -> Reading:
        """Build a detector spectrum from the supplied powers and PSDs (SA02F).

        Uses the shared ``gabes.spectrum_analyzer`` arithmetic:
        - ``open_circuit`` 50 ohm conversion (5e4 V/A for a 1e5 V/A high-Z
          amplifier, -6.0206 dB relative to misused loaded 1e5 V/A; Photodiode
          and Oscilloscope stay at high-Z 1e5 V/A).
        - Aggregate pump leakage shot noise is included in the all-light shot
          reference strictly once.
        - Dark floor (electronics) is kept distinct from optical backgrounds.
        - Diagnostic margin uses the signed linear signal / background ratio.
        """
        from gabes import spectrum_analyzer as sa

        frequency = np.linspace(self.start_hz, self.stop_hz, self.points)
        response = sa.single_pole_power_response(frequency, signal.bandwidth_hz)
        resp_a_per_w = float(signal.responsivity_a_per_w)
        bandwidth = self.resolution_bandwidth_hz

        if eom_noise is not None:
            wanted_power_w = max(float(eom_noise.desired_twin_detector_power_w), 0.0)
            unwanted_eom_w = max(float(eom_noise.unwanted_detector_power_w), 0.0)
            unwanted_eom_i = resp_a_per_w * unwanted_eom_w
            eom_rin_psd = max(float(eom_noise.classical_rin_psd_a2_per_hz), 0.0)
        else:
            wanted_power_w = max(
                float(total_power_w if total_power_w is not None else signal.optical_power_w),
                0.0)
            unwanted_eom_i = 0.0
            eom_rin_psd = 0.0

        leak_i = 0.0
        leak_rin_per_hz = 0.0
        if pump_leakage_dbm is not None and np.isfinite(pump_leakage_dbm):
            leak_w = decibel.dbm_to_watt(float(pump_leakage_dbm))
            leak_i = resp_a_per_w * leak_w
            if pump_rin_db_per_hz is not None and np.isfinite(pump_rin_db_per_hz):
                leak_rin_per_hz = decibel.from_db(float(pump_rin_db_per_hz))

        background = sa.OpticalBackgroundSpec(
            aggregate_leakage_current_a=leak_i,
            aggregate_leakage_rin_per_hz=leak_rin_per_hz,
            probe_extra_current_a=unwanted_eom_i,
            extra_rin_psd_a2_per_hz=eom_rin_psd,
            label="sa02f_background",
        )
        elec_psd, elec_quadratic = signal.electronic_psd_coefficients
        budget = sa.compute_reference_budget(
            sa.ArmOperatingState("probe", resp_a_per_w * wanted_power_w,
                                 optical_power_w=wanted_power_w),
            sa.ArmOperatingState("conjugate", 0.0, optical_power_w=0.0),
            electronic_dark_psd_a2_per_hz=elec_psd,
            electronic_dark_quadratic_a2_per_hz3=elec_quadratic,
            background=background,
            mode="balanced",
            plane="photodiode_current",
        )

        # Open-circuit 50 ohm analyser conversion (halves high-Z 1e5 -> 5e4 V/A).
        def psd_to_dbm(current_psd_scalar):
            p_psd, _ = sa.current_psd_to_loaded_power_psd(
                current_psd_scalar * response,
                signal.transimpedance_v_per_a,
                50.0,
                gain_convention="open_circuit",
                output_impedance_ohm=50.0,
            )
            return sa.watts_to_dbm(p_psd * bandwidth)

        shot_psd = budget.all_light_shot_psd_a2_per_hz
        wanted_shot_psd = budget.wanted_shot_psd_a2_per_hz
        dark_psd = budget.dark_total_psd_a2_per_hz + elec_quadratic * frequency ** 2
        leak_rin_psd = max(budget.background_rin_psd_a2_per_hz - eom_rin_psd, 0.0)
        dark_plus_leak_psd = dark_psd + budget.leakage_shot_psd_a2_per_hz + leak_rin_psd

        snl = psd_to_dbm(shot_psd)
        dark = psd_to_dbm(dark_psd)
        bg_level = psd_to_dbm(dark_plus_leak_psd)

        total_clearance = budget.clearance_db
        wanted_contrast = budget.wanted_over_background_db
        if elec_quadratic:
            # The budget holds the low-frequency noise; read the ratios where the
            # quantities below are read, at the first frequency.
            first = dark_psd[0] - budget.dark_total_psd_a2_per_hz
            if total_clearance is not None:
                total_clearance = decibel.power_db(shot_psd / dark_psd[0])
            if wanted_contrast is not None:
                wanted_contrast = decibel.power_db(wanted_shot_psd / (
                    budget.dark_total_psd_a2_per_hz + first + budget.leakage_shot_psd_a2_per_hz
                    + budget.background_rin_psd_a2_per_hz))
        clr_val = float(total_clearance) if total_clearance is not None else float("nan")

        quantities = [
            Quantity("Shot-noise level", float(snl[0]), "dBm",
                     "All-light shot reference including unpaired EOM and aggregate leakage shot once."),
            Quantity("Noise floor", float(dark[0]), "dBm",
                     "Detector electronics dark floor."),
            Quantity("Total clearance (all-light / dark)", clr_val, "dB",
                     "All-light shot noise above the detector dark floor."),
            Quantity("Resolution bandwidth", bandwidth / 1e3, "kHz"),
        ]
        if wanted_contrast is not None:
            quantities.append(Quantity(
                "Wanted / background contrast", float(wanted_contrast), "dB",
                "Wanted twin-beam shot noise relative to dark plus optical background."))
        if pump_leakage_dbm is not None:
            quantities.extend((
                Quantity("Background (dark + leak)", float(bg_level[0]), "dBm",
                         "Detector dark floor plus aggregate pump leakage shot and RIN when supplied."),
                Quantity("Pump leakage", float(pump_leakage_dbm), "dBm",
                         "Observed at the detector, not derived from geometry."),
                Quantity("Pump RIN", float(pump_rin_db_per_hz)
                         if pump_rin_db_per_hz is not None else float("nan"),
                         "dBc/Hz", "Applied only when supplied."),
            ))
        warnings = []
        if shot_psd <= 0.0:
            warnings.append(
                "no optical current; shot-noise clearance and contrast ratios are unavailable")
        series = {"shot-noise level": snl, "noise floor": dark}
        if pump_leakage_dbm is not None:
            series["background"] = bg_level
        if gain_referred_noise_db is not None:
            diagnostic = np.full_like(frequency, float(gain_referred_noise_db))
            if self.technical_corner_hz > 0:
                spoil = 1.0 / (1.0 + (self.technical_corner_hz / frequency) ** 2)
                diagnostic *= spoil
            baseline = decibel.from_db(diagnostic)

            # Apply the diagnostic factor only to wanted twin shot; add unpaired
            # EOM shot, leak shot, EOM RIN, leak RIN and dark strictly once.
            shot_only_psd_arr = (
                baseline * wanted_shot_psd
                + budget.extra_arm_shot_psd_a2_per_hz
                + budget.leakage_shot_psd_a2_per_hz
            )
            rin_loaded_psd_arr = shot_only_psd_arr + eom_rin_psd
            observed_psd_arr = rin_loaded_psd_arr + leak_rin_psd + dark_psd

            # Convert to analyser dBm at 50 ohm with detector roll-off.
            def psd_arr_to_dbm(psd_arr):
                p_psd, _ = sa.current_psd_to_loaded_power_psd(
                    psd_arr * response,
                    signal.transimpedance_v_per_a,
                    50.0,
                    gain_convention="open_circuit",
                    output_impedance_ohm=50.0,
                )
                return sa.watts_to_dbm(p_psd * bandwidth)

            diagnostic_level = psd_arr_to_dbm(shot_only_psd_arr)
            shot_only_level = diagnostic_level
            rin_loaded_level = psd_arr_to_dbm(rin_loaded_psd_arr)
            observed = psd_arr_to_dbm(observed_psd_arr)

            quantities.insert(1, Quantity(
                "Gain-diagnostic level", float(diagnostic_level[0]), "dBm",
                "Algebraic overlay only; physical squeezing unavailable."))
            diag_after_elec = (float(observed[0] - snl[0])
                               if np.isfinite(snl[0]) and np.isfinite(observed[0])
                               else float("nan"))
            quantities.append(Quantity(
                "Diagnostic after electronics", diag_after_elec, "dB",
                "Detector-headroom overlay; not an atomic noise spectrum."))
            series.update({"gain diagnostic": diagnostic_level,
                           "diagnostic + electronics": observed})

            if eom_noise is not None:
                rin_loaded_offset_db = (
                    float(rin_loaded_level[0] - snl[0])
                    if np.isfinite(snl[0]) and np.isfinite(rin_loaded_level[0])
                    else float("nan"))
                quantities.extend((
                    Quantity("EOM unwanted-mode RIN", eom_noise.rin_db_per_hz,
                             "dBc/Hz"),
                    Quantity("EOM fractional intensity RMS",
                             100.0 * eom_noise.fractional_intensity_rms, "%"),
                    Quantity("Unwanted EOM power",
                             eom_noise.unwanted_detector_power_w * 1e9, "nW"),
                    Quantity("Classical EOM RIN excess",
                             eom_noise.classical_rin_excess_sql, "×SQL"),
                    Quantity("RIN-loaded diagnostic",
                             rin_loaded_offset_db, "dB"),
                ))
                series.update({
                    "EOM shot-noise-only": shot_only_level,
                    "EOM RIN-loaded": rin_loaded_level,
                })

            # Signed margin from disjoint signal vs dark+leak background at marker.
            sig_lin0 = float(
                baseline[0] * wanted_shot_psd
                + budget.extra_arm_shot_psd_a2_per_hz
                + eom_rin_psd
            )
            bg_lin0 = float(dark_plus_leak_psd[0])
            if sig_lin0 > 0.0 and bg_lin0 > 0.0:
                margin_db = float(decibel.power_db_array(sig_lin0 / bg_lin0))
                if margin_db < 6.0:
                    warnings.append(
                        f"the diagnostic overlay sits {margin_db:.1f} dB above the "
                        "noise floor; electronics dominate below about 6 dB")
        trace = Trace(
            x=frequency / 1e6,
            series=series,
            x_label="RF frequency", x_unit="MHz",
            y_label="Noise power", y_unit="dBm",
        )
        if gain_referred_noise_db is None:
            note = "Computed detector noise levels for this beam."
        elif noise_model is None:
            note = ("MEAN_FIELD_DIAGNOSTIC / PHYSICAL_SQUEEZING_UNAVAILABLE. "
                    "The RF shape is not measured or modeled.")
        else:
            note = (f"{noise_model} supplies a scalar NF for the synthetic detector-headroom "
                    "overlay. RF source shape and bandwidth are unavailable.")
        return Reading(self.name, tuple(quantities), trace, tuple(warnings),
                       SYNTHESISED, note=note)


@dataclass(frozen=True)
class BenchSpectrumAnalyzer:
    """SA03/SA04 opt-in bench view adapter wrapping ``gabes.spectrum_analyzer``.

    Uses Sim et al. (2025) Fig. 3(a) and Rigol DSA875 defaults: 0-4 MHz,
    601 points, RBW 30 kHz, VBW 300 Hz, auto sweep time
    ``2.5 * span / (RBW * VBW)``, typical nominal band floor table
    (-120 dBm/Hz 9-100 kHz, -138 dBm/Hz 0.1-5 MHz, -144 dBm/Hz 5 MHz-1.5 GHz;
    preamp off, 0 dB atten., upper limits per band, no log-bias correction),
    9 kHz lower band masked, and ``open_circuit`` gain convention for the
    PDB450A (50 ohm output into 50 ohm load halves the high-Z transimpedance
    gain, 5e4 V/A, -6.02 dB).  A typed ``sa_danl_dbm_per_hz`` value overrides
    the band table with a flat floor across the span.  The DSA875 RBW filter is
    Gaussian (ideal ENBW is ~0.27 dB above rectangular); rectangular IF is kept
    until SA10.  SA02F aligned ``SpectrumAnalyzer.analyze(...)`` with the shared
    ``gabes.spectrum_analyzer`` open-circuit 50 ohm arithmetic (without SA floor).

    The electronic noise of the detector is ``A + B f^2`` before the one-pole
    response (`sabes.balanced_detector`), so the dark trace rises with
    frequency while the shot noise falls, as in the published Fig. 3(a). The
    analyser floor is added here once and never in the detector term.
    """
    head = HEAD_PHOTOCURRENT
    name: str = "Spectrum analyser"
    start_hz: float = 0.0
    stop_hz: float = 4.0e6
    points: int = 601
    rbw_hz: float = 3.0e4
    vbw_hz: float | None = 300.0
    dwell_s: float | None = None
    sweep_time_s: float | None = None
    averages: int = 1
    gain_convention: str = "open_circuit"
    load_ohm: float = 50.0
    output_impedance_ohm: float = 50.0
    sa_danl_dbm_per_hz: float | None = None
    sa_floor_bands: tuple[tuple[float, float, float], ...] | None = (
        DSA875_DANL_BANDS_DBM_PER_HZ
    )
    min_valid_rf_hz: float = 9.0e3
    display_unit: str = "dBm"

    def _settings(self, transimpedance_v_per_a, bandwidth_hz):
        from gabes import spectrum_analyzer as sa
        return sa.SAInstrumentSettings(
            start_hz=self.start_hz,
            stop_hz=self.stop_hz,
            points=self.points,
            rbw_hz=self.rbw_hz,
            vbw_hz=self.vbw_hz,
            dwell_s=self.dwell_s,
            sweep_time_s=self.sweep_time_s,
            averages=self.averages,
            gain_convention=self.gain_convention,
            load_ohm=self.load_ohm,
            output_impedance_ohm=self.output_impedance_ohm,
            transimpedance_v_per_a=transimpedance_v_per_a,
            detector_bandwidth_hz=bandwidth_hz,
            sa_danl_dbm_per_hz=self.sa_danl_dbm_per_hz,
            sa_floor_bands=self.sa_floor_bands,
            min_valid_rf_hz=self.min_valid_rf_hz,
        )

    def evaluate(self, reference_budget, *, transimpedance_v_per_a=1.0e5,
                 bandwidth_hz=4.0e6, include_single_arms=False,
                 include_sample=True, seed=0, run_id="sa-bench"):
        from gabes import spectrum_analyzer as sa
        settings = self._settings(transimpedance_v_per_a, bandwidth_hz)
        return sa.evaluate_bench_spectrum(
            reference_budget,
            settings,
            display_unit=self.display_unit,
            include_single_arms=include_single_arms,
            include_sample=include_sample,
            seed=seed,
            run_id=run_id,
        )

    def evaluate_local_tap(self, signal: PhotocurrentSignal, *,
                           include_sample=True, seed=0,
                           run_id="sa-bench-local"):
        from gabes import spectrum_analyzer as sa
        arm = sa.ArmOperatingState(
            name=signal.label or "local_tap",
            light_current_a=signal.dc_current_a,
            optical_power_w=signal.optical_power_w,
        )
        budget = sa.compute_reference_budget(
            arm, None,
            electronic_dark_psd_a2_per_hz=signal.electronic_psd_coefficients[0],
            electronic_dark_quadratic_a2_per_hz3=signal.electronic_psd_coefficients[1],
            mode="local_tap",
            plane="local_tap",
        )
        return self.evaluate(
            budget,
            transimpedance_v_per_a=signal.transimpedance_v_per_a,
            bandwidth_hz=signal.bandwidth_hz,
            include_single_arms=False,
            include_sample=include_sample,
            seed=seed,
            run_id=run_id,
        )

    def three_power_test(self, base_probe_current_a, base_conjugate_current_a=0.0, *,
                         scales=(0.5, 1.0, 2.0),
                         electronic_dark_psd_a2_per_hz=0.0,
                         fractional_rin_per_hz=0.0,
                         rin_mode="common_mode", weight=1.0,
                         rf_transimpedance_v_per_a=None,
                         rf_max_swing_v=None,
                         monitor_gain_v_per_a=None,
                         monitor_max_v=None):
        from gabes import spectrum_analyzer as sa
        return sa.generate_three_power_cases(
            base_probe_current_a,
            base_conjugate_current_a,
            scales=scales,
            electronic_dark_psd_a2_per_hz=electronic_dark_psd_a2_per_hz,
            fractional_rin_per_hz=fractional_rin_per_hz,
            rin_mode=rin_mode,
            weight=weight,
            rf_transimpedance_v_per_a=rf_transimpedance_v_per_a,
            rf_max_swing_v=rf_max_swing_v,
            monitor_gain_v_per_a=monitor_gain_v_per_a,
            monitor_max_v=monitor_max_v,
        )

    def analyze_budget(self, reference_budget, *, transimpedance_v_per_a=1.0e5,
                       bandwidth_hz=4.0e6, marker_hz=1.5e5,
                       include_single_arms=False, include_sample=True,
                       seed=0, run_id="sa-bench",
                       three_power=None, evaluation=None) -> Reading:
        from gabes import spectrum_analyzer as sa
        ev = evaluation if evaluation is not None else self.evaluate(
            reference_budget,
            transimpedance_v_per_a=transimpedance_v_per_a,
            bandwidth_hz=bandwidth_hz,
            include_single_arms=include_single_arms,
            include_sample=include_sample,
            seed=seed,
            run_id=run_id,
        )
        mk = sa.marker_readout(ev, marker_hz)
        unit = ev.display_unit
        use_sample = include_sample and ev.sampled_shot_w is not None
        sql_w = (ev.sampled_shot_w if use_sample
                 else ev.shot_record.integrated_power_w["light_on_total"])
        elec_w = (ev.sampled_dark_w if (use_sample and ev.sampled_dark_w is not None)
                  else ev.dark_record.integrated_power_w["dark_floor"])
        series = {
            "SQL": ev.display_array(sql_w, unit=unit),
            "electronic": ev.display_array(elec_w, unit=unit),
        }
        pump_w = (ev.sampled_pump_w if (use_sample and ev.sampled_pump_w is not None)
                  else ev.pump_background_w)
        if pump_w is not None:
            series["pump"] = ev.display_array(pump_w, unit=unit)
        if include_single_arms and ev.probe_shot_record is not None:
            series["probe"] = ev.display_array(
                ev.probe_shot_record.integrated_power_w["probe_shot"], unit=unit)
        if include_single_arms and ev.conjugate_shot_record is not None:
            series["conjugate"] = ev.display_array(
                ev.conjugate_shot_record.integrated_power_w["conjugate_shot"],
                unit=unit)

        def _qval(v):
            return float("nan") if v is None else float(v)

        quantities = [
            Quantity("Marker RF", mk["rf_hz"] / 1e6, "MHz"),
            Quantity("ENBW (rectangular)", mk["enbw_hz"] / 1e3, "kHz"),
            Quantity("SQL", _qval(mk["sql_total_level"]), unit),
            Quantity("SQL − Elec.", _qval(mk["shot_level"]), unit),
            Quantity("Elec.", _qval(mk["dark_level"]), unit),
            Quantity("Clearance ((SQL − Elec.)/Elec.)", _qval(mk["clearance_db"]), "dB"),
            Quantity("Relative power scatter", mk["relative_power_std"], "1"),
        ]
        trace = Trace(
            x=ev.rf_hz / 1e6,
            series=series,
            x_label="Frequency", x_unit="MHz",
            y_label="Noise power" if unit in ("dBm", "W") else "Noise density",
            y_unit=unit,
        )
        provenance = SYNTHESISED if ev.provenance == "synthesised" else COMPUTED
        note = ("Simulated noise" if provenance == SYNTHESISED else "")
        payload = {
            "capability": "instrument_only",
            "physical_squeezing_db": None,
            "scalar_nf_as_rf": False,
            "marker": mk,
            "shot_record": ev.shot_record.to_json_dict(),
            "dark_record": ev.dark_record.to_json_dict(),
            "three_power": three_power.to_dict() if three_power is not None else None,
            "sweep_time_s": ev.sweep_time_s,
            "rbw_dwell_s": ev.rbw_dwell_s,
        }
        return Reading(self.name, tuple(quantities), trace, ev.warnings,
                       provenance, note=note, payload=payload)
