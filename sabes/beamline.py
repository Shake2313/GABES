"""
The Sim et al. source chain, assembled.

    ECDL -> TA -> PBS ---- pump ---> fiber -> collimator -> telescope -> cell
                       \
                        -- seed ---> fiber EOM -> etalon x3 -> fiber
                                     -> collimator -> telescope -> trim -> cell

Two paths with different jobs, which is why they are modelled at different
depths. The pump path is a *power* budget: nothing about its spectrum is in
question, and the pump/seed PBS half-wave plate is the knob that sets it. The
seed path is a *purity* budget: it has 30x more power than it needs and is
deliberately attenuated, so what matters is the residual carrier the etalons let
through. Sim et al. identify it as an experimental technical-noise concern; this
module records its cell-plane power but does not infer an uncalibrated squeezing
or detector-noise contribution from it.

What is deliberately NOT modelled
  - ECDL frequency from temperature / current / PZT. Mode hops make it
    non-monotonic and hysteretic, so a first-principles model would be fiction.
    `SetupSettings.opd_ghz` is the detuning; the three ECDL knobs are recorded as
    annotations so a working point can be written down and returned to.
  - Amplifier gain competition between spectral components. The modulator sits
    *after* the split, so the amplifier only ever sees one carrier.
  - Anything time-dependent: locks, drift, phase noise.
"""
from dataclasses import dataclass, replace
from typing import Tuple

import math

from gabes import constants
from gabes.optical_frequency import RB85_D1_SEEDED_MAP, RbOpticalFrequency

from .beamstate import (BeamState, JONES_H, JONES_V, SpectralLine, linear_jones,
                        monochromatic)
from .amplifier_stage import AmplifierStage, PhysicalAmplifier, input_warnings
from .calibration import default_calibration
from .etalon_stage import (PhysicalEtalons, PhysicalStage, fibre_mode_fraction,
                           row_transmission, stage_warnings)
from .eom_stage import ModulatorStage, PhysicalModulator
from .layout import parts as layout_parts
from .layout.parts import CELL_TO_DMIRROR_M
from .devices import (EtalonFilter, FiberCollimator, FiberCoupling, FreeSpace,
                      HalfWavePlate, LossElement, PhaseModulator, Polarizer,
                      PolarizingBeamSplitter, QuarterWavePlate,
                      TaperedAmplifier, ThinLens, WaistRescale)

WAVELENGTH_M = constants.WAVELENGTH_D1_85RB
NU_HF_HZ = constants.NU_GROUND_HF
SEED_SPECTRUM_PROVENANCE = (
    "modelled SABES cell-plane spectrum: PhaseModulator Bessel sideband ladder "
    "followed by the declared etalon, delivery, and polarization optics; not an "
    "independent spectral measurement"
)
_SPECTRAL_MATCH_TOLERANCE_HZ = 1.0
ETALON_MODELS = ("effective", "physical")
EOM_MODELS = ("effective", "physical")
TA_MODELS = ("effective", "physical")


@dataclass(frozen=True)
class SetupSettings:
    """Lab controls used to derive GABES parameters."""
    # --- source ---
    ecdl_power_mw: float = 40.0
    ta_current_a: float = 2.5
    hwp_ta_deg: float = 0.0
    # "effective" is one-pole saturation and a constant ASE share from the calibration.
    # "physical" uses `ta_physical`.
    ta_model: str = "effective"
    ta_physical: PhysicalAmplifier | None = None

    # --- pump / seed split ---
    # `nominal_settings()` solves this angle for 600 mW with the active calibration.
    hwp_split_deg: float = 8.0996

    # --- seed modulation ---
    # The upstream polarizer keeps EOM input below its ~10 mW operating limit.
    seed_polarizer_deg: float = 19.1607
    hwp_eom_deg: float = 0.0
    # Sim 2025 TPD = f_EOM - nu_HF = -8 MHz (lab convention, user 2026-12-09),
    # so the internal delta = nu_HF - f_EOM is +8 MHz.
    eom_frequency_hz: float = NU_HF_HZ - 8.0e6
    eom_rf_dbm: float = 18.0
    # "effective" is one ideal phase tone from `eom_rf_dbm` and the nominal V_pi.
    # "physical" uses `eom_physical`, and `eom_rf_dbm` has no effect.
    eom_model: str = "effective"
    eom_physical: PhysicalModulator | None = None
    etalon_detune_ghz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # "effective" follows the seed and uses the calibrated width, peak and floor.
    # "physical" uses `etalon_physical`; its peaks stay where temperature puts them
    # and `etalon_detune_ghz` has no effect.
    etalon_model: str = "effective"
    etalon_physical: PhysicalEtalons | None = None

    # --- seed power trim (QWP + HWP + GTP) ---
    seed_trim_qwp_deg: float = 0.0
    seed_trim_hwp_deg: float = 37.6333
    seed_gtp_deg: float = 0.0

    # --- beam shaping (lenses are swappable, so they are settings) ---
    pump_telescope_f1_mm: float = 300.0
    pump_telescope_f2_mm: float = 150.0
    seed_telescope_f1_mm: float = 400.0
    seed_telescope_f2_mm: float = 150.0
    # Independent cell-radius inputs. None retains the telescope/calibration
    # estimate; supplied values do not establish the waist's physical z.
    pump_waist_override_um: float | None = None
    seed_waist_override_um: float | None = None

    # --- geometry / cell ---
    opd_ghz: float = 0.9
    cell_temp_c: float = 107.0
    dmirror_separation_mm: float = 3.2628

    # --- recorded but not modelled (see module docstring) ---
    ecdl_temp_c: float = float("nan")
    ecdl_current_ma: float = float("nan")
    ecdl_pzt_v: float = float("nan")
    ta_temp_c: float = float("nan")

    def __post_init__(self):
        for name in ("pump_waist_override_um", "seed_waist_override_um"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value))
                                      or float(value) <= 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if self.etalon_model not in ETALON_MODELS:
            raise ValueError(f"unknown etalon model: {self.etalon_model!r}")
        if self.etalon_model == "physical" and self.etalon_physical is None:
            raise ValueError("the physical etalon model needs etalon_physical")
        if self.eom_model not in EOM_MODELS:
            raise ValueError(f"unknown EOM model: {self.eom_model!r}")
        if self.eom_model == "physical" and self.eom_physical is None:
            raise ValueError("the physical EOM model needs eom_physical")
        if self.ta_model not in TA_MODELS:
            raise ValueError(f"unknown amplifier model: {self.ta_model!r}")
        if self.ta_model == "physical" and self.ta_physical is None:
            raise ValueError("the physical amplifier model needs ta_physical")

    @property
    def f_eom_mhz(self):
        """Generator frequency and pump-to-seed spacing for the -1 sideband."""
        return self.eom_frequency_hz / 1e6

    @property
    def internal_delta_mhz(self):
        """Signed solver coordinate before the bridge rounds to its grid."""
        delta = RB85_D1_SEEDED_MAP.delta_hz_from_sideband_beat_hz(
            self.eom_frequency_hz, branch=-1)
        return delta / 1e6 or 0.0

    @property
    def lab_tpd_mhz(self):
        """Generator offset from the ground-state splitting, in MHz."""
        return RB85_D1_SEEDED_MAP.lab_tpd_mhz_from_delta_mhz(self.internal_delta_mhz) or 0.0

    @property
    def tpd_mhz(self):
        """Legacy alias for the internal detuning, opposite to lab TPD."""
        return self.internal_delta_mhz

    @staticmethod
    def eom_hz_from_lab_tpd_mhz(lab_tpd_mhz):
        """Convert the dial to hardware Hz before adding the hyperfine splitting."""
        delta = RB85_D1_SEEDED_MAP.delta_hz_from_lab_tpd_hz(lab_tpd_mhz * 1e6)
        return RB85_D1_SEEDED_MAP.sideband_beat_hz(delta, branch=-1)

    @property
    def crossing_angle_deg(self):
        """Approximate angle from the output-end alignment triangle.

        The gap is probe-to-pump at the D-mirror, not probe-to-conjugate.
        Overlap is checked at the output cell end; its approximately 23 inch
        distance to the mirror sets this angle. This does not determine an
        exact crossing coordinate inside the cell.
        """
        return math.degrees(math.atan(
            self.dmirror_separation_mm * 1e-3 / CELL_TO_DMIRROR_M))


@dataclass(frozen=True)
class Stage:
    """One row of the power budget."""
    path: str
    name: str
    beam: BeamState

    @property
    def power_w(self):
        return self.beam.total_power_w

    @property
    def radius_m(self):
        return self.beam.mode.radius_m

    @property
    def waist_m(self):
        """The quantity GABES wants: over a 12.5 mm cell the beam is collimated
        to within 0.01 %, so the waist is the effective radius in the vapour."""
        return self.beam.mode.waist_m


@dataclass(frozen=True)
class EtalonModeTransfer:
    """Per-mode transmission through the cascaded etalons.

    The stages are diagonal in optical frequency: an etalon does not create or
    frequency-convert a sideband, it multiplies each existing EOM mode by its
    own transfer coefficient.  A centre error therefore changes the *mixture*
    at the output by transmitting the modes in different proportions.

    The last three tuples are fractions of the power that reaches each stage. The
    effective model does not know them: its floor does not say where light goes.
    """
    order: int
    label: str
    offset_hz: float
    eom_power_w: float
    eom_power_fraction: float
    stage_power_transmissions: Tuple[float, ...]
    total_power_transmission: float
    field_magnitude_transmission: float
    after_filter_power_w: float
    cell_power_w: float
    stage_power_reflections: Tuple[float, ...] = ()
    stage_power_absorptions: Tuple[float, ...] = ()
    stage_fibre_mode_transmissions: Tuple[float, ...] = ()

    @property
    def filtered_power_fraction(self):
        return 1.0 - self.total_power_transmission


@dataclass(frozen=True)
class SourceChain:
    """Result of running the chain: the two beams at the cell, plus the audit."""
    pump: BeamState
    seed: BeamState
    seed_offset_hz: float
    stages: Tuple[Stage, ...] = ()
    warnings: Tuple[str, ...] = ()
    eom_output: BeamState | None = None
    etalon_filters: Tuple[EtalonFilter | PhysicalStage, ...] = ()
    carrier_frequency: RbOpticalFrequency | None = None
    etalon_model: str = "effective"
    # The product assumes that no light returns between stages.
    etalon_cascade: str = "isolated"
    eom_model: str = "effective"
    modulator: PhaseModulator | ModulatorStage | None = None
    # Lines that left the modulator in the other polarisation. They are not part of
    # `seed`: the polariser behind the modulator removes them.
    eom_other_polarisation: Tuple[SpectralLine, ...] = ()
    ta_model: str = "effective"
    amplifier: TaperedAmplifier | AmplifierStage | None = None
    # Power along the gain axis in front of the amplifier.
    amplifier_input_w: float = 0.0

    @property
    def frequency_metadata(self):
        """Physical carrier with the separately preserved Gaussian geometry reference."""
        carrier = (self.carrier_frequency.as_dict() if self.carrier_frequency is not None
                   else dict(absolute_hz=self.pump.carrier_hz,
                             reference_kind="legacy absolute carrier; structured reference unavailable"))
        return dict(carrier=carrier,
                    source_detuning_reference="Rb85 D1 F=2 to F'=3; positive is blue",
                    gaussian_geometry_wavelength_m=self.pump.mode.wavelength_m,
                    gaussian_geometry_reference="fixed Rb85 D1 fine-centroid wavelength for compatibility",
                    scope="carrier metadata corrected; Gaussian geometry and FWM OPD model unchanged")

    @property
    def pump_power_w(self):
        return self.pump.total_power_w

    @property
    def seed_power_w(self):
        """Power in the wanted sideband only -- the residual carrier is not seed."""
        return self.wanted_seed_sideband_power_w

    @property
    def wanted_seed_sideband_power_w(self):
        """Cell-plane power in the selected EOM sideband used as the FWM seed."""
        return self.seed.power_at(
            self.seed_offset_hz, tolerance_hz=_SPECTRAL_MATCH_TOLERANCE_HZ)

    @property
    def eom_residual_carrier_power_w(self):
        """Cell-plane residual power at the unmodulated EOM carrier."""
        return self.seed.power_at(
            0.0, tolerance_hz=_SPECTRAL_MATCH_TOLERANCE_HZ)

    @property
    def eom_other_sidebands_power_w(self):
        """Aggregate cell-plane power outside the wanted sideband and carrier."""
        return sum(
            line.power_w for line in self.seed.lines
            if (abs(line.offset_hz - self.seed_offset_hz)
                > _SPECTRAL_MATCH_TOLERANCE_HZ
                and abs(line.offset_hz) > _SPECTRAL_MATCH_TOLERANCE_HZ)
        )

    def _relative_to_wanted(self, power_w):
        wanted = self.wanted_seed_sideband_power_w
        return float(power_w) / wanted if wanted > 0.0 else float("inf")

    @property
    def carrier_ratio(self):
        """Backward-compatible carrier/wanted-sideband power ratio."""
        return self.eom_residual_carrier_to_wanted_ratio

    @property
    def eom_residual_carrier_to_wanted_ratio(self):
        return self._relative_to_wanted(self.eom_residual_carrier_power_w)

    @property
    def eom_other_sidebands_to_wanted_ratio(self):
        return self._relative_to_wanted(self.eom_other_sidebands_power_w)

    @property
    def seed_spectrum_provenance(self):
        """Origin and evidence class of the cell-plane spectral powers."""
        if self.eom_model == "physical":
            return SEED_SPECTRUM_PROVENANCE.replace(
                "PhaseModulator Bessel sideband ladder",
                "physical modulator lines, drive "
                f"{self.modulator.inputs.drive_origin}")
        return SEED_SPECTRUM_PROVENANCE

    @property
    def seed_purity(self):
        return self.seed.purity(self.seed_offset_hz)

    @property
    def etalon_mode_transfers(self):
        """Per-mode transmission; field magnitude is the square root of the total.

        Calibration has no phase data.
        """
        if self.eom_output is None:
            return ()
        total_eom = self.eom_output.total_power_w
        eom_frequency_hz = abs(self.seed_offset_hz)
        rows = []
        for line in self.eom_output.lines:
            stage_t = tuple(
                etalon.transmission(line.offset_hz)
                for etalon in self.etalon_filters)
            total_t = (math.prod(stage_t) if self.etalon_cascade == "isolated"
                       else row_transmission(self.etalon_filters, line.offset_hz,
                                             self.etalon_cascade))
            extra = {}
            if self.etalon_model == "physical":
                splits = [stage.power_split(line.offset_hz)
                          for stage in self.etalon_filters]
                extra = dict(
                    stage_power_reflections=tuple(float(s.reflected) for s in splits),
                    stage_power_absorptions=tuple(float(s.absorbed) for s in splits),
                    stage_fibre_mode_transmissions=tuple(
                        float(stage.beam_transmission(line.offset_hz).fibre)
                        for stage in self.etalon_filters))
            order = (int(round(line.offset_hz / eom_frequency_hz))
                     if eom_frequency_hz > 0.0 else 0)
            rows.append(EtalonModeTransfer(
                order=order,
                label=line.label,
                offset_hz=line.offset_hz,
                eom_power_w=line.power_w,
                eom_power_fraction=(line.power_w / total_eom
                                    if total_eom > 0.0 else 0.0),
                stage_power_transmissions=stage_t,
                total_power_transmission=total_t,
                field_magnitude_transmission=math.sqrt(max(total_t, 0.0)),
                after_filter_power_w=line.power_w * total_t,
                cell_power_w=self.seed.power_at(
                    line.offset_hz,
                    tolerance_hz=_SPECTRAL_MATCH_TOLERANCE_HZ),
                **extra,
            ))
        return tuple(rows)

    @property
    def pump_waist_m(self):
        return self.pump.mode.waist_m

    @property
    def seed_waist_m(self):
        return self.seed.mode.waist_m

    @property
    def sql_reference_arms(self):
        """Ideal alternative SQL branches, before uncalibrated attenuation.

        They are not simultaneous extra power in the FWM configuration and are
        not a matched-power experimental SQL normalization.
        """
        return tuple(stage.beam for stage in self.stages
                     if stage.path == "reference"
                     and stage.name in ("SQL BS probe", "SQL BS conjugate"))

    def stage_power(self, path, name):
        for stage in self.stages:
            if stage.path == path and stage.name == name:
                return stage.power_w
        raise KeyError(f"no stage {path}/{name!r} in this chain")

    def budget_rows(self, path=None):
        """(path, stage, power_W, waist_m) for the budget table."""
        return tuple(
            (s.path, s.name, s.power_w, s.waist_m)
            for s in self.stages if path is None or s.path in ("common", path))


def _telescope_recorded(beam, f1_m, f2_m, record, path):
    """Afocal pair, but recording the state between the lenses.

    `Telescope.apply` collapses the whole thing into one step, which is fine for
    a power budget and wrong for a table view: a probe dropped between L1 and L2
    would otherwise be handed the state from *after* the telescope. Recording the
    intermediate makes the layout's labels true. The optics are identical, so the
    delivered waist is unchanged.
    """
    stage = FreeSpace(f1_m).apply(beam)
    stage = ThinLens(f1_m).apply(stage)
    record(path, "telescope L1", stage)
    stage = FreeSpace(f1_m + f2_m).apply(stage)
    stage = ThinLens(f2_m).apply(stage)
    return FreeSpace(f2_m).apply(stage)


def _etalon(calibration, seed_offset_hz, detune_ghz):
    """One filter stage, tuned so the wanted sideband sits on the passband."""
    return EtalonFilter(
        fsr_hz=calibration.value("etalon_fsr_hz"),
        fwhm_hz=calibration.value("etalon_fwhm_hz"),
        peak_transmission=calibration.value("etalon_peak_transmission"),
        center_offset_hz=seed_offset_hz + float(detune_ghz) * 1e9,
        leak=calibration.value("etalon_leak"),
    )


def build_source_chain(settings=None, calibration=None):
    """Run the source chain at its nominal cell mode plane.

    The telescope estimate uses a nominal cell-centre mode origin. Actual
    waist and crossing positions inside the cell remain unmeasured.
    """
    settings = settings or SetupSettings()
    calibration = calibration or default_calibration()
    c = calibration.value
    stages = []
    warnings = []

    def record(path, name, beam):
        stages.append(Stage(path, name, beam))
        return beam

    # ---------------- common: ECDL -> TA -> split ----------------
    # FWM OPD is referenced to F=2 -> F'=3, not the fine-structure centroid.
    # Preserve the established Gaussian geometry wavelength; physical carrier
    # wavelength is exposed separately through SourceChain.frequency_metadata.
    carrier_frequency = RbOpticalFrequency.from_detuning(
        "Rb85", "D1", settings.opd_ghz*1e9, reference="hyperfine_transition",
        ground_f=2, excited_f=3)
    beam = monochromatic(
        settings.ecdl_power_mw * 1e-3, WAVELENGTH_M,
        waist_m=0.5e-3, m2=1.0,
        carrier_hz=carrier_frequency.absolute_hz)
    record("common", "ECDL output", beam)

    beam = LossElement(c("loss_ecdl_to_ta")).apply(beam)
    record("common", "to amplifier", beam)

    beam = HalfWavePlate(settings.hwp_ta_deg).apply(beam)
    if settings.ta_model == "physical":
        amplifier = settings.ta_physical.build(
            settings.ta_current_a, carrier_frequency.absolute_hz, calibration)
    else:
        amplifier = TaperedAmplifier(
            current_a=settings.ta_current_a,
            threshold_a=c("ta_threshold_a"),
            slope_w_per_a=c("ta_slope_w_per_a"),
            saturation_w=c("ta_saturation_w"),
            m2_out=c("ta_m2_out"),
            ase_fraction=c("ta_ase_fraction"),
        )
    amplifier_input_w = amplifier.entering(beam).total_power_w
    warnings.extend(amplifier.warnings(amplifier_input_w)
                    if settings.ta_model == "physical" else input_warnings(amplifier_input_w))
    beam = amplifier.apply(beam)
    record("common", "tapered amplifier", beam)

    beam = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_TA_TO_SPLIT, calibration)).apply(beam)
    beam = HalfWavePlate(settings.hwp_split_deg).apply(beam)
    pump, seed = PolarizingBeamSplitter().split(beam)
    record("pump", "PBS transmitted", pump)
    record("seed", "PBS reflected", seed)

    # ---------------- pump path ----------------
    pump = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_PUMP_TO_FIBER, calibration)).apply(pump)
    pump = FiberCoupling(c("pump_fiber_efficiency")).apply(pump)
    record("pump", "delivery fiber", pump)

    pump = FiberCollimator(c("pump_collimator_diameter_mm") * 1e-3).apply(pump)
    record("pump", "collimator", pump)
    pump = _telescope_recorded(pump, settings.pump_telescope_f1_mm * 1e-3,
                               settings.pump_telescope_f2_mm * 1e-3,
                               record, "pump")
    pump = WaistRescale(c("waist_scale_factor")).apply(pump)
    if settings.pump_waist_override_um is not None:
        pump = pump.with_mode(replace(
            pump.mode, waist_m=float(settings.pump_waist_override_um) * 1e-6))
    record("pump", "collimator + telescope", pump)

    # In the alternative SQL configuration the pump takes the bypass instead
    # of the atomic cell. Unknown HWP setting, attenuation and splitter loss
    # are not inferred from the FWM detector power. The ideal balanced HWP/PBS
    # reference has orthogonally polarized equal-output branches; this does not
    # assert the HWP setting currently used on the table.
    # A probe on this drawn alternative resolves to coherent carrier light.
    bypass_route = tuple(node_id for node_id in layout_parts.ROUTE_PUMP_DELIVERY
                         if node_id != "cell")
    sql_pump = LossElement(layout_parts.transmission_of(
        bypass_route, calibration)).apply(pump)
    record("reference", "SQL bypass", sql_pump)
    record("reference", "SQL HWP balanced",
           sql_pump.with_jones(linear_jones(45.0)))
    record("reference", "SQL BS probe", sql_pump.scaled(0.5).with_jones(JONES_H))
    record("reference", "SQL BS conjugate",
           sql_pump.scaled(0.5).with_jones(JONES_V))

    pump = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_PUMP_DELIVERY, calibration)).apply(pump)
    record("pump", "at cell", pump)

    # ---------------- seed path ----------------
    seed_offset_hz = -settings.eom_frequency_hz

    seed = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_SEED_TO_EOM, calibration)).apply(seed)
    seed = Polarizer(settings.seed_polarizer_deg).apply(seed)
    record("seed", "input polarizer", seed)

    seed = HalfWavePlate(settings.hwp_eom_deg).apply(seed)
    seed = FiberCoupling(c("seed_fiber_in_efficiency")).apply(seed)
    record("seed", "into fiber EOM", seed)

    other_polarisation = ()
    if settings.eom_model == "physical":
        modulator = settings.eom_physical.build(settings.eom_frequency_hz, calibration)
        warnings.extend(modulator.warnings(seed))
        seed, other_polarisation = modulator.apply(seed)
    else:
        modulator = PhaseModulator(
            frequency_hz=settings.eom_frequency_hz,
            v_pi_v=c("eom_v_pi_v"),
            rf_power_dbm=settings.eom_rf_dbm,
            insertion_loss_db=c("eom_insertion_loss_db"),
            max_input_w=c("eom_max_input_w"),
            orthogonal_leakage=c("eom_orthogonal_leakage"),
        )
        if modulator.overdriven(seed):
            warnings.append(
                f"fiber EOM input {seed.total_power_w * 1e3:.1f} mW exceeds its "
                f"{c('eom_max_input_w') * 1e3:.0f} mW rating; modulation depth is "
                f"not trustworthy above it")
        seed = modulator.apply(seed)
    eom_output = seed
    record("seed", "EOM sidebands", seed)

    stage_count = int(round(c("etalon_stages")))
    etalon_cascade = "isolated"
    if settings.etalon_model == "physical":
        inputs = settings.etalon_physical
        etalon_cascade = inputs.cascade
        etalon_filters = inputs.build(
            carrier_frequency.absolute_hz,
            carrier_frequency.absolute_hz - settings.opd_ghz * 1e9, stage_count)
        for index in range(stage_count):
            # The power behind stage k of a row that ends there.
            row = etalon_filters[:index + 1]
            seed = eom_output.with_lines(
                line.scaled(row_transmission(row, line.offset_hz, etalon_cascade))
                for line in eom_output.lines)
            record("seed", f"etalon {index + 1}", seed)
        warnings.extend(stage_warnings(
            inputs, etalon_filters, eom_output.lines, seed_offset_hz,
            fwhm_hz=c("etalon_fwhm_hz"), fsr_hz=c("etalon_fsr_hz"),
            peak_transmission=c("etalon_peak_transmission")))
    else:
        detunes = list(settings.etalon_detune_ghz)
        detunes += [0.0] * max(stage_count - len(detunes), 0)
        etalon_filters = []
        for index in range(stage_count):
            etalon = _etalon(calibration, seed_offset_hz, detunes[index])
            etalon_filters.append(etalon)
            seed = etalon.apply(seed)
            record("seed", f"etalon {index + 1}", seed)

    seed = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_SEED_FILTERS_TO_GT, calibration)).apply(seed)
    record("seed", "after seed GT", seed)
    seed = LossElement(c("t_m_seed_out")).apply(seed)
    record("seed", "before noise eater", seed)
    # The inserted, powered NEL is not optimized. Only its throughput enters;
    # there is no feedback/noise-suppression transfer function in this model.
    seed = LossElement(c("t_noise_eater")).apply(seed)
    record("seed", "noise eater", seed)
    seed = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_SEED_FILTERS_AFTER_NEL, calibration)).apply(seed)
    if settings.etalon_model == "physical" and settings.etalon_physical.fibre_mode_loss:
        seed = seed.with_lines(
            line.scaled(fibre_mode_fraction(etalon_filters, line.offset_hz))
            for line in seed.lines)
    seed = FiberCoupling(c("seed_fiber_out_efficiency")).apply(seed)
    seed = FiberCollimator(c("seed_collimator_diameter_mm") * 1e-3).apply(seed)
    record("seed", "delivery fiber + collimator", seed)

    seed = QuarterWavePlate(settings.seed_trim_qwp_deg).apply(seed)
    seed = HalfWavePlate(settings.seed_trim_hwp_deg).apply(seed)
    record("seed", "collimator", seed)
    seed = _telescope_recorded(seed, settings.seed_telescope_f1_mm * 1e-3,
                               settings.seed_telescope_f2_mm * 1e-3,
                               record, "seed")
    seed = WaistRescale(c("waist_scale_factor")).apply(seed)
    if settings.seed_waist_override_um is not None:
        seed = seed.with_mode(replace(
            seed.mode, waist_m=float(settings.seed_waist_override_um) * 1e-6))
    seed = Polarizer(settings.seed_gtp_deg).apply(seed)
    record("seed", "trim + telescope", seed)

    seed = LossElement(layout_parts.transmission_of(
        layout_parts.ROUTE_SEED_DELIVERY, calibration)).apply(seed)
    record("seed", "at cell", seed)

    if seed.power_at(seed_offset_hz) <= 0.0:
        warnings.append("no power left in the wanted sideband at the cell")

    return SourceChain(
        pump=pump, seed=seed, seed_offset_hz=seed_offset_hz,
        eom_output=eom_output, etalon_filters=tuple(etalon_filters),
        stages=tuple(stages), warnings=tuple(warnings), carrier_frequency=carrier_frequency,
        etalon_model=settings.etalon_model, etalon_cascade=etalon_cascade,
        eom_model=settings.eom_model, modulator=modulator,
        eom_other_polarisation=other_polarisation, ta_model=settings.ta_model,
        amplifier=amplifier, amplifier_input_w=amplifier_input_w)


def incident_collimator_beam(chain, arm):
    """The current pump or seed beam at its collimator exit (R18b launch plane)."""
    if arm not in ("pump", "seed"):
        raise ValueError("arm must be 'pump' or 'seed'")
    return next(
        stage.beam for stage in chain.stages if (stage.path, stage.name) == (arm, "collimator"))


def telescope_focals_m(settings, arm):
    """The set telescope focal lengths (f1, f2) in metres for the pump or seed."""
    settings = settings or SetupSettings()
    if arm == "pump":
        return settings.pump_telescope_f1_mm * 1e-3, settings.pump_telescope_f2_mm * 1e-3
    if arm == "seed":
        return settings.seed_telescope_f1_mm * 1e-3, settings.seed_telescope_f2_mm * 1e-3
    raise ValueError("arm must be 'pump' or 'seed'")


# ---------------------------------------------------------------------------
# Knob inversion: "what angle gives me X?"
#
# Solved numerically rather than from the cos^2 law, because the beam reaching a
# waveplate is never exactly the polarization the ideal law assumes -- PBS
# extinction leaves a small orthogonal component. Endpoints bracket monotone
# controls; the trim HWP uses its sinusoidal turning point to select a branch.
# ---------------------------------------------------------------------------


def _solve_angle(field, target, readout, settings, calibration,
                 lo=0.0, hi=90.0, iterations=60,
                 angle_tolerance_deg=1e-7, value_rtol=1e-10,
                 half_wave_response=False):
    def value(angle):
        chain = build_source_chain(replace(settings, **{field: angle}),
                                   calibration)
        return readout(chain)

    a, b = float(lo), float(hi)
    value_a, value_b = value(a), value(b)
    fa, fb = value_a - target, value_b - target
    value_tolerance = max(abs(float(target)) * value_rtol, 1e-15)
    if abs(fa) <= value_tolerance:
        return a
    if abs(fb) <= value_tolerance:
        return b
    if fa * fb > 0.0:
        samples = [(a, value_a)]
        if half_wave_response:
            midpoint = 0.5 * (a + b)
            value_midpoint = value(midpoint)
            mean = 0.5 * (value_a + value_b)
            cosine = 0.5 * (value_a - value_b)
            sine = value_midpoint - mean
            phase = math.atan2(sine, cosine) % math.pi
            if 1.0e-12 < phase < math.pi - 1.0e-12:
                turning = a + (b - a) * phase / math.pi
                samples.append((turning, value(turning)))
        samples.append((b, value_b))
        samples.sort()
        bracket = None
        for (left, left_value), (right, right_value) in zip(
                samples, samples[1:]):
            left_error = left_value - target
            right_error = right_value - target
            if abs(right_error) <= value_tolerance:
                return right
            if left_error * right_error < 0.0:
                bracket = (left, right, left_error)
                break
        if bracket is None:
            best_angle, best_value = min(
                samples, key=lambda item: abs(item[1] - target))
            raise ValueError(
                f"{field}: target {target:.6g} is out of reach; the closest "
                f"achievable value is {best_value:.6g} at {best_angle:.3f} deg")
        a, b, fa = bracket

    for _ in range(iterations):
        mid = 0.5 * (a + b)
        fm = value(mid) - target
        if abs(fm) <= value_tolerance or b - a <= angle_tolerance_deg:
            return mid
        if fa * fm <= 0.0:
            b = mid
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)


def solve_split_angle_deg(target_pump_w, settings=None, calibration=None):
    """Half-wave-plate angle at the pump/seed PBS giving a target pump power."""
    return _solve_angle(
        "hwp_split_deg", float(target_pump_w), lambda ch: ch.pump_power_w,
        settings or SetupSettings(), calibration or default_calibration(),
        lo=0.0, hi=45.0)


def solve_seed_polarizer_deg(target_eom_input_w, settings=None, calibration=None):
    """Seed polarizer angle for a target optical power at the fiber EOM."""
    return _solve_angle(
        "seed_polarizer_deg", float(target_eom_input_w),
        lambda ch: ch.stage_power("seed", "into fiber EOM"),
        settings or SetupSettings(), calibration or default_calibration(),
        lo=0.0, hi=88.0)


def nominal_settings(calibration=None, *, pump_w=0.600, eom_input_w=7.0e-3,
                     seed_w=8.0e-6, base=None):
    """Solve the three power controls for the requested operating point."""
    calibration = calibration or default_calibration()
    settings = base or SetupSettings()
    settings = replace(settings, hwp_split_deg=solve_split_angle_deg(
        pump_w, settings, calibration))
    settings = replace(settings, seed_polarizer_deg=solve_seed_polarizer_deg(
        eom_input_w, settings, calibration))
    return replace(settings, seed_trim_hwp_deg=solve_seed_trim_deg(
        seed_w, settings, calibration))


def solve_seed_trim_deg(target_seed_w, settings=None, calibration=None):
    """Trim half-wave-plate angle for a target seed power at the cell."""
    return _solve_angle(
        "seed_trim_hwp_deg", float(target_seed_w), lambda ch: ch.seed_power_w,
        settings or SetupSettings(), calibration or default_calibration(),
        lo=0.0, hi=45.0, half_wave_response=True)
