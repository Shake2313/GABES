"""
Everything after the cell: separate the twins from the pump, get them onto the
photodiodes, and decide whether the measurement can see squeezing at all.

Split in two on purpose.

  `geometry()`  runs BEFORE the atomic solve. Beam sizes, crossing separation
                and the post-cell transmission depend only on where the optics
                are, so they can produce the `loss_pct` GABES needs as a solve
                input.
  `readout()`   runs AFTER, because photodiode power density, amplifier
                saturation and shot-noise clearance all need the parametric
                gains that only the solve knows.

That ordering is what keeps the pipeline acyclic.

What this module adds over GABES: GABES takes a detection efficiency as a number.
Here it is a consequence -- of how far the D-shaped mirrors are, the per-optic
transmissions along the way, which lens is in the mount, and how far the diode
sits from focus. Every one of those can be wrong in a way GABES cannot express.

Pump rejection is NOT derived. A Gaussian tail at five beam radii says 1e-9,
which is an answer so good it is useless and one the paper contradicts by
naming pump scatter as a real limit. `pump_leakage_dbm` is an observed number
instead: measure it at the detector, and the spectrum analyser uses it.

EOM sideband powers *are* derived by the source chain.  Their microscopic
fluctuation mechanism is not: `readout()` combines those powers with one
explicit effective unwanted-mode RIN, adding unpaired shot noise and a positive
classical excess-intensity PSD without feeding residual modes into the atomic
solve.
"""
from dataclasses import dataclass
from typing import Tuple

import math

from gabes import beam, constants, detection as photodetection

from .calibration import default_calibration
from .layout import parts as layout_parts
from .noise import EOMNoiseBudget, build_eom_noise_budget

ELEMENTARY_CHARGE = constants.ELEMENTARY_CHARGE   # kept for importers

# Separation over beam radius below which a Gaussian tail is no longer a fair
# description of "these beams are resolved": at 3 the overlap integral is already
# ~1e-4 and real scatter dominates long before the Gaussian does.
SEPARATION_MARGIN_WARN = 3.0

# Detector-headroom criterion: resolving an independently established noise
# offset S dB requires shot-noise clearance above |S| plus a usable margin.  This
# says nothing about whether the atomic model predicts that offset.
CLEARANCE_WARN_DB = 15.0


@dataclass(frozen=True)
class DetectionSettings:
    """Post-cell knobs. Every one of these is something adjustable on the table.

    The iris is deliberately absent. It is opened past the twin beams in
    practice, and modelling pump rejection as a Gaussian tail claimed 1e-9
    suppression -- an answer so good it was useless, and one the paper
    contradicts. Pump leakage is now an OBSERVED quantity, `pump_leakage_dbm`,
    measured at the detector and fed to the spectrum analyser.
    """
    pump_leakage_dbm: float = -60.0
    probe_lens_focal_mm: float = 75.0
    conjugate_lens_focal_mm: float = 100.0
    pd_defocus_mm: float = 0.0
    bpd_gain_v_per_a: float = 1e5
    analysis_bandwidth_hz: float = 1.0e5
    # Input one-sided fractional-intensity PSD for each unwanted EOM mode.
    # It is not calculated from the RF drive.  -100 dBc/Hz is a simulation
    # setting, not a measured system value.
    eom_unwanted_rin_db_per_hz: float = -100.0
    # Independently confirmed aggregate values for a dated lab snapshot. None
    # retains the per-optic and responsivity estimates of the paper profile.
    post_cell_transmission_override: float | None = None
    qe_pct_override: float | None = None

    def __post_init__(self):
        transmission = self.post_cell_transmission_override
        if transmission is not None and (
                not math.isfinite(float(transmission))
                or not 0.0 <= float(transmission) <= 1.0):
            raise ValueError(
                "post_cell_transmission_override must be between 0 and 1")
        qe = self.qe_pct_override
        if qe is not None and (not math.isfinite(float(qe))
                               or not 0.0 < float(qe) <= 100.0):
            raise ValueError("qe_pct_override must be positive and at most 100")


@dataclass(frozen=True)
class ArmGeometry:
    """One twin-beam arm from the cell to its photodiode."""
    name: str
    radius_at_dmirror_m: float
    spot_radius_m: float
    lens_focal_m: float
    optics_transmission: float = 1.0


@dataclass(frozen=True)
class DetectionGeometry:
    """Pre-solve result: what the optics do to power, independent of gain."""
    arms: Tuple[ArmGeometry, ...]
    twin_separation_m: float
    pump_separation_m: float
    pump_radius_at_dmirror_m: float
    twin_radius_at_dmirror_m: float
    optics_transmission: float
    loss_pct: float
    qe_pct: float
    warnings: Tuple[str, ...] = ()
    exit_to_dmirror_m: float = 0.0
    mode_to_dmirror_m: float = 0.0
    mode_origin: str = "nominal cell centre; waist position unmeasured"

    @property
    def separation_margin(self):
        """Pump-to-twin centre separation in twin beam radii.

        It rises with distance and saturates at `theta * pi * w0 / lambda`, the
        crossing angle divided by the divergence angle. Near the cell separation
        outruns the beam's growth; far away the two grow together and the ratio
        locks onto that ceiling. So moving the D-shaped mirrors back buys a
        bounded amount -- at the actual 23 inch the margin is already ~82 % of
        the ceiling -- and raising the ceiling itself needs a larger waist or a
        larger angle.
        """
        return self.pump_separation_m / self.twin_radius_at_dmirror_m

    @property
    def eta(self):
        return self.qe_pct / 100.0 * (1.0 - self.loss_pct / 100.0)

    @property
    def responsivity_a_per_w(self):
        """795 nm photocurrent conversion consistent with the adopted QE."""
        return photodetection.photodiode_responsivity_a_per_w(
            self.qe_pct * 0.01, 795e-9)

    @property
    def squeezing_floor_db(self):
        """10 log10(1 - eta): no operating point can beat this."""
        return 10.0 * math.log10(max(1.0 - self.eta, 1e-300))


@dataclass(frozen=True)
class ArmReadout:
    name: str
    power_w: float
    residual_pump_w: float
    power_density_w_per_cm2: float
    spot_radius_m: float
    fills_active_area: bool


@dataclass(frozen=True)
class DetectionReadout:
    """Post-solve detector headroom including unpaired unwanted-mode DC power."""
    arms: Tuple[ArmReadout, ...]
    total_power_w: float
    shot_noise_a_per_rthz: float
    electronic_noise_a_per_rthz: float
    clearance_db: float
    warnings: Tuple[str, ...] = ()
    eom_noise: EOMNoiseBudget | None = None

    @property
    def measurable(self):
        return self.clearance_db >= CLEARANCE_WARN_DB

    def margin_above_electronic_db(self, diagnostic_db):
        """Electronics margin for an independently supplied dB offset.

        This is useful detector bookkeeping, but passing a mean-field diagnostic
        does not turn it into physical squeezing.
        """
        return self.clearance_db - abs(float(diagnostic_db))


def _propagate(mode, distance_m):
    return mode.propagated(distance_m)


def post_cell_arm_transmission(route, calibration, detection):
    """Cell-exit-to-detector transmission of one twin arm, and how it is known.

    Returns ``(total, unlocated_factor, total_only)``. The located part is the
    product of the calibrated optics on ``route``; the fitted post-cell
    residual is known only for the route as a whole (``unlocated_factor``).
    An override is a measured total with no location (``total_only``).
    """
    if detection.post_cell_transmission_override is not None:
        return float(detection.post_cell_transmission_override), None, True
    residual = calibration.value("loss_post_cell_residual")
    return layout_parts.transmission_of(route, calibration) * residual, residual, False


def geometry(chain, settings, detection=None, calibration=None, layout=None):
    """Beam sizes, separation, and the post-cell loss GABES should solve with.

    Distances come from `layout`; transmissions come from the calibrated route
    for each detector arm.
    """
    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    layout = layout or layout_parts.PART2
    c = calibration.value

    # The 23 inch measurement starts at the OUTPUT END, whereas the Gaussian
    # mode is represented at a nominal cell-centre plane. Its waist/crossing z
    # has not been measured; half-cell propagation is a stated model convention,
    # never an inference that the physical beams cross at the centre.
    exit_distance = layout_parts.cell_to_dmirror_m(layout)
    half_cell = 0.5 * c("cell_length_mm") * 1e-3
    distance = exit_distance + half_cell
    angle_rad = math.radians(settings.crossing_angle_deg)

    # Both twin beams use the seed transverse mode after the cell.
    twin_mode = chain.seed.mode
    pump_mode = chain.pump.mode

    twin_at_dmirror = _propagate(twin_mode, distance)
    pump_at_dmirror = _propagate(pump_mode, distance)

    pump_separation = exit_distance * math.tan(angle_rad)
    twin_separation = 2.0 * pump_separation

    lens_distance = layout_parts.cell_to_lens_m(layout) + half_cell
    arm_specs = (
        ("probe", detection.probe_lens_focal_mm,
         layout_parts.ROUTE_POST_CELL_PROBE),
        ("conjugate", detection.conjugate_lens_focal_mm,
         layout_parts.ROUTE_POST_CELL_CONJUGATE),
    )
    arms = []
    for name, focal_mm, route in arm_specs:
        focal_m = focal_mm * 1e-3
        at_lens = _propagate(twin_mode, lens_distance)
        focused = at_lens.through_thin_lens(focal_m)
        # Place the diode at the post-lens waist, then apply the defocus knob.
        at_pd = focused.propagated(-focused.z_m + detection.pd_defocus_mm * 1e-3)
        transmission = post_cell_arm_transmission(route, calibration, detection)[0]
        arms.append(ArmGeometry(
            name=name,
            radius_at_dmirror_m=twin_at_dmirror.radius_m,
            spot_radius_m=at_pd.radius_m,
            lens_focal_m=focal_m,
            optics_transmission=transmission,
        ))

    # GABES uses the mean arm loss; detector calculations retain each arm value.
    transmission = sum(arm.optics_transmission for arm in arms) / len(arms)
    qe_pct = (_quantum_efficiency_pct(calibration)
              if detection.qe_pct_override is None
              else float(detection.qe_pct_override))

    warnings = []
    margin = pump_separation / twin_at_dmirror.radius_m
    if margin < SEPARATION_MARGIN_WARN:
        warnings.append(
            f"pump sits {margin:.1f} twin radii away at the D-shaped mirrors; "
            f"below {SEPARATION_MARGIN_WARN:.0f} the beams are not cleanly "
            f"resolved, and the assumption that the pump is cleanly "
            f"rejected stops holding")

    return DetectionGeometry(
        arms=tuple(arms),
        twin_separation_m=twin_separation,
        pump_separation_m=pump_separation,
        pump_radius_at_dmirror_m=pump_at_dmirror.radius_m,
        twin_radius_at_dmirror_m=twin_at_dmirror.radius_m,
        optics_transmission=transmission,
        loss_pct=100.0 * (1.0 - transmission),
        qe_pct=qe_pct,
        warnings=tuple(warnings),
        exit_to_dmirror_m=exit_distance,
        mode_to_dmirror_m=distance,
    )


def _quantum_efficiency_pct(calibration):
    """QE implied by the photodiode responsivity: QE = R * hc / (e * lambda)."""
    responsivity = calibration.value("pd_responsivity_a_per_w")
    return 100.0 * photodetection.photodiode_quantum_efficiency(responsivity, 795e-9)


def readout(geom, chain, gains, settings, detection=None, calibration=None):
    """Return photodiode powers, linearity, and shot-noise clearance."""
    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    c = calibration.value

    seed_w = chain.seed_power_w
    density_limit = c("pd_max_power_density_w_per_cm2")
    active_radius = 0.5 * c("pd_active_diameter_mm") * 1e-3
    # Keep the photocurrent/noise conversion consistent with an independently
    # supplied QE. With no override this reconstructs the calibration exactly.
    from gabes import spectrum_analyzer as sa

    responsivity = geom.responsivity_a_per_w
    nep = c("bpd_nep_w_per_rthz")
    transimpedance = c("bpd_transimpedance_v_per_a")
    rf_swing = sa.rf_output_max_swing_v(
        transimpedance,
        low_gain_swing_v=c("bpd_rf_max_swing_v"),
        high_gain_swing_v=c("bpd_rf_max_swing_1e7_v"),
    )
    mon_gain = (
        c("bpd_monitor_conversion_v_per_w")
        / c("bpd_stock_peak_responsivity_a_per_w")
    )
    mon_max = c("bpd_monitor_max_v")

    eom_noise = build_eom_noise_budget(
        chain=chain,
        gains=gains,
        optics_transmission=geom.optics_transmission,
        probe_transmission=next(
            arm.optics_transmission for arm in geom.arms
            if arm.name == "probe"),
        conjugate_transmission=next(
            arm.optics_transmission for arm in geom.arms
            if arm.name == "conjugate"),
        responsivity_a_per_w=responsivity,
        rin_db_per_hz=detection.eom_unwanted_rin_db_per_hz,
        analysis_bandwidth_hz=detection.analysis_bandwidth_hz,
    )

    warnings = []
    arms = []
    total = 0.0
    # Pump leakage is measured at the detector, not derived: a Gaussian tail
    # claims 1e-9 rejection, which the paper contradicts, and the part that
    # actually matters is diffuse scatter no spatial filter removes.
    leakage_w = 1e-3 * 10.0 ** (detection.pump_leakage_dbm / 10.0)
    for arm, gain in zip(geom.arms, gains):
        power = seed_w * float(gain) * arm.optics_transmission
        # Residual EOM modes add detector power and noise to the probe arm only.
        if arm.name == "probe":
            power += eom_noise.unwanted_detector_power_w
        residual = leakage_w
        density = beam.peak_intensity(power, arm.spot_radius_m) / 1e4
        total += power
        arms.append(ArmReadout(
            name=arm.name, power_w=power, residual_pump_w=residual,
            power_density_w_per_cm2=density, spot_radius_m=arm.spot_radius_m,
            fills_active_area=arm.spot_radius_m > 0.25 * active_radius,
        ))
        if density > density_limit:
            warnings.append(
                f"{arm.name}: {density:.1f} W/cm^2 on the diode exceeds the "
                f"{density_limit:.0f} W/cm^2 linearity limit -- use a longer "
                f"focal length or move the diode off focus")
        if arm.spot_radius_m > active_radius:
            warnings.append(
                f"{arm.name}: spot radius {arm.spot_radius_m * 1e6:.0f} um is "
                f"larger than the {active_radius * 1e6:.0f} um active radius")
        if residual > 0.05 * power:
            if power > 0.0:
                warnings.append(
                    f"{arm.name}: residual pump is {100 * residual / power:.1f} % of "
                    f"the signal; pump scatter will dominate the noise floor")
            else:
                warnings.append(
                    f"{arm.name}: no transmitted signal; residual pump is still "
                    f"an independently supplied detector input")

    arm_currents = {arm.name: responsivity * arm.power_w for arm in arms}
    rf_sat, _, _, rf_msg = sa.check_rf_saturation(
        arm_currents.get("probe", 0.0),
        arm_currents.get("conjugate", 0.0),
        transimpedance_v_per_a=transimpedance,
        balanced=True,
        max_swing_v=rf_swing,
    )
    if rf_sat and rf_msg is not None:
        warnings.append(rf_msg)
    for arm in arms:
        mon_sat, _, mon_msg = sa.check_monitor_saturation(
            arm.name,
            arm_currents[arm.name],
            monitor_gain_v_per_a=mon_gain,
            monitor_max_v=mon_max,
        )
        if mon_sat and mon_msg is not None:
            warnings.append(mon_msg)

    bandwidth = 1.0
    shot = math.sqrt(photodetection.shot_noise_current_psd(responsivity * total) * bandwidth)
    electronic = responsivity * nep
    if shot <= 0.0:
        clearance = -math.inf
        warnings.append(
            "no transmitted twin-beam power; shot-noise normalization is "
            "unavailable")
    else:
        clearance = (20.0 * math.log10(shot / electronic)
                     if electronic > 0 else math.inf)
    if clearance < CLEARANCE_WARN_DB:
        warnings.append(
            f"shot noise is only {clearance:.1f} dB above the amplifier noise; "
            f"precision noise readout would sit close to the electronic floor. "
            f"This is a detector-headroom warning, not a source-noise prediction")

    return DetectionReadout(
        arms=tuple(arms), total_power_w=total,
        shot_noise_a_per_rthz=shot, electronic_noise_a_per_rthz=electronic,
        clearance_db=clearance, eom_noise=eom_noise,
        warnings=tuple(warnings))


def power_for_clearance(target_db, calibration=None):
    """Total optical power giving a target shot-noise-to-electronic clearance."""
    calibration = calibration or default_calibration()
    responsivity = calibration.value("pd_responsivity_a_per_w")
    nep = calibration.value("bpd_nep_w_per_rthz")
    ratio_sq = 10.0 ** (float(target_db) / 10.0)
    # Shot PSD is linear in power: per watt it is the PSD of the responsivity current.
    return ratio_sq * (responsivity * nep) ** 2 / photodetection.shot_noise_current_psd(responsivity)


def focal_length_for_density(target_w_per_cm2, power_w, radius_at_lens_m,
                             wavelength_m):
    """Lens focal length whose focal spot keeps a diode inside its linearity limit.

    w_f = lambda f / (pi w_L), and peak density is 2P / (pi w_f^2), so the
    required focal length grows as sqrt(P / I_max).
    """
    density = float(target_w_per_cm2) * 1e4
    waist = math.sqrt(2.0 * float(power_w) / (math.pi * density))
    return math.pi * waist * float(radius_at_lens_m) / float(wavelength_m)


def bench_reference_from_readout(detector_readout, geom, detection=None,
                                 calibration=None, *, bypass_available_w=None,
                                 weight=1.0):
    """Adapt a SABES DetectionReadout into a shared SA02 SAReferenceBudget.

    Counts unwanted EOM power once on the probe arm and aggregate pump leakage
    strictly once (never duplicated per arm).  Leaves legacy ``readout()``
    values untouched.
    """
    from gabes import spectrum_analyzer as sa

    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    c = calibration.value
    responsivity = geom.responsivity_a_per_w
    density_limit = c("pd_max_power_density_w_per_cm2")
    transimpedance = c("bpd_transimpedance_v_per_a")
    rf_swing = sa.rf_output_max_swing_v(
        transimpedance,
        low_gain_swing_v=c("bpd_rf_max_swing_v"),
        high_gain_swing_v=c("bpd_rf_max_swing_1e7_v"),
    )
    mon_gain = (
        c("bpd_monitor_conversion_v_per_w")
        / c("bpd_stock_peak_responsivity_a_per_w")
    )
    mon_max = c("bpd_monitor_max_v")

    eom = getattr(detector_readout, "eom_noise", None)
    unwanted_eom_w = (float(eom.unwanted_detector_power_w)
                      if eom is not None else 0.0)
    unwanted_eom_i = responsivity * unwanted_eom_w
    extra_rin_psd = (float(eom.classical_rin_psd_a2_per_hz)
                     if eom is not None else 0.0)

    arm_by_name = {arm.name: arm for arm in detector_readout.arms}
    probe_r = arm_by_name.get("probe")
    conj_r = arm_by_name.get("conjugate")

    def _arm_state(name, arm_ro, unwanted_w=0.0):
        if arm_ro is None:
            return sa.ArmOperatingState(
                name=name, light_current_a=0.0, optical_power_w=0.0,
                max_power_density_w_per_cm2=density_limit)
        total_w = float(arm_ro.power_w)
        wanted_w = max(total_w - unwanted_w, 0.0)
        return sa.ArmOperatingState(
            name=name,
            light_current_a=responsivity * wanted_w,
            optical_power_w=total_w,
            power_density_w_per_cm2=float(arm_ro.power_density_w_per_cm2),
            max_power_density_w_per_cm2=density_limit,
        )

    leakage_dbm = detection.pump_leakage_dbm
    if leakage_dbm is not None and math.isfinite(leakage_dbm):
        leak_w = 1e-3 * 10.0 ** (float(leakage_dbm) / 10.0)
        leak_i = responsivity * leak_w
    else:
        leak_i = 0.0

    background = sa.OpticalBackgroundSpec(
        aggregate_leakage_current_a=leak_i,
        probe_extra_current_a=unwanted_eom_i,
        extra_rin_psd_a2_per_hz=extra_rin_psd,
        label="sabes_detection_background",
    )
    elec_psd = float(detector_readout.electronic_noise_a_per_rthz) ** 2
    return sa.compute_reference_budget(
        _arm_state("probe", probe_r, unwanted_eom_w),
        _arm_state("conjugate", conj_r, 0.0),
        electronic_dark_psd_a2_per_hz=elec_psd,
        weight=weight,
        background=background,
        mode="balanced",
        plane="photodiode_current",
        bypass_available_w=bypass_available_w,
        rf_transimpedance_v_per_a=transimpedance,
        rf_max_swing_v=rf_swing,
        monitor_gain_v_per_a=mon_gain,
        monitor_max_v=mon_max,
    )
