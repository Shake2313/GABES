"""
Optic models. Each device maps a `BeamState` to a `BeamState`.

Everything here is a closed-form device law with a small number of coefficients.
Coefficients that cannot be predicted (alignment efficiency, etalon leakage, the
tapered-amplifier P-I curve) are inputs, not guesses baked into the code -- see
`sabes.calibration` for how they carry their provenance.

Scope note: these are steady-state power/mode/polarization laws. No thermal
transients, no feedback loops, no phase noise. SABES answers "what arrives at the
cell, and what arrives at the detector", not "how does the lock behave".
"""
from dataclasses import dataclass

import math

from gabes import decibel, electro_optic
from gabes import etalon as etalon_optics
from gabes import optical_amplifier
from gabes.electro_optic import bessel_j, dbm_to_watt, rf_peak_volts  # noqa: F401 (API)

from .beamstate import SpectralLine, apply_jones_matrix, linear_jones


def aligned_fraction(beam, axis):
    """Fraction of the power whose polarization lies along the Jones vector `axis`."""
    return abs(beam.jones[0] * axis[0].conjugate()
               + beam.jones[1] * axis[1].conjugate()) ** 2


def db_to_fraction(db):
    """Transmission fraction of a positive insertion loss in dB."""
    return decibel.from_db(-abs(float(db)))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FreeSpace:
    """Propagation. The only device that makes divergence visible."""
    distance_m: float

    def apply(self, beam):
        return beam.with_mode(beam.mode.propagated(self.distance_m))


@dataclass(frozen=True)
class ThinLens:
    focal_m: float

    def apply(self, beam):
        return beam.with_mode(beam.mode.through_thin_lens(self.focal_m))


@dataclass(frozen=True)
class Telescope:
    """Afocal Keplerian pair, waist to waist: magnification exactly f2 / f1.

    This is the device that sets the waist in the cell. In the Sim et al. setup
    the pump is a 2.0 mm collimator through f300 -> f150 and the seed a 1.6 mm
    collimator through f400 -> f150, which is where 530 / 330 um come from.

    The input waist is taken to sit at L1's front focal plane and the output
    waist lands on L2's back focal plane, which is the arrangement that makes the
    magnification purely geometric. Putting the waist at the lens instead would
    leave the output slightly converging, so the waist depends on the cell
    position. Use the designed arrangement until those distances are measured.
    """
    f1_m: float
    f2_m: float

    def apply(self, beam):
        stage = FreeSpace(self.f1_m).apply(beam)
        stage = ThinLens(self.f1_m).apply(stage)
        stage = FreeSpace(self.f1_m + self.f2_m).apply(stage)
        stage = ThinLens(self.f2_m).apply(stage)
        return FreeSpace(self.f2_m).apply(stage)

    @property
    def magnification(self):
        return self.f2_m / self.f1_m


@dataclass(frozen=True)
class FiberCollimator:
    """Fiber output collimated to a stated 1/e^2 diameter.

    Also resets the mode origin: the collimator's output waist is the reference
    plane for everything downstream.
    """
    output_diameter_m: float
    m2: float = 1.0

    def apply(self, beam):
        mode = beam.mode
        return beam.with_mode(type(mode)(
            waist_m=0.5 * float(self.output_diameter_m),
            wavelength_m=mode.wavelength_m,
            z_m=0.0,
            m2=float(self.m2)))


@dataclass(frozen=True)
class WaistRescale:
    """Multiply the waist by a calibration factor, holding z/z_R.

    Not an optic. It carries the one shared factor by which the ideal
    collimator-times-magnification chain misses the measured cell waists, so that
    discrepancy stays visible as a named coefficient instead of being absorbed
    into a lens focal length that does not match the one on the table.
    """
    factor: float = 1.0

    def apply(self, beam):
        mode = beam.mode
        ratio = mode.z_m / mode.rayleigh_m
        waist = mode.waist_m * float(self.factor)
        rayleigh = math.pi * waist ** 2 / mode.wavelength_eff_m
        return beam.with_mode(type(mode)(
            waist_m=waist, wavelength_m=mode.wavelength_m,
            z_m=ratio * rayleigh, m2=mode.m2))


@dataclass(frozen=True)
class Aperture:
    """Circular iris. `offset_m` is the beam centre's distance from the iris centre."""
    radius_m: float
    offset_m: float = 0.0

    def apply(self, beam):
        return beam.scaled(
            beam.mode.clipping_transmission(self.radius_m, self.offset_m))


@dataclass(frozen=True)
class LossElement:
    """Lumped alignment / surface / handling loss for one stage.

    Every stated loss in SABES is one of these, so the budget table can show
    where the power went instead of hiding it in a device's efficiency.
    """
    transmission: float = 1.0
    label: str = ""

    @classmethod
    def from_db(cls, db, label=""):
        return cls(db_to_fraction(db), label)

    def apply(self, beam):
        return beam.scaled(self.transmission)


# ---------------------------------------------------------------------------
# Polarization
# ---------------------------------------------------------------------------


def _conjugate_by_rotation(diagonal, angle_rad):
    """R(theta) . diag(a, b) . R(-theta) as a nested tuple."""
    a, b = diagonal
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return ((a * c * c + b * s * s, (a - b) * c * s),
            ((a - b) * c * s, a * s * s + b * c * c))


@dataclass(frozen=True)
class HalfWavePlate:
    """Rotates linear polarization by 2*(angle - zero). `zero_deg` is mount zero."""
    angle_deg: float
    zero_deg: float = 0.0

    def apply(self, beam):
        a = math.radians(self.angle_deg - self.zero_deg)
        c, s = math.cos(2.0 * a), math.sin(2.0 * a)
        fraction, jones = apply_jones_matrix(beam.jones, ((c, s), (s, -c)))
        return beam.scaled(fraction).with_jones(jones)


@dataclass(frozen=True)
class QuarterWavePlate:
    angle_deg: float
    zero_deg: float = 0.0

    def apply(self, beam):
        a = math.radians(self.angle_deg - self.zero_deg)
        matrix = _conjugate_by_rotation((1.0 + 0j, 1j), a)
        fraction, jones = apply_jones_matrix(beam.jones, matrix)
        return beam.scaled(fraction).with_jones(jones)


@dataclass(frozen=True)
class Polarizer:
    """Glan-Taylor / sheet polarizer. `extinction_ratio` is power, e.g. 1e5."""
    angle_deg: float = 0.0
    extinction_ratio: float = 1e5
    insertion_loss: float = 0.0

    def apply(self, beam):
        leak_amp = math.sqrt(1.0 / max(float(self.extinction_ratio), 1.0))
        matrix = _conjugate_by_rotation((1.0 + 0j, complex(leak_amp)),
                                        math.radians(self.angle_deg))
        fraction, jones = apply_jones_matrix(beam.jones, matrix)
        return beam.scaled(fraction * (1.0 - self.insertion_loss)).with_jones(jones)


@dataclass(frozen=True)
class PolarizingBeamSplitter:
    """Two-port PBS. `split` returns (transmitted, reflected).

    The finite-extinction leakage is transferred to the wrong port, so the two
    output powers sum to the input power after insertion loss.
    """
    extinction_ratio: float = 3000.0
    insertion_loss: float = 0.0

    def split(self, beam):
        loss = float(self.insertion_loss)
        if not 0.0 <= loss <= 1.0:
            raise ValueError("insertion_loss must lie between zero and one")
        ratio = max(float(self.extinction_ratio), 1.0)
        main = ratio / (ratio + 1.0)
        leak = 1.0 / (ratio + 1.0)
        main_amp, leak_amp = math.sqrt(main), math.sqrt(leak)
        t_fraction, t_jones = apply_jones_matrix(
            beam.jones, ((main_amp, 0j), (0j, leak_amp)))
        r_fraction, r_jones = apply_jones_matrix(
            beam.jones, ((leak_amp, 0j), (0j, main_amp)))
        transmitted = beam.scaled(t_fraction * (1.0 - loss)).with_jones(t_jones)
        reflected = beam.scaled(r_fraction * (1.0 - loss)).with_jones(r_jones)
        return transmitted, reflected

    def apply(self, beam):
        return self.split(beam)[0]


# ---------------------------------------------------------------------------
# Active devices
# ---------------------------------------------------------------------------


#: Suppression of the light across the gain axis of an amplifier.
INPUT_EXTINCTION_RATIO = 1e4


def amplified(beam, output_w, m2_out=1.0, output_axis_deg=0.0):
    """``beam``, which entered an amplifier, as its output line of ``output_w``."""
    input_w = beam.total_power_w
    out = beam.scaled(0.0 if input_w <= 0.0 else output_w / input_w)
    out = out.with_jones(linear_jones(output_axis_deg))
    return out.with_mode(out.mode.with_m2(m2_out))


@dataclass(frozen=True)
class TaperedAmplifier:
    """Saturable MOPA stage.

        P_out = P_max(I) * P_in / (P_in + P_sat),   P_max = slope * (I - I_th)

    Three coefficients, all fixable from one measured P-I curve at a known seed
    power. Saturation is what makes the output insensitive to seed drift, which
    is why a bare linear gain would misreport the pump budget.

    The amplifier also degrades beam quality (`m2_out`) and adds broadband ASE.
    ASE is a continuum several nm wide. It lies under the pump, the seed and the
    conjugate. Etalons pass a few per cent of its power and leave its density next
    to the seed line as it was. Here `ase_fraction` only reduces the useful power.
    Where the rest goes is in `sabes.ase_budget`.
    """
    current_a: float
    threshold_a: float
    slope_w_per_a: float
    saturation_w: float
    m2_out: float = 1.0
    ase_fraction: float = 0.0
    input_axis_deg: float = 0.0
    output_axis_deg: float = 0.0
    input_extinction_ratio: float = INPUT_EXTINCTION_RATIO

    @property
    def max_power_w(self):
        return self.slope_w_per_a * max(self.current_a - self.threshold_a, 0.0)

    @property
    def law(self):
        """The same numbers as a `gabes.optical_amplifier.OnePoleLaw`."""
        return optical_amplifier.OnePoleLaw(self.threshold_a, self.slope_w_per_a,
                                            self.saturation_w)

    def gain_output_w(self, input_w):
        return optical_amplifier.one_pole_output(input_w, self.max_power_w,
                                                 self.saturation_w)

    def entering(self, beam):
        """The part of ``beam`` that is amplified, the one along the gain axis.

        The HWP in front of the amplifier exists to put the light there.
        """
        return Polarizer(self.input_axis_deg, self.input_extinction_ratio).apply(beam)

    def line_output_w(self, input_w):
        """Output without the ASE share."""
        return self.gain_output_w(input_w) * (1.0 - self.ase_fraction)

    def apply(self, beam):
        entering = self.entering(beam)
        return amplified(entering, self.line_output_w(entering.total_power_w),
                         self.m2_out, output_axis_deg=self.output_axis_deg)


@dataclass(frozen=True)
class PhaseModulator:
    """Fiber phase EOM: carrier -> Bessel sideband ladder at n * frequency_hz.

        beta = pi * V_peak / V_pi,   P_n = P_in * J_n(beta)^2

    The -1 sideband is the FWM seed; the residual carrier (J_0) is the undesired
    mode the etalons must kill. Because J_0 and J_1 are comparable at the drive
    that maximizes J_1, the carrier leaving the modulator is *not* small -- the
    filter chain, not the EOM, is what makes the seed pure.

    Polarization: only light on the waveguide axis counts as modulated.
    `orthogonal_leakage` is the fraction of the other component that is added to
    the carrier on the modulated axis, and the default of 0 loses it. That is a
    simplification: a guide that carries the other polarization modulates it too,
    about a third as deeply, and does not turn it. `sabes.eom_stage` models this.
    """
    frequency_hz: float
    v_pi_v: float
    rf_power_dbm: float
    impedance_ohm: float = 50.0
    insertion_loss_db: float = 0.0
    max_input_w: float = float("inf")
    axis_deg: float = 0.0
    orthogonal_leakage: float = 0.0
    # ``None`` sums Bessel sideband power adaptively.  The old fixed order
    # of six silently discarded 17 % of the optical power at the UI's 30 dBm
    # limit (beta ~= 7.1).
    max_order: int | None = None
    sideband_tail_tolerance: float = 1.0e-12

    def __post_init__(self):
        if self.frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be positive")
        if self.v_pi_v <= 0.0 or self.impedance_ohm <= 0.0:
            raise ValueError("v_pi_v and impedance_ohm must be positive")
        if self.max_order is not None and self.max_order < 0:
            raise ValueError("max_order must be non-negative or None")
        if not 0.0 < self.sideband_tail_tolerance < 1.0:
            raise ValueError("sideband_tail_tolerance must lie between 0 and 1")

    @property
    def modulation_index(self):
        return electro_optic.modulation_index(
            rf_peak_volts(self.rf_power_dbm, self.impedance_ohm), self.v_pi_v)

    @property
    def resolved_max_order(self):
        """Sideband order that closes ``sum J_n(beta)^2 = 1`` to tolerance."""
        if self.max_order is not None:
            return int(self.max_order)
        return electro_optic.phase_order(self.modulation_index,
                                         self.sideband_tail_tolerance)

    @property
    def lines(self):
        """Line amplitudes and what a change of the drive does to them."""
        return electro_optic.phase_lines(self.modulation_index, self.resolved_max_order)

    def sideband_fractions(self):
        """``{order: J_n(beta)^2}`` with a power-closed adaptive ladder."""
        return self.lines.powers

    def apply(self, beam):
        axis = linear_jones(self.axis_deg)
        aligned = aligned_fraction(beam, axis)
        p_in = beam.total_power_w
        transmission = db_to_fraction(self.insertion_loss_db)

        modulated_w = p_in * aligned * transmission
        leaked_w = p_in * (1.0 - aligned) * transmission * self.orthogonal_leakage

        lines = []
        for order, fraction in sorted(self.sideband_fractions().items()):
            power = modulated_w * fraction
            if order == 0:
                power += leaked_w
            lines.append(SpectralLine(order * self.frequency_hz, power,
                                      sideband_label(order)))
        return beam.with_lines(lines).with_jones(axis)

    def overdriven(self, beam):
        """True when the input exceeds the modulator's rated optical power."""
        return beam.total_power_w > self.max_input_w


def sideband_label(order):
    if order == 0:
        return "carrier"
    return f"sideband{order:+d}"


@dataclass(frozen=True)
class EtalonFilter:
    """Fabry-Perot filter, Airy transmission plus a lumped leakage floor.

        T(nu) = (T_peak - leak) / (1 + F sin^2(pi (nu - nu_0) / FSR)) + leak

    written so that T(peak) = T_peak exactly and T(stopband) -> leak: the floor
    is a stopband pedestal, not extra throughput.

    `leak` is the part an ideal Airy cascade cannot explain: surface scatter,
    the finite angular spread of a real beam washing out the resonance dip,
    alignment, and the noise floor of whatever measured the suppression. It
    matters because without it three cascaded ideal etalons predict a carrier
    suppression far below what Sim et al. report, which would overestimate the
    achievable squeezing. See `sabes.calibration` for the fitted default and its
    provenance.

    Tuning: tilt and temperature move the passband centre. This class takes the
    result as `center_offset_hz` and does not compute it from either.
    """
    fsr_hz: float
    fwhm_hz: float
    peak_transmission: float = 0.85
    center_offset_hz: float = 0.0
    leak: float = 0.0

    def __post_init__(self):
        if self.fsr_hz <= 0.0 or not 0.0 < self.fwhm_hz < self.fsr_hz:
            raise ValueError("require 0 < fwhm_hz < fsr_hz")
        if not 0.0 <= self.leak <= self.peak_transmission <= 1.0:
            raise ValueError("require 0 <= leak <= peak_transmission <= 1")

    @property
    def finesse(self):
        return self.fsr_hz / self.fwhm_hz

    @property
    def coefficient_of_finesse(self):
        return etalon_optics.coefficient_from_fwhm(self.fwhm_hz, self.fsr_hz)

    def airy_shape(self, offset_hz):
        """Normalized Airy profile: 1 on resonance, ~1/F deep in the stopband."""
        detune = (float(offset_hz) - self.center_offset_hz) / self.fsr_hz
        return etalon_optics.airy(math.pi * detune, self.coefficient_of_finesse)

    def transmission(self, offset_hz):
        return ((self.peak_transmission - self.leak) * self.airy_shape(offset_hz)
                + self.leak)

    def log_slope(self, offset_hz):
        """d ln T/dν [1/Hz] of the full transmission, floor included."""
        transmission = self.transmission(offset_hz)
        if transmission <= 0.0:
            return 0.0
        return ((transmission - self.leak) / transmission * float(
            etalon_optics.log_slope(float(offset_hz) - self.center_offset_hz,
                                    self.fsr_hz, self.coefficient_of_finesse)))

    def field_amplitude_transmission(self, offset_hz):
        """Calibration has no phase data; return ``sqrt(T)`` only."""
        return math.sqrt(max(self.transmission(offset_hz), 0.0))

    def apply(self, beam):
        return beam.with_lines(
            line.scaled(self.transmission(line.offset_hz)) for line in beam.lines)


def leak_from_carrier_ratio(etalon, stages, offset_hz, input_ratio, target_ratio):
    """Leakage floor per stage that reproduces a measured carrier:seed ratio.

    Solves `input_ratio * (T(offset) / T_peak)^stages = target_ratio` for the
    stopband floor, assuming the seed sits on the passband peak. This is the hook
    that turns a single measured suppression number into a model coefficient.
    """
    if stages <= 0 or target_ratio <= 0.0 or input_ratio <= 0.0:
        raise ValueError("stages, input_ratio and target_ratio must be positive")
    peak = etalon.peak_transmission
    # wanted = (peak - leak) * shape + leak  ->  solve the linear equation.
    wanted = (target_ratio / input_ratio) ** (1.0 / stages) * peak
    shape = etalon.airy_shape(offset_hz)
    denominator = 1.0 - shape
    if denominator <= 0.0:
        raise ValueError("offset_hz sits on the passband; no floor can be solved")
    return max((wanted - peak * shape) / denominator, 0.0)


@dataclass(frozen=True)
class FiberCoupling:
    """Free space -> single-mode fiber.

    Two separate effects, kept separate because only one of them is calibratable:

      alignment  a measured efficiency, the dominant term in practice;
      mode       a beam-quality penalty 4 M^2 / (1 + M^2)^2, the standard
                 Gaussian-overlap form (1 at M^2 = 1, falling monotonically).

    The fiber is also a spatial filter: whatever couples in emerges with
    M^2 ~ 1. That is why the tapered amplifier's degraded beam quality costs
    power here but does not propagate downstream.
    """
    alignment_efficiency: float = 1.0
    apply_mode_penalty: bool = True
    output_m2: float = 1.0

    @staticmethod
    def mode_penalty(m2):
        m2 = max(float(m2), 1.0)
        return 4.0 * m2 / (1.0 + m2) ** 2

    def apply(self, beam):
        efficiency = float(self.alignment_efficiency)
        if self.apply_mode_penalty:
            efficiency *= self.mode_penalty(beam.mode.m2)
        out = beam.scaled(efficiency)
        return out.with_mode(out.mode.with_m2(self.output_m2))
