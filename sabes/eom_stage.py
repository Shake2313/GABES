"""Physical modulator for the SABES seed path. Opt-in.

The default source chain uses `devices.PhaseModulator`: one ideal phase tone, with a
nominal V_π and an effective RF power. This module builds the same stage from what a
bench can say about a real one: the device type, a drive that was calibrated or is
assumed, a second harmonic, the bias, the polarisation and the loss with the RF off.
The optics are in `gabes.electro_optic`; this module holds the apparatus inputs.

A generator display is not a drive. It says nothing about the voltage at the electrode
until a `DriveScale` was measured with the same generator, amplifier and cable at the
same frequency. Without one a display gives no line powers.

Nothing about the installed modulator is known here.
"""
from dataclasses import dataclass

import math

from gabes import electro_optic
from gabes.electro_optic import DriveScale, Lines

from .beamstate import SpectralLine, linear_jones
from .devices import aligned_fraction, db_to_fraction, sideband_label

DEVICES = ("phase", "opposite arms", "single arm")
FREQUENCY_TOLERANCE = 0.01
POLARISATION_LIMIT_DB = 20.0


class DriveCalibrationMissing(ValueError):
    """Line powers were asked of an RF reading that has no calibration."""


@dataclass(frozen=True)
class PhysicalModulator:
    """Inputs of the physical route.

    The drive is stated in one of two ways:
      index, index_origin   β of one optical path, "assumed" or from a "line ratio"
      reading_dbm, scale    an RF reading with the scale measured for it

    device                  "phase", or a two-arm intensity modulator driven on
                            "opposite arms" or on a "single arm"
    phase_difference_rad    bias of a two-arm device: 0 at maximum, π at minimum
    extinction_db           its undriven maximum over minimum. None: not given, the arms
                            then count as equal
    harmonic_dbc, harmonic_phase_rad
                            second harmonic at the electrode against the tone
    other_polarisation_ratio
                            κ, how deeply the other polarisation is modulated. None
                            for a guide that does not carry it
    insertion_loss_db       with the RF off, a two-arm device at maximum. None takes the
                            calibrated value, which was derived for the default drive
    max_input_w             optical limit, None for the calibrated one
    rf_port_dbm, rf_limit_dbm
                            RF power measured at the connector and its rating
    limits_source           where the limits come from
    """
    device: str = "phase"
    index: float | None = None
    index_origin: str = "assumed"
    reading_dbm: float | None = None
    scale: DriveScale | None = None
    phase_difference_rad: float | None = None
    extinction_db: float | None = None
    harmonic_dbc: float | None = None
    harmonic_phase_rad: float = 0.0
    other_polarisation_ratio: float | None = None
    insertion_loss_db: float | None = None
    max_input_w: float | None = None
    rf_port_dbm: float | None = None
    rf_limit_dbm: float | None = None
    limits_source: str = ""

    def __post_init__(self):
        if self.device not in DEVICES:
            raise ValueError(f"unknown modulator type: {self.device!r}")
        if (self.index is None) == (self.reading_dbm is None):
            raise ValueError("state the drive once: a modulation index or an RF reading")
        if self.index is not None and not 0.0 <= self.index < math.inf:
            raise ValueError("the modulation index must be finite and not negative")
        if self.index_origin not in ("assumed", "line ratio"):
            raise ValueError(f"unknown origin of the index: {self.index_origin!r}")
        if self.insertion_loss_db is not None and not self.insertion_loss_db >= 0.0:
            raise ValueError("the insertion loss must not be negative")
        if self.extinction_db is not None and not 0.0 < self.extinction_db < math.inf:
            raise ValueError("the extinction ratio must be positive and finite: leave it "
                             "out for equal arms")
        if self.device == "phase":
            if self.phase_difference_rad is not None or self.extinction_db is not None:
                raise ValueError("a phase modulator has no bias and no extinction ratio")
            return
        if self.phase_difference_rad is None:
            raise ValueError("a two-arm modulator needs its phase difference")
        if self.index_origin == "line ratio" or (
                self.scale is not None and self.scale.source == "ratio"):
            raise ValueError("a carrier ratio gives the index of a phase modulator only: "
                             "with two arms it also depends on the bias")
        if self.harmonic_dbc is not None:
            raise ValueError("the second harmonic is modelled for a phase modulator only")
        if self.other_polarisation_ratio is not None:
            raise ValueError("the other polarisation of a two-arm modulator has a bias of "
                             "its own, which is unknown")

    @classmethod
    def from_carrier_ratio(cls, ratio, *, side, **inputs):
        """A phase modulator whose output shows this carrier over first order."""
        return cls(index=electro_optic.index_from_carrier_ratio(ratio, side=side),
                   index_origin="line ratio", **inputs)

    @property
    def drive_origin(self):
        """Where the index comes from: assumed, line ratio, marker, ratio, port, scan."""
        if self.index is not None:
            return self.index_origin
        return "uncalibrated" if self.scale is None else self.scale.source

    @property
    def modulation_index(self):
        """β of the driven path."""
        if self.index is not None:
            return self.index
        if self.scale is None:
            raise DriveCalibrationMissing(
                "an RF reading without a calibration gives no modulation index: measure "
                "the reading of the first-order maximum, of the carrier null or of one "
                "carrier ratio, or the V_pi and power at the connector")
        return self.scale.index(self.reading_dbm)

    def _lines(self, factor=1.0):
        beta = factor * self.modulation_index
        if self.device != "phase":
            return electro_optic.two_arm_lines(
                beta, -beta if self.device == "opposite arms" else 0.0,
                self.phase_difference_rad,
                math.inf if self.extinction_db is None else self.extinction_db)
        if self.harmonic_dbc is None:
            return electro_optic.phase_lines(beta)
        return electro_optic.two_tone_lines(
            beta, electro_optic.harmonic_index(beta, self.harmonic_dbc),
            self.harmonic_phase_rad)

    def build(self, frequency_hz, calibration):
        """The stage of a chain. Asks for the lines now, so a missing scale shows here."""
        calibrated = self.insertion_loss_db is None
        return ModulatorStage(
            inputs=self, frequency_hz=frequency_hz, lines=self._lines(),
            other_lines=None if self.other_polarisation_ratio is None
            else self._lines(self.other_polarisation_ratio),
            insertion_loss_db=calibration.value("eom_insertion_loss_db") if calibrated
            else self.insertion_loss_db,
            insertion_loss_origin="calibrated" if calibrated else "stated",
            max_input_w=calibration.value("eom_max_input_w") if self.max_input_w is None
            else self.max_input_w)


@dataclass(frozen=True)
class ModulatorStage:
    """The modulator at one setting. ``lines`` are those of light on its axis."""
    inputs: PhysicalModulator
    frequency_hz: float
    lines: Lines
    other_lines: Lines | None
    insertion_loss_db: float
    insertion_loss_origin: str
    max_input_w: float
    axis_deg: float = 0.0

    @property
    def modulation_index(self):
        return self.inputs.modulation_index

    def _spectrum(self, powers, power_w):
        return tuple(SpectralLine(order * self.frequency_hz, power_w * fraction,
                                  sideband_label(order))
                     for order, fraction in powers.items())

    def apply(self, beam):
        """(output on the modulator axis, lines of the other polarisation).

        The second part keeps its own polarisation, so it is not added to the beam. The
        polariser that follows in the seed path removes it.
        """
        axis = linear_jones(self.axis_deg)
        split = electro_optic.split_polarisations(
            min(aligned_fraction(beam, axis), 1.0), self.lines, self.other_lines)
        power_w = beam.total_power_w * db_to_fraction(self.insertion_loss_db)
        return (beam.with_lines(self._spectrum(split.axis, power_w)).with_jones(axis),
                self._spectrum(split.other, power_w))

    def warnings(self, beam):
        """Conditions under which the numbers of this stage should not be trusted."""
        found, inputs = [], self.inputs
        source = f" ({inputs.limits_source})" if inputs.limits_source else ""
        if beam.total_power_w > self.max_input_w:
            found.append(f"EOM input {beam.total_power_w * 1e3:.1f} mW is above "
                         f"{self.max_input_w * 1e3:.0f} mW{source}")
        if (inputs.rf_port_dbm is not None and inputs.rf_limit_dbm is not None
                and inputs.rf_port_dbm > inputs.rf_limit_dbm):
            found.append(f"RF power {inputs.rf_port_dbm:.1f} dBm at the EOM is above "
                         f"{inputs.rf_limit_dbm:.1f} dBm{source}")
        if inputs.scale is not None and (
                inputs.scale.frequency_error(self.frequency_hz) > FREQUENCY_TOLERANCE):
            found.append(
                f"the EOM drive was calibrated at {inputs.scale.frequency_hz / 1e9:.3f} GHz "
                f"and is used at {self.frequency_hz / 1e9:.3f} GHz")
        if self.modulation_index > electro_optic.CARRIER_NULL:
            found.append("the EOM drive is above the carrier null")
        # A guide that rejects the other polarisation only loses that light.
        off_axis = 1.0 - aligned_fraction(beam, linear_jones(self.axis_deg))
        if self.other_lines is not None and off_axis > db_to_fraction(POLARISATION_LIMIT_DB):
            found.append(f"{off_axis * 100:.1f} % of the EOM input is off its axis and "
                         "leaves in the other polarisation")
        return tuple(found)


def drive_view(chain):
    """The drive of either route: index, its origin and the RF power still missing to
    the first-order maximum and to the carrier null (None where a device has none)."""
    stage = chain.modulator
    physical = chain.eom_model == "physical"
    beta = stage.modulation_index
    has_null = not physical or stage.inputs.device != "single arm"
    return dict(
        modulation_index=beta,
        origin=stage.inputs.drive_origin if physical else "nominal",
        to_first_order_maximum_db=electro_optic.drive_distance_db(beta),
        to_carrier_null_db=electro_optic.drive_distance_db(
            beta, electro_optic.CARRIER_NULL) if has_null else None)


def eom_record(chain):
    """The modulator of a chain as plain values, for a session export."""
    stage, output = chain.modulator, chain.eom_output
    arrived = next(row.beam for row in chain.stages
                   if (row.path, row.name) == ("seed", "into fiber EOM"))
    aligned = min(aligned_fraction(arrived, linear_jones(stage.axis_deg)), 1.0)
    record = dict(
        model=chain.eom_model, **drive_view(chain), frequency_hz=stage.frequency_hz,
        insertion_loss_db=stage.insertion_loss_db, input_power_w=arrived.total_power_w,
        aligned_fraction=aligned, off_axis_power_w=(1.0 - aligned) * arrived.total_power_w,
        lines=[dict(order=round(line.offset_hz / stage.frequency_hz),
                    power_w=line.power_w) for line in output.lines])
    if chain.eom_model == "physical":
        slopes = stage.lines.power_slopes
        for row in record["lines"]:
            row["log_sensitivity"] = stage.lines.log_sensitivity(row["order"])
            row["power_slope"] = slopes[row["order"]]
        record.update(
            insertion_loss_origin=stage.insertion_loss_origin,
            other_polarisation=[
                dict(order=round(line.offset_hz / stage.frequency_hz), power_w=line.power_w)
                for line in chain.eom_other_polarisation],
            inputs=stage.inputs)
        if stage.inputs.device != "phase":
            record["extinction"] = ("equal arms assumed" if stage.inputs.extinction_db is None
                                    else "stated")
    return record
