"""Pump light on the D-mirrors and twin collection as the alignment moves.

The three beams of the cell (``beam_picture``, RT08) are carried from the cell
exit to the D-mirror plane, where all of them still share the pump axis. Each
D-mirror is a half-plane whose straight edge lies between the pump and its twin:
the probe mirror takes x > e and the conjugate mirror x < -e. The edges belong
to the table. They are set once for the nominal alignment at the chosen crossing
angle, ``e = edge_fraction * x_twin``, where ``x_twin`` is the nominal twin
distance from the pump axis at that plane. A seed offset or tilt then moves the
beams, not the mirrors.

Numbers at one point, with one error bound for all of them (constraint C28; the
light outside the beam is always taken from the field):

    pump share   pump power on each mirror / pump power at the cell exit
    collection   twin power on its own mirror / twin power at that plane
    gain         twin power at the cell exit / seed power at the entrance

The beam centres at the plane come from the same field and are not part of the
bound.

What reaches a detector also passes the exit PBS, which reflects the pump to its
dump. ``detector_tail`` takes the pump transmission of that PBS from the PBS
model of ``sabes.devices`` unless one is given, and the transmissions after the
D-mirror from the calibration. Diffuse scatter is not calculated: the fixed
``DetectionSettings.pump_leakage_dbm`` stays a separate term and stays the
default. ``detector_tail`` reports how the calculated tail compares with it.

Every point names its one-photon detuning (OPD), its two-photon detuning and the
modulator frequency f_EOM that sets it.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np

from gabes import beam_accuracy as accuracy
from gabes import decibel
from gabes.beam_accuracy import Request
from gabes.beam_medium import through_cell
from gabes.beam_transport import free_space

from . import beam_picture as picture
from . import bridge
from .beam_route import stations_behind_cell
from .beamline import SetupSettings
from .calibration import default_calibration
from .detection import DetectionSettings
from .devices import PolarizingBeamSplitter
from .layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT
from .layout.parts import CELL_TO_DMIRROR_M
from .layout.table import BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP, BEAM_SEED

#: Relative error asked of every number of a point (C28 needs its own bound).
TOLERANCE = .2
#: The mirror edge halfway between the pump axis and the nominal twin.
EDGE_FRACTION = .5
TWINS = (BEAM_PROBE, BEAM_CONJUGATE)
SIDES = {BEAM_PROBE: 1., BEAM_CONJUGATE: -1.}
SCOPE = ("weak seed; D-mirrors as half-planes fixed at the nominal alignment; "
         "lossless air from the cell exit to the D-mirrors; diffuse scatter not calculated")


@dataclass(frozen=True)
class Alignment:
    """One beam moved from its nominal path, at the cell centre.

    ``beam`` is "seed" or "pump"; the other one and the mirrors stay where the
    nominal alignment put them. ``offset_*_m`` moves it sideways and
    ``tilt_x_rad`` turns it about the cell centre in the plane of the crossing
    (x). A tilt out of that plane is not offered: the local response takes pump
    and seed crossing in one plane only (``gabes.fwm_local_response.check_input``).
    """
    offset_x_m: float = 0.
    offset_y_m: float = 0.
    tilt_x_rad: float = 0.
    beam: str = BEAM_SEED

    def __post_init__(self):
        if self.beam not in (BEAM_SEED, BEAM_PUMP):
            raise ValueError("the seed or the pump moves")

    def as_dict(self):
        return dict(beam=self.beam, offset_x_m=self.offset_x_m, offset_y_m=self.offset_y_m,
                    tilt_x_rad=self.tilt_x_rad)


@dataclass(frozen=True)
class SeparationPoint:
    """Pump share, collection, gain and centres at the D-mirror plane."""
    opd_ghz: float
    tpd_mhz: float
    f_eom_hz: float
    crossing_angle_deg: float
    alignment: Alignment
    distance_to_mirror_m: float     # cell exit -> D-mirror plane
    edge_m: float                   # distance of each mirror edge from the pump axis
    pump_exit_w: float
    pump_share: dict                # {twin: pump power on its mirror / pump at the exit}
    collection: dict                # {twin: twin power on its mirror / twin at the plane}
    gain: dict                      # {twin: twin at the exit / seed at the entrance}
    centres_m: dict                 # {beam: (x, y)} from the pump axis at the plane
    record: dict
    facts: dict = field(default_factory=dict)

    @property
    def bound(self):
        """Relative error bound of every number of the point; inf where none was found."""
        value = self.record.get("bound")
        return math.inf if value is None else float(value)

    @property
    def met(self):
        return self.record["status"] == accuracy.MET

    def pump_share_db(self, twin):
        share = self.pump_share[twin]
        return decibel.power_db(share) if share > 0. else -math.inf

    def as_dict(self):
        return dict(opd_ghz=self.opd_ghz, tpd_mhz=self.tpd_mhz, f_eom_hz=self.f_eom_hz,
                    crossing_angle_deg=self.crossing_angle_deg, alignment=self.alignment.as_dict(),
                    distance_to_mirror_m=self.distance_to_mirror_m, edge_m=self.edge_m,
                    pump_exit_w=self.pump_exit_w, pump_share=dict(self.pump_share),
                    collection=dict(self.collection), gain=dict(self.gain),
                    centres_m={k: list(v) for k, v in self.centres_m.items()},
                    calculation=self.record, scope=SCOPE)


def separation_for_angle_mm(angle_deg):
    """The D-mirror separation of ``SetupSettings`` that gives this crossing angle."""
    return 1e3*CELL_TO_DMIRROR_M*math.tan(math.radians(float(angle_deg)))


def settings_at(opd_ghz, angle_deg, base=None):
    """``SetupSettings`` at an OPD and a crossing angle; everything else as ``base``."""
    base = base or SetupSettings()
    return replace(base, opd_ghz=float(opd_ghz),
                   dmirror_separation_mm=separation_for_angle_mm(angle_deg))


def distance_to_mirror_m(layout, chain, detection=None, calibration=None):
    """Cell exit to the probe D-mirror along the drawn route."""
    total = 0.
    for station in stations_behind_cell(layout, BEAM_PROBE, chain, detection, calibration):
        total += station.length_m
        if station.optic.startswith("dm_"):
            return total
    raise ValueError("the route behind the cell has no D-mirror")


def _moved(beams, length_m, angle_rad, alignment):
    """The entrance beams with one of them moved about the cell centre."""
    name = alignment.beam
    beam = beams[name]
    nominal = angle_rad if name == BEAM_SEED else 0.
    tx = nominal+alignment.tilt_x_rad
    half = .5*length_m
    ray = (alignment.offset_x_m-half*math.tan(tx), tx, alignment.offset_y_m, beam.ray[3])
    return dict(beams, **{name: replace(beam, ray=ray)})


def _measure(distance_m, edge_m, seed_w):
    def side(sign):
        return (lambda x, y: x > edge_m) if sign > 0 else (lambda x, y: x < -edge_m)

    def measure(beams):
        pump = beams[BEAM_PUMP]
        at_pump = pump.through(free_space(distance_m))
        out = {}
        for twin in TWINS:
            out[f"pump_share_{twin}"] = at_pump.masked(side(SIDES[twin])).power_w/pump.power_w
            light = beams[twin].through(free_space(distance_m))
            out[f"collection_{twin}"] = light.masked(side(SIDES[twin])).power_w/light.power_w
            out[f"gain_{twin}"] = beams[twin].power_w/seed_w
        return out
    return measure


def separation_at(settings=None, alignment=Alignment(), *, tolerance=TOLERANCE,
                  layout=SIM_GOLD_PHYSICAL_LAYOUT, edge_fraction=EDGE_FRACTION,
                  detection=None, calibration=None, medium_=None):
    """One point. Raises ``ValueError`` where the local response refuses it."""
    settings = settings or SetupSettings()
    result = bridge.run(settings, solve=False)
    params = result.params
    length = picture.cell_length_m(params)
    angle = math.radians(float(params["seeded_angle_deg"]))
    distance = distance_to_mirror_m(layout, result.chain, detection, calibration)
    edge = edge_fraction*(distance+.5*length)*math.tan(angle)
    beams = _moved(picture.entrance_beams(result.chain, params), length, angle, alignment)
    medium_ = medium_ or picture.medium(params)
    measure = _measure(distance, edge, beams[BEAM_SEED].power_w)
    checked = through_cell(beams, medium_, length, Request(accuracy.LEAKAGE, tolerance),
                           measure=measure)
    out = checked.value.beams
    if not set(TWINS) <= set(out):
        raise ValueError("no twins leave the cell at this point")
    values = measure(out)
    centres = {}
    for name in (BEAM_PUMP, *TWINS):
        seen = out[name].through(free_space(distance)).moments()
        centres[name] = (seen["x_m"], seen["y_m"])
    return SeparationPoint(
        opd_ghz=float(settings.opd_ghz), tpd_mhz=float(params["tpd"]),
        f_eom_hz=float(settings.eom_frequency_hz),
        crossing_angle_deg=float(params["seeded_angle_deg"]), alignment=alignment,
        distance_to_mirror_m=distance, edge_m=edge, pump_exit_w=out[BEAM_PUMP].power_w,
        pump_share={t: values[f"pump_share_{t}"] for t in TWINS},
        collection={t: values[f"collection_{t}"] for t in TWINS},
        gain={t: values[f"gain_{t}"] for t in TWINS},
        centres_m=centres, record=checked.record.as_dict(),
        facts=dict(largest_twin_share=checked.value.facts.get("largest_twin_share")))


def downstream_transmission(layout, twin, chain, detection=None, calibration=None):
    """Power transmission from the D-mirror to the end of a twin route."""
    stations = stations_behind_cell(layout, twin, chain, detection, calibration)
    share, after = 1., False
    for station in stations:
        if after or station.optic.startswith("dm_"):
            share *= station.transmission
            after = True
    return share


def detector_tail(point, *, pbs_pump_transmission=None, detection=None, calibration=None,
                  layout=SIM_GOLD_PHYSICAL_LAYOUT, chain=None):
    """The calculated pump tail at each detector beside the fixed scatter term.

    The tail is pump at the exit x pump share x PBS pump transmission x the
    transmissions behind the D-mirror. The fixed term is
    ``DetectionSettings.pump_leakage_dbm``, unchanged. ``tail_over_fixed_db``
    is the difference; ``pbs_transmission_for_fixed`` is the PBS transmission at
    which the tail alone would equal the fixed term.
    """
    detection = detection or DetectionSettings()
    calibration = calibration or default_calibration()
    if pbs_pump_transmission is None:
        ratio = PolarizingBeamSplitter().extinction_ratio
        pbs_pump_transmission, pbs_source = 1./(ratio+1.), f"sabes.devices PBS, extinction {ratio:g}"
    else:
        pbs_source = "given"
    t_pbs = float(pbs_pump_transmission)
    if not 0. < t_pbs <= 1.:
        raise ValueError("pbs_pump_transmission must lie in (0, 1]")
    if chain is None:
        chain = bridge.run(settings_at(point.opd_ghz, point.crossing_angle_deg), solve=False).chain
    fixed_w = decibel.dbm_to_watt(detection.pump_leakage_dbm)
    arms = {}
    for twin in TWINS:
        after = downstream_transmission(layout, twin, chain, detection, calibration)
        on_mirror = point.pump_exit_w*point.pump_share[twin]
        tail = on_mirror*t_pbs*after
        arms[twin] = dict(
            pump_on_mirror_before_pbs_w=on_mirror, transmission_after_mirror=after,
            tail_w=tail, tail_dbm=decibel.watt_to_dbm(tail) if tail > 0. else -math.inf,
            fixed_dbm=detection.pump_leakage_dbm,
            tail_over_fixed_db=decibel.power_db(tail/fixed_w) if tail > 0. else -math.inf,
            tail_plus_fixed_dbm=decibel.watt_to_dbm(tail+fixed_w),
            pbs_transmission_for_fixed=fixed_w/(on_mirror*after) if on_mirror > 0. else math.inf)
    return dict(pbs_pump_transmission=t_pbs, pbs_source=pbs_source, bound=point.bound,
                default_unchanged=True, arms=arms)


#: Small alignment changes for the sensitivity: 50 um and 0.2 mrad, of either beam.
STEPS = {
    "seed offset x": Alignment(offset_x_m=50e-6),
    "seed offset y": Alignment(offset_y_m=50e-6),
    "seed tilt x": Alignment(tilt_x_rad=2e-4),
    "pump offset x": Alignment(offset_x_m=50e-6, beam=BEAM_PUMP),
    "pump offset y": Alignment(offset_y_m=50e-6, beam=BEAM_PUMP),
    "pump tilt x": Alignment(tilt_x_rad=2e-4, beam=BEAM_PUMP),
}


def sensitivity(settings=None, steps=None, *, tolerance=TOLERANCE, nominal=None, **kwargs):
    """Change of pump share (dB), collection, gain and centres for each small step.

    ``steps`` maps a name to an ``Alignment``.

    Each moved point is calculated with its own bound. A change is ``resolved``
    when it exceeds the combined bound of the two points; otherwise it is below
    what the calculation can tell apart.
    """
    settings = settings or SetupSettings()
    steps = dict(STEPS if steps is None else steps)
    nominal = nominal or separation_at(settings, tolerance=tolerance, **kwargs)
    rows = {}
    for name, step in steps.items():
        moved = separation_at(settings, step, tolerance=tolerance, **kwargs)
        limit = nominal.bound+moved.bound
        row = dict(step=step.as_dict(), bound=limit, met=nominal.met and moved.met)
        for twin in TWINS:
            before, after = nominal.pump_share[twin], moved.pump_share[twin]
            # A share that rounds to zero has no ratio; it is not resolved either.
            ratio = after/before if before > 0. and after > 0. else math.nan
            row[f"pump_share_{twin}_db"] = decibel.power_db(ratio) if ratio == ratio else math.nan
            row[f"pump_share_{twin}_resolved"] = bool(ratio == ratio and abs(ratio-1.) > limit)
            change = moved.collection[twin]-nominal.collection[twin]
            row[f"collection_{twin}"] = change
            row[f"collection_{twin}_resolved"] = abs(change) > limit*nominal.collection[twin]
            row[f"gain_{twin}_relative"] = moved.gain[twin]/nominal.gain[twin]-1.
        row["centre_shift_m"] = {beam: tuple(np.subtract(moved.centres_m[beam],
                                                         nominal.centres_m[beam]))
                                 for beam in moved.centres_m}
        rows[name] = row
    return dict(nominal=nominal, steps=rows)


#: The comparison of the checklist: two OPDs, crossing angles 0.30-0.50 degrees.
COMPARED_OPDS_GHZ = (1.0, -1.04)
COMPARED_ANGLES_DEG = (.30, .40, .50)


def compare(opds_ghz=COMPARED_OPDS_GHZ, angles_deg=COMPARED_ANGLES_DEG, *, base=None,
            steps=None, tolerance=TOLERANCE, **kwargs):
    """Sensitivity and gain at each OPD and crossing angle; refusals keep their reason."""
    rows = []
    for opd in opds_ghz:
        for angle in angles_deg:
            settings = settings_at(opd, angle, base)
            try:
                found = sensitivity(settings, steps, tolerance=tolerance, **kwargs)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as refused:
                rows.append(dict(opd_ghz=float(opd), crossing_angle_deg=float(angle),
                                 f_eom_hz=float(settings.eom_frequency_hz), refused=str(refused)))
                continue
            rows.append(dict(opd_ghz=float(opd), crossing_angle_deg=float(angle),
                             f_eom_hz=found["nominal"].f_eom_hz, tpd_mhz=found["nominal"].tpd_mhz,
                             **found))
    return rows
