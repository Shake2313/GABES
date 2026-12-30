"""From the source chain through the cell to the picture at any point behind it.

Glue between the drawn table and ``gabes.beam_medium``: which light enters the
cell, which plane a click means, and what is written down about the result. The
atoms, the light and the errors are calculated in ``gabes``.

The beams start from the nominal cell-centre modes of the chain, as the solver
parameters do, and with the powers that the solver gets. ``operating_gain`` is the
gain of these beams. The FWM panel takes it at the selected point when its atoms are
the same 24-level ones, and otherwise keeps its own.
"""
from dataclasses import replace
import math

import numpy as np

from gabes import beam_accuracy as accuracy
from gabes import fwm_local_response as local
from gabes import fwm_zeeman_gain as engine
from gabes.beam import peak_intensity
from gabes.beam_accuracy import OUTPUT_TOLERANCE, PICTURE, Request
from gabes.beam_medium import through_cell
from gabes.beam_transport import Beam, Frame, free_space

from .beam_route import UNMEASURED, carry, stations_behind_cell, wavefront_at_cell
from .bridge import beam_shape_left_out
from .layout.table import BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP, BEAM_SEED

#: Links on which the pump axis is still the common axis of all three beams.
COMMON_AXIS = ("cell_entrance", "cell", "cell_exit", "pbs_out")
SCOPE = ("weak seed; powers of the FWM solver input; nominal cell-centre modes; "
         "lossless flat mirrors, thin lenses, known transmissions")


class NoPlane(ValueError):
    """This point of the table has no calculated plane; the text says why."""


def table_key(params):
    """(atoms, upper intensity [W/m^2]): equal keys share one atomic table.

    The upper end moves in factors of two, so a changed pump power mostly reuses
    the table.
    """
    raw = engine.context_from_params(params)
    peak = peak_intensity(raw["input_pump_power_W"], raw["w_pump_m"])
    top = local.HEADROOM*2.**math.ceil(math.log2(peak)) if peak > 0. else local.HEADROOM
    return local.atoms_key(raw, params["tpd"]), top


def medium(params):
    """The local response at these parameters. No atom is solved here."""
    return local.LocalResponse(local.atom_table(
        engine.context_from_params(params), params["tpd"], top_w_m2=table_key(params)[1]))


def cell_length_m(params):
    return 1e-3*float(params["cell_mm"])


def entrance_beams(chain, params):
    """{"pump", "seed"} at the cell entrance; they cross in the middle of the cell."""
    length = cell_length_m(params)
    angle = math.radians(float(params["seeded_angle_deg"]))
    back = free_space(-.5*length)
    pump = Beam(Frame.from_mode(chain.pump.mode).through(back)[0], 1e-3*float(params["pump_mw"]))
    seed = Beam(Frame.from_mode(chain.seed.mode).through(back)[0], 1e-6*float(params["probe_uw"]),
                ray=(-.5*length*math.tan(angle), angle, 0., 0.))
    return dict(pump=pump, seed=seed)


def beams_key(beams, length_m):
    """Plain numbers: everything of the light that the calculation in the cell depends on."""
    return tuple((name, *(number for q in (beam.frame.q_x, beam.frame.q_y)
                          for number in (float(q.real), float(q.imag))),
                  float(beam.frame.wavelength_m), float(beam.frame.m2), float(beam.power_w), *beam.ray)
                 for name, beam in sorted(beams.items()))+(float(length_m),)


def depth_in_cell(link, fraction, length_m):
    """Depth behind the cell entrance of a point on a drawn link, or None outside."""
    share = min(max(float(fraction), 0.), 1.)
    if (link.a, link.b) == ("cell_entrance", "cell"):
        return .5*length_m*share
    if (link.a, link.b) == ("cell", "cell_exit"):
        return .5*length_m*(1.+share)
    return None


def shows(link):
    """Whether a click on this link asks for light in or behind the cell."""
    if link.beam in (BEAM_PROBE, BEAM_CONJUGATE):
        return True
    return link.beam in (BEAM_PUMP, BEAM_SEED) and link.a in COMMON_AXIS


def at_point(passage, layout, link, fraction, chain, *, detection=None, calibration=None):
    """(Beam, distance behind the cell exit [m]) at a point of a drawn link.

    The distance is negative inside the cell. Every optic on the way acts once.
    """
    depth = depth_in_cell(link, fraction, passage.length_m)
    if depth is not None:
        found = passage.inside(depth)
        for name in ((link.beam, BEAM_PROBE, BEAM_SEED) if link.beam in (BEAM_PROBE, BEAM_SEED)
                     else (link.beam,)):
            if name in found:
                return found[name], depth-passage.length_m
        raise NoPlane(f"no {link.beam} light at this plane")
    names = (link.beam, BEAM_SEED) if link.beam == BEAM_PROBE else (link.beam,)
    beam = next((passage.beams[name] for name in names if name in passage.beams), None)
    if beam is None:
        raise NoPlane(f"no {link.beam} light behind the cell")
    if not shows(link):
        raise NoPlane("this plane lies in front of the cell")
    stations = stations_behind_cell(layout, link.beam, chain, detection, calibration)
    behind = 0.
    for station in stations:
        if (station.link.a, station.link.b) == (link.a, link.b):
            share = min(max(float(fraction), 0.), 1.)
            return carry(beam, stations, link.a, link.b, share), behind+share*station.length_m
        behind += station.length_m
    raise NoPlane(UNMEASURED if link.path_m is None else "this link is not on the way behind the cell")


def without_atoms(chain, params):
    """The same beams through an empty cell, for comparison."""
    return through_cell(entrance_beams(chain, params), None, cell_length_m(params)).value


def gain_ratios(medium_, checked):
    """{beam: whole-beam gain over the plane wave of the same atoms}, or {} without FWM."""
    entrance, out = checked.value.entrance, checked.value.beams
    if BEAM_CONJUGATE not in out or BEAM_SEED not in entrance:
        return {}
    plane = medium_.plane_wave_gains(entrance, checked.value.length_m)
    seed = entrance[BEAM_SEED].power_w
    return {name: out[name].power_w/seed/value
            for name, value in zip((BEAM_PROBE, BEAM_CONJUGATE), plane)}


def operating_gain(chain, params, passage=through_cell, medium_=None):
    """Whole-beam gains at the selected detuning for the FWM readout, with their record.

    ``refused`` holds the reason when the local response does not apply or its error
    bound is not met; the readout then keeps the plane-wave gain.
    """
    out = dict(internal_delta_mhz=float(params["tpd"]))
    try:
        checked = passage(entrance_beams(chain, params), medium_ or medium(params),
                          cell_length_m(params))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(out, refused=str(error))
    seed = checked.value.entrance[BEAM_SEED].power_w
    out.update(G_s=checked.value.beams[BEAM_PROBE].power_w/seed,
               G_c=checked.value.beams[BEAM_CONJUGATE].power_w/seed,
               record=checked.record.as_dict())
    if checked.record.status != accuracy.MET:
        out["refused"] = f"error bound {100*checked.record.bound:.2g} %"
    return out


def curvature_effect(medium_, beams, length_m, inverse_curvature_per_m):
    """{beam: relative change of the whole-beam gain} by a wavefront at the cell centre.

    ``inverse_curvature_per_m`` is {"pump": 1/R, "seed": 1/R} at the cell centre with
    the radii of ``beams``. The FWM solver gets no curvature, so this is the size of
    what it leaves out. Coarse runs on equal grids: their errors cancel in the ratio.
    """
    if not {BEAM_PUMP, BEAM_SEED} <= {name for name, beam in beams.items() if beam.power_w > 0.}:
        return {}
    centre, back = free_space(.5*length_m), free_space(-.5*length_m)

    def bent(name, beam, bend):
        frame = beam.frame.through(centre)[0]
        radius = math.inf if bend == 0. else 1./bend
        return replace(beam, frame=Frame.from_radius(frame.radius_m, frame.wavelength_m,
                                                     radius).through(back)[0])

    def gains(bends):
        light = {name: bent(name, beam, bends.get(name, 0.)) for name, beam in beams.items()}
        widest = max(float(max(beam.frame.radius_m)) for beam in light.values())
        raw = medium_.propagate(light, length_m, steps=4, samples=128, knots=medium_.knots[0],
                                half_width_m=5.*widest)
        return {name: raw.grid.integrated_power(raw.fields[name])
                for name in (BEAM_PROBE, BEAM_CONJUGATE)}
    flat, curved = gains({}), gains(inverse_curvature_per_m)
    return {name: curved[name]/flat[name]-1. for name in flat}


def numbers(beam, link):
    """Power, radii and centre at a plane, with what the centre refers to.

    Up to the D-mirrors all beams share the pump axis. Behind them each twin has its
    own mirrors and lens, so only the distance from its own chief ray has a meaning.
    """
    seen = beam.moments()
    out = dict(power_w=seen["power_w"], radius_x_m=seen["radius_x_m"], radius_y_m=seen["radius_y_m"],
               centre_from_chief_ray_m=(seen["x_m"]-beam.ray[0], seen["y_m"]-beam.ray[2]))
    if link is None or link.a in COMMON_AXIS:
        out["centre_from_pump_axis_m"] = (seen["x_m"], seen["y_m"])
    return out


def record(checked, medium_, *, beam=None, link=None, distance_m=None, plane_id=None, nominal=None):
    """What is exported with a picture: the calculation, its limits and the numbers."""
    facts, note = checked.value.facts, checked.record
    out = dict(
        calculation=note.as_dict(), scope=SCOPE,
        atoms=facts.get("atoms"), crossing_angle_rad=facts.get("crossing_angle_rad"),
        vacuum_mismatch_per_m=facts.get("vacuum_mismatch_per_m"),
        largest_twin_share=facts.get("largest_twin_share"),
        largest_twin_share_limit=local.TWIN_LIMIT,
        gain_whole_beam_over_plane_wave=gain_ratios(medium_, checked),
        gain_scope=(f"both gains from {medium_.model}; the FWM panel shows the whole-beam one "
                    "only when 24-level atoms are selected there"),
        cell_exit={name: numbers(light, None) for name, light in checked.value.beams.items()})
    if beam is not None:
        out["plane"] = dict(beam=link.beam, a=link.a, b=link.b, plane_id=plane_id,
                            distance_behind_cell_exit_m=distance_m, optics=list(beam.applied),
                            **numbers(beam, link))
    if nominal is not None:
        out["without_atoms"] = numbers(nominal, link)
    return out


def for_output(medium_, beams, length_m):
    """The same calculation at the tolerance of an output (1 percent), not of the screen."""
    return through_cell(beams, medium_, length_m, Request(PICTURE, OUTPUT_TOLERANCE))


def output_record(layout, chain, settings, params, *, detection=None, calibration=None, medium_=None):
    """Whole beams for a session export: gains, radii and centres with their record.

    It stands beside the FWM values and replaces none of them. ``curvature_effect``
    offers what the solver leaves out: the change of the whole-beam gain by the
    wavefront of the live lens route at the cell centre.
    """
    medium_ = medium_ or medium(params)
    beams, length = entrance_beams(chain, params), cell_length_m(params)
    try:
        checked = for_output(medium_, beams, length)
    except ValueError as refused:
        return dict(status="refused", reason=str(refused), scope=SCOPE,
                    left_out_by_the_solver=beam_shape_left_out(chain))
    planes = []
    for name, light in checked.value.beams.items():
        behind, stations = 0., stations_behind_cell(layout, name, chain, detection, calibration)
        for station in stations:
            behind += station.length_m
            here = carry(light, stations, station.link.a, station.link.b)
            planes.append(dict(beam=name, before=station.optic, distance_behind_cell_exit_m=behind,
                               length_source=station.scope, power_share_of_exit=here.power_w/light.power_w,
                               **numbers(here, station.link)))
    bends = wavefront_at_cell(layout, chain, settings)
    return dict(record(checked, medium_), status="calculated", planes=planes,
                left_out_by_the_solver=beam_shape_left_out(chain),
                live_wavefront_at_cell_centre_per_m=bends,
                curvature_effect=dict(
                    relative_change_of_gain=curvature_effect(medium_, beams, length, bends),
                    scope="same radii and powers, wavefront of the live lens route instead of a flat one"))


def sentence(note):
    """One line for the screen: atoms, calculation and bound. The record holds the model error."""
    model = note.medium.rsplit(" (rung", 1)[0]
    if note.status == accuracy.PROVISIONAL:
        return f"{model}. Provisional picture without an error bound; the checked one follows."
    points = note.levels.get("samples") if note.levels else None
    how = "Gaussian" if note.representation == "Gaussian" else (
        f"field on {points} × {points} points" if points else "field")
    if note.status != accuracy.MET:
        return (f"{model}, {how}. The calculation did not reach {100*note.tolerance:g} %: "
                f"bound {100*note.bound:.2g} %.")
    return f"{model}, {how}, calculation within {100*note.bound:.2g} %."
