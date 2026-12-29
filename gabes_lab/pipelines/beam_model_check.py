"""Judge of the local beam response: its gains against finished Spatial results.

Run: python -m gabes_lab.pipelines.beam_model_check [--cases cases.json] [--out runs/...]
Inputs: finished Spatial results (`case` writes one entry); this pipeline starts none.
Outputs: table.json with one row per condition and run.json under runs/.

The SABES beam module says "model error not assessed" on every calculated picture.
Only a row of this table can change that, and only at the condition of the row:
the Spatial result must have passed its own refinement (status RESOLVED), and both
sides must use the same emission form. Any other result gives "not assessed" and no
difference, so an unconverged number is never quoted. Nothing in the app reads this.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path

import numpy as np

from gabes import fwm_local_response as local
from gabes import fwm_zeeman_gain as engine
from gabes.beam_accuracy import MET, MODEL_NOT_ASSESSED, OUTPUT_TOLERANCE, PICTURE, Request
from gabes.beam_medium import through_cell
from gabes.beam_transport import Beam, Frame, free_space
from gabes.fwm_spatial_contracts import Beam as SpatialBeam
from gabes.fwm_spatial_contracts import Cell, Setup, comparison_setup
from gabes.schemes import fwm
from gabes_lab.blocks.io import read_json, write_json
from gabes_lab.blocks.runner import start_run

RESOLVED = "RESOLVED"
ASSESSED = "assessed"
#: The frozen comparison points of the Spatial backend. No result passed its refinement yet.
OPEN_POINTS = ("Sim", "P", "C", "D")


class NotComparable(ValueError):
    """The two sides do not describe the same physics; no row is written for them."""


def case(label, setup, status, receiver=None):
    """One finished Spatial result as strict JSON. ``status`` is that of its
    ``assess_refinements``; ``receiver`` its ``Receiver`` or None."""
    gains = None if receiver is None else [float(receiver.whole_gain[row, 0]) for row in (0, 1)]
    return dict(label=str(label), status=str(status), setup=asdict(setup), whole_gain=gains)


def open_points():
    """The comparison points with the emission form of the local response."""
    return [case(label, replace(comparison_setup(label, radius_m=3e-3), emission_mode=local.EMISSION_FORM),
                 "REFINEMENT_REQUIRED") for label in OPEN_POINTS]


def setup_from(values):
    values = dict(values)
    beams = {name: SpatialBeam(**values.pop(name)) for name in ("pump", "probe", "conjugate")}
    return Setup(cell=Cell(**values.pop("cell")), **beams, **values)


def local_inputs(setup):
    """(LocalResponse, entrance beams, cell length) for the condition of a Spatial result."""
    if setup.emission_mode != local.EMISSION_FORM:
        raise NotComparable(f"emission forms differ: Spatial {setup.emission_mode}, "
                            f"local {local.EMISSION_FORM}")
    if setup.entry_f3_fraction is not None:
        raise NotComparable("the local response lets atoms enter in the thermal state")
    if setup.pump.offset_xy_m != (0., 0.) or setup.probe.offset_xy_m != (0., 0.):
        raise NotComparable("the local comparison takes beams that cross on the axis")
    pump, probe, length = setup.pump, setup.probe, setup.cell.length_m
    params = dict(fwm.FWMScheme().defaults(), opd=setup.detuning_rad_s/(2e9*math.pi),
                  tpd=setup.delta_rad_s/(2e6*math.pi), temp_c=setup.temperature_k-273.15,
                  pump_mw=1e3*setup.pump_power_w, probe_uw=1e6*setup.seed_power_w,
                  pump_waist_um=1e6*pump.waist_m, probe_waist_um=1e6*probe.waist_m, cell_mm=1e3*length,
                  seeded_angle_deg=math.degrees(probe.angle_rad))
    medium = local.LocalResponse(local.atom_table(engine.context_from_params(params), params["tpd"]))
    waves = dict(pump=medium.table.wavenumbers[0], seed=medium.table.wavenumbers[1])
    out = {}
    for name, beam, power in (("pump", pump, setup.pump_power_w), ("seed", probe, setup.seed_power_w)):
        frame = Frame.from_radius(beam.waist_m, 2*math.pi/waves[name]).through(
            free_space(-beam.focus_z_m))[0]
        slope = beam.angle_rad
        out[name] = Beam(frame, power, (-beam.crossing_z_m*math.tan(slope), slope, 0., 0.))
    return medium, out, length


def compare(entry):
    """One row. The local gains are calculated only for a Spatial result that passed."""
    medium, beams, length = local_inputs(setup_from(entry["setup"]))
    row = dict(label=entry["label"], spatial_status=entry["status"], setup=entry["setup"],
               emission_form=local.EMISSION_FORM, model_error=MODEL_NOT_ASSESSED)
    if entry["status"] != RESOLVED:
        return dict(row, reason=f"the Spatial result is {entry['status']}, not {RESOLVED}")
    try:
        checked = through_cell(beams, medium, length, Request(PICTURE, OUTPUT_TOLERANCE))
    except local.StrongTwins as refused:
        return dict(row, local_status="refused", reason=str(refused))
    seed = beams["seed"].power_w
    gains = {name: checked.value.beams[name].power_w/seed for name in ("probe", "conjugate")}
    row.update(local_status=checked.record.status, local_bound=checked.record.bound, local_gain=gains)
    if checked.record.status != MET:
        return dict(row, reason="the local calculation missed its tolerance")
    truth = dict(zip(("probe", "conjugate"), entry["whole_gain"] or ()))
    if len(truth) != 2 or not all(np.isfinite(v) and v > 0. for v in truth.values()):
        raise ValueError(f"{entry['label']}: a resolved result needs two positive whole-arm gains")
    return dict(row, model_error=ASSESSED, spatial_gain=truth,
                relative_difference={name: gains[name]/truth[name]-1. for name in truth},
                valid_for="the condition of this row only")


def table(entries):
    """Rows for all comparable entries; the others keep their reason."""
    rows = []
    for entry in entries:
        try:
            rows.append(compare(entry))
        except NotComparable as error:
            rows.append(dict(label=entry["label"], spatial_status=entry["status"], refused=str(error),
                             model_error=MODEL_NOT_ASSESSED))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, help="JSON list made with `case`")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    entries = read_json(args.cases) if args.cases else open_points()
    with start_run("beam_model_check", out=args.out,
                   config=dict(cases=str(args.cases or "open points"))) as run:
        rows = table(entries)
        write_json(run.path("table.json"), rows)
    done = sum(row["model_error"] == ASSESSED for row in rows)
    print(f"{done} of {len(rows)} conditions assessed")
    for row in rows:
        print(f"{row['label']}: {row.get('relative_difference') or row.get('refused') or row.get('reason')}")
    return rows


if __name__ == "__main__":
    main()
