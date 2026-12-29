"""The atoms on the way of a beam: a ladder that is climbed by conditions.

    rung 0  no atoms, or none that matter
    rung 1  one beam and its own complex index chi(I)
    rung 2  pump, probe and conjugate with the local 2x2 response
            (``gabes.fwm_local_response``)

``through_cell`` looks at which beams carry light and what the medium offers. A
caller names an observable and a tolerance, never a rung. Every result carries
its record. The Spatial solver is not on this ladder: it is the judge of rung 2
in the backend and is never called from here.

The light step is ``gabes.paraxial``; this module adds no second propagator.
"""
from dataclasses import dataclass, replace
import math

import numpy as np

from . import beam_accuracy as accuracy
from .beam_accuracy import Checked, Level, Record, Request
from .beam_transport import EDGE_LIMIT, Beam, free_space
from .nonlinear_response import ComplexSusceptibilityTable
from .paraxial import ParaxialGrid, _edge_mask, propagate

#: Half-width of the window in the cell, in units of the largest input radius.
CELL_WINDOW = 4.
STEPS, SAMPLES = (2, 32), (64, 256)
NO_ATOMS = "no atoms"


def nested_axis(count, level):
    """Indices of ``level`` knots out of ``count``, both ends kept."""
    stride = max(1, round((count-1)/(level-1)))
    index = np.arange(0, count, stride)
    return index if index[-1] == count-1 else np.r_[index, count-1]


@dataclass(frozen=True)
class CellExit:
    """Raw sampled fields {beam: E(y, x)} at the exit on one grid, plus facts.

    ``inside`` holds (z, {beam: E}) at a few planes in the cell.
    """
    grid: ParaxialGrid
    fields: dict
    inside: tuple = ()
    facts: dict = None


class OneBeamIndex:
    """Rung 1: the self-made index of a single beam from a chi(I) table."""
    rung = 1
    unbounded = ()                  # outputs outside the bound, with their reason in the notes

    def __init__(self, table, model, *, notes=()):
        if not isinstance(table, ComplexSusceptibilityTable):
            raise TypeError("table must be a ComplexSusceptibilityTable")
        self.table, self.model, self.notes = table, str(model), tuple(notes)
        count = len(table.intensity_w_m2)
        if count < 5:
            raise ValueError("a table needs at least five knots, or its error cannot be estimated")
        self.knots = (count, count)
        self._levels = {}

    @classmethod
    def from_response(cls, response):
        """From ``single_beam_profile.build_response_table`` with its checks."""
        notes = () if response["checks"]["passed"] else ("atomic table did not pass its checks",)
        return cls(response["refined_table"], response["model_id"], notes=notes)

    def at(self, knots):
        if knots not in self._levels:
            axis = nested_axis(len(self.table.chi), knots)
            self._levels[knots] = self.table if len(axis) == len(self.table.chi) else (
                ComplexSusceptibilityTable(self.table.intensity_w_m2[axis], self.table.chi[axis]))
        return self._levels[knots]

    def check_input(self, beams):
        (beam,) = beams.values()
        if beam.intensity()[2].max() > self.table.max_intensity_w_m2:
            raise ValueError("input intensity exceeds the atomic table; make a table with a larger bound")

    def rays(self, beams, z_m):
        return {name: (x+tx*z_m, tx, y+ty*z_m, ty) for name, beam in beams.items()
                for x, tx, y, ty in (beam.ray,)}

    def propagate(self, beams, length_m, *, steps, samples, knots, half_width_m, keep=0):
        (name, beam), = beams.items()
        grid = ParaxialGrid.square(half_width_m, samples)
        field, inside, chi = beam.on_grid(grid), [], self.at(knots)
        dz, stride = length_m/steps, max(1, math.ceil(steps/keep)) if keep else steps
        inside.append((0., {name: field}))
        for start in range(0, steps, stride):
            count = min(stride, steps-start)
            field = propagate(field, grid, wavelength_m=beam.frame.wavelength_m,
                              length_m=count*dz, steps=count, susceptibility=chi,
                              snapshot_stride=count, boundary_tolerance=None).final_field
            inside.append(((start+count)*dz, {name: field}))
        return CellExit(grid, {name: field}, tuple(inside) if keep else (), {})

    def advance(self, fields, grid, beams, start_m, distance_m, steps, knots):
        """Fields a little further on in the cell, on the same grid."""
        (name, field), = fields.items()
        return {name: propagate(field, grid, wavelength_m=beams[name].frame.wavelength_m,
                                length_m=distance_m, steps=steps, susceptibility=self.at(knots),
                                snapshot_stride=steps, boundary_tolerance=None).final_field}


@dataclass(frozen=True)
class CellPassage:
    """The beams behind the cell and, on request, inside it."""
    beams: dict                     # name -> Beam at the exit plane
    length_m: float
    entrance: dict                  # name -> Beam at the entrance plane
    facts: dict
    _step: object = None

    def inside(self, z_m):
        """{name: Beam} at a plane in the cell, from the last stored plane before it.

        Only the light is propagated again; the atomic table is reused. A lossy
        cell is never run backwards.
        """
        z = float(z_m)
        if not 0. <= z <= self.length_m:
            raise ValueError("the plane lies outside the cell")
        if self._step is None:
            return {name: beam.through(free_space(z)) for name, beam in self.entrance.items()}
        return self._step(z)


def _edge(raw):
    """Largest power share of a field in the outer strip of the window."""
    strip, worst = _edge_mask(raw.grid), 0.
    for values in raw.fields.values():
        light = abs(values)**2
        total = light.sum()
        worst = max(worst, float(light[strip].sum()/total) if total else 0.)
    return worst


def _wrap(medium, beams, exit_, z_m):
    """Sampled fields at a depth as beams: their rays, wavelengths and history."""
    out, rays = {}, medium.rays(beams, z_m)
    for name, values in exit_.fields.items():
        source = beams.get(name) or beams["seed"]
        if not np.any(values):
            continue                # the conjugate does not exist at the entrance
        out[name] = Beam.from_sampled(values, exit_.grid, source.frame.wavelength_m, ray=rays[name],
                                      applied=source.applied+(f"cell: {medium.model}",))
    return out


def _vacuum(beams, length, request, model):
    out = {name: beam.behind("cell", free_space(length)) for name, beam in beams.items()}
    record = Record("Gaussian" if all(b.field is None for b in out.values()) else "field", model,
                    request.tolerance, 0., accuracy.MET, plane=request.plane,
                    model_error="no atoms, no model error")
    return Checked(CellPassage(out, length, dict(beams), {}), record)


def through_cell(beams, medium, length_m, request=None, *, measure=None, provisional=False):
    """{name: Beam} through a cell. Returns ``Checked(CellPassage, Record)``.

    ``beams`` are Gaussian beams at the entrance: one beam, or ``pump`` and
    ``seed``. ``medium`` is None, a ``OneBeamIndex`` or a ``LocalResponse``.
    ``measure(beams)`` -> {name: number} is needed for light outside the beam
    (LEAKAGE), whose relative error is estimated on its own (C28).

    ``provisional=True`` returns the coarsest run at once. It is marked, has no
    bound, and is meant to be replaced on the screen by the checked result.
    """
    request = request or Request()
    length = float(length_m)
    if not math.isfinite(length) or length <= 0.:
        raise ValueError("length_m must be finite and positive")
    beams = {name: beam for name, beam in beams.items() if beam is not None}
    if not beams or not any(beam.power_w > 0. for beam in beams.values()):
        raise ValueError("no light reaches the cell")
    if medium is not None:
        medium, beams = medium.for_beams(beams) if hasattr(medium, "for_beams") else (medium, beams)
    if medium is None:
        return _vacuum(beams, length, request, NO_ATOMS)
    if medium.rung == 1 and len(beams) != 1:
        raise ValueError("this medium knows one beam; pump and seed need the three-field response")
    medium.check_input(beams)
    leakage = request.observable == accuracy.LEAKAGE
    if leakage and measure is None:
        raise ValueError("light outside the beam needs the measured region (C28)")

    widest = max(float(max(plane.frame.radius_m)) for beam in beams.values()
                 for plane in (beam, beam.through(free_space(length))))
    window = CELL_WINDOW

    def run(steps, samples, knots, window=None, keep=0):
        size = window or base_window
        # A wider window keeps the sample spacing.
        count = int(round(samples*size/CELL_WINDOW))
        return medium.propagate(beams, length, steps=steps, samples=count+count % 2, knots=knots,
                                half_width_m=size*widest, keep=keep)

    def finish(raw):
        return _wrap(medium, beams, raw, length)

    if leakage:
        def difference(a, b):
            first, second = measure(finish(a)), measure(finish(b))
            return {name: abs(first[name]/second[name]-1.) if second[name] else math.inf
                    for name in second}
    else:
        def difference(a, b):
            return {name: accuracy.field_difference(a.fields[name], b.fields[name])
                    for name in a.fields if name not in medium.unbounded}
    levels = [Level.doubling("steps", *STEPS), Level.doubling("samples", *SAMPLES),
              Level.nested_knots("knots", *medium.knots)]
    if leakage:
        levels.append(Level("window", CELL_WINDOW, 2*CELL_WINDOW, lambda v: (v, 1.5*v, 2*v),
                            lambda v: v, lambda v: 2*v))
    while True:
        base_window = window
        if provisional:
            values = dict(steps=STEPS[0], samples=SAMPLES[0], knots=medium.knots[0])
            raw = run(**values)
            facts = dict(bound=math.inf, parts={}, levels=values, runs=1,
                         status=accuracy.PROVISIONAL)
        else:
            raw, facts = accuracy.controlled(
                run, difference, levels, tolerance=request.tolerance,
                factor=1. if leakage else 2., floor=1/3 if leakage else 0.)
        # The returned light must lie inside the window; otherwise the window grows (C27).
        if _edge(raw) <= EDGE_LIMIT:
            break
        if window >= 4*CELL_WINDOW:
            raise ValueError("the light leaves the largest window in the cell")
        window *= 2
    record = Record("field", f"{medium.model} (rung {medium.rung})", request.tolerance,
                    facts["bound"], facts["status"], facts["levels"], facts["parts"],
                    plane=request.plane, runs=facts["runs"], notes=tuple(medium.notes))
    out = finish(raw)
    if not provisional:
        out, record = _simplify(out, record, request)
    state = {}

    def inside(z):
        if "planes" not in state:
            state["planes"] = run(**facts["levels"], keep=8)
        kept = state["planes"]
        start, fields = max((plane for plane in kept.inside if plane[0] <= z*(1+1e-12)),
                            key=lambda plane: plane[0])
        if z-start > 1e-12*length:
            steps = max(1, math.ceil((z-start)/length*facts["levels"]["steps"]))
            fields = medium.advance(fields, kept.grid, beams, start, z-start, steps,
                                    facts["levels"]["knots"])
        return _wrap(medium, beams, replace(kept, fields=fields), z)

    details = dict(raw.facts or {}, half_width_m=raw.grid.x_m[0]*-1.)
    return Checked(CellPassage(out, length, dict(beams), details, _step=inside), record)


def _simplify(beams, record, request):
    """Each field becomes a Gaussian if that fits in the rest of the tolerance."""
    if record.status != accuracy.MET:
        return beams, record
    out, shares = {}, {}
    for name, beam in beams.items():
        out[name], share = accuracy.simplest(beam, request, spent=record.bound)
        if out[name].field is None:
            shares[name] = share
    if not shares:
        return beams, record
    largest = accuracy.with_projection(record, request, max(shares.values()))
    if len(shares) < len(out):
        largest = replace(largest, representation="Gaussian for "+", ".join(sorted(shares)))
    return out, largest
