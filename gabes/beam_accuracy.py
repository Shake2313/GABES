"""How good a beam calculation is, and how fine it therefore has to be.

A caller asks for an observable within a tolerance. It cannot ask for a method:
steps, samples and table knots follow from measured differences between runs,
and the representation (Gaussian or field) from a projection. The choice depends
on inputs only, never on a clock, so equal inputs give equal numbers.

Two errors stay apart. The *calculation* error is bounded here. The *model*
error of the medium is a statement of its own and starts as "not assessed".
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np
from scipy.optimize import minimize

from .beam_transport import Beam, Frame, _grid

VERSION = "beam-module-v1"
SCREEN_TOLERANCE = .05          # user decision 2026-12-29
OUTPUT_TOLERANCE = .01          # user decision 2026-12-29
MET, NOT_MET, PROVISIONAL = "tolerance met", "tolerance not met", "provisional"
MODEL_NOT_ASSESSED = "model error not assessed"
#: Differences below this are rounding, not discretization.
ROUNDING = 1e-9
#: Below this ratio of successive differences no error can be estimated.
SMALLEST_RATIO = 1.1
#: Safety factor for differences that stalled far below the tolerance.
STALLED = 10.

PICTURE, RADIUS, POWER, GAIN, LEAKAGE = "picture", "radius", "power", "gain", "leakage"
OBSERVABLES = (PICTURE, RADIUS, POWER, GAIN, LEAKAGE)


@dataclass(frozen=True)
class Request:
    """What is wanted, where, and how well."""
    observable: str = PICTURE
    tolerance: float = SCREEN_TOLERANCE
    plane: str = ""

    def __post_init__(self):
        if self.observable not in OBSERVABLES:
            raise ValueError(f"unknown observable {self.observable!r}; have {OBSERVABLES}")
        if not math.isfinite(self.tolerance) or not 0. < self.tolerance < 1.:
            raise ValueError("tolerance must lie between 0 and 1")

    @property
    def may_become_gaussian(self):
        """Light far outside the beam is never taken from a Gaussian (C28)."""
        return self.observable != LEAKAGE


@dataclass(frozen=True)
class Record:
    """How a number was made. No result exists without one."""
    representation: str
    medium: str
    tolerance: float
    bound: float
    status: str
    levels: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)       # name -> (share of the bound, ratio)
    model_error: str = MODEL_NOT_ASSESSED
    plane: str = ""
    runs: int = 0
    version: str = VERSION
    notes: tuple = ()

    def __post_init__(self):
        if self.status not in (MET, NOT_MET, PROVISIONAL):
            raise ValueError(f"unknown status {self.status!r}")
        if self.status == MET and not self.bound <= self.tolerance:
            raise ValueError("a bound above the tolerance is not 'met'")

    def as_dict(self):
        return dict(representation=self.representation, medium=self.medium,
                    tolerance=self.tolerance, bound=self.bound if math.isfinite(self.bound) else None,
                    status=self.status, levels=dict(self.levels),
                    parts={name: dict(share=share if math.isfinite(share) else None,
                                      ratio=ratio if math.isfinite(ratio) else None)
                           for name, (share, ratio) in self.parts.items()},
                    model_error=self.model_error, plane=self.plane, runs=self.runs,
                    version=self.version, notes=list(self.notes))


@dataclass(frozen=True)
class Checked:
    """A value together with its record."""
    value: object
    record: Record

    def __post_init__(self):
        if not isinstance(self.record, Record):
            raise TypeError("a beam result needs its Record")


def weight(coarse_difference, fine_difference, *, floor=0.):
    """(factor on the finer difference, measured ratio) from three levels.

    1/(ratio - 1) sums the remaining geometric series. Below a ratio of 3 it is
    not trusted to lower the error, and at 1.1 or less there is no estimate.
    """
    if fine_difference <= 0.:
        return floor, math.inf
    ratio = coarse_difference/fine_difference
    if ratio <= SMALLEST_RATIO:
        return math.inf, ratio
    series = 1/(ratio-1)
    return max(series if ratio >= 3. else max(1., series), floor), ratio


@dataclass(frozen=True)
class Level:
    """One resolution knob: value, ceiling, and its three levels around a value.

    ``around`` maps a value to (coarse, middle, fine). ``base`` picks the level
    used while the other knobs vary, ``returned`` the level of the final run.
    """
    name: str
    start: int
    ceiling: int
    around: object
    base: object
    returned: object

    @classmethod
    def doubling(cls, name, start, ceiling):
        return cls(name, start, ceiling, lambda v: (v//2, v, 2*v), lambda v: v, lambda v: 2*v)

    @classmethod
    def nested_knots(cls, name, start, ceiling):
        """K, (K+1)/2 and (K+3)/4 knots of one table: no new atomic work."""
        def around(v):
            return (v-1)//4+1, (v-1)//2+1, v
        return cls(name, start, ceiling, around, lambda v: v, lambda v: v)

    def finer(self, value):
        value = 2*value if self.around(value)[2] != value else 2*(value-1)+1
        return value if value <= self.ceiling else None


def controlled(run, difference, levels, *, tolerance, factor=1., floor=0.):
    """Refine until the bound meets the tolerance. Returns (result, facts).

    ``run(**levels)`` makes one calculation. ``difference(coarse, fine)`` gives
    {output: relative difference}. The bound is ``factor`` times the largest sum
    over the knobs; the largest share that can still shrink is refined next. One run at
    the finest estimated level of every knob is returned, never a mixture.
    """
    done = {}

    def at(values):
        key = tuple(values[level.name] for level in levels)
        if key not in done:
            done[key] = run(**values)
        return done[key]

    values = {level.name: level.start for level in levels}
    while True:
        base = {level.name: level.base(values[level.name]) for level in levels}
        shares = {}
        for level in levels:
            coarse, middle, fine = (at({**base, level.name: v})
                                    for v in level.around(values[level.name]))
            first, second = difference(coarse, middle), difference(middle, fine)
            for output in second:
                factor_here, ratio = weight(first[output], second[output], floor=floor)
                share = second[output]*factor_here if second[output] > ROUNDING else 0.
                # Differences that no longer fall but are far below the tolerance
                # (kinks of an interpolated table) count ten times, not forever.
                plateau = STALLED*max(first[output], second[output])
                if share == math.inf and factor*plateau <= tolerance/STALLED:
                    share = plateau
                shares.setdefault(output, {})[level.name] = (share, ratio)
        totals = {output: sum(share for share, _ in parts.values())
                  for output, parts in shares.items()}
        worst = max(totals, key=totals.get)
        bound = factor*totals[worst]
        if bound <= tolerance:
            break
        order = sorted(levels, key=lambda level: -shares[worst][level.name][0])
        options = [(level, level.finer(values[level.name])) for level in order]
        # A knob at its ceiling whose own share is too large cannot be helped.
        if any(finer is None and factor*shares[worst][level.name][0] > tolerance
               for level, finer in options):
            break
        level, finer = next(((level, finer) for level, finer in options if finer is not None),
                            (None, None))
        if level is None:
            break
        values[level.name] = finer
    final = {level.name: level.returned(values[level.name]) for level in levels}
    result = at(final)
    return result, dict(bound=float(bound), parts=shares[worst], levels=final, runs=len(done),
                        status=MET if bound <= tolerance else NOT_MET)


def field_difference(coarse, fine):
    """Relative distance of two fields on nested grids, without a common phase."""
    a, b = np.asarray(coarse), np.asarray(fine)
    if a.shape != b.shape:
        big, small = (b, a) if b.shape[0] >= a.shape[0] else (a, b)
        stride = big.shape[0]//small.shape[0]
        if tuple(stride*n for n in small.shape) != big.shape:
            raise ValueError("fields are not on nested grids")
        big = big[::stride, ::stride]
        a, b = (small, big) if small is a else (big, small)
    size = np.linalg.norm(b)
    if not size:
        return 0. if not np.linalg.norm(a) else math.inf
    overlap = np.vdot(a, b)
    return float(np.linalg.norm(a*(overlap/abs(overlap) if overlap else 1.)-b)/size)


def picture_difference(a, b):
    """L1 distance of two pictures relative to the second, on nested grids."""
    stride = b.shape[0]//a.shape[0]
    b = b[::stride, ::stride]
    return float(abs(a-b).sum()/b.sum())


def project_on_gaussian(beam):
    """(best Gaussian with the full power, relative field error delta).

    delta = sqrt(1 - |<a|b>|^2) is what no later lens or stretch of air can
    enlarge, so every later picture moves by at most 2 delta in L1.
    """
    if beam.field is None:
        return beam, 0.
    grid = _grid(beam.field, beam.extent)

    def missing(p, stride):
        x2, y2 = grid.x_m[::stride]**2, grid.y_m[::stride]**2
        gx, gy = np.exp(-(np.exp(p[0])-1j*p[1])*x2), np.exp(-(np.exp(p[2])-1j*p[3])*y2)
        u = beam.field[::stride, ::stride]
        size = (abs(gx)**2).sum()*(abs(gy)**2).sum()*(abs(u)**2).sum()
        return 1-abs(gy@u@gx)**2/size

    # The search runs on at most 128 samples per axis, the result on all of them.
    stride = max(1, max(beam.field.shape)//128)

    def search(start):
        return minimize(missing, start, args=(stride,), method="Nelder-Mead",
                        options=dict(xatol=1e-5, fatol=1e-13, maxiter=600))

    best = search((0., 0., 0., 0.))
    if best.fun > .05:              # a strong self-lens may have a second minimum
        best = min([best]+[search((0., bend, 0., bend)) for bend in (1.5, -1.5)],
                   key=lambda found: found.fun)
    delta = math.sqrt(max(missing(best.x, 1), 0.))
    wx, wy = beam.frame.radius_m
    k = beam.frame.wavenumber_per_m
    radius = [w*math.exp(-p/2) for w, p in ((wx, best.x[0]), (wy, best.x[2]))]
    bent = [inverse-2*p/(k*w**2) for inverse, w, p in zip(
        beam.frame.inverse_curvature_per_m, (wx, wy), (best.x[1], best.x[3]))]
    with np.errstate(divide="ignore"):
        frame = Frame.from_radius(radius, beam.frame.wavelength_m, 1/np.array(bent))
    return Beam(frame, beam.power_w, beam.ray, applied=beam.applied), delta


def simplest(beam, request, *, transmission=1., spent=0.):
    """(beam, share of the bound) after the test whether a Gaussian is enough.

    ``spent`` is the part of the tolerance that the calculation already uses.
    ``transmission`` is the share of the true light that later apertures let
    through; both pictures are normalized to their own power (C12).
    """
    if not 0. < transmission <= 1.:
        raise ValueError("transmission must lie in (0, 1]")
    if beam.field is None or not request.may_become_gaussian:
        return beam, 0.
    gaussian, delta = project_on_gaussian(beam)
    bound = 2*delta/math.sqrt(transmission)
    return (gaussian, bound) if spent+bound <= request.tolerance else (beam, 0.)


def with_projection(record, request, gaussian_share):
    """The record after a field was replaced by its Gaussian."""
    bound = record.bound+gaussian_share
    return replace(record, representation="Gaussian", bound=bound,
                   parts={**record.parts, "projection": (gaussian_share, math.inf)},
                   status=(record.status if record.status != MET or bound <= request.tolerance
                           else NOT_MET))
