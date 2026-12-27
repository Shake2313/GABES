"""F=3 fraction of the atoms that enter the sampled cylinder of an uncoated, buffer-free cell.

An atom leaves the glass with f = f_th + s (f_hit - f_th). f_hit is its F=3
fraction on arrival, f_th the thermal one, and s the share of the hyperfine
imbalance that survives one glass collision (0 for a full loss). Re-emission
is diffuse and thermal, so the new velocity holds no memory of the old one.
Each straight flight between two glass points is one crossing of the pump,
solved with the same 24-level atom as the gain. The result is a linear
equation between points of the glass. Nothing here is fitted to a gain.

Spin exchange with unpolarized partners is optional. Elastic scattering in
the vapour and pumping by trapped fluorescence are left out.
"""

from dataclasses import dataclass, replace
from math import pi, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import constants, fwm_spatial_atom_fast as fast
from .fwm_spatial_atom import _blocks
from .fwm_spatial_contracts import Cell, Path, Setup, _scalar
from .fwm_spatial_history import _RABI_PER_FIELD
from .hyperfine import number_density
from .quantum.contracts import readonly_array

THERMAL_F3 = 7/12
_CUT = 3.2          # pump support in waists (field below 4e-5 of the peak)
_BATCH = 256


@dataclass(frozen=True)
class GlassEntry:
    """F=3 fraction of atoms leaving the glass, axially symmetric.

    entrance and exit belong to the windows at z = 0 and z = L on radii_m,
    wall to the side glass on wall_z_m. The fraction does not depend on the
    velocity of the leaving atom.
    """

    cell: Cell
    survival: float
    radii_m: np.ndarray
    entrance: np.ndarray
    exit: np.ndarray
    wall_z_m: np.ndarray
    wall: np.ndarray

    def at(self, position_m):
        """Fraction at a glass point."""
        x, y, z = position_m
        if min(z, self.cell.length_m-z) > 1e-9*self.cell.length_m:
            return float(np.interp(z, self.wall_z_m, self.wall))
        window = self.entrance if z < self.cell.length_m/2 else self.exit
        return float(np.interp(np.hypot(x, y), self.radii_m, window))

    def for_path(self, path: Path):
        """Fraction at the start of a sampled chord, followed straight back to the glass."""
        x, v = np.array(path.position_m), np.array(path.velocity_m_s)
        return self.at(x - _flight(self.cell, x, -v)*v)


def _flight(cell, x, v):
    """Time from a point in or on the cell to the glass."""
    times = [np.inf]
    if v[2]:
        times.append(((cell.length_m if v[2] > 0 else 0.) - x[2])/v[2])
    a, b = v[0]**2+v[1]**2, x[0]*v[0]+x[1]*v[1]
    if a:
        c = x[0]**2+x[1]**2-cell.radius_m**2
        times.append((-b+sqrt(max(b*b-a*c, 0.)))/a)
    return max(min(times), 0.)


def crossing_map(setup, position_m, velocity_m_s, duration_s, *, steps=40):
    """Exit F=3 fraction of each chord for entry with F=2 only and with F=3 only.

    The state is linear in the entry, so every other entry fraction is the
    interpolation of the two. The pump keeps its waist through the cell.
    """
    x, v = np.atleast_2d(position_m), np.atleast_2d(velocity_m_s)
    duration = np.atleast_1d(duration_s)
    w = setup.pump.waist_m
    speed2 = (v[:, :2]**2).sum(1)
    nearest = -(x[:, :2]*v[:, :2]).sum(1)/speed2
    impact2 = ((x[:, :2]+v[:, :2]*nearest[:, None])**2).sum(1)
    half = np.sqrt(np.maximum((_CUT*w)**2-impact2, 0.)/speed2)
    start, stop = np.maximum(nearest-half, 0.), np.minimum(nearest+half, duration)
    result = np.tile([0., 1.], (len(v), 1))
    model = _blocks(setup.temperature_k, setup.emission_mode).model
    ground = np.isin(np.arange(len(model.level_F)), model.atom.ground)
    upper = ground & (model.level_F == 3)
    peak = sqrt(2*setup.pump_power_w/pi)/w * _RABI_PER_FIELD
    k = setup.wavevectors_rad_m[0, 2]
    hit = np.flatnonzero(stop > start)
    for first in range(0, len(hit), _BATCH):
        i = hit[first:first+_BATCH]
        t = (stop-start)[i, None]*np.linspace(0., 1., steps+1)

        def pump(times):
            shape = (-1,) + (1,)*(times.ndim-1)
            s = times + (start-nearest)[i].reshape(shape)
            return peak*np.exp(-(impact2[i].reshape(shape)+speed2[i].reshape(shape)*s*s)/w**2) + 0j

        for column, fraction in enumerate((0., 1.)):
            histories = fast.evolve_batch(
                setup.temperature_k, setup.detuning_rad_s-k*v[i, 2], setup.beat_rad_s, t, pump(t),
                stage_samples=(pump(fast.stage_times(t)), None), entry_f3_fraction=fraction,
                emission_mode=setup.emission_mode)
            for j, history in zip(i, histories):
                p = history.density[-1].diagonal().real
                result[j, column] = p[upper].sum()/p[ground].sum()
    return result


def _rule(n, a, b):
    x, w = leggauss(n)
    return a+(x+1)*(b-a)/2, w*(b-a)/2


def _arrivals(sigma, polar, azimuth, speeds):
    """Backward velocities (tangent, tangent, inward normal) and flux weights at a glass point."""
    from scipy.special import gammaincinv
    c2, wc = _rule(polar, 0., 1.)
    angle, wa = _rule(azimuth, 0., pi)
    e, we = _rule(speeds, 0., 1.)
    c2, angle, v = np.meshgrid(c2, angle, sigma*np.sqrt(2*gammaincinv(2., e)), indexing="ij")
    s = np.sqrt(1-c2)
    d = v[..., None]*np.stack([s*np.cos(angle), s*np.sin(angle), np.sqrt(c2)], -1)
    return d.reshape(-1, 3), (wc[:, None, None]*wa[:, None]/pi*we).ravel()


def spin_exchange_rate(temperature_k):
    """n sigma v_rel in 1/s, the loss rate of the hyperfine imbalance between glass hits."""
    sigma = constants.thermal_speed(temperature_k, constants.MASS_85RB)
    return number_density(temperature_k)*constants.RB_GROUND_COHERENCE_XSECTION*4*sigma/sqrt(pi)


def solve_glass_entry(setup, cell_radius_m, survival, *, spin_exchange=False,
                      polar=14, azimuth=12, speeds=5, steps=40):
    """Solve the glass-to-glass balance for the whole cell of radius cell_radius_m.

    survival is s above, a scalar or a sequence (then a tuple is returned at
    no extra atomic cost). Refine polar, azimuth and speeds to check the
    quadrature.
    """
    if not isinstance(setup, Setup):
        raise TypeError("Setup required")
    cell = replace(setup.cell, radius_m=_scalar(cell_radius_m, "cell radius", positive=True))
    scalar = np.ndim(survival) == 0
    values = [_scalar(s, "survival") for s in np.atleast_1d(survival)]
    if min(values) < 0 or max(values) > 1:
        raise ValueError("survival must lie between 0 and 1")
    w, length = setup.pump.waist_m, cell.length_m
    if cell.radius_m <= 5*w:
        raise ValueError("the pump must clear the side glass")
    radii = np.r_[w*np.array([0., .5, 1., 1.5, 2., 3., 5.]), cell.radius_m]
    radii[-2] = min(radii[-2], (radii[-3]+radii[-1])/2)
    heights = length*np.array([.02, .25, .5, .75, .98])
    n, size = len(radii), 2*len(radii)+len(heights)
    backward, weight = _arrivals(constants.thermal_speed(setup.temperature_k, constants.MASS_85RB),
                                 polar, azimuth, speeds)
    loss = spin_exchange_rate(setup.temperature_k) if spin_exchange else 0.
    points = [((r, 0., 0.), backward) for r in radii]
    points += [((r, 0., length), backward*[1., 1., -1.]) for r in radii]
    side = np.stack([-backward[:, 2], backward[:, 0], backward[:, 1]], 1)
    points += [((cell.radius_m, 0., z), side*[1., 1., sign]) for z in heights for sign in (1., -1.)]
    source, kernel = np.zeros(size), np.zeros((size, size))
    x = np.repeat([p for p, _ in points], len(weight), 0).astype(float)
    x[:, 0] *= 1-1e-12
    b = np.concatenate([v for _, v in points])
    time = np.array([_flight(cell, p, v) for p, v in zip(x, b)])
    origin = x + time[:, None]*b
    exits = crossing_map(setup, origin, -b, time, steps=steps) - THERMAL_F3
    # Spin exchange acts before and after the short crossing at the closest approach.
    after = np.clip(-(x[:, :2]*b[:, :2]).sum(1)/(b[:, :2]**2).sum(1), 0., time)
    a = np.exp(-loss*after)*((1-THERMAL_F3)*exits[:, 0]+THERMAL_F3*exits[:, 1])
    g = np.exp(-loss*time)*(exits[:, 1]-exits[:, 0])
    row = np.r_[np.arange(2*n), 2*n+np.repeat(np.arange(len(heights)), 2)].repeat(len(weight))
    weights = np.tile(weight, len(points))*np.where(row < 2*n, 1., .5)
    np.add.at(source, row, weights*a)
    on_wall = np.minimum(origin[:, 2], length-origin[:, 2]) > 1e-9*length
    for grid, chosen, coordinate, shift in (
            (radii, ~on_wall & (origin[:, 2] < length/2), np.hypot(*origin[:, :2].T), 0),
            (radii, ~on_wall & (origin[:, 2] > length/2), np.hypot(*origin[:, :2].T), n),
            (heights, on_wall, origin[:, 2], 2*n)):
        u = np.clip(coordinate[chosen], grid[0], grid[-1])
        j = np.clip(np.searchsorted(grid, u)-1, 0, len(grid)-2)
        fraction = (u-grid[j])/(grid[j+1]-grid[j])
        for column, share in ((j, 1-fraction), (j+1, fraction)):
            np.add.at(kernel, (row[chosen], shift+column), (weights*g)[chosen]*share)
    entries = []
    for s in values:
        # d = f_out - f_th = s (source + kernel d)
        d = np.linalg.solve(np.eye(size)-s*kernel, s*source)
        f = [readonly_array(part, real=True) for part in np.split(THERMAL_F3+d, [n, 2*n])]
        entries.append(GlassEntry(cell, s, readonly_array(radii, real=True), f[0], f[1],
                                  readonly_array(heights, real=True), f[2]))
    return entries[0] if scalar else tuple(entries)


def core_average(entry, setup, core_radius_m, *, samples=20000, seed=1):
    """Mean fraction, over the atoms inside a core radius, of the state they left the glass with.

    Returns the mean and its window share. Atoms are uniform in the core and
    Maxwellian, each followed straight back to the sampled cylinder and from
    there to the glass. The pump inside that cylinder belongs to the gain.
    """
    rng = np.random.default_rng(seed)
    sigma = constants.thermal_speed(setup.temperature_k, constants.MASS_85RB)
    total = windows = 0.
    for r, z, v in zip(core_radius_m*np.sqrt(rng.random(samples)), rng.random(samples),
                       sigma*rng.normal(size=(samples, 3))):
        x = np.array([r, 0., z*setup.cell.length_m])
        y = x - _flight(setup.cell, x, -v)*v
        windows += min(y[2], setup.cell.length_m-y[2]) <= 1e-9*setup.cell.length_m
        total += entry.at(y - _flight(entry.cell, y, -v)*v)
    return total/samples, windows/samples
