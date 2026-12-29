"""Pump, probe and conjugate as whole beams with the local 24-level response.

Third rung of ``gabes.beam_medium``. At every point the atoms answer as in a
plane wave of the local pump intensity: the pump sees its own index, probe and
conjugate a 2x2 matrix. The three fields diffract, walk apart and act on each
other through that response. Opt-in and backend; no scheme calls it.

Atoms. ``fwm_zeeman_gain.build_response`` (24 levels, emission form
"hyperfine_secular") solved at nested pump intensities. The vacuum mismatch and
the pump index are taken out of its drift, so the table holds atoms only. What
enters the atoms is the key of the table: transit reset rate (pump radius),
temperature, both detunings, branch, line strength, emission form, velocity grid
and versions. Beam powers, seed radius, curvature, crossing angle and cell
length do not.

Light. One symmetric step per slice: half a slice of air, the atoms, half a
slice of air. Inside the atoms the pump phase turns at a constant rate, which is
solved exactly. The angle enters as walk-off and as 2k_p - (k_s + k_c) cos(angle).

Limits, all in the record: weak seed (twin photons made at a place stay below 5
percent of the pump photons there, else the result is refused), no pump lost to
the twins, atoms do not carry their state sideways, one reset rate for the whole
beam, and no Doppler shift from the crossing angle. Strong seed and pump
depletion belong to checklist item ``fwm-finite-field-whole-beam-transport``.
"""
from dataclasses import dataclass, field
import json
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import fwm_zeeman_gain as engine
from .beam import peak_intensity
from .beam_medium import CellExit, OneBeamIndex, nested_axis
from .beam_transport import Beam, Frame, _WORKERS
from .core import matrix_exp_2x2
from .paraxial import ParaxialGrid, _diffract, _half_diffraction, _material_step

MODEL_ID = "24-level atoms, local response"
EMISSION_FORM = "hyperfine_secular"         # the default of fwm_zeeman_response.build_model
TABLE_VERSION = "local-response-v1"
VELOCITY_STEP, VELOCITY_CUTOFF = 2., 6.
KNOTS = (29, 57)
#: Table range below its upper end; under it the response no longer changes.
RANGE = 3e4
#: Upper end over the input peak: room for a pump that focuses itself.
HEADROOM = 3.
#: Largest share of the local pump photons that the twins may take (C22).
TWIN_LIMIT = .05
#: Places with less pump than this share of its peak are not judged.
PUMP_FLOOR = 1e-6
PUMP, SEED, PROBE, CONJUGATE = "pump", "seed", "probe", "conjugate"


def crossed_beams(table, pump, seed, angle_rad, length_m):
    """{"pump", "seed"} at the cell entrance, crossing in the middle of the cell.

    ``pump`` and ``seed`` are (power [W], 1/e^2 radius [m], wavefront radius [m]) at
    the entrance; an infinite wavefront radius is flat.
    """
    angle, out = float(angle_rad), {}
    for name, (power, radius, bend), k in ((PUMP, pump, table.wavenumbers[0]),
                                           (SEED, seed, table.wavenumbers[1])):
        ray = (0., 0., 0., 0.) if name == PUMP else (-.5*length_m*math.tan(angle), angle, 0., 0.)
        out[name] = Beam(Frame.from_radius(radius, 2*math.pi/k, bend), power, ray)
    return out


class StrongTwins(ValueError):
    """The weak-seed response does not hold; ``share`` broke the limit at ``radius_m``."""

    def __init__(self, share, radius_m):
        self.share, self.radius_m = share, radius_m
        super().__init__(
            f"the twins take {100*share:.3g} % of the local pump photons {1e3*radius_m:.3g} mm from "
            f"the pump axis (limit {100*TWIN_LIMIT:g} %); the weak-seed response does not hold")


def atoms_key(raw, delta_mhz):
    """Everything that enters the atoms, and nothing else, as strict JSON."""
    inputs = engine.atomic_inputs(raw, VELOCITY_STEP, VELOCITY_CUTOFF)
    return json.dumps(dict(
        transit_rate_s=inputs["transit_rate"], temperature_K=inputs["T"], one_photon_GHz=inputs["D_GHz"],
        two_photon_MHz=float(delta_mhz), branch=int(raw["branch"]),
        line_strength=engine._line_strength_residual(raw), emission_form=EMISSION_FORM,
        velocity_step_m_s=VELOCITY_STEP, velocity_cutoff_sigma=VELOCITY_CUTOFF,
        solver=engine.profile()["solver_version"], table=TABLE_VERSION), sort_keys=True)


@dataclass
class AtomTable:
    """Pump susceptibility and probe-conjugate drift [1/m] at nested intensities.

    ``solve(intensity)`` -> (chi_pump, 2x2 atomic drift). Knots are solved when a
    level first needs them, and every coarser level is a subset.
    """
    key: str
    top_w_m2: float
    wavenumbers: tuple              # (k_pump, k_probe, k_conjugate), 1/m
    solve: object
    values: dict = field(default_factory=dict)      # index on the finest axis -> 5 numbers
    solves: int = 0
    finest: int = KNOTS[1]          # knots on the finest axis

    @property
    def axis_w_m2(self):
        return self.top_w_m2*np.geomspace(1/RANGE, 1., self.finest)

    def level(self, knots):
        index = nested_axis(self.finest, knots)
        axis = self.axis_w_m2
        for i in index:
            if int(i) not in self.values:
                chi, drift = self.solve(float(axis[i]))
                self.values[int(i)] = np.r_[complex(chi), np.asarray(drift, complex).ravel()]
                self.solves += 1
        return axis[index], np.array([self.values[int(i)] for i in index])

    def as_dict(self):
        """Solved knots for a fixture or an export."""
        return dict(key=json.loads(self.key), top_w_m2=self.top_w_m2, finest=self.finest,
                    wavenumbers=list(self.wavenumbers),
                    knots={str(i): [[v.real, v.imag] for v in row] for i, row in sorted(self.values.items())})

    @classmethod
    def from_dict(cls, data):
        def missing(_):
            raise ValueError("this stored table has no such knot")
        return cls(json.dumps(data["key"], sort_keys=True), float(data["top_w_m2"]),
                   tuple(data["wavenumbers"]), missing,
                   {int(i): np.array([complex(*v) for v in row]) for i, row in data["knots"].items()},
                   finest=int(data["finest"]))


def atom_table(raw, delta_mhz, *, top_w_m2=None, finest=KNOTS[1]):
    """Table for one atomic condition; ``raw`` is ``engine.context_from_params(params)``.

    No atom is solved here. The upper end is ``HEADROOM`` times the peak of the
    given pump, so a weaker pump of the same radius reuses the table.
    """
    from .schemes import fwm

    radius, delta = float(raw["w_pump_m"]), float(delta_mhz)
    peak = peak_intensity(float(raw["input_pump_power_W"]), radius)
    top = HEADROOM*peak if top_w_m2 is None else float(top_w_m2)
    if not math.isfinite(top) or top <= 0.:
        raise ValueError("the pump table needs a positive upper intensity")
    center = raw["raman_center_minus_GHz"] if int(raw["branch"]) == -1 else raw["raman_center_plus_GHz"]
    probe_axis = np.array([float(center)+delta*1e-3])
    k_pump, _, _ = fwm.seeded_option_a_wavenumbers(raw["D_GHz"], np.array([raw["D_GHz"]]))
    _, k_probe, k_conjugate = fwm.seeded_option_a_wavenumbers(raw["D_GHz"], probe_axis)

    def solve(intensity):
        response = engine.build_response(
            dict(raw, input_pump_power_W=intensity*math.pi*radius**2/2), [delta],
            velocity_step=VELOCITY_STEP, velocity_cutoff=VELOCITY_CUTOFF)
        phase = response["zeeman_response_provenance"]["pump_phase"]
        # Vacuum mismatch and pump index belong to the light and are taken out.
        turn = .5j*float(response["delta_k_z"][0])
        return (phase["pump_chi_real"]+1j*phase["pump_chi_imag"],
                response["propagation_snapshot"]["drift_per_m"][0]+np.diag((turn, -turn)))

    waves = tuple(float(np.real(k).ravel()[0]) for k in (k_pump, k_probe, k_conjugate))
    return AtomTable(atoms_key(raw, delta), top, waves, solve, finest=finest)


class LocalResponse:
    """Rung 2 for one atomic condition: see the module text."""
    rung = 2
    model = MODEL_ID
    knots = KNOTS
    unbounded = ()

    def __init__(self, table):
        self.table = table
        self.notes = ("weak seed, no pump lost to the twins",
                      "atoms do not carry their state sideways",
                      "one transit reset rate for the whole beam",
                      "no Doppler shift from the crossing angle")
        self._fine = {}

    @classmethod
    def from_params(cls, params):
        """From the parameters of the seeded FWM scheme (``tpd`` is the detuning)."""
        return cls(atom_table(engine.context_from_params(params), params["tpd"]))

    # ---- which rung ----
    def for_beams(self, beams):
        """The rung that these beams need, and the beams that carry light."""
        lit = {name: beam for name, beam in beams.items() if beam.power_w > 0.}
        if not set(lit) <= {PUMP, SEED}:
            raise ValueError("this medium takes the beams 'pump' and 'seed'")
        if len(lit) == 2:
            return self, lit
        return (_PumpAlone(self) if PUMP in lit else _SeedAlone(self)), lit

    def check_input(self, beams):
        peak = float(beams[PUMP].intensity()[2].max())
        if peak*1.2 > self.table.top_w_m2:
            raise ValueError("the pump exceeds the atomic table; make a table with a higher end")
        for name, k in ((PUMP, self.table.wavenumbers[0]), (SEED, self.table.wavenumbers[1])):
            if abs(beams[name].frame.wavenumber_per_m/k-1.) > 1e-4:
                raise ValueError(f"the {name} has another wavelength than the atomic table")
        if beams[PUMP].ray[3] != beams[SEED].ray[3]:
            raise ValueError("pump and seed cross in the x plane")

    # ---- atoms ----
    def at(self, intensity, knots):
        """(..., 5): chi_pump and the atomic drift (ss, sc, cs, cc) at an intensity."""
        if knots not in self._fine:
            axis, rows = self.table.level(knots)
            x = np.log(axis)
            fine = np.linspace(x[0], x[-1], 4001)
            curve = PchipInterpolator(x, np.c_[rows.real, rows.imag], axis=0)(fine)
            self._fine[knots] = (x[0], fine[1]-fine[0], curve[:, :5]+1j*curve[:, 5:])
        start, step, curve = self._fine[knots]
        if intensity.max() > self.table.top_w_m2*(1+1e-9):
            raise ValueError("the pump exceeds the atomic table; make a table with a higher end")
        place = np.maximum((np.log(np.maximum(intensity, 1e-300))-start)/step, 0.)
        index = np.minimum(place.astype(int), len(curve)-2)
        share = (place-index)[..., None]
        return curve[index]*(1-share)+curve[index+1]*share

    def mismatch_per_m(self, angle_rad):
        """Vacuum mismatch of the crossing, outside the table and in the record."""
        k_pump, k_probe, k_conjugate = self.table.wavenumbers
        return 2*k_pump-(k_probe+k_conjugate)*math.cos(angle_rad)

    def plane_wave_gains(self, beams, length_m, *, steps=32, knots=None):
        """(probe, conjugate) gain of a plane wave at the pump peak of the entrance.

        The same atoms without any profile: the pump only loses to absorption. A
        whole beam is compared with this number and with no other model.
        """
        knots = knots or self.knots[0]
        intensity, dz = float(beams[PUMP].intensity()[2].max()), length_m/steps
        turn = .5j*self.mismatch_per_m(beams[SEED].ray[1]-beams[PUMP].ray[1])
        k_pump = self.table.wavenumbers[0]
        product = np.eye(2, dtype=complex)
        for _ in range(steps):
            loss = k_pump*self.at(np.array(intensity), knots)[0].imag
            atoms = self.at(np.array(intensity*math.exp(-.5*loss*dz)), knots)
            g = .5j*k_pump*atoms[0].real
            drift = atoms[1:].reshape(2, 2)-np.diag((turn+g, -turn-g))
            product = matrix_exp_2x2(drift, dz)@product
            intensity *= math.exp(-k_pump*atoms[0].imag*dz)
        return float(abs(product[0, 0])**2), float(abs(product[1, 0])**2)

    # ---- light ----
    def rays(self, beams, z_m):
        """Chief rays at a depth. All three grids stay on the pump axis."""
        x, tilt, y, tilt_y = beams[PUMP].ray
        slope = beams[SEED].ray[1]-tilt
        here = (x+tilt*z_m, y+tilt_y*z_m)
        return {PUMP: (here[0], tilt, here[1], tilt_y),
                PROBE: (here[0], tilt+slope, here[1], tilt_y),
                CONJUGATE: (here[0], tilt-slope, here[1], tilt_y)}

    def propagate(self, beams, length_m, *, steps, samples, knots, half_width_m, keep=0):
        grid = ParaxialGrid.square(half_width_m, samples)
        pump, seed = beams[PUMP], beams[SEED]
        # The seed enters beside the pump axis by the difference of the rays.
        shifted = ParaxialGrid(grid.x_m-(seed.ray[0]-pump.ray[0]), grid.y_m-(seed.ray[2]-pump.ray[2]))
        fields = {PUMP: pump.on_grid(grid), PROBE: seed.on_grid(shifted),
                  CONJUGATE: np.zeros(grid.shape, complex)}
        stride = max(1, math.ceil(steps/keep)) if keep else steps
        inside = [(0., dict(fields))]
        worst = (0., 0.)
        for start in range(0, steps, stride):
            count = min(stride, steps-start)
            fields, share = self._slices(fields, grid, beams, count*length_m/steps, count, knots)
            worst = max(worst, share)
            inside.append(((start+count)*length_m/steps, dict(fields)))
        angle = beams[SEED].ray[1]-beams[PUMP].ray[1]
        facts = dict(largest_twin_share=worst[0], largest_twin_share_radius_m=worst[1],
                     crossing_angle_rad=angle, vacuum_mismatch_per_m=self.mismatch_per_m(angle),
                     atoms=json.loads(self.table.key), atomic_solves=self.table.solves)
        return CellExit(grid, fields, tuple(inside) if keep else (), facts)

    def advance(self, fields, grid, beams, start_m, distance_m, steps, knots):
        return self._slices(dict(fields), grid, beams, distance_m, steps, knots)[0]

    def _slices(self, fields, grid, beams, distance_m, steps, knots):
        dz = distance_m/steps
        angle = beams[SEED].ray[1]-beams[PUMP].ray[1]
        slope, turn = math.tan(angle), .5j*self.mismatch_per_m(angle)
        waves = dict(zip((PUMP, PROBE, CONJUGATE), self.table.wavenumbers))
        air = {name: _half_diffraction(grid, waves[name], dz, slope_x=tilt)
               for name, tilt in ((PUMP, 0.), (PROBE, slope), (CONJUGATE, -slope))}
        k_pump, worst = waves[PUMP], (0., 0.)
        for _ in range(steps):
            fields = {name: _diffract(a, air[name], workers=_WORKERS) for name, a in fields.items()}
            pump, probe, conjugate = (fields[name] for name in (PUMP, PROBE, CONJUGATE))
            intensity = abs(pump)**2
            phase = np.where(intensity > 0., pump/np.sqrt(np.maximum(intensity, 1e-300)), 1.)
            seen = {}

            def chi(value):
                seen["atoms"] = self.at(value, knots)
                return seen["atoms"][..., 0]

            pump = pump.copy()
            _material_step(pump, intensity, chi, k_pump, dz)
            atoms = seen["atoms"]           # at the intensity in the middle of the slice
            # In the frame of the pump phase, which turns at the rate g, the 2x2
            # matrix is constant: vacuum mismatch and pump index each enter once.
            g = .5j*k_pump*atoms[..., 0].real
            drift = atoms[..., 1:].reshape(*grid.shape, 2, 2).copy()
            drift[..., 0, 0] -= turn+g
            drift[..., 1, 1] += turn+g
            t = matrix_exp_2x2(drift, dz)
            u, v = probe*phase.conj(), conjugate.conj()*phase
            turned = phase*np.exp(g*dz)
            fields = {PUMP: pump, PROBE: (t[..., 0, 0]*u+t[..., 0, 1]*v)*turned,
                      CONJUGATE: ((t[..., 1, 0]*u+t[..., 1, 1]*v)*turned.conj()).conj()}
            fields = {name: _diffract(a, air[name], workers=_WORKERS) for name, a in fields.items()}
            worst = max(worst, self._twin_share(fields, grid))
        return fields, worst

    @staticmethod
    def _twin_share(fields, grid):
        """(largest twin photons over pump photons at one place, distance from the axis)."""
        pump = abs(fields[PUMP])**2
        # Two pump photons per pair of twins.
        taken = np.where(pump > PUMP_FLOOR*pump.max(),
                         2*abs(fields[CONJUGATE])**2/np.maximum(pump, 1e-300), 0.)
        place = np.unravel_index(int(taken.argmax()), taken.shape)
        share, radius = float(taken[place]), math.hypot(grid.x_m[place[1]], grid.y_m[place[0]])
        if share > TWIN_LIMIT:
            raise StrongTwins(share, radius)
        return share, radius


class _PumpAlone(OneBeamIndex):
    """Rung 1 from the same table, so that a vanishing seed changes nothing."""

    def __init__(self, parent):
        self.parent, self.knots = parent, parent.knots
        self.model, self.notes = parent.model, parent.notes[1:3]
        self.rung, self.unbounded = 1, ()

    def at(self, knots):
        return lambda intensity: self.parent.at(np.asarray(intensity, float), knots)[..., 0]

    def check_input(self, beams):
        (beam,) = beams.values()
        if float(beam.intensity()[2].max())*1.2 > self.parent.table.top_w_m2:
            raise ValueError("the pump exceeds the atomic table; make a table with a higher end")


class _SeedAlone(_PumpAlone):
    """The weak seed through atoms without a pump: one constant index."""

    def at(self, knots):
        dark = self.parent.at(np.zeros(()), knots)
        chi = dark[1]/(.5j*self.parent.table.wavenumbers[1])
        return lambda intensity: chi

    def check_input(self, beams):
        pass
