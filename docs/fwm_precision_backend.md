# Slow precise FWM reference: backend only

For AI agents that choose a seeded-FWM gain model, scan operating points or
prepare a Grand Challenge comparison.

**User decision, 2026-12-23.** The spatial FWM reference (`gabes/fwm_spatial_*`)
is intended for precision work and can be very slow. It stays in the backend
and never appears in the GABES or SABES front-end. Use it for optimization such
as the squeezing frontier, and for Grand Challenge work.

**⟦AI⟧ Status, 2026-12-23.** The backend for practical stages 1–4 is
available. Its Python entry point passed the independent numerical
workflow checks. No Kim or Sim operating point has passed all spatial,
time, mode and velocity refinements. Keep gain claims separate from
software verification.

⟦AI⟧ Largest runs so far: Sim, 107 °C, 600 mW, 4096 chords, six modes per arm,
200 steps, 12 workers. 8 axial layers took 174 s and gave ln G 2.943 (probe)
and 2.948 (conjugate). 16 layers took 236 s and gave 3.000 and 3.005. Both are
`UNRESOLVED`: the density error per layer was 6 % and 16 %, and ln G still moved
by more than 0.02 between them. Do not quote them as predictions. These runs used
`Controls(steps=200, max_calls=100, integrator="radau5", mode_order=2,
cache_operator=True, lagged_pump=True, anderson_pump=True, workers=12)`. Without
the last two pump options the pump did not converge in 32 iterations.

## ⟦AI⟧ Which model to use

| Need | Use | Why |
|---|---|---|
| Front-end, sliders, quick estimates | `gabes.schemes.fwm`, 24-level or lumped gain model | Interactive speed |
| Wide scans of detuning, temperature or power | `gabes.schemes.fwm`, 24-level gain model, called from `gabes_lab` scripts | Many points; fast enough to find candidates |
| Final check of a few selected points | `gabes/fwm_spatial_*` | Resolves transit, beam shape and crossing |
| Reference data to build or test a faster model | `gabes/fwm_spatial_*` | Follow the `gabes-fast-tier` skill |

## ⟦AI⟧ What it adds

The scheme treats transit as a constant relaxation rate (100 kHz by default).
The spatial reference follows thermal atoms through the beams and the finite
cell. It includes the following effects.

- pump, probe and conjugate beams with their waists, crossing angle and offset
- 24-level ⁸⁵Rb D1 pumping during each crossing, with no transit reset rate
- pump diffraction, nonlinear refraction and absorption
- atoms that move along or against the beams and carry their coherence with them
- probe and conjugate gain, as whole detected power and as the part in the input
  mode

## ⟦AI⟧ Limits

- It is a small-signal model. It flags points where the converted power reaches
  1 % of the local pump energy. At negative one-photon detuning, results
  beyond this limit are at most heuristic upper estimates.
  This is not a rigorous bound.
- It returns mean fields and gains. It does not return noise, covariance or
  squeezing. A squeezing value computed from its gains needs a separate noise
  model, and the result must name that model.
- Scope: pure ⁸⁵Rb, D1, zero magnetic field, crossed linear polarizations.
- Compare uncalibrated results with measurements separately.
- Atoms enter with equal population in all 12 ground sublevels by default.
  `Setup.entry_f3_fraction` instead sets the total F=3 population (0 to 1),
  spread evenly within each hyperfine level. The values 0 and 1 are bracketing
  boundary states to test sensitivity, not a claim about real cells.

## ⟦AI⟧ Python entry point

Use `gabes.fwm_spatial_reference.run_reference` from a Python script. For
more than one process, put the call under `if __name__ == "__main__"`.
Each solve starts a bounded pool and deposits results in input order.
The default integrator is SDIRK2. Select `radau5` explicitly for the
Numba implementation. It requires an enabled JIT compiler.

For strong pump phase shifts, `Controls(lagged_pump=True, ...)` uses
one complex coefficient per axial layer in an implicit midpoint update.
It projects the source onto the pump in that plane and retains the rest
of the source explicitly. This avoids dividing by the field in a dark
pixel. `anderson_pump=True` mixes the last six updates by complex least
squares. Both options default to off and can be combined. A mixed field
gets a fresh propagation and a check against the original additive
source equation before acceptance. Neither option changes the material
response or adds a refractive term.

For repeated weak-field iterations, set `integrator="radau5"`,
`mode_order=p` and `cache_operator=True` in `Controls`. After solving for
the pump, the backend computes the weak response once for each atom
path on the optical planes the path visits. Both input columns reuse the
same linear operator for the rest of that solve. A new run rebuilds it.
For M transverse modes per arm and n axial layers, the dense matrix uses
64 M² n(n+1) bytes. Allow additional memory for the paths, fields, workers
and factorization. The numerical gates are unchanged.

The following small example checks the connection between the numerical
stages. The temperature, pump power and glass radius are synthetic. This
coarse discretization should return `UNRESOLVED`.

```python
from dataclasses import replace
from gabes.fwm_spatial_contracts import comparison_setup
from gabes.fwm_spatial_local import Controls
from gabes.fwm_spatial_reference import Resolution, run_reference

setup = replace(comparison_setup("Sim", radius_m=.004),
                temperature_k=275., pump_power_w=.0001)
plan = Resolution(
    half_width_m=.0027, pixels=64, layers=2, radius_m=.00106,
    local=(1, 1, 2, 2), entry=(1, 2, 1, 2), velocity=(2, 1, 2),
    speed_cut=3., controls=Controls(steps=96, max_calls=12, integrator="radau5"),
)
run = run_reference(setup, plan)
print(run.status, run.path_evaluations, run.local_seconds, run.global_seconds)
```

The equivalent one-process calculation with the local and global solvers
took 1.64 s for 8 local paths and 2.46 s for 24 full chords on the
development machine. Each solve needed four pump and six weak-field
evaluations. The mesh had at most 122 intervals per path including cell
faces. The peak process working set was 175 MiB. These timings describe
one coarse test. Actual costs depend on the time grid, thermal quadrature,
optical grid, convergence and worker count.

For a comparison, use `comparison_setup(label, radius_m=...)` directly
with label `"P"`, `"C"`, `"D"` or `"Sim"`. Supply the physical wall radius
in metres. `Resolution.radius_m` is the sampled thermal boundary. The
Kim seed of 8 µW and centred focus and crossing are assumptions. Sim
uses an OD-based 107 °C with a ±5 K axis systematic. The line-strength
multiplier is one and gain calibration is off.

### Thermal sampling

`Resolution` uses the deterministic window and wall quadrature unless
you pass `importance=Importance(paths=..., seed=...)`. Import
`Importance` and `check_density` from `gabes.fwm_spatial_reference`.
Use `check_density(setup, plan)` to check full-cell sampling before
solving for the optical response.

With this option, a scrambled Sobol sequence samples impact parameter,
axial velocity, transverse speed, direction and axial position jointly.
The `entry` and `velocity` tuples are ignored. The local initializer
still uses `local` and `speed_cut`. To concentrate samples around known
Doppler resonances, pass `axial_velocity_mixture=AxialVelocityMixture(...)`
to `Importance`. The mixture takes axial velocity centres and Lorentzian
half-widths in m/s, plus optional dimensionless slopes for changes in
centre with transverse velocity. Keep a positive Maxwell component.
The engine corrects each weight by the physical density divided by the
sampling density. It does not renormalize the set.

The optional `resonance_proposal(setup, extra_width_hz=...)` uses the
two bare probe lines from F=3 and, when powered, the two pump lines
from F=2. It includes the signed projection of transverse velocity.
Supply an extra half-width in Hz wide enough to span the expected light
shifts. This leaves the physical detuning unchanged. A mixture run
requires a check against plain Maxwell sampling to test sensitivity to
the chosen centres and widths.

The refinement plan doubles one Sobol coordinate at a time. It also
doubles the total path count independently and repeats the original
count with three new scrambles. Leave `split_axis=None` on the base plan.
These checks test numerical sampling of a fixed thermal distribution.

### Reading the result

- `run.local` supplies the initial field. In that calculation the axial
  velocity shifts the pump frequency. The envelopes and grating phases
  stay on a single slice. `run.solution` follows complete paths and
  includes axial transport and the axial two-photon Doppler shift.
- The final `receiver` holds `transfer`, `whole_gain` and `modal_gain`.
  Rows and columns use (probe, conjugate*). Column zero describes the
  physical probe seed. Both columns refer to unit incident power at
  the vapor entrance. Collection uses the vacuum continuation of each
  input mode at the vapor exit.
- `budget` rescales column zero to the specified seed. At fixed transverse
  position it accumulates each step's positive material work divided by
  the local pump intensity at the same step. It reports both the sum
  of positive arm contributions and positive net work. The 1 % flag
  uses the first quantity. The 100 % budget flag uses the second.
  Positive work at zero pump gives an infinite ratio. A maximum moving
  by more than 10 % on transverse refinement, or more than 0.1 % of
  conversion where pump intensity falls below a millionth of its peak,
  leaves the diagnostic unresolved.
- `UNCONVERGED` means the iterations failed. `UNRESOLVED` includes failed
  state, density or boundary checks. A fixed point on one eligible mesh
  still has status `REFINEMENT_REQUIRED`. Use `refinements(setup, plan)`
  to build separate runs, then pass the mapping from axis to run into
  `assess_refinements(run, variants)`. Examine `issues` and `differences`.
  Only `usable` permits a numerical small-signal comparison. This is
  separate from agreement with data.
- The grid method tests free-gas density in the interior pixels. Set
  `Controls(mode_order=p, ...)` to use Hermite–Gaussian modes up to
  total order p for coupling to the atoms. Optical propagation still
  uses FFT planes. The density check then uses the largest spectral
  error of the free-gas mode overlap from identity and the mode sampling
  error on the optical grid. Use `density_preflight` from
  `gabes.fwm_spatial_local` before an expensive run. Passing the 2 %
  density test does not establish Doppler or optical convergence.
- Check the velocity cutoff separately from increasing quadrature
  orders. Near a Doppler resonance, resolve velocities within an optical
  half-width of the resonant velocity. Compare both arms and columns
  under independent changes in entry, speed, direction, time, axial
  and transverse spacing, window and any truncated thermal radius or
  modal order. The thresholds for the largest changes in log power
  gain and complex transfer are both 0.02. At an amplitude of 10⁻⁶ or
  below, compare normalized amplitudes instead of log gain.

## ⟦AI⟧ How to use it

1. **Scan with the 24-level model first.** Then run the spatial reference at the
   few best points and at their neighbours in detuning and temperature. If the
   order of the candidates changes, widen the set before naming an optimum.
2. **Estimate the time first.** Time one point, multiply, and report the
   estimate. Run long jobs in the background. The pilot limit during development
   is 10 minutes, 4 GiB and 4 workers per run.
3. **Save results** through `gabes_lab.blocks.runner` in `runs/`. Record the
   commit, all inputs, the refinement checks and any unconverged flag. Do not
   quote an unconverged point.
4. **Grand Challenge.** Main supplies the code. The archive pins an engine commit
   and applies its own acceptance criteria. A passing check here is not Grand
   Challenge evidence by itself.
5. **Front-end.** Do not import `gabes.fwm_spatial_*` from `streamlit_app.py`,
   `gabes_ui/`, `sabes/` or `gabes/schemes/`, and do not add it as a scheme
   option. `tests/test_fwm_spatial_backend_only.py` enforces this. A fast model
   built from its results is a separate product change and needs a user decision.
