# Slow precise FWM reference: backend only

For AI agents that choose a seeded-FWM gain model, scan operating points or
prepare a Grand Challenge comparison.

**User decision, 2026-12-23.** The spatial FWM reference (`gabes/fwm_spatial_*`)
is intended for precision work and can be very slow. It stays in the backend
and never appears in the GABES or SABES front-end. Use it for optimization such
as the squeezing frontier, and for Grand Challenge work.

**⟦AI⟧ Status, 2026-12-25.** The whole-cell solver returns gain, the noise
spectrum of the detected intensity difference, and the contribution of each
atom flight to the gain. No Kim or Sim operating point has passed all
refinements. Calculated gains at Kim's three measured points are lower than
the published gains, so do not use the model there as a prediction.

⟦AI⟧ The table gives whole-arm gains for F=3 entry, 1 W pump, waists 950 and
300 µm, a 12 mm cell and the recipe under *Whole-cell recipe*. The sampling
error is one standard deviation of ln G (probe, conjugate). All runs pass the
state and density checks and keep the status `REFINEMENT_REQUIRED`. OPD is the
pump detuning from ⁸⁵Rb F=2→F′=3, and f_EOM is pump minus probe.

| Point | f_EOM (MHz) | Slabs | Probe / conjugate output per probe input | Sampling error | Published probe gain |
|---|---:|---:|---:|---:|---:|
| P: OPD −1.04858 GHz, 89 °C, 0.45° | 3051.7 | 16 | 1.39 / 0.64 | 0.03 / 0.02 | 5.6 |
| C: OPD −1.13258 GHz, 89 °C, 0.45° | 3051.7 | 8 | 1.34 / 0.48 | 0.02 / 0.01 | 3.8 |
| D: OPD −1.04858 GHz, 91 °C, 0.50° | 3009.7 | 8 | 0.87 / 0.26 | 0.07 / 0.04 | 1.9 |
| OPD +0.85 GHz, 91 °C, 0.50° | 3009.7 | 32 | 5.51 / 9.54 | 0.06 / 0.04 | none |

At P the calculated gain peaks near f_EOM 3100 MHz (3.79 / 3.53, 16 slabs).
The peak moves toward the measured setting when the pump power is lowered:
the light shift sets its position. The cause of the difference from the
measurement is open.

Effects that were already sized, with the conditions of each result, are in
[the effect ledger](fwm_effect_ledger.md). Check it before a new sensitivity run.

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
- The noise functions linearize about the solved fields. The weak-seed form
  leaves out the effect of the seed on the atoms. The finite-seed form
  includes it at a given pump and reports when the pump itself would change.
- Scope: pure ⁸⁵Rb, D1, zero magnetic field, crossed linear polarizations.
- Compare uncalibrated results with measurements separately.
- Atoms enter with equal population in all 12 ground sublevels by default.
  `Setup.entry_f3_fraction` instead sets the total F=3 population (0 to 1),
  spread evenly within each hyperfine level. The values 0 and 1 are bracketing
  boundary states to test sensitivity, not a claim about real cells.
- `Setup.emission_mode` selects the spontaneous emission model. The default
  `global_polarization` keeps the coherence between F′=2 and F′=3 when it decays
  to the ground state. `hyperfine_secular` drops it, which needs a pump Rabi
  frequency far below their 361.6 MHz splitting. It was the only model until
  2026-12-28. All results quoted in this document use it, so select it to
  repeat them. The gain and both noise calculations accept either mode.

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

### Whole-cell recipe

For a radially symmetric pump, use these options together. They reproduce
the direct map within the residual gate and are much faster than the
six-mode pump map, which also turns a pure pump phase into false focusing.

| Option | Purpose |
|---|---|
| `pump_map="radial"`, `weak_map="radial"` | Fields on radial functions, with the pump phase kept |
| `drive="slab_mean"` | One axial average per slab. Use `slab_linear` to retain the slope as well |
| `time_order=120`, `axial_nodes=6` | One stored response per chord, checked against the direct map |
| `chord_refinement=1`, `centre_step_s=None` | Time step from each chord's own rates. Set 2 to halve every step |
| `gain_lattice_paths(...)` | Chords drawn where the gain is made, in independent batches |

### Radial refinement of whole-cell gain

`weak_radial_order` sets the number of radial functions for the weak fields
and the atomic response. Its default of 8 is not enough at every point. In
one calculated high-gain case at negative one-photon detuning, the
probe/conjugate gains were 2.2/3.9 with 8 functions, 10.0/17.2 with 16 and
14.3/19.2 with 24 on a grid twice as fine. The last value is not yet shown to be
converged. At the two published points checked, x = 0 of Kim et al. 2018
Fig. 3(a) and Fig. 5(a), 8 and 16 functions agreed within 0.4 %.
Repeat each quoted point with twice the radial order. The
solver raises an error if the optical grid cannot carry the functions.
Then refine the grid as well.

### Axial refinement of whole-cell gain

For a slab comparison, generate the chords once on the finer lattice and
pass the same `rays` to both solves. Regenerating the lattice at a new slab
count changes the entry positions and window crossings even at a fixed seed.
Two independent controls are available for the radial recipe above.

- `drive="slab_linear"` keeps a constant and a linear axial moment of the
  weak field and projects emission onto the same two functions. The material
  transfer is fourth order for a uniform medium without diffraction. The
  vacuum half steps, sampling and pump map still need independent checks.
  This requires both radial maps, Radau, `mode_order` and `cache_operator=True`.
  It doubles the matrix dimension relative to `slab_mean`. Local slices
  sample only the midpoint, where the slope term vanishes.
- `polar_pump=True` interpolates the pump amplitude and the shortest phase
  change between adjacent faces on every flight, including the pump solve.
  A pure phase ramp then keeps its amplitude. Refine until the phase advance
  is below π per slab where the pump drives the atoms. At a zero endpoint
  the interpolation retains the phase of the nonzero endpoint.

Both options can be enabled together. The two-moment drive and emission
are adjoint under the residence and Radau weights. Both `gain_influence`
and the weak- and finite-seed noise functions support these two moments.
Only the mean source propagates to the next face. The slope and its
feedback enter the field and the detector response inside the slab.

### Several pump-minus-probe frequencies

Use `solve_global_beats` with both radial maps, a specified `mode_order`,
Radau, `cache_operator=True` and either slab drive. It returns one
`FieldSolution` per requested frequency in input order. Frequencies are
positive f_EOM in MHz. They replace the setup's two-photon detuning.

```python
from dataclasses import replace
from gabes.fwm_spatial_global_solve import solve_global_beats

# Same setup, grid, z, rays and radial controls as for solve_global.
if controls.chord_refinement is not None:
    controls = replace(controls, mesh_delta_rad_s=setup.delta_rad_s)
solutions = solve_global_beats(setup, grid, z, rays, controls, [3051.7, 3075., 3100.])
for sol in solutions:
    print(sol.status, sol.pump_residual, sol.weak_residual)
```

With `chord_refinement`, the ordinary mesh predictor depends on the
beat. Set `mesh_delta_rad_s` explicitly to use the same time cuts for
different beats. Use that same control in any single-frequency comparison.
This fixes only the sampling grid. Check time refinement across the scan.
Without `chord_refinement`, leave `mesh_delta_rad_s=None`.

The scan solves one pump. For each pass through the chords it shares
geometry, radial samples, pump samples and corrected pump stages across
the active beats. Each beat has its own grating, temporal projection,
weak evolution, optical propagation and residual checks. There is no
frequency interpolation. `axial_nodes` still acts along z at each beat.
Allow memory for one dense operator and, during the coupled solve, one
factorization per active beat. Pump histories are released after each
chord or aligned family. Check the status of each solution separately.

### Sampling error of whole-cell gain

A small density error does not show that the gain is sampled. At P, atoms at
−600 to −520 m/s are 0.2 % of the vapor and absorb the probe on resonance.
A sample without them gave a probe gain of 1.65 instead of 1.39. Put a
Lorentzian centre of the proposal on the Doppler-shifted probe line, and read
the sampling error of ln G from the independent batches:

```python
from gabes.fwm_spatial_chords import AxialVelocityMixture
from gabes.fwm_spatial_gain import gain_influence
from gabes.fwm_spatial_gain_sampling import GainProposal, gain_lattice_paths
from gabes.fwm_spatial_global_solve import solve_global

# Point P, F'=2 probe line at -559 m/s. setup, grid, z and controls as above.
proposal = GainProposal(AxialVelocityMixture((-559.,), (20.,), .82), 215e-6,
                        balance_peak=True)
rays = gain_lattice_paths(setup, radius_m=2.85e-3, core_radius_m=4e-4,
                          slabs=len(z)-1, n_base=256, rotations=8, seed=1,
                          proposal=proposal, batches=8, candidate_power=14)
sol = solve_global(setup, grid, z, rays, controls, initial=None)
share = gain_influence(sol, controls, batches=8)
print(sol.receiver.whole_gain[:, 0], share.standard_error)
```

`share.flight` holds d ln G / d ln n for each flight. Its sum is the
sensitivity of the gain to the density in the weak fields. The derivative
and batch error hold the pump field, pump state, collision rates and
sampling basis fixed. They exclude fluctuations of the solved pump.
For a compressed solve the receiver uses the assembled operator and
the individual emissions use the direct mesh. Check compression and
sampling independently.

### Noise

`gabes.fwm_spatial_seeded_solve.noise_spectrum(solution, W)` returns the
detected intensity-difference noise at angular analysis frequency W, with
the Langevin noise of the atoms that cross the beams. Add `finite_seed=True`
to include the seed in the mean atomic state. That form costs about 12 times
more, and its `PumpCheck` flags a change of ln G above 0.02 from the pump.
Use the weak-seed form for scans and the finite-seed form for the last check.
Both inherit the status of the gain solution. Sampling error of the gain
dominates the error of the noise.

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
