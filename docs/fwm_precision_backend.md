# Slow precise FWM reference: backend only

For AI agents that choose a seeded-FWM gain model, scan operating points or
prepare a Grand Challenge comparison.

**User decision, 2026-12-23.** The spatial FWM reference (`gabes/fwm_spatial_*`)
will be very precise and very slow. It stays in the backend and never appears in
the GABES or SABES front-end. Use it for optimization such as the squeezing
frontier, and for Grand Challenge work.

**Status, 2026-12-23.** Planned, not yet usable. The modules are being written
(nodes A to J, practical FWM stages 1–4). Until node J has passed its independent
check, use the 24-level model below. The writer of node J updates this line, adds
the entry point and replaces the cost line with measured times.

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
cell. It includes:

- pump, probe and conjugate beams with their waists, crossing angle and offset
- 24-level ⁸⁵Rb D1 pumping during each crossing, with no transit reset rate
- pump diffraction, nonlinear refraction and absorption
- atoms that move along or against the beams and carry their coherence with them
- probe and conjugate gain, as whole detected power and as the part in the input
  mode

## ⟦AI⟧ Limits

- It is a small-signal model. It flags points where the converted power reaches
  1 % of the local pump energy. Results at such points, including many at
  negative one-photon detuning, are upper estimates.
- It returns mean fields and gains. It does not return noise, covariance or
  squeezing. A squeezing value computed from its gains needs a separate noise
  model, and the result must name that model.
- Scope: pure ⁸⁵Rb, D1, zero magnetic field, crossed linear polarizations.
- Agreement with an experiment is evidence, not calibration. Do not fit it.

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
