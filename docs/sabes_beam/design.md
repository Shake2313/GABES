# SABES beam module: ray, Gaussian and field in one route

**User request · 2026-12-29 KST** — A ray-tracing module for SABES with four degrees of rigour: (1) very simple, for the beam path on the SABES screen, with only the law of reflection and a simple focus formula to find focus positions; (2) moderately rigorous, for the beam-profile screen, close to the real physics and later able to show complex effects such as the self-phase after FWM quickly; (3) very rigorous, for what is calculated on output, and not necessarily slow; (4) the most rigorous, for Grand Challenge work. In the end it must run as **one module without any choice between separate structures**, or, where that is hard, switch by conditions without a user selection. Research, references, constraints and a design DAG first, by the steps of the etalon, EOM and TA modules.

## ⟦AI⟧ Agreed design, version 2, with what was built in section 13

Base `origin/main 0bb69be`, which holds the finished TA module. Revised after one review round on 2026-12-29. The user approved the implementation on 2026-12-29 ("제안대로 시작"). No value, calibration or default is changed. Evidence: [beam-transport reference database](../../references/beam_transport/README.md) and its [notes](../../references/beam_transport/NOTES.md). The [TA design](../sabes_ta/design.md) is the pattern.

### 1. Answer in short

1. **Light needs one structure, not four.** A beam is a chief ray, a Gaussian frame q and, only when something has distorted it, a residual field on a grid that moves with the frame. Without a residual field this is today's Gaussian optics. The first three degrees of rigour are the same step with more or fewer steps, points and table knots.
2. **The number of steps and points follows from an error estimate**, never from a selector, a mode name or the time available.
3. **The atoms cannot be merged in the same way.** A cheap medium and an expensive one differ in physics, not in resolution. Here the module climbs a ladder: vacuum, one beam's own index, a local response of all three fields, and the Spatial solver as the judge in the backend. It climbs by conditions and prints the rung it used.
4. **Two errors are always reported apart.** The calculation error is bounded and controlled. The model error of the local atomic response is stated as *not assessed* until Spatial has converged for that case.

### 2. What exists

| Item | Today | Verdict |
|---|---|---|
| `sabes/layout/trace.py` | Chief ray, law of reflection, nearest hit. Lenses pass straight. No focus, no physical length | **Keep** as the ray layer. Focus markers are added beside it |
| `sabes/beamstate.py` `GaussianMode` | q, embedded Gaussian with M² | **Keep** every returned bit. It becomes the frame |
| `sabes/sim_gold_gaussian.py` | Fixed display back-propagated from the nominal cell-centre radii, live route optional and only to the cell centre | Keep until R18d of `review-20261219-b7` is decided |
| `sabes/layout/probe.py` `_post_cell_mode` | Probe and conjugate restart after the cell from the nominal cell-centre mode | **Replace** after a default decision (RT12). The atoms' phase is lost there today |
| `gabes/paraxial.py` | FFT and Hankel propagation, thin lens, material step | **Keep** as the numerical core. The prototype agrees with it to 4.5 × 10⁻¹⁵ |
| `gabes/single_beam_profile.py` | One beam with its own index, full convergence checks, free space only after the cell | Keep. Its table becomes the second rung of the ladder |
| `gabes/fwm_pump_propagation.py` | Opt-in pump skeleton, called only by tests | **Retired** in RT06, its limits are tests of the new module |
| `sabes/bridge.py` `to_gabes_params` | Passes powers, two radii and the angle. Curvature and M² are dropped without a message | **Correct**: state it, offer the values, change no default (RT09) |
| `sabes/sim_gold_profiler.py` | Empirical pictures of the published slide | Keep as a comparison target, never as an input |
| Spatial (`gabes/fwm_spatial_*`) | Backend, pump given and centred, results REFINEMENT_REQUIRED | Not touched. User decision 2026-12-23 keeps it out of the interface |

The four degrees of the request are not written down anywhere in the repository. The nearest records are the profiler plan BP0–BP8 and `review-20261219-b7`.

### 3. One structure for the light

    beam = chief ray (x, y, heading, path length) + frame (q_x, q_y) + field u in the frame (optional)

    E(x, y) = u(x/w, y/w) · exp[i k (x² + y²)/(2R)]          q = z + iz_R,  1/q = 1/R − iλ/(πw²),  exp(ikz − iωt)

A lens, a flat mirror or a stretch of air acts on all three with one ABCD matrix:

    ray      (x, θ)' = M (x, θ)          frame    q' = (Aq + B)/(Cq + D)          field    one FFT pair, output grid scaled by the frame

The scaling is the known transformation of a spreading beam into a collimated one (Sziklas and Siegman 1975, Collins 1970). Consequences:

- **An undistorted beam has no field.** Only the ray and q are computed. This is today's display and costs microseconds.
- **The focus formula of the first degree is −Re q.** Its limit for a long Rayleigh range is the geometric focus. It needs no second code path.
- **A distorted beam keeps its field through every later optic**, in one step per stretch of vacuum, focus and image planes included.
- **The field is never fitted back to a Gaussian** to feed the next element.

**In the cell** the pump, probe and conjugate take the same symmetric step: half a diffraction step with walk-off, a local step of the atoms, half a diffraction step. The local step is exact for a pump phase that turns at a constant rate, which matters: freezing the pump phase in the middle of a step gives errors of order 1.

### 4. The ladder on the atomic side

| Rung | Medium | When the module takes it | What it cannot say |
|---|---|---|---|
| 0 | None | No atoms on the route, or the bound of the projection test (C12) is below the tolerance | Nothing missing |
| 1 | One beam's own complex index χ(I) | One beam in the cell | FWM |
| 2 | Local 2×2 response of probe and conjugate against pump intensity, with the pump's own index | Pump and seed present | Atoms carrying their state sideways, seed saturation, pump lost to the twins |
| 3 | Spatial | Backend and GC only, on an explicit output request | Its own convergence must pass first |

Rung 2 uses the existing 24-level engine (`gabes/fwm_zeeman_gain.py`, emission form `hyperfine_secular`) at 29 or 57 pump intensities on nested knots. The atomic work is about 10 s for 29 knots on one core and 3 s on 4 cores, twice that for 57.

**What needs a new table and what does not.** The key holds everything that enters the atoms: pump radius (through the transit reset rate), temperature, both detunings, branch, line strength, emission form, velocity grid and code version. Pump power, seed power, seed radius, curvature, cell length and crossing angle are not in it. Pump power is the axis of the table, up to its upper end. The engine takes its Doppler shift along one line, so the angle enters only as a constant in the phase mismatch, which is added outside the table and stays in the record. **A lens or collimator in front of the cell changes the pump radius and needs a new table.** Optics behind the cell reuse the exit field.

Rung 3 is reached by the request *certify this number*, which is a kind of output and not a display option. It never replaces rung 2 silently.

### 5. How the module decides

The caller states **what** is wanted (focus position, radius, picture at a plane, power through an aperture, gain, table for GC) and a **tolerance**. The caller cannot name a method.

1. **May the beam stay a Gaussian?** Project the field at the cell exit on the best Gaussian and keep the full power. The rest δ = √(1 − |⟨a|b⟩|²) bounds every later picture by 2δ in L1, because lenses and air change no overlap. Below the tolerance the field is dropped, so the jump at the switch is smaller than the tolerance. Behind an aperture of transmission T the bound is 2δ/√T. **A power far outside the beam never uses this test** (C28): for pump light at the twin positions the field stays.
2. **Enough steps, points and knots?** Each has its own three levels: steps s/2, s, 2s at grid N, grid N/2, N, 2N at steps s, knots K/4, K/2, K from the same table. The difference D of the two finer levels is multiplied by a weight from the measured ratio ρ of the two differences: 1/(ρ − 1) for ρ ≥ 3, otherwise max(1, 1/(ρ − 1)), and no estimate at all for ρ ≤ 1.1. The bound of a picture is twice the sum of the three. The largest part decides what is refined.
3. **Which run is returned?** One run with 2s steps, 2N points and K knots, so that all three errors are at the level that was estimated. It is not mixed with the others.
4. **Not reached?** The result carries its real bound and the status *tolerance not met*. It is never relabelled.

The choice depends on inputs only. A clock never enters, so the same inputs give the same numbers on every computer. While a finer result is being computed the screen may show the coarser one, marked *provisional*, with its own bound.

Every result carries: representation (Gaussian or field), rung, steps, grid, table size, bound of the calculation, status of the model error, plane, and code version.

| Request | Default tolerance (proposal) | What it takes at the published Sim settings |
|---|---|---|
| Path and focus markers | exact | Ray and q |
| Picture on screen | 5 % in L1 | 256² points, 8 steps, bound 3.0 %, 1.3 s with its own check. The provisional picture before it takes 0.01–0.05 s |
| Output | 1 % in L1 | 512² points, 32 steps, bound 0.34 %, 15 s with its own check. At half the density 2 s |
| GC | Set by the task, model error included | Spatial comparison |

### 6. Constraints

Values from a prototype outside the repository. **Settings of the published Sim profile** unless noted: atomic model `zeeman24_b0` with emission form `hyperfine_secular`, one-photon detuning +0.9 GHz, TPD parameter +8 MHz (f_EOM 3027.7 MHz), 600 mW, 8 µW, radii 530 and 330 µm, 0.32°, 107 °C, 12.5 mm, flat beams at the cell entrance. The radii of the shipped SABES chain are 540 and 324 µm and give 18.13 and 17.40 with the same model. *Published* marks independent evidence. The rest checks the implementation.

| ID | Constraint | Domain | Numeric check |
|---|---|---|---|
| C01 | Reflection turns the heading to 2φ − θ. A drawing length is never used as a physical length | ray layer | existing tests stay, the marker position uses the physical fraction of a link |
| C02 | q' = (Aq + B)/(Cq + D), Im q > 0 | any train | `reference_values.json`, three beams through three lenses, 10⁻¹² |
| C03 | Focus of a beam whose waist sits at the lens: f/(1 + (f/z_R)²) | f = 300 mm | 298.28, 274.67, 65.19 mm for radii 1, 0.5, 0.2 mm. Geometric limit 300 mm |
| C04 | Without a residual field every present value is returned bit for bit | default route | snapshot of today's outputs |
| C05 | A Gaussian carried as a field agrees with q | 4 lenses | radius 2 × 10⁻¹³, power 2 × 10⁻¹⁵ relative |
| C06 | Image planes and focus planes are regular. A negative magnification turns the picture over | B → 0, A → 0 | at B = 0, 10⁻⁶, 10⁻⁴, 10⁻² m profile errors below 10⁻¹⁵, centre ratio −1.000000 at B = 0 |
| C07 | The centre of any field follows the ray law, <x>' = A<x> + B<θ> | lossless, centred optics | 5 planes around a focus, agreement below 1 nm |
| C08 | Pump alone equals `gabes.paraxial.propagate` with the same table | same grid and steps | 4.5 × 10⁻¹⁵ relative field difference |
| C09 | One scaled step to a camera equals propagation on a wide fixed grid | 304.8 mm | pump radius 0.269841 mm both ways |
| C10 | Gaussian with a Gaussian phase φ₀: M⁴ = 1 + (7/36)φ₀² | thin medium | exact fractions. 1.0929 at 1 rad, 2.4210 at 5 rad |
| C11 | The lens that moves the whole beam is φ₀/(kw²), a quarter of the lens on the axis | thin medium | exact. Same factor as a = 1 against a = 4, *published* (Bridges 1993) |
| C12 | Relative field error δ after the last atom bounds every later picture by 2δ in L1 when the Gaussian keeps the full power, and by 2δ/√T behind an aperture of transmission T. The share is of the **whole beam**. It bounds neither the rms radius nor a small power in the wings (C28) | lossless train, apertures as masks | Gaussian phase 0.03, 0.3, 1 rad: worst of three planes 0.0064, 0.063, 0.195 for bounds 0.0087, 0.086, 0.284. The review found the same at five planes and up to 3 rad. Aperture T = 0.27 at 0.3 rad: bound 0.165 |
| C13 | Uniform wide beams return the plane-wave gains of the same engine, with the pump index applied exactly once | intensity and transit reset rate (4.93 × 10⁵ s⁻¹) held at the 530 µm values while the beams widen, seed/pump radius 0.1, 0.05 | 18.077, 18.145 → 18.163 and 17.342, 17.411 → 17.427, gap falling fourfold per halving. **Negative controls** for 18.15: index applied twice 1.01, left out 0.98, wrong sign 0.95 |
| C14 | Vacuum in the cell returns the frame alone | density 0 | within C05 |
| C15 | Second order in the step on a fixed grid | 64² and 128² points | ratio of successive differences 3.3–4.3 once 4 or more steps are used, 2.2–5.2 with 1, 2, 4 and 2, 4, 8 steps, lowest at high gain. Against a finer grid the ratio falls to 1.1, which is the grid and not the step |
| C16 | Grid error is estimated on its own, from its own three levels | 32² to 512² | ratio 1.7 to 37, so no fixed factor may be assumed. An estimate from the steps alone fell **below** the true error at 5 of 13 densities for a tolerance of 1 % |
| C17 | Table knots resolve the Raman absorption ring, and the table error is part of the bound | ring at 0.62 mm radius, 110 µm wide (FWHM) | 28 knots give 0.5 % for the probe picture. Nested 15, 29, 57 knots estimate it without a new atomic solve |
| C18 | The reported bound is never below the true error | tolerance 5 and 1 %, 9 densities from 0.002 to 1.25 | 18 of 18 against an independent reference with 1024² points, 48 steps and 113 knots, twice the finest grid and table of the program. The bound is 1.6 to 4.0 times the true error, and 18 of 18 meet their tolerance |
| C19 | Dropping the field moves a picture by less than the tolerance | pump at 0.002 and 0.01 of the density | bound 0.0007 and 0.0034, true 0.0003 and 0.0014 |
| C20 | Same inputs, same choice, same bits | all | two runs, one of them slowed down |
| C21 | A phase that is in the field is not applied again as a lens, and a loss that is in the power budget is not applied again to the field | every element | ledger of applied elements |
| C22 | Weak seed: twin photons made at a place stay far below the pump photons **at that place** | rung 2, every point of the beam | largest local share 0.0012 at the Sim settings. Above 0.05 the result is refused, not extrapolated. An earlier study found an off-axis ring at negative detuning where the weak response breaks this. That condition is a required test case |
| C23 | Curvature at the cell is an input with a size | same radii, pump R = −0.5 and +0.5 m | G_s 14.29 and 13.60 for 13.88 with a flat pump. Pump radius at 304.8 mm 0.219 and 0.571 for 0.270 mm. The local angle turns by 1.06 of 5.59 mrad at the pump radius. Its phase is in the field, its Doppler part is model error (C25) |
| C24 | M² above 1 is a sum of modes that do not interfere, weights (1 − β)βⁿ, β = (M² − 1)/(M² + 1). No phase is invented | M² given, no field given | M² 1.6 returned as 1.6000, 5 modes per axis for 99.9 % |
| C25 | Model error of the local response, listed and not bounded | hot vapour | (a) Atoms carry their state sideways: excited atoms travel 7.5 µm, a fit to data gives 70 µm at 160 °C, *published* (Skupin 2007, Azam 2021), and the ring of C17 is 110 µm wide. (b) One reset rate for the whole beam: half the rate turns 13.9 into 3.0 for the same light. (c) The engine has no Doppler shift from the crossing angle: 1.36 MHz rms at 0.32°. Measured with `gabes/fwm_zeeman_noise.py` it changes the gain by +0.08 % at Sim and by at most 0.3 % at the settings of Kim 2018, Fig. 3(a). A curvature adds 0.26 MHz more or less at the pump radius for R = 0.5 m, against a reset rate of 0.079 MHz |
| C26 | The squeezing law S = 1 + 2u†Cu/I₀ + ε and every noise number are unchanged | all nodes | regression |
| C27 | The window follows the frame but must hold the distorted beam. Power in the outer strip stays below 10⁻⁵ of the total, otherwise the window grows | near a focus, phase 3 rad | window equal to the frame: edge power 3 × 10⁻³ and a centre wrong by 0.27 µm. Window 2.5 times wider: 2.5 × 10⁻⁹ and exact |
| C28 | Light far outside the beam has its own relative error and is always taken from the field | pump power in a circle of 0.5 mm radius at the probe, 304.8 mm | field 1.4 × 10⁻⁶ of the pump, still moving by 6–9 % between 128 and 512 points. The best Gaussian says 8 × 10⁻²⁰ with a picture error of 13 %. The number is shown only with its own bound, or not at all |
| C29 | A table is used only for the atoms it was made for | key of section 4 | pump radius 1060 for 530 µm at the same power: 7.82 and 7.12, refused by the key. Angle 0.40 for 0.32°: table identical, one constant changes by 138.7 m⁻¹ in the mismatch |

### 7. What the numbers say

**The present picture after the cell is wrong in kind, not only in detail.** At 304.8 mm behind the cell exit the nominal mode gives one radius of 0.410 mm for the probe. The local calculation gives

| Beam | Rms radius (2σ) | Centre | Slide fit in the repository, core |
|---|---|---|---|
| Pump | 0.270 mm (vacuum 0.551) | 0 | about 0.15 with a ring |
| Probe | 0.448 mm | −1.74 mm | 0.42–0.46, centre 1.66 |
| Conjugate | 0.329 mm | +1.75 mm | 0.26–0.27, centre 1.80 |

Nothing was fitted. Order and size agree. Rms radii and core widths are different measures, and the real curvature in front of the cell is not known, so this is **not a validation**. The pump phase on the axis is about 5 rad, far outside the range where one lens describes it: the profile error of the best single Gaussian is 27 % as a bound and 13 % in fact.

**Within one atomic model, a whole beam gains less than its centre.** With `zeeman24_b0` the plane-wave gains are 18.16 and 17.43 and the whole-beam gains 13.88 and 13.15, a ratio of 0.76 and 0.75. SABES showed `lumped_legacy` by default until 2027-01-01, with 1.064 and 0.121 at the same settings. Since then it shows the whole-beam gain of the 24-level atoms. The published gain of 15 to 16 does not test any of these numbers, because the atomic model, the temperature range and the curvature all move them. The bridge drops curvature without a message, which moves the gain by about 3 % at R = ±0.5 m.

**How fast.** On 4 cores: a new atomic condition, a changed pump radius included, 3–6 s for the table. A changed seed, curvature, angle or pump power 0.05 s for a provisional picture and about 1.3 s for the checked one. A moved camera or a lens behind the cell 0.005 s, because the exit field is reused. The self-phase after FWM is therefore in the screen route and not a later extension.

### 8. The interface

| | Now | After, default | After the switch decision (RT12) |
|---|---|---|---|
| Path | Rays | Adds a focus marker with its distance, for each beam that has one | Same |
| Profile before the cell | Fixed or live Gaussian | Same bits | Live Gaussian |
| Profile after the cell | Nominal mode | Same bits, with a second picture that names its atomic model | Calculated picture |
| Method | Two instruments to choose from | Same, plus one line naming the calculation and its bound | One profiler, no choice |
| Export | Gaussian values | Adds the record of section 5 | Same |

**Two gains must not be mixed.** With the lumped model selected, the FWM panel shows 1.06 and the new picture uses the 24-level model. Every number carries the name of its atomic model, and the whole-beam effect is shown as a **ratio within one model** (0.76), never as 13.9 beside 1.06.

The user sees one sentence, for example "24-level atoms, field on 256 × 256 points, calculation within 3 %, atomic model not checked against Spatial". No solver file name, level number or tolerance control is on the screen.

### 9. Overlap with registered work

| Item | Relation |
|---|---|
| `sabes-profiler-linked-gaussian-inspector` (BP2), `sabes-profiler-field-route-transport` (BP3), `sabes-profiler-in-cell-planes` (BP4), `single-beam-camera-plane-refinement` (BP5) | Their acceptance criteria stay and are met by RT03, RT04, RT05 and RT08. No second registration |
| `review-20261219-b7` R18a, R18b, R18d, XG, XP | Owns the inherited entrance beam and the switch of the fixed display. RT03 takes its q as input. RT12 is R18d. RT14, the picture after the cell, is a separate decision recorded on its own, and both can be asked in one conversation |
| `sabes-spm-self-lensing-derivation-and-integration` | User request of 2026-12-18. C10, C11 and C21 deliver the independent derivation and its check. RT05 and RT06 are the integration |
| `fwm-finite-field-whole-beam-transport`, `fwm-pump-transverse-profile-and-self-focusing` | Owner Codex. User decision: a shared `gabes/` module. RT06 is that module for a weak seed. The finite seed and the pump loss stay with the owner. The user assigned the refinement of the pump skeleton to Codex, so who writes RT06 is asked together with the start of the implementation, and RT06 does not begin before the answer |
| `sabes-negative-opd-beam-separation` | Its trigger needs three things: RT08, a leakage number that meets C28, and a passing C22 at its negative detuning |
| `fwm-spatial-measured-beam-input`, `fwm-spatial-zeeman24-transport-backaction` | Stay parked. RT10 only reads finished Spatial results |
| `sabes-ta-physical-module`, done and on main | Its M² (`ta_m2_out` and the `m2_out` of the physical route) changes the coupled power only: both beams pass a single-mode fibre, and `FiberCollimator` starts a new mode with M² 1. RT09 states that. RT07 stays dormant until a beam with M² above 1 reaches the cell. RT09 adds its record beside `amplifier` in `sabes/session_export.py` and removes no field |

### 10. Left out

Rays through real glass (Snell's law at surfaces, spherical aberration, coma), coatings, polarisation-dependent phase of mirrors, thermal lenses of optics, pulses, Zeeman structure beyond the 24-level engine, cell windows as optics, the quantum covariance of a spatially varying gain (owned by `sabes-collected-mode-noise-and-filter-transfer`). Named in the module docstring, no placeholder parameters. A tilted lens or a flat window can enter later as different matrices for the two axes.

### 11. Decisions that stay with the user

1. Start of implementation: approved 2026-12-29 for RT01–RT06 and RT08–RT11.
2. The default tolerances of section 5. Proposed: 5 % on the screen, 1 % on output.
3. RT12, the live Gaussian as the only display before the cell (this is R18d), and RT14, the calculated picture after the cell as the default. Two decisions, because the first is checked optics and the second depends on an atomic model whose error is not assessed.
4. RT13, whether whole-beam gain or curvature may ever become the default input or output of the FWM result. The gain is decided: on 2027-01-01 the user made the 24-level model the default, and its operating point is the whole-beam gain. Curvature stays closed until a camera and gain data set exists.
5. Who writes RT06: claude-duet, decided 2026-12-29.

Decisions 1, 2 and 5 were taken on 2026-12-29: start as proposed, 5 % and 1 %, and claude-duet writes RT06 for a weak seed. Decision 3 and the curvature part of 4 are open.

### 12. Order of work

RT01 adds the evidence. RT02 freezes today's outputs and adds the light core with two axes. RT03 joins ray, frame and route and draws focus markers. RT04 adds the estimate and the record. RT05 connects one beam's index, RT06 the three-field response after the user has said who writes it. RT08 shows it, RT09 writes it out and offers curvature to the bridge. RT10 compares with Spatial. RT11 closes the documentation and the retirements. RT07 is dormant until a beam with M² above 1 reaches the cell. RT12, RT13 and RT14 are dormant until a decision. RT02, RT04 and RT06 add new files only and can run beside other SABES work. See [dag.json](dag.json).

### 13. What was built

RT01–RT06 and RT08–RT11 are done. RT07 waits for a beam with M² above 1 at the cell. RT12, RT13 and RT14 wait for dated user decisions. With *Gain model: 24-level*, the default since 2027-01-01, the gain, the noise estimate and the detector powers at the operating point come from the whole beams (`beam_picture.operating_gain`), while the spectrum keeps the plane-wave gain of the same atoms. Without a met error bound the plane-wave gain stays and a warning says why. The selection disappears when the lumped model retires.

| Part | Where |
|---|---|
| Ray, Gaussian frame and optional field in one step | `gabes/beam_transport.py` |
| Error estimates, refinement, projection on a Gaussian, record | `gabes/beam_accuracy.py` |
| Ladder of the atomic side, passage through the cell, planes inside it | `gabes/beam_medium.py` |
| Rung 2: atomic table, three fields with walk-off, refusal of a strong seed | `gabes/fwm_local_response.py` |
| Route of each beam, foci, optics behind the cell, wavefront of the live route | `sabes/beam_route.py` |
| From the source chain to a clicked plane, whole-beam record, size of the curvature effect | `sabes/beam_picture.py` |
| What the solver does not get | `sabes/bridge.py`, `beam_shape_left_out` |
| Record in the session export, `beam` | `sabes/session_export.py` |
| Focus marks and lens panel, calculated light below the profiler reading | `gabes_ui/sabes/render.py`, `page.py`, `calculated_beam.py` |
| Judge against finished Spatial results | `gabes_lab/pipelines/beam_model_check.py` |

Corrected during the work:

- **Centres at the camera.** The prototype counted half the cell twice. The twins sit at 1.743 and 1.751 mm, not at 1.78 and 1.79.
- **Sign of q.** The first text used two conventions. The code keeps the one of `GaussianMode`.
- **A stalled estimate.** Kinks of an interpolated table leave differences that no longer fall. Far below the tolerance they count ten times instead of without limit.
- **Lengths on the folded table.** A plane there lies at the length that the drawing states, up to the D-mirrors. The nominal lengths of the detection model start behind them.

Points settled during the work:

- The plane-wave limit is the engine with the pump that is left at each depth: 18.17 and 17.44. A pump that is not absorbed would give 18.25 and 17.51. Beams 40 times wider reach 18.08 and 18.15 for seed radii of 0.1 and 0.05 of the pump.
- Against the retired radial solver the pump on the axis agrees within 3 × 10⁻⁵ for a focusing, a defocusing and an absorbing medium.
- At the settings of Kim 2018, Fig. 3(a), a seed of 8 µW takes 5 × 10⁻⁵ of the local pump. A seed of 10 mW is refused.
- With the shipped chain (540 and 324 µm) the whole beam gains 0.776 and 0.766 of the plane wave.
- The live lens route brings a diverging seed to the cell (1/R = 1.38 m⁻¹). At equal radii that wavefront changes the gain by +0.7 %. It is written in the record and enters no FWM number.
- The table of a new atomic condition takes 2–3 s for the first picture and as long again for the checked one on 4 cores. A moved plane takes about 0.15 s to calculate and draw. The upper end of the table moves in factors of 2, so a changed pump power mostly reuses it.
- A download is calculated at 1 %, the screen at 5 %. An export holds the record of its own calculation.
- The iris in front of the detector stays out, as in the detection model. The record gives the known transmissions and the radius at every optic, no clipped share.
- The calculation is for continuous light: the phase follows the intensity in space. Self-phase modulation in time is not part of it.

**When a replaced route goes.** The fixed Gaussian before the cell: with RT12, by the criteria of XG. The nominal mode behind the cell (`_post_cell_mode`): with RT14. The *Rb single-beam* instrument: after RT14, once the free choice of line, isotope mixture and cell has a place in the common profiler.

**Constraints and their tests.** In `tests/test_beam_transport.py`, `test_beam_accuracy.py`, `test_beam_medium.py`, `test_fwm_local_response.py`, `test_sabes_beam_route.py`, `test_sabes_beam_snapshot.py`, `test_sabes_beam_profiler_ui.py` and `test_sabes_beam_export.py`. C24 waits with RT07.

| ID | Test |
|---|---|
| C01 | `test_only_physical_lengths_move_a_focus`, `test_a_marker_can_fall_behind_a_mirror_and_on_a_bend` |
| C02 | `test_q_follows_the_ray_matrix_of_a_lens_train`, `test_markers_agree_with_an_independent_ray_matrix` |
| C03 | `test_focus_is_minus_re_q_and_tends_to_the_geometric_focus` |
| C04 | `test_rays_modes_and_bridge_inputs_are_unchanged`, `test_the_snapshot_notices_a_change` |
| C05 | `test_a_gaussian_carried_as_a_field_agrees_with_q`, `test_two_axes_are_two_independent_one_axis_beams` |
| C06 | `test_image_and_near_image_planes_are_regular_and_turn_the_picture_over` |
| C07 | `test_the_centre_follows_the_ray_law_and_the_ray_carries_an_offset` |
| C08 | `test_the_pump_alone_equals_the_paraxial_core` |
| C09 | `test_one_step_equals_a_wide_fixed_grid` |
| C10 | `test_beam_quality_and_lens_of_a_self_made_phase`, `test_exact_sum_of_gaussians_behind_a_phase_plate` |
| C11 | `test_beam_quality_and_lens_of_a_self_made_phase`, `test_lens_of_a_thin_medium_has_the_derived_size_and_sign` |
| C12 | `test_dropping_the_field_is_bounded_at_every_plane` |
| C13 | `test_wide_beams_reach_the_plane_wave_of_the_engine`, `test_a_uniform_response_is_the_undepleted_transfer` |
| C14 | `test_no_atoms_returns_the_frame_alone` |
| C15 | `test_second_order_in_the_step` |
| C16 | `test_steps_are_second_order_and_the_grid_ratio_is_not_fixed` |
| C17 | `test_table_error_is_seen_by_the_nested_knots` |
| C18 | `test_the_bound_holds_against_a_finer_independent_run`, `test_the_bound_covers_the_error_against_a_finer_reference` |
| C19 | `test_dropping_the_field_costs_less_than_the_record_says` |
| C20 | `test_same_inputs_same_bits`, `test_equal_inputs_give_equal_bits_at_any_speed` |
| C21 | `test_nothing_acts_twice`, `test_the_way_behind_the_cell_uses_every_optic_once` |
| C22 | `test_a_strong_seed_is_refused_with_the_share_and_the_place`, `test_the_share_is_judged_where_the_pump_is_weak`, `test_red_detuned_condition_of_kim_2018` |
| C23 | `test_curvature_of_the_pump_is_an_input`, `test_size_of_the_curvature_effect_has_the_known_sign` |
| C25 | `test_size_of_the_crossing_angle_in_the_atoms`, `test_sim_picture_on_the_screen_and_at_the_camera` |
| C26 | `test_the_record_stands_beside_the_old_fields`, `test_the_bridge_says_what_it_leaves_out_and_sends_the_same_parameters` |
| C27 | `test_the_window_grows_until_the_light_stays_inside` |
| C28 | `test_light_far_outside_has_its_own_relative_error`, `test_a_light_outside_the_beam_has_its_own_estimate` |
| C29 | `test_the_key_holds_the_atoms_and_nothing_else`, `test_a_moved_plane_and_another_beam_solve_no_atoms` |

### 14. Pump on the D-mirrors (2026-12-31)

⟦AI⟧ `sabes/beam_leakage.py` carries the RT08 field of pump, probe and conjugate from the cell exit to the D-mirror plane (0.5275 m on the folded table), where all three still share the pump axis. Each D-mirror is a half-plane whose edge lies halfway between the pump axis and the nominal twin centre, fixed at the nominal alignment of the chosen crossing angle. A point reports the pump power on each mirror over the pump at the cell exit, the twin power on its own mirror, the gain and the centres, with one C28 bound from `through_cell(..., Request(LEAKAGE))`; the window is one of the refined knobs. `Alignment` moves the seed or the pump by an offset in x or y or by a tilt in the crossing plane; the mirrors stay. A tilt out of the crossing plane is refused by `gabes.fwm_local_response.check_input`, and a half-plane mirror does not see a vertical offset of the pump. `compare()` runs OPD +1.0 and −1.04 GHz at 0.30, 0.40 and 0.50° with f_EOM and the two-photon detuning on every row, and refuses a point with its reason.

At the SABES defaults (600 mW, 107 °C, f_EOM 3027.7 MHz, TPD +8 MHz) the pump share per mirror is about 6 × 10⁻⁶, 2 × 10⁻⁸ and below 10⁻¹⁰ at +1.0 GHz for 0.30, 0.40 and 0.50°, and 1.5 × 10⁻², 1.2 × 10⁻³ and 7 × 10⁻⁵ at −1.04 GHz: the defocused pump of the red side needs the larger angle. A seed moved by 50 µm or 0.2 mrad changes no pump share (weak seed) and collection by less than 0.2 %; a pump moved by 50 µm or 0.2 mrad changes the share on the near mirror by +1 to +5 dB. The 0.50° point at +1.0 GHz meets no bound, because its share is too small to resolve. At −1.04 GHz these defaults give no gain (probe 0.15–0.17); the red operating point is not part of this item.

The exit PBS reflects the pump. `detector_tail` multiplies the share by the pump transmission of the PBS model of `sabes.devices` (1/3001 unless one is given) and the transmissions behind the D-mirror, and sets the tail beside `DetectionSettings.pump_leakage_dbm`, which is unchanged and stays the default: diffuse scatter is not calculated. It also gives the PBS transmission at which the tail alone would equal the fixed value. Criterion 3 of `sabes-negative-opd-beam-separation`, the comparison with measured profiles, stays open.
