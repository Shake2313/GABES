# GABES — Generic Atomic Bloch Equation Solver

Ensemble optical-Bloch-equation solver for warm-vapor / cold-atom spectroscopy,
with a **scheme-driven** Streamlit front-end: pick a physics scheme in the
top bar and it declares its own controls and plots. Started as a single 85Rb D1
double-Λ four-wave-mixing model (now one scheme among several).

## Development principle

[Theory volumes and review standard](docs/theory/README.md) · [Scheme and alias register](docs/theory/volumes.json)

GABES develops the many calculations of atomic optics in one integrated system,
so that the code stays consistent across them. It aims to describe physical
phenomena precisely by composing shared mathematical operations. Absorption and
saturated absorption, Λ coherence, Rydberg electrometry, Hanle/EIA/NMOR,
polarization self-rotation and four-wave mixing are schemes of one engine.

Each piece of physics or numerics has one implementation. A scheme declares only
what is specific to it: its levels, fields, controls and observables. A fix or a
better method then lands once and reaches every scheme.

Start a new model by deriving the calculation with the [existing operations](docs/common_math_engine.md).
Specify the state, inputs, boundaries, units, integration measure and
observables. For example, a polarization self-rotation spectrum and a
periodically driven atom use different generators. Both can obtain the
response at selected output ports by solving the same matrix equation
`Y A = C`, where `A` describes the dynamics at the chosen frequency and
`C` selects the measured quantities. The model determines the frequency
convention, the constraints and the noise sources.

Reuse atomic data from `species`, shared level and dissipator builders, the
solvers in `core`, Doppler averages and readout helpers. Add an operation only
when the existing ones cannot express the calculation with the required
accuracy. Check transformations on the stated subspace, and compare reduced
models with independent calculations of the measured quantities.

Refactors keep results unchanged. Choosing between duplicated values, conventions
or measures changes results, so each choice is a separate user decision recorded
in `docs/checklist.json`. Working rules: [AGENTS.md → Unified engine](AGENTS.md#unified-engine-development-principle).

## Seeded FWM gain and experimental calibration

The default **Uncalibrated gain model** is **Zeeman24 (B=0, crossed linear)**:
24 levels, a uniform pump and infinitesimal weak fields. It supplies the
displayed gains and the gains of the effective Jasperse noise. With empirical
gain calibration enabled, the selected calibration still supplies both. The
lumped double-Λ model stays selectable, and saved settings without a gain model
replay with it. Retirement is planned. At the Sim 2025 condition Zeeman24 gives
18.2 / 17.4 for plane waves and 14.04 / 13.31 for the whole beams in SABES
(measured 13.9 / 13.6). It does not reproduce the gains of Kim et al.

Choose **DEFAULTS → 2026-10-13 experiment**. **Sim Gold Reference** restores
the simulation reference settings. **Save as default** names the current settings:
save in this browser or download a local JSON file; **Import** restores a JSON file.
Browser defaults are stored per site and can disappear when browser data is cleared.
The gain toggle corrects peak position, width and both arm gains using the 23
measured points. It continues the current model outside the measured interval
and after changing operating conditions; extrapolation is labelled.
Both probe and conjugate gain curves are shown with calibration on or off.
The 10/13 lab profile (v3) retains its lumped-model calibration with corrected
per-manifold dipoles and the untruncated Ultra Maxwell solution at each arm's
fitted detunings. All 23
measured detector ratios per arm trained the correction. The operating-point
report distinguishes directly solved training rows from native-grid interpolation.
The v1/v2 profiles are retired. Older saved lab selections migrate to v3.
The fit has no held-out gain or noise spectrum.
The [FWM literature database](references/fwm_experiments/README.md) records the
published operating conditions and their sources.
For the new multi-paper model, enable **Empirical gain calibration**, then select
**Gain calibration model → Multi-paper literature (experimental)**. It uses a
shared generation-strength correction at the same detuning for both arms.
Nested validation across nine papers and five lab/apparatus groups reduced the
geometric factor error from 7.27 to 3.51, but the training-only constant baseline
scored 2.20: independent predictive accuracy is **not established**. The UI and
JSON export retain this status and identify condition extrapolation.
[Data, frozen protocol and held-out predictions](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_literature_calibration_20261023/README.md).
**Multi-paper χ propagation (experimental)** instead corrects the complex
susceptibility couplings and diagonals before segmented optical propagation.
Lab-group validation gives a factor error of 3.21 versus 2.20 for the constant
baseline; red-detuned gain remains unresolved. Its experimental status, κ/d
scales and extrapolation scope are shown in the readout and JSON.
[Mechanism diagnosis, implementation and grouped validation](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_chi_calibration_20261023/README.md).
**Multi-paper pump/Stark + χ (experimental)** adds an effective pump Hamiltonian
self-energy and recomputes the atomic response before susceptibility correction
and propagation. Repeated lab-group validation gives a factor error of 1.99
versus 2.20 for the constant baseline; the held-out Allen power-peak error falls
from 23.56 to 1.39 MHz. The red-detuned Kim group still fails the per-group gate,
so overall predictive validation remains incomplete. Original atomic and noise
results are retained separately.
[Pump/Stark diagnosis, source-supported targets and validation](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_stark_calibration_20261023/README.md).
**Multi-paper Zeeman pump + χ (experimental)** is a separate diagnostic model
with 24 actual sublevels, polarization-dependent optical pumping and the pump's
consistent refractive phase. It does **not** resolve the red-detuned Kim gains:
held-out predictions are 0.890 / 0.972 / 0.699 versus 5.6 / 3.8 / 1.9.
Grouped prediction error is 5.74 versus the constant baseline's 2.20, so this
mode is not a validated improvement over the previous Stark model.
[Zeeman diagnosis, preserved failures and validation](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_zeeman_calibration_20261030/README.md).
The legacy lumped spectrum uses the untruncated **Exact Maxwell** velocity
average. Zeeman24 uses its resolved collinear velocity quadrature.
**Experimental Jasperse** computes noise with distributed vacuum loss in both arms
and an explicit common cell-loss assumption. Older saved settings load with these models.
These practical approximations are separate from Grand Challenge acceptance.
[Implementation, calibration and validation](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/fwm_experiment_2026_10_22/README.md).

## FWM squeezing defaults from Kim & Marino (2018)

In **FWM → Squeezing → DEFAULTS**, choose **Kim & Marino 2018 — singly resonant probe**
or **Kim & Marino 2018 — singly resonant conjugate**. Both generate twin beams in a
12 mm ⁸⁵Rb D1 cell at 89 °C. The selected beam is resonant with ⁸⁷Rb D1.

| Resonant beam and ⁸⁷Rb transition | Pump Δ from ⁸⁵Rb F=2→F′=3 | Measured probe output / probe input | Measured intensity-difference noise at 750 kHz | After electronic-noise subtraction |
|---|---:|---:|---:|---:|
| Probe, F=2→F′=2 | −1.04858 GHz | 5.6 | −5.4 dB | −6.3 dB |
| Conjugate, F=1→F′=1 | −1.13258 GHz | 3.8 | −5.0 dB | −6.2 dB |

The paper references the pump to F′=2 (−687 and −771 MHz). Its pump–probe
spacing gives lab TPD = +16 MHz in the paper and in the focused view. The solver uses internal δ = −16 MHz.
The 1 W pump and the seed cross at 0.45°, with 1/e² radii of 950 and 300 µm.
The paper gives no seed power, so both presets assume an 8 µW shot-noise-limited seed.
They use the midpoint of the 98–99% exit-window transmission and 96% optical
transmission after the window. With 95% photodiode QE the detection efficiency
is 89.832%. The uncalibrated Jasperse readout includes optical losses and has
no analysis-frequency or detector-electronics response.
[Kim & Marino, §2.1 and Figs. 3–4](https://doi.org/10.1364/OE.26.033366)
· [Kim, doctoral dissertation](https://shareok.org/items/78a450bd-1efd-4c60-83a5-b621db6dc9c2)
· [GABES literature record](references/fwm_experiments/papers/kim_2018_oe.json).

## Schemes (current)

| Cluster | Scheme | Output |
|---|---|---|
| A — Absorption | **OD / SAS** | probe absorption with a counter-propagating pump. Pump off → Doppler-broadened OD (validated ⁸⁵Rb D1 hyperfine scale); pump on → Doppler-free Lamb dips + crossovers with **hyperfine optical pumping**. A 0–100 µW finite-probe control adds transition-resolved two-level saturation/power broadening plus self-consistent Gaussian transverse/longitudinal propagation, with 0 µW preserving the exact weak-probe result. Natural/pure-isotope Rb D2 is software-reference matched to frozen outputs from the retired AutoOD-Rb calculator at its baseline conditions; Rb D1 and Cs D1/D2 are clearly labelled generalized qualitative estimates. An Advanced paraffin-cell switch adds ground-hyperfine population memory between velocity-randomized beam passages without adding a coating-throughput loss. In the weak-probe branch, a **Dispersion** view carries the Kramers-Kronig partner of the same complex line profile (refractive index, single-pass phase), and the cold-spot and beam-path (Doppler-width) temperatures can be released from each other; the beam-path density is then the ideal gas at the cold-spot vapor pressure, n_sat(T_cold)·T_cold/T_path. Under **Fit OD Data**, a three-channel oscilloscope CSV can be gated and assigned to OD, SAS and trigger by waveform. The measured OD trace can then be aligned and fitted to the pump-free model. ⁸⁵Rb / ⁸⁷Rb / ¹³³Cs · D1/D2 or natural Rb |
| A | **Lambda coherence (EIT / AT / CPT)** | one 3-level Lambda engine with regime-driven defaults, physical MHz/kHz controls, Rb/Cs D-line media, EIT transparency, AT splitting, and CPT dark resonance |
| A | **Rydberg-EIT electrometry** | 85Rb cascade EIT / microwave AT spectrum for the 5S-5P-40D ladder and 37 GHz 40D-39F RF leg; first-order finite-IF weak-SIG response, AT→field calibration, balanced-detector PSN/RIN/electronics budget, temperature/cold-spot sweep, and conditional absolute sensitivity |
| C — Magneto-optics | **Hanle / EIA / NMOR** | two distinct effects vs B: the **Hanle** effect (zero-field transmission dip/peak, EIA variant) from ground-state coherence, and **magneto-optical rotation** (MOR/NMOR, polarization-plane rotation) — both over the Zeeman manifold |
| C | **Polarization squeezing (PSR)** | Rb85/Rb87 D1/D2 atomic self-rotation slope with conditional Gaussian polarization noise; phase and optical-detuning scans, distributed absorption, detector loss and explicit assumed atomic excess noise. [Model and applicability](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/psr/README.md) |
| D — Wave mixing | **FWM** | seeded 85Rb D1 double-Λ gains, optional 10/13 experimental peak/width/gain calibration, and effective Jasperse two-arm noise; generic SFWM biphoton source estimates (`g²_SI(τ)`, CAR, rates, phase matching, velocity-class waveform) |

Optional reference calculations are documented in the [User's Guide](docs/Userguide/GABES_User_Guide_v2.html).
OD/SAS has a segmented weak-probe cell model for graded conditions and pump
depletion. Uniform pump-off OD supports physical CSV fitting after explicit
frequency and transmission calibration. Λ offers a joint Maxwell reference
for angled beams. OD/SAS, Λ and Magneto expose a [measured Ne optical
reference](docs/optical_collisions.md). Magneto also offers a [quenching
finite cylinder relaxation estimate](docs/buffer_cell_relaxation.md).
All seeded FWM tiers use the selected source coordinates for focused
intensity-difference and quadrature readouts with raw or laboratory-calibrated gains. The finite-seed angular
Doppler extra view evaluates the minus branch over a bounded scan. Both are
numerical reference modes with separate experimental applicability.

Run `python -m gabes_lab.tools.current_scheme_examples` for reproducible
headless OD, CPT and Rydberg examples with input and source provenance.
The opt-in [single-beam self-action workflow](docs/beam_self_action.md) tests
Rb87 D1 nonlinear diffraction and extends the same full OBE to arbitrary Rb85/Rb87 mixtures on D1/D2 with explicit optical-frequency references. In SABES, choose
**Beam profiler → Rb single-beam** for explicit cell propagation, convergence
checks, free-space camera profiles and field export; **Gaussian optics** retains
the existing instrument readout. For a point in or behind the cell it adds the
[calculated light](docs/sabes_beam/design.md) of pump, probe and conjugate with a
bound on the calculation error.

Roadmap (parking lot): group-index / slow-light readout (OD/SAS now returns the
dispersive refractive index, but no group quantity), Raman gain, higher-order
wave mixing, Bell-Bloom magnetometry, Na D-lines (SAS species data); time-domain
(STIRAP, Ramsey) and two-time correlations (Mollow, g²(τ)) would need new engine layers.

## Layout

- `gabes/` — the package:
  - `constants.py` — physical constants + 85Rb D1 line data + `rabi_freq`.
  - `core.py` — physics-agnostic engine: super-operators (−i[H,·] and the one
    D[L] dissipator), Liouvillian, general
    finite-order Floquet continued fractions plus an independent dense-block
    reference, the single-mode steady-state solver, projected trace-zero
    Liouvillian response and pole-residue checks, and 2×2 matrix exp.
  - `doppler.py` — Maxwell velocity grids, Δ_eff axis, one-dimensional Doppler
    average, and the opt-in two-dimensional non-collinear Raman-Doppler reference
    quadrature.
  - `affine_doppler.py` — `AffineScan`, the exact Maxwell average of a Λ/Rydberg
    scan whose Liouvillian is base + s·A + kv·S_v (pole form with a per-row guard,
    with direct Maxwell integration for rejected rows). The fallback checks the
    complex response on successively finer grids, including the actual phasor
    at finite IF. It requires two consecutive relative changes within 1e-8
    and withholds the readout if it reaches 351,811 classes without convergence.
  - `atoms.py` — `AtomModel` (level scheme as data; `with_reset` adds the
    transit/thermal reset γ(ρ_th·Trρ − ρ)) + factories
    (`two_level`, `lambda3`, `sas_atom`, `double_lambda_rb85`).
  - `angular.py` — hand-rolled (Racah) Clebsch-Gordan and Wigner 3j/6j; a
    stdlib-only leaf shared by `species`, `zeeman` and the multilevel builders.
  - `hyperfine.py` — 85Rb D1 view of `species` for the AutoOD-validated full-D1
    OD: line table (4 transitions + shifts), exact C_F², ground populations p_F,
    self-broadening Γ(N) on the legacy `constants.GAMMA`, and the pure-85Rb CRC
    density.
  - `zeeman.py` — `zeeman_manifold(F_g, F_e)` builder (σ±/π couplings,
    CG-branched decay) for the magneto-optics schemes.
  - `species.py` — alkali D-line data (⁸⁵Rb/⁸⁷Rb/¹³³Cs hyperfine A/B constants,
    line-centre frequencies, masses, linewidths, abundances, g_J/g_I; Steck),
    line strengths, Casimir hyperfine energies, Landé g_F, and the single source of the vapor
    pressure, densities (CRC; legacy Steck × abundance) and self-broadening β
    (Weller on Rb D1 and Kondo on D2 in the default uniform OD/SAS set
    `d20_ntotal`). Each Rb isotope absorbs in proportion to its abundance, and
    both see the same total Rb perturber density. Recorded `d20_d2sb` models
    and the segmented-cell replay use the isotope-density convention;
    plus the SAS hyperfine-manifold builder `build_manifold(iso, line)`
    (CG-branched decay + transit-time relaxation) and the Zeeman-resolved
    `level_structure(isotope, line)` (signed dipoles C_q, Σ_q C_q†C_q = I) that
    `magneto_multilevel` builds on.
  - Other shared modules: `beam.py` (beam power to intensity, field and Rabi
    frequency, wave-vector geometry), `pole_doppler.py` (exact velocity-class
    reduction by poles and residues), `lineshape.py` (line-width extractors),
    `report.py` (readout tables), `collisions.py` (D-line pressure and density
    coefficients) and `kernels.py` (optional Numba solve kernels).
  - `observables.py` — gain, squeezing, legacy twin-beam coincidence, calibrated biphoton statistics, absorption / OD / dispersion.
  - `plot_style.py` — the shared figure palette plus `apply_gabes_plot_style`,
    which pins its own font stack on every figure it styles. Figure text carries
    isotope superscripts, Greek letters and units (⁸⁵Rb, Γ, µ, °C), and a single
    import can change matplotlib's global font for a whole process (the AutoOD
    GUI under `references/` sets a Korean family at import), which would drop
    those glyphs. Pinning per figure keeps rendering independent of that.
  - `experimental_csv.py` — strict A/B oscilloscope CSV import, robust denoising,
    explicitly relative extrema normalization or evidence-backed absolute
    transmission calibration, acquisition-order sweep diagnostics, and manual
    x-axis transforms.
  - `detection.py` — photodetection shared by every scheme: photon energy and
    flux, photodiode responsivity ηeλ/(hc), Schottky 2eI and optical 2ħωP shot
    noise, the balanced-detector budget (shot, common-mode RIN, electronics), and the
    operations of a real detector: arm response, common-mode rejection, amplifier
    transfer and noise, compression.
  - `etalon.py` — Fabry–Perot etalons: fields and powers (unequal mirrors, loss),
    exact widths, materials with temperature and tilt tuning, figure error and
    tilted beams by exact averages, and four named rules for stages in a row.
  - `electro_optic.py` — electro-optic modulators: complex line amplitudes of one or
    two tones, of two arms and of a second polarisation, and the RF drive calibrated
    by the first-order maximum, the carrier null or a carrier ratio.
  - `beam_transport.py`, `beam_accuracy.py`, `beam_medium.py`, `fwm_local_response.py` —
    one beam as chief ray, Gaussian frame and, where atoms distorted it, a field: any
    lens train in one step, accuracy chosen by an error estimate, and the passage through
    the cell for a pump alone or for pump, probe and conjugate at a weak seed.
  - `rydberg_electrometry.py` — finite-IF Liouvillian response, explicit RF
    dipole/peak-RMS conventions, and absolute field ASD; re-exports the
    `detection` detector model.
  - `vapor_cell.py` — heated-cell layer shared by every scheme: heater/sensor/
    effective/cold-spot temperature states and the heater-to-vapor calibration,
    the cold-spot-limited density n_sat(T_cold)·T_cold/T_path, axial
    temperature/density profiles, and the segmented Beer–Lambert integral.
  - `rydberg_experiment.py` — effective atom number, SAM uncertainty, and
    temperature/density dephasing fits; re-exports the `vapor_cell` layer.
  - `rydberg_experimental_csv.py` — unit-aware EIT/RF/PSD trace import with
    duplicate handling and SHA-256 provenance.
  - `probe_saturation.py` — alkali D-line finite-probe saturation, power broadening,
    and Gaussian radial/longitudinal propagation helpers ported from the tested
    Rb-D2 AutoOD reference; D1/Cs callers carry a generalized-model qualifier.
  - `schemes/` — experiment plugins: `base.py` (`Scheme`/`ParamSpec`/`Preset`/`ExtraView`),
    `absorption.py` (Lambda EIT/AT/CPT + the unregistered `ODScheme` validation
    primitive), `rydberg.py` (Rydberg-EIT electrometry), `sas.py`
    (the merged **Absorption OD/SAS** scheme on `species.py`),
    `magneto.py` (Hanle/EIA/NMOR),
    `fwm/` (seeded, biphoton, phase, readout and scheme modules), `__init__.py` (registry).
- `streamlit_app.py` — generic UI. Renders only the selected scheme's
  `param_schema()`; caches the heavy solve on `recompute` knobs only (so
  navigate-only knobs like the FWM two-photon detuning update instantly).
- `gabes_ui/` — UI package: design tokens, controls, plot components, assets
  (`gabes_ui/assets/`) and the SABES screen (`gabes_ui/sabes/`, opened with
  `?app=sabes`). Package map, rules and status: `gabes-ui-design` skill (`gabes_ui/DESIGN.md` points to it).
- `sabes/` — SABES apparatus model: beamline, instruments, detection and the
  optical-table layout geometry. `etalon_stage.py` holds the optional physical
  etalons, `eom_stage.py` the modulator and `amplifier_stage.py` the tapered amplifier.
  `etalon_scan.py`, `eom_scan.py` and `amplifier_scan.py` fit measurements of them, and
  `ase_budget.py` follows the broad light of the amplifier. `beam_route.py` finds the
  foci and carries a beam behind the cell, and `beam_picture.py` joins the source chain
  to the calculation in the cell. `balanced_detector.py` holds the
  detector with its gain table, noise and limits, and `bpd_calibration.py` turns bench
  traces into its tables.
- Retired legacy entry points and artifacts live under `archive/` in
  GABES-archive since the split, not in main: the early `AutoOD/` calculator, the
  `fwm_obe.py` compatibility shim and its generated
  `fwm_double_lambda_gain_squeezing.png`.
  The standalone AutoOD desktop app lives in a sibling `AutoOD/` project and
  runs the OD path from a pinned GABES engine revision. The historical
  `references/AutoOD-Rb/` calculator was moved to `AutoOD/legacy/AutoOD-Rb/`.
- `tests/` — regression + physics validation; `baseline_focused.npz` is an
  intentional compatibility snapshot documented by `baseline_focused_manifest.json`.
- `gabes_lab/` — development package. `blocks/` holds helpers without physics:
  `paths` (repository root), `provenance` (hashes, git state, portable paths),
  `io` (UTF-8 JSON), `figures`, `snapshot` (before/after comparison for
  refactors that must keep results), `runner` (run folders under `runs/` with a
  `run.json` record) and `publish_to_archive` (copies a finished result into a
  GABES-archive working copy with a provenance manifest). `pipelines/` holds
  reusable analyses that call `gabes`:
  `rydberg_cell_heating` (config-driven temperature sweep, clean CSV overlays,
  provenance manifest, figures, XeLaTeX report inputs) and the `squeezing`
  scanners, which write to `runs/squeezing/<scan>/`; `tools/` holds `ui_audit`,
  the PSR benchmarks and repository maintenance (`split_boundary`,
  `migration_manifest`). Run a module from the repository root with
  `python -m gabes_lab.<area>.<module>`. Package map, block usage and rules:
  [`gabes_lab/README.md`](gabes_lab/README.md).
- `requirements.txt` — Streamlit, NumPy, SciPy, matplotlib and runtime helpers.
- `references/` — Sim et al. 2025 paper PDF + Steck Rb85 data + OE stabilization paper. The Rydberg-EIT scheme cites arXiv:2606.04354 for its 85Rb reference defaults; the Biphoton defaults cite the Cs biphoton-temporal-waveform paper and the 87Rb telecom biphoton source paper from the app's Reference panel.
- `references/rydberg_experiments/` — [Rydberg-EIT electrometry literature database](references/rydberg_experiments/README.md), using the FWM/PSR evidence structure. Ju et al. (2026) is the temporary Gold reference for experimental geometry and conditions, designated by the user on 2026-11-03.
- `references/etalon_optics/` — [etalon optics evidence database](references/etalon_optics/README.md): vendor documents and calculator readings, papers and material data behind the SABES seed filter, with [long-term notes](references/etalon_optics/NOTES.md).
- `references/eom_modulators/` — [electro-optic modulator evidence database](references/eom_modulators/README.md): vendor documents, papers, RF sources and material data behind the SABES seed modulator, with [long-term notes](references/eom_modulators/NOTES.md).
- `references/tapered_amplifiers/` — [tapered-amplifier evidence database](references/tapered_amplifiers/README.md): measured devices, vendor documents, amplifier noise and four-wave-mixing setups pumped by a tapered amplifier, with [long-term notes](references/tapered_amplifiers/NOTES.md).
- `references/balanced_detectors/` — [balanced-detector evidence database](references/balanced_detectors/README.md): vendor documents, amplifier and photodiode papers and the detection of twin beams behind the SABES balanced detector, with [long-term notes](references/balanced_detectors/NOTES.md).
- `references/beam_transport/` — [beam-transport evidence database](references/beam_transport/README.md): Gaussian and field propagation, nonlinear lenses, transverse effects in hot-vapour four-wave mixing and error estimates, with [long-term notes](references/beam_transport/NOTES.md).

## Run

```
streamlit run streamlit_app.py
```

Direct scheme links use registry names, for example `?scheme=fwm` or `?scheme=sas`.
Changing the Scheme selection updates this URL parameter.

**Trap**: `python streamlit_app.py` does NOT work (no server, prints "run it with
streamlit run"). The supported application entry point is the Streamlit command
above. Root-level `fwm_obe` CLI/import compatibility is retired; its shim is kept
under `archive/` for historical reference only.

### File watching for development

The standard command above starts GABES with source file watching off. Restart
the server after updating the code. To watch for edits during development,
enable file watching for that session from the repository root.

```
streamlit run streamlit_app.py --server.fileWatcherType=auto
```

### Experimental CSV comparison (OD / SAS)

Under the OD/SAS readout, choose **Fit OD Data → Open CSV...**. The full spectrum
and both zoom plots stay on screen. While a file is open, the theory uses zero
pump power and the pump controls disappear. **Close CSV** restores the simulation
pump power, waist and depletion settings. Open a measured CSV or a Standard or
Origin comparison export. A named
transmission column takes precedence over reference intensity. General files
can be up to 10 MiB and self-describing comparison exports up to 16 MiB.

For a three-channel scope CSV, the workspace identifies the trigger, SAS and
transmitted probe from the waveforms and extracts the central part of the gate.
**OD Channel...** shows the available scope traces. If the assignment is
ambiguous, choose the transmitted probe there. A manual choice uses the full
recording. Acquisition indices preserve individual readings when timestamps
repeat. A row with detector readings and a missing timestamp keeps its index
unused, so later samples retain their original indices. The detector voltage
remains relative until calibrated.

**Fast fitting** uses line shape to place the measurement on the current theory
curve. For comparable placements it prefers the one nearest the current
alignment. If no feature matches, it frames the span and reports the fallback.
Ordinary CSVs start with an arbitrary X axis and relative signal. A comparison
export retains its declared units and calibration. **Automatic noise correction**
and **Invert X-axis** act on the display. **Back to initial** restores the
initial alignment for the open file.

- **Precise fitting** opens a dialog. **Fast fitting** in the dialog seeds the
  fit from the selected samples. Select the measured region in the preview on
  the left. On the right, choose the transition and ground-state group and
  enter each free condition’s starting value and ± tolerance. Beam diameter
  means twice the 1/e² intensity radius. Move the X/Y scale and shift sliders
  or type the exact values beside them. **Apply alignment** transfers the
  manual adjustment to the workspace. **Close** discards unapplied edits.
  The profile fit estimates the frequency scale and shift jointly with the
  chosen conditions. The sample selection stays fixed as the frequency axis moves.
  For relative signals the fit also estimates detector gain and offset.
  For calibrated transmission the measured Y values stay fixed.
  **Preview profile fit** shows the result before **Apply profile fit** updates
  the alignment and selected conditions. A shape fit to detector voltage
  gives model-dependent estimates. An independent transmission calibration is
  required to report measured optical depth.
- **Pump-off OD transit** follows the current cell model. For a supported uniform,
  uncoated, buffer-free Rb cell, the Gaussian model uses the probe's 1/e² intensity
  radius and kinetic temperature to compute a replacement rate per isotope. The
  same rate enters the population reset and optical coherence decay. **AutoOD beam
  transit** selects the desktop's Gaussian model for Rb oscilloscope data. The
  fixed-transit OD model is legacy. Recorded comparisons can still replay it by
  model ID. Its backend support is expected to be removed in a future revision.
  The comparison CSV records the applied rates and beam conditions. With pure ⁸⁵Rb D1 and the pump off, **Beam-crossing history**
  follows initially thermal atoms through the probe and predicts the collected transmitted
  power. It assumes linear polarization, zero magnetic field and a Gaussian transverse
  profile at each position along the cell. **Fast** reuses absorption cross sections
  computed with the full reference trajectory solver. It evaluates the Maxwell average
  and cell propagation at the entered temperature, power and frequencies. Within the
  validated range it interpolates the cross sections between 0.5 °C temperature
  knots. Outside it the app runs the reference and records the reason in the model details. Turning the pump on switches the pumped spectrum and its
  0 mW comparison curve to the configured SAS transit relaxation rate. Returning
  the pump to 0 mW restores the selected OD transit model.
  See [transit models and validation](docs/transit_time.md).
- **Fit physical OD parameters** uses an independently calibrated frequency
  scale and absolute transmission. Select an acquisition branch to fit.
  The bounded fit reports residuals and identifiability, and transfers
  selected conditions only when applied. D2 probe power is offered on the Rb
  rate model at fixed beam radius (0–100 µW). A custom Rb mixture can release
  its ⁸⁵Rb fraction on either D line.

Select a frequency in the spectrum to compare the theory sample with the nearest
measured point. The detail view shows measured optical depth for absolute
transmission. Noise correction, plots and comparison exports use the same
measurement gaps. Rounded coordinates that switch to a coarser regular spacing
stay connected. **Prepare comparison CSV** and **Download comparison CSV** save
the original acquisition rows alongside the aligned display values, theory
grid and calibration metadata.

Reopening a GABES comparison CSV uses its recorded pump-off theory model with
the current conditions. **Close CSV** restores the
active model selection. The fit result's model ID is separate. Plain
measurement CSVs and AutoOD 0.2.2 comparison files keep the active selection.
AutoOD source builds using GABES `41bee30` or later can reopen both worksheet
formats with the original measurements and recorded detector calibration.
A desktop export can exceed the web comparison upload limit of 16 MiB.

GABES comparison exports record the origin of `detuning_GHz` in
`axis_reference` and the evaluator's origin in `contract_reference` (⁸⁵Rb for
rubidium, ¹³³Cs for cesium). Add `display_reference_offset_hz` once to the
display detuning in Hz to obtain the contract detuning. Older GABES exports
stored the display origin as `frequency_reference`. An independently declared
`experiment_frequency_reference` applies to the original measurement samples.

Choose **Rb isotope composition → Custom** to set the ⁸⁵Rb fraction from 0 to 1;
the ⁸⁷Rb fraction is complementary. Natural composition stays at 72.17/27.83%.
Mixtures use a fixed ⁸⁵Rb frequency centroid even when the dominant isotope
changes. The existing pure-isotope menu retains its own isotope centroid.

The OD/SAS workspace shows the full transmission spectrum and zoomed
transmission and optical depth at the selected frequency window. The dimensionless quantities
are `A10 = -log10(T)` and `tau = -ln(T) = ln(10)*A10`. The compatibility API
`observables.optical_density()` retains its original base-10 value. For finite
probe power, both logs describe the effective collected transmission. JSON and
each plotted CSV identify the convention and unit explicitly.
CSV comparison is on Transmission. Comparison and
export controls rerun only their plot section, reuse the cached theory, and
export the same aligned data shown on the graph with correction provenance.

In seeded FWM, edit **Temperature (°C)** beside **Atom** under **Conditions**.
Changing the temperature recalculates the vapor density, Doppler width and spectrum.
**Two-photon Detuning** uses lab TPD. Type `−8 MHz` or enter the equivalent
optical spacing as `f_EOM=3027.732439 MHz`. The Detunings group shows the
spacing. The plain slider fallback accepts lab TPD only.
Dragging the control or the plot cursor previews gain and noise on the cached
curves. Release commits the selected point and updates the readout and exports.
The preview interpolates the linear Jasperse NF before taking its dB log.

**Squeezing view → Quadrature phase scan** holds the selected two-photon detuning
fixed and rotates both homodyne local-oscillator phases together from 0 to 180°.
Quadrature A measures the equal-weight probe-minus-conjugate collective mode;
B is its orthogonal quadrature, shifted by 90°. Their noise traces exchange
minima/maxima around the 0 dB shot-noise reference. Gain is shown as the current
operating-point value and does not change with detection phase. The dB curves
are periodic, not exact sine waves; their crossing need not lie at 0 dB.

This view uses an effective Jasperse covariance with both distributed vacuum-loss
reservoirs, the current amplitude RIN, and **shot-noise seed phase** with no input
amplitude–phase correlation. Phase zero is the real-coupling model reference,
not a measured apparatus phase. It is a static approximation, not a microscopic
or finite-RF noise prediction. Gain calibration remains active under its existing
scope and does not calibrate phase noise. JSON exports retain the covariance, phase
convention, operating-point gains and assumptions. Plotted CSVs use degrees.

### Hanle / EIA / NMOR readouts

Magneto-optics uses the **Budker-based multihyperfine model throughout**.
The initial view is a magnetic-field scan. **Scan axis** changes between
**Magnetic field** and **Optical detuning** while retaining the same isotope,
line, intensity, cell, relaxation and polarization conditions.
The sidebar **Defaults** menu contains two built-in configurations (**Hanle** and
**NMOR**): selecting one loads the magnetic-field scan, cell, relaxation and
polarization controls together. In the registered app, **Magnetic field** scans
display polarization rotation while **Optical detuning** scans display
transmission; in this scheme, EIT/EIA/LCA describe Hanle-configuration features
determined by the polarization, cell and relaxation controls.
Both presets use the same atomic model and are available in Defaults only.
All registered Hanle/EIA/NMOR aliases use this same engine. The historical
single-pair solver remains an unregistered numerical reference.

The model includes all ground/excited hyperfine magnetic-sublevel dipole
channels, open hyperfine pumping and coherent light shifts, with optical
excitation eliminated in the weak-excitation approximation. Coated cells
share a dark reservoir between velocity classes. Exit, return, isotropic
population reset and pure dephasing are independent rates in s⁻¹. The
buffer/transit option uses a single-region effective ground reset; optical
pressure broadening and diffusion are not included in that approximation.

`B_physical = B_command + B_zero_offset`. The magnetic scan reports the
rotation or transmission at the declared physical bias. Optical scans show
local magnetic responsivity, transmission and photon-limited field ASD.
Detuning zero is the selected ground-F component's **line-strength centroid**;
all hyperfine manifolds are still included. This reference need not equal
the absorption-profile center used in the paper.

Magnetic slopes come from differentiating the coupled steady-state equations,
including the dark-reservoir response. The graph therefore does not omit
points because two finite-difference steps disagree. A true zero response has
unbounded equivalent field noise; invalid samples are explicitly marked.
Velocity quadrature and optical-grid convergence remain separate checks.

Rotation sensitivity uses an ideal balanced polarimeter. Transmission uses a
fixed noiseless incident-power reference and its corresponding photocurrent
noise. Both use the same local atomic state and detected photon budget:
`P_in = I π(d/2)²`, `σ_T = sqrt(2 hν ENBW T / (η P_in))`, and
`σ_θ = sqrt(hν ENBW / (2 η P_in T))` rad. Field ASD is signal-noise ASD divided
by the local magnetic response in SI units. Small-field SNR uses the declared
RMS field and ENBW; a separate ±1 pT excursion check qualifies finite-amplitude
linearity without hiding the analytic sensitivity curve. Larger declared
signals have SNR withheld. Detector controls reuse the atomic result.

**Show shot noise** overlays a reproducible simulated reference on magnetic
scans. The effective collected beam defaults to 3 mm, detection efficiency
to 0.8 and one-sided ENBW to 1 Hz; these are assumed settings. Rotation is
supported for linear input; elliptical/circular input retains transmission
and its magnetic response. JSON/CSV preserve the common model, conditions,
frequency reference, derivative method, curves and validation statuses.

These are conditional photon-noise predictions. Full optical saturation,
self-consistent longitudinal propagation, optical Zeeman shifts/linear Faraday
background, and technical/electronic/atomic noise require further validation.
The UI identifies high optical depth and excitation outside the conservative
weak-coupling range. The paper's sensitivity and optimum detuning are not
calibration inputs.
[References, implementation scope and checks](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/magneto_budker_20261030/README.md).

### Rydberg finite-IF electrometry and cell heating

The Rydberg scheme separates heater setpoint, effective vapor temperature, and
cold-spot temperature; the cold spot fixes vapor pressure while the effective
temperature controls motion and temperature-dependent dephasing. In the AT view,
GABES solves the first-order weak-SIG response around the LO-dressed steady state
at the declared IF, then refers balanced-detector PSN, RIN, and electronics noise
back to RF field through an explicit 40D–39F dipole and peak/RMS convention.
Displayed absolute sensitivities are conditional predictions: the literature
11.2/12.5 nV/cm/√Hz values are not injected as anchors.

Advanced **Effective opacity participation (assumed)** exposes the legacy `0.001` optical
scaling factor. It multiplies the atomic susceptibility once in transmission
and finite-IF propagation, separately from atomic line strength and the
atom-number participation control. It remains **UNCALIBRATED**. Temperature
and probe-power panels carry **PREDICTED** status and lower/nominal/upper opacity
scenarios. Their default ±50% range is an assumed sensitivity check, not a
measured uncertainty or confidence interval; each scenario retains its own
predicted optimum. The analysis workflow exports the same provenance and scope.

The advanced SAM controls convert source power/gain/loss/distance to field with a
standard-uncertainty budget and flag a failed `2D²/λ` far-field criterion. The
batch workflow additionally supports axial `T(z),n(z)`, segmented Beer–Lambert,
effective atom number, and unit-aware EIT/RF/PSD CSV overlays:

```powershell
python -m gabes_lab.pipelines.rydberg_cell_heating.workflow --config gabes_lab/pipelines/rydberg_cell_heating/example_config.json
```

Full time-domain LO+SIG/lock-in processing, full Zeeman/polarization, spatial
horn/standing-wave RF fields, and three-photon imaging remain deliberately
deferred.

## Tests

```
python -m pytest -q tests/test_regression.py      # FWM matches the versioned compatibility baseline
python -m pytest -q tests/test_absorption.py      # OD width, full-D1 AutoOD scale + line ratio, Lambda AT/EIT/CPT
python -m pytest -q tests/test_rydberg_eit.py     # 85Rb Rydberg-EIT reference defaults, linewidth, RF AT split
python -m pytest -q tests/test_rydberg_electrometry.py # finite-IF response and detector/noise conventions
python -m pytest -q tests/test_detection.py # shared photodetection: photon count, 2eI = R^2 2hbar omega P, Planck split pin
python -m pytest -q tests/test_etalon.py # etalon optics against docs/sabes_etalon/design.md C01-C26
python -m pytest -q tests/test_electro_optic.py # modulator optics against docs/sabes_eom/design.md
python -m pytest -q tests/test_optical_amplifier.py # amplifier laws and ASE against docs/sabes_ta/design.md
python -m pytest -q tests/test_sabes_etalon.py # physical etalon route against the default one
python -m pytest -q tests/test_sabes_eom.py tests/test_sabes_eom_drive_noise.py # physical modulator route against the default one, drive noise
python -m pytest -q tests/test_sabes_amplifier.py tests/test_sabes_amplifier_noise.py # physical amplifier route against the default one, noise
python -m pytest -q tests/test_beam_transport.py tests/test_beam_accuracy.py tests/test_beam_medium.py # beam as ray, Gaussian and field, error estimates, docs/sabes_beam/design.md
python -m pytest -q tests/test_fwm_local_response.py tests/test_beam_model_check.py # pump, probe and conjugate through the cell at a weak seed
python -m pytest -q tests/test_sabes_beam_route.py tests/test_sabes_beam_snapshot.py tests/test_sabes_beam_profiler_ui.py tests/test_sabes_beam_export.py # foci, unchanged defaults, calculated light on the page and in the export
python -m pytest -q tests/test_detection_bpd.py tests/test_sabes_bpd.py tests/test_sabes_bpd_limits.py tests/test_sabes_bpd_calibration.py tests/test_sabes_bpd_published.py # balanced detector against docs/sabes_bpd/design.md
python -m pytest -q tests/test_sabes_bpd_snapshot.py tests/test_sabes_bpd_callers.py tests/test_sabes_bpd_ui.py # unchanged defaults, callers and the Detection tab
python -m pytest -q tests/test_sabes_etalon_ui.py tests/test_sabes_eom_ui.py tests/test_sabes_amplifier_ui.py tests/test_sabes_etalon_scan.py tests/test_sabes_eom_scan.py tests/test_sabes_amplifier_scan.py # sections of the page, fits of measurements
python -m pytest -q tests/test_rydberg_experiment.py # thermal/axial/SAM/dephasing experiment helpers
python -m pytest -q tests/test_vapor_cell.py # shared cell layer: cold-spot pressure, Rydberg density pin
python -m pytest -q tests/test_rydberg_experimental_csv.py # unit-aware EIT/RF/PSD import
python -m pytest -q tests/test_rydberg_cell_heating_workflow.py # report workflow
python -m pytest -q tests/test_sas.py             # 6j↔CF2, HF splittings, no-pump→OD (7/5), hyperfine-pumping crossovers, internal Generic compatibility
python -m pytest -q tests/test_probe_saturation.py # alkali D-line finite probe, Gaussian propagation, tiered AutoOD anchors
python -m pytest -q tests/test_experimental_csv.py # A/B parsing, correction, ReferenceOD, manual alignment

python -m pytest -q tests/test_magneto.py         # CG values, Hanle dip, EIA peak, NMOR zero-crossing
python -m pytest -q tests/test_coincidence.py     # twin-beam photon-pair statistics
python -m pytest -q tests/test_fwm_generic.py     # generic SFWM topology + biphoton detector model
python -m pytest -q tests/test_fwm_floquet.py     # N_F=1,2,3 direct/kernel parity + full-scan gate
python -m pytest -q tests/test_fwm_pump_response.py # pump-only frame, trace-zero Nambu response + poles
python -m pytest -q tests/test_fwm_angular_doppler.py # 2-D Maxwell geometry + grid/cutoff convergence
python -m pytest -q tests/test_schemes_render.py  # every registered scheme computes + renders
```
Run the whole suite with `python -m pytest -q`. `pytest.ini` puts the repository
root on the import path, so test files do not edit `sys.path` and are run through
pytest rather than as scripts.

Microscopic FWM research code lives in `gabes/quantum/` and `gabes/fwm_quantum/`.
Its Grand Challenge research — independent references, campaigns, audits, the
research log and the master design — lives in the private research archive
[`GABES-archive`](https://github.com/Shake2313/GABES-archive), which pins this engine
and runs the GC test suite. Archive paths cited in this repository resolve there at
tag `pre-split-2026-11-09`.

## Scientific documents

Each current publication is self-contained; earlier editions are archives.
The current editions are in [`docs/papers/`](docs/papers/README.md).

| Document | Purpose |
|---|---|
| [Squeezing report](docs/papers/squeezing_report_v8.pdf) | Simulation–experiment agreement, parameter/frontier exploration, uncertainty and applicability |
| [Analytic reconstruction](docs/papers/squeezing_analytic_reconstruction_v5.pdf) | Definitions, derivations, physical assumptions and theoretical precision |
| [Unified physics atlas · Quotient structure](docs/papers/gabes_quotient_structure_v5.7.html) | Interactive map of scheme dependencies, local cycles and information quotients with the FWM reference |

[Publication policy](https://github.com/Shake2313/GABES-archive/blob/main/docs/grand_challenge/publication_policy.md) requires content
preservation and keeps development/version records in Grand Challenge, including
after its completion. [Current source and artifact paths](https://github.com/Shake2313/GABES-archive/blob/main/docs/grand_challenge/current_publications.json).

## Adding a scheme

Subclass `gabes.schemes.base.Scheme` — declare `param_schema()`, `compute(params)`,
`observables(raw, params)` (and optionally `presets`, `info`, `extra_views`) — then
add an instance to the list in `gabes/schemes/__init__.py`. No UI edits: the
sidebar controls and the plots follow `param_schema()` and the observables dict.

## FWM conventions (must-know, not obvious from numbers)

### Seeded squeezing (mean-field indicator)

- Levels: g₁=F=2, g₂=F=3, e₂=F'=2, e₃=F'=3.
- One-photon detuning Δ: ω_pump = ω(F=2→F'=3) + Δ.
- On the red seed branch, **lab TPD = f_EOM − ν_HF = −δ**. All three
  frequencies are in cycles per second. For ⁸⁵Rb, ν_HF = 3035.732439 MHz.
  The net optical spacing f_EOM = |ν_pump − ν_seed| includes all AOM passes
  or the chosen EOM sideband order. Keep the branch separately.
- The focused plot, phase operating point and Zeeman map use lab TPD.
  The wide plot keeps both branches on the probe axis relative to
  **F=2→F′=3**. Internally ν_seed = ν_pump − ν_HF + δ on the red branch.
- In Python use `scheme.with_frequency(params, f_eom_mhz=3034.0)` or
  `scheme.with_frequency(params, lab_tpd_mhz=-8.0)` to replace a preset point.
  Read `view["seeded_frequency"]` for the spacing, lab TPD, internal δ and branch.
  The legacy `params["tpd"]`, gain-point and peak `two_photon_detuning_mhz`,
  and historical V6 `TPD_MHz` columns store internal δ. Sim Gold therefore
  still stores +8 MHz and displays −8 MHz. Biphoton controls are independent.
- Seed power and small-signal gains refer to the atomic-medium entrance/exit,
  after/before the cell windows. Comparing with pump-on/pump-off output ratios
  requires the atomic pump-off transmission and output throughputs; total-cell
  transmission alone cannot identify them. Unknown reference conversion is
  reported as unavailable. Historical empirical fixtures retain their own
  measured-ratio convention.
- Absorbing probe gains remain below one. Optical carriers use the F=2→F'=3
  origin relative to the fine-structure centroid; atomic detuning is unchanged.
- One seeded model (decision 2026-12-08): 64-segment propagation with dynamic
  pump depletion and the Gaussian overlap profile. The frozen-pump fixed-k path
  (`legacy_mean_field_fixture`, `phase_detail`) and the post-hoc Manley–Rowe cap
  are retired; `pump_depletion_cap` is reported as a diagnostic bound only.
  Dated results from those paths stay in `GABES-archive`.
  [Independent light-shift and gain-plane review](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/grand_challenge/mean_gain_2026_10_15/README.md).
- Phase mismatch = vacuum geometry `2k_p−(k_s+k_c)cosθ` **plus the pump index
  `k_p Re χ_pump`** (decision 2026-12-08). χ_pump is the Maxwell average of the
  same pump state as the weak χ. Probe and conjugate Re χ stay in the diagonal
  Maxwell terms, never in Δk. At the Sim Gold point the pump term is about
  −1.9×10³ m⁻¹ against +247 m⁻¹ geometric. Records fitted before the decision
  replay with `vacuum_phase_mismatch_fixture=True`.
- Beam waists = **1/e² radius** (paper convention), not diameter. They are sidebar
  knobs (`pump_waist_um`, `probe_waist_um`) whose defaults are the paper geometry
  530 / 330 µm; `W_PUMP` / `W_PROBE` remain as those defaults. The pump waist sets
  the pump Rabi through I=2P/πw² **and** the Gaussian crossing overlap; the seed
  waist is nearly inert (its own Rabi is weak and the overlap is already ≈1), so it
  matters mainly for the downstream divergence λ/πw₀, which this scheme does not model.
- **Seed classical noise a** is the one-sided input classical RIN [Hz⁻¹]. The
  disabled **Seed shot noise b** slider directly below it shows the calculated
  shot RIN `b = 2ℏω_seed/P_seed` in the same units. The input Fano factor is
  `1+a/b`; the corresponding optical power PSDs are `a P_seed²` and
  `2ℏω_seed P_seed` [W²/Hz]. An integrated variance also needs measurement
  bandwidth. Constant N and the old gain-proportional coefficient are retired.
- The linear intensity-difference noise factor follows Jasperse:
  `NF = Var(N_probe−N_conjugate)/mean(N_probe+N_conjugate)`. **Squeezing
  [dB]** is `10 log₁₀(NF)`; SQL is 0 dB. Input a and downstream efficiencies
  update the readout without repeating the atomic scan.
- **After-cell optical efficiency** and **Detector quantum efficiency** are the
  adjustable loss controls. Disabled total-efficiency sliders show
  `η_probe = η_in cell,probe × η_after cell × η_QE` and the corresponding
  conjugate product at the selected detuning. QRT separates positive absorption
  from emission in the finite-seed dressed atomic state; cell absorption
  transmission is `exp(−α_abs L)`, whereas net diagonal transmission uses
  `α_abs−α_em` and can exceed one. Emission is retained separately. Cell
  absorption is already included in the propagated gains, and the NF comes
  from the effective Jasperse inverse fitted to those gains; the QRT reservoirs
  do not drive the NF. These total products are therefore not applied to NF
  again. Zero detected power has no NF.
- **Effective inverse.** Two output gains do not identify the medium. The NF
  fits one uniform real medium to them under the stated closure (Advanced:
  **Jasperse common cell loss**, remaining loss on one arm). Its transmissions
  `Ta`, `Tb` are closure parameters. They differ from the pumped-cell net
  transmission (mixing off, can exceed one when the arm has net gain) and from
  the ordered QRT absorption transmission. The table and the export record the
  NF source: model ID, gain source and plane, coordinates, detection plane
  (after-cell transmission × QE, applied once per arm), assumptions, and a
  reason code when the NF is unavailable (outside the gain axis, withheld gain
  input, no bright output).

### Retired affine gain replay

Public main has retired the historical fitted cross-coupling and affine
output-gain replay. Older file and browser settings with inactive replay flags
still load. Import drops the inactive flags and keeps the other settings.
A request that sets both `legacy_gain_calibration_fixture=True` and
`gain_closure_enabled=True` raises `ValueError` in the API. Settings import
displays the same retirement notice. Replay remains available at the
[GABES-archive tag `pre-split-2026-11-09`](https://github.com/Shake2313/GABES-archive/tree/pre-split-2026-11-09).
The development method, data and labelled fixtures remain in
[the historical development log](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/analysis/fwm_gain_hotfix/DEVLOG.md).

With **2026-10-13 lab (corrected atomic model)** selected, the **Empirical gain calibration** toggle applies a frozen frequency shift/width
and armwise gain correction to the current model. It remains active outside
3022–3044 MHz and after changing temperature, powers, detuning or geometry;
the readout identifies extrapolation and changed conditions. The corrected
quantity is the measured pump-on / pump-off detector-reference ratio.
The **DEFAULTS → 2026-10-13 experiment** preset enables this path.
The old bounded measured-data interpolation remains a separate Advanced reference.
The [fit pipeline](gabes_lab/pipelines/fwm_lab_gain_refit.py) generates the
[active coefficients](gabes/data/fwm_lab_gain_refit_v3.json).
See the [measured-reference review](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/grand_challenge/gain_calibration_2026_10_16/README.md)
and [Jasperse equation, noise and efficiency review](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/grand_challenge/jasperse_2026_10_16/README.md).

### Generic SFWM / biphoton mode

- Mode selector: **Squeezing** selects the 85Rb
  double-Λ model; **Biphoton** switches to the generic SFWM source
  estimate.
- Topologies are shown as **⁸⁷Rb telecom cascade**, **¹³³Cs cascade**, and
  **Generic diamond SFWM**. Their stored API keys remain
  `cascade_rb87_telecom`, `cascade_cs_btw`, and `diamond_generic`.
- Biphoton Conditions include temperature, pump power, coupling power scale,
  pump detuning, two-photon detuning, collection geometry, filter bandwidth,
  and coincidence window. The coupling scale is relative to the reference
  power. At 4× power, the coupling Rabi frequency doubles. Detector calibration,
  Diamond wavelengths, source-model comparison, and numerics live under Advanced.
- **Generic diamond SFWM** uses three carrier wavelengths. The idler follows
  `1/λ_idler = 1/λ_pump + 1/λ_coupling − 1/λ_signal` with a positive right-hand side. The drive
  detunings enter separately. Energy conservation does not guarantee vector
  phase matching. New settings use a missing or null `diamond_idler_nm`.
  A number in an old file or API call fixes the idler for reproducibility.
  **Calculate idler from energy conservation** releases that override in the
  active settings. The exported `view.biphoton_readout` includes the actual
  `idler_wavelength_nm`, `idler_wavelength_source` and `idler_angle_deg`.
- Biphoton readout: `g²_SI(τ)`, intrinsic source FWHM, timing-response-broadened
  detected FWHM, pair-rate estimate, singles, true and accidental coincidences,
  CAR, heralding estimates, and an assumed thermal-arm Cauchy-Schwarz comparison.
  That comparison assumes both unmodelled auto-correlations equal two; it is
  not an established nonclassicality test. The legacy `fwhm_ns` API key is
  retained as an alias for the detected width.
  True coincidences and CAR integrate a symmetric full-width gate `[-W/2, W/2]`
  against the normalized source delay density and full Gaussian timing response.
  `all_time_coincidence_cps` retains the ungated rate; histogram `g²_SI(τ)` is
  independent of that gate width. Normalization uses the supplied finite source
  delay domain; the filter is a scalar throughput estimate without waveform reshaping.
- The waveform is a coherent sum over Doppler velocity classes. Biphoton v3 phase
  matching uses calibrated longitudinal Δk plus absolute transverse Δk, with a
  strict vector `sinc²(|Δk| L / 2)` collection weight.
- Reference anchors: the 87Rb telecom source is calibrated to order
  `g²_SI≈44`, OD≈112, and source pair-rate scale≈38,000 cps/mW before filter
  and detector losses. The 300 MHz filter setting is an input, not a source-bandwidth validation;
  the Cs BTW preset exposes the wavelength-dependent temporal-width change
  reported for the 852-917 nm and 852-795 nm cascade channels.
- **Source model** (`biphoton_model`, under Advanced):
  - **Reduced model** calculates the Doppler-averaged waveform, including the
    Ω_c² Autler-Townes term, velocity-class coherent sum, natural-linewidth decay,
    and vector phase matching. Its Rb/Cs pair-rate scale remains reference-anchored;
    Generic diamond uses an assumed template coefficient without a paper anchor.
  - **Reference model** reproduces the stored reference calibration for comparison.
- **Reduced-model limits:** absolute ns-widths and the Cs channel ratio are
  **approximate**; the
  wavelength ordering emerges, while exact per-source widths still need the
  deferred Rabi/dephasing calibration. At the default telecom point the modeled
  source FWHM is about 0.17 ns; the 0.55 ns net signal-idler timing response
  broadens the detected FWHM to about 0.50 ns, which is the quantity compared
  with the measured 0.56(4) ns. That agreement is not an independent validation.
  Each output carries its own origin and numerical scope in the JSON export.
  Velocity refinement checks FWHM stability only; it does not certify the entire
  waveform, bandwidth, detector counts, or independent experimental agreement.
  A failed check withholds affected numeric heroes. Seeded-FWM validation does
  not validate spontaneous-source rate, waveform or correlation statistics.
  The Rb/Cs absolute pair rate stays **reference-anchored** and currently
  scales with pump power, the square root of the coupling power scale, vector
  phase matching, and the square root of the density ratio. OD/cell length do
  not directly scale the rate. The model compares the phase-slope delay of the
  longitudinal transfer at zero sideband detuning with the coupling Rabi
  period to label the regime. The same transfer is used for optional waveform
  reshaping (`biphoton_od_reshaping`), which is **off by default** because the
  lumped Du/Chen model overestimates broadening at high OD. Full quantum-Langevin
  noise is still future work
  (`docs/checklist.json`).

## Traps

The four-level ⁸⁵Rb D1 model averages each optical line's summed strength over
the `2F+1` magnetic sublevels in its ground manifold. Both the light drive and
the polarization use this per-atom dipole. The trace-one density matrix then
supplies the actual pumped population of that manifold. Spontaneous branching
uses the radiative line strengths. With the residual set to unity the zero-pump,
weak-probe limit recovers the passive OD of each manifold. Density uses the
pure-85Rb CRC fit (`hyperfine.number_density`), consistent with that path. The
remaining seeded coupling is internally factorized (and hidden from the GABES UI) as
`reference residual × additional mode-overlap penalty × additional polarization
penalty × additional Zeeman-participation penalty`. The backward-compatible
reference residual defaults to `1.0` (no fit). The inherited `0.74` fit was
retired on 2026-12-08 because it predated the normalization, Maxwell-sign,
mismatch-sign, and transit-reset corrections. The three lab-facing penalties
also default to `1.0`; no unsupported numerical split of the residual is implied.
They represent one-sided extra coupling loss relative to the inherited setup,
not independently predicted overlap, Stokes purity, or population fractions.
The finite-reference-field atomic solve defaults to `N_F=3` and compares every
reported complex susceptibility/transfer coefficient, gain, wrapped phase, and
probe-gain optimum with `N_F=2` across the full displayed scan. A failed check is
returned as `UNCONVERGED`; trace/positivity alone never certifies truncation.
The pump-only reference solves a static pump state and evaluates the infinitesimal
2×2 Nambu response on the trace-zero subspace at an independent analysis
frequency. Both one-dimensional Raman branches use the signed pump–probe beat
and agree with the static-pump reference. Production uses finite-seed Floquet
response. The optional two-dimensional Raman-Doppler reference supports the
(−) branch with independent `(v_z,v_x)` Maxwell velocities at fixed lab beat
and RF analysis frequency. At 121 °C and 0.32° it reproduces the analytic
  1.380 MHz Raman rms width and passes the documented grid/cutoff gates. Production
  remains one-dimensional, and neither reference supplies microscopic Langevin
  diffusion.
All three seeded tiers use segmented propagation. The full 24-level Zeeman
Floquet scan remains a separate diagnostic.

1. **FWM gain is exponentially sensitive at high density.** At paper optimum
   T=121 °C linear Maxwell-Bloch still over-amplifies. The unit reference
   residual and three unit-default lab factors multiply the physical coupling.
   Vary a lab factor when a corresponding effective-coupling measurement is available. `mode_overlap_penalty` is an
   additional unresolved transverse mode-matching penalty and is separate from
   the normalized axial crossing-angle profile. Segment-wise dynamic pump
   depletion limits runaway power but is not a self-consistent depleted
   three-field solve.
   Absolute gain is therefore marked unsupported, and the dB curve remains a
   mean-field Squeezing indicator because atomic Langevin diffusion is absent.
2. **FWM Raman branches are separate mode pairs, not one summed susceptibility.**
   The Sim et al. 85Rb operating point uses the standard red-detuned seed on the
   (−) Raman branch. The production finite-seed path computes `branch=-1` and
   `branch=+1` independently; do not add their χ matrices into one 2×2 propagation
   matrix. Both signed one-dimensional frames reproduce the static pump state.
   The two-dimensional Doppler reference covers `branch=-1`. The old branch-summed model created artificial high-gain extrema
   (for example near internal δ = +70 MHz, or lab TPD = −70 MHz on the red branch).
3. **Rb is very absorbing — absorption schemes use short cells.** ls=1.0 is the
   true cross-section, so on-resonance OD saturates in a cm-scale cell; the
   OD/EIT/AT/CPT defaults use mm-scale cells / moderate T to keep features visible.
4. **Twin-beam coincidences depend on the source and both channels.** Pass
   detected photon-number moments for arm-resolved correlations. The explicit
   ideal vacuum-input fixture gives n=G_s−1 and g²_sc=2+1/n for a lossless pair.
   The seeded gain calculation by itself supplies no atomic-noise covariance.
5. **OD is the pump-off limit of the Absorption (OD/SAS) scheme.** Pump power = 0
   → linear Doppler-broadened absorption; raising it burns the SAS sub-Doppler
   features on the *same* spectrum. For ⁸⁵Rb D1 the pump-off limit reproduces the
   normalization-corrected retired AutoOD calculator (GABES-archive `archive/AutoOD/`): the scale uses
   the CRC vapor-pressure density (Rb) and C_F²·|d|²/[2(2I+1)] normalization
   (`species.line_integrated_alpha`, `species.cf2`/`reduced_dipole_sq`). The old
   **single 2-level** OD model is kept as an internal validation primitive
   (`schemes.absorption.ODScheme`, *no longer registered*) that the Λ schemes
   reduce to and the analytic FWHM=Γ tests use. Probe power is exposed over
   0–100 µW in 0.1 µW steps and defaults to 0 µW, which preserves this weak-probe
   result exactly. A finite probe applies the supplied AutoOD-style model:
   I₀=2P/πw², line-specific I_sat=πhcΓ/3λ³, transition
   `s_t∝C_F²/C_F,max²`, Γ_eff√(1+s_t) power broadening, self-consistent
   `dI/dz=−α(I)I`, and full Gaussian power averaging. Natural Rb D2 and the
   pure-⁸⁵Rb/pure-⁸⁷Rb D2 endpoints are regression-matched to the supplied
   isotope-composition calculator for pump-off, unbuffered, tied-temperature,
   unit-line-strength conditions. The reference contains no trusted finite-power
   experimental CSV and therefore does not experimentally validate those results.
   Rb D1 and Cs D1/D2 use their own line frequency and natural linewidth in the
   same closed-two-level construction, but are labelled **generalized qualitative
   estimates**: D1 has no closed hyperfine cycling transition, mF/polarization and
   shared-population saturation are absent, and Cs omits self-broadening by default
   unless an explicit opt-in reference is selected.
   With the SAS pump on, its correction is applied to frozen pump-prepared profiles
   and is qualitative (no probe-induced hyperfine repumping or coherent joint
   pump/probe solve). If the separated correction would imply gain, its residual is
   reduced to a passive scale and the result is flagged passivity-limited.
   The beam waist is held constant and the detector collects the full output beam;
   diffraction, clipping and transverse atomic transport are omitted, so small-waist
   long-cell settings require a Rayleigh-range check. New elements remain hidden
   until their hyperfine, dipole, vapor-pressure, saturation, and collisional data
   have sourced provenance.
6. **Count thermal sublevel populations once.** `C_F²` sums magnetic
   sublevels, so the weak-probe absorption area is proportional to
   `C_F²/[2(2I+1)]`, with no extra ground-manifold `p_F`. The September 2026
   normalization correction changes the 85Rb upper/lower ground-manifold
   integrated absorption ratio from 49/25 to 7/5 (87Rb: 25/9 to 5/3).
   `line_strength` is the per-ground-atom absorption weight; multiplying it by
   `(2Fg+1)` and normalizing over ground states gives spontaneous-emission
   branching. The inherited effective pump Rabi uses the square root of this
   sublevel-summed strength and remains a lumped-manifold approximation.
   **Hyperfine pumping** transfers population between ground states and creates
   the crossover features. A transit-time relaxation `γ_t` replenishes the
   thermal ground populations; slower replenishment strengthens pumping.
   The Advanced **Paraffin-coated cell** checkbox replaces the immediate thermal
   reset with a two-ground-F reservoir: velocity is rethermalized between beam
   passages, while hyperfine population relaxes with the nominal `T1 = 25.1 ms`
   measured for one paraffin-coated ⁸⁷Rb cell at 300 K
   ([Bandi *et al.*, J. Appl. Phys. 111, 124906 (2012)](https://doi.org/10.1063/1.4729925)).
   The existing `γ_t` closes the MVP as both beam-exit and return cadence, so the
   coated result is semi-quantitative until cell/beam geometry and a cell-specific
   T1 are supplied. The switch changes atomic populations only: direct coating or
   window transmission remains exactly unity.
7. **OD/SAS carries two temperatures, tied by default.** `temp_c` is the
   *cold-spot* (vapor-pressure) temperature. The *Doppler-width* (beam-path)
   temperature sets both the thermal velocity distribution and, at the cold-spot
   vapor pressure, the ideal-gas density `n_sat(T_cold)·T_cold/T_path` (which
   enters the absorption scale and density-dependent self-broadening). It follows
   `temp_c` unless the Advanced tie is released (cold spot below the beam-path
   temperature). With
   the tie on — the default, and what a params dict predating the knob gets —
   every spectrum is bit-for-bit what it was before the split. Buffer-gas
   broadening here is pressure-only, and the transit rate is a separate knob;
   temperature-resolved collisional coefficients belong to
   `collisional-coefficient-provenance-and-pressure-shift` in the checklist.
8. **Weak-probe absorption and dispersion are two quadratures of one line profile.** Each
   hyperfine component contributes `χ_t = (A_t/k)·i/(π(Γ_eff/2 − iδ_t))`: the
   imaginary part is the unit-area profile that builds α (so α is unchanged),
   the real part is its Kramers-Kronig partner, and both are weighted by the
   *same* velocity-resolved population difference. Under pumping the Dispersion
   view is therefore the saturated medium's index, not a weak-probe curve
   pasted beside a saturated spectrum. Sign follows `observables.chi_phys`
   (α = k·Im χ), so n = 1 + Re χ/2 > 1 below resonance; `Peak phase shift`
   is a single-pass **phase** φ = k(n−1)L, not a group delay — no group-index
   readout is exposed (see the roadmap). At finite probe power, the spatially
   varying nonlinear susceptibility has no unique collected phase in the supplied
   reference, so the Dispersion view and phase metric are intentionally hidden.

## Speed (why the architecture)

- L₀(Δ_eff) = L₀_base − Δ_eff·S_v (only the excited diagonal shifts with velocity).
  → all velocities stacked, one batched `np.linalg.solve`.
- The reduced χ̄ table is rebuilt for each temperature because the collisional
  broadening and thermal transit-reset dissipator depend on T and density.
  Within one such table, Δ shifts the effective-detuning axis and T sets the
  Maxwell velocity weights.
- The seeded app evaluates the `N_F=3` response and checks it against `N_F=2`
  across the scan on every recompute. It caches the result for the two-photon
  detuning readout.
- The compiled Floquet grid checks the exact Hermiticity/adjoint identities
  before transforming to Hermitian operator coordinates. At every symmetric
  finite cutoff, `Q_-h = R_h.conj()` and the zero-harmonic Schur complement is
  real: only one harmonic chain and a real trace-one solve are needed. The
  general two-chain fallback and full adjacent-order audit remain available.
  See [the proof and performance validation](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/ultra_performance.md) before
  reintroducing a redundant negative-chain solve for numerical rigor.
- Seeded FWM in GABES and SABES uses the Fast setting by default. The focused
  scan uses sparse Schur products when Numba is available. At fixed δ the velocity enters
  only through `−Δ_eff·S_v`, so eliminating the shift-free coordinates makes each
  response an exact partial fraction in Δ_eff; the Maxwell sum is a cheap pole sum
  (`gabes/pole_doppler.py`), and the continuous Gaussian is a closed-form Faddeeva
  function. The focused and two-branch full scans evaluate the pole response at
  every displayed probe detuning and check each row against a direct solve. See
  `analysis/fwm_lite/DEVLOG.md`.
- The `gabes_lab/pipelines/squeezing` scanners use the same pole engine on their own velocity
  measures (`GABES_FWM_RESPONSE=maxwell_grid` restores the per-class grid).
- **Magneto** Doppler on in the registered multihyperfine scheme uses
  resonance-centered composite Gauss–Legendre quadrature (default `±6σ`).
  The exact untruncated pole-residue Maxwell average (`pole_doppler.ShiftInvertSystem`,
  guarded per B row against a direct solve; see `analysis/pole_reuse/DEVLOG.md`)
  applies to the unregistered `SinglePairMagnetoReference` solver.

## FWM future physics work

The seeded view uses **Experimental Jasperse**, a uniform effective
distributed mixing/loss model including vacuum injection into both arms.
It matches the displayed gain pair with a declared common cell-loss assumption
(Advanced: **Jasperse common cell loss**). Calibrated detector-reference gains
can be adopted as effective source gains; this is an experimental approximation.
When numerical limits prevent an exact gain match, the selected readout and table
identify the approximation and its residual. The original atomic solve is unchanged.

The retired **Passive L1** diagnostic used the endpoint canonical transfer and a
passive vacuum completion. Its low-level output remains available for comparisons.
The Jasperse readout assumes a bright seed with Fano factor `1+a/b`, conjugate
vacuum and equal downstream efficiencies. Experimentally validated microscopic
squeezing remains open. The separate QRT absorption/emission readout uses the
reduced, locally uniform four-level state and a truncated one-dimensional
Maxwell average; it does not yet propagate the full microscopic covariance.
[Jasperse verification and scope](https://github.com/Shake2313/GABES-archive/blob/pre-split-2026-11-09/docs/grand_challenge/jasperse_2026_10_16/README.md).

- Every seeded tier uses Option-A bare frequency-specific wavevectors,
  vacuum/geometric mismatch, 64-segment propagation, Gaussian overlap and
  approximate segment-wise pump-budget depletion.
- The separate pump-only reference includes a converged two-dimensional
  non-collinear Maxwell average. Promotion into the production scan and
  beam-divergence averaging remain open.
- The opt-in [three-carrier longitudinal reference](gabes/schemes/fwm/longitudinal.py)
  solves the finite-seed Floquet state of the pump, probe, and conjugate at
  each axial stage. The same fixed Gaussian profiles enter the atomic drives
  and the reciprocal Maxwell projection. The bare geometric mismatch enters
  once, with the accumulated material phases carried by the complex envelopes.
  The input residual scales all three Maxwell sources in this reference.
  Its use for the pump polarization is a model assumption.
  The photon budget records spontaneous emission and removal of excited atoms
  by transit reset. The ordered atomic source ledger uses the same jump channels
  and transverse profiles as the mean. Optical covariance and detector spectra
  require a field response calculation.

  ```bash
  python -m gabes_lab.pipelines.squeezing.compare_longitudinal_fwm kim-probe
  python -m gabes_lab.pipelines.squeezing.compare_longitudinal_fwm gold --point-audit --pump-controls
  ```

  The longitudinal refinement tests output powers and complex envelopes
  at fixed transverse, velocity, and Floquet settings. Vary
  `--transverse-order`, `--velocity-step`, and `--floquet-order` separately
  to assess those discretizations. The production scan still uses its
  existing reduced propagation model.
- The diagonal Maxwell drift carries mean-field attenuation. Microscopic
  distributed atomic covariance remains unavailable.
  Pump scatter is an optional phenomenological diagnostic. EOM configuration
  belongs to SABES, which passes seed, residual-carrier, and other-sideband powers
  into the internal audit ledger. Residual
  modes remain explicitly `unapplied/unsupported` in the reduced **atomic**
  response, but the SABES balanced-detector layer now applies their calculable
  unpaired shot noise and an explicit effective unwanted-mode RIN as a positive
  thermal-like (`I²·RIN`) penalty. That RIN is assumed until measured; the result
  is a sensitivity diagnostic, not a microscopic squeezing prediction or proof
  that EOM sidebands dominate the present apparatus.
- The 24-level 85Rb D1 Zeeman manifold is built for CG diagnostics and correction
  bookkeeping; the full Zeeman Floquet solve remains future work because the
  density matrix jumps from 4-level `M=16` to 24-level `M=576`.

## Sim et al. 85Rb experimental reference (not a reproduced prediction)

G. Sim, H. Kim, H. S. Moon, Sci. Rep. **15**, 7727 (2025). 85Rb squeezing-optimal:

| Δ | δ | T | pump | seed | detection η | → result |
|---|---|---|---|---|---|---|
| 0.9 GHz | −8 MHz | 121 °C | 600 mW | 8 µW | 86.94 % | gain ≈ 15, IDS −7.8 dB |

Geometry: cell L=12.5 mm, pump⊥probe. Pump/seed waist, crossing angle and detector
efficiency describe this apparatus point. GABES exposes total detection efficiency
η; SABES retains the optical-loss and detector-QE split. The historical
Fast/Balanced gain hotfix was anchored at this point. Replay it at the
[GABES-archive tag `pre-split-2026-11-09`](https://github.com/Shake2313/GABES-archive/tree/pre-split-2026-11-09).
Current production retains the uncalibrated reduced model as its baseline.
No tier predicts validated physical squeezing.

**Detection reference.** The 86.94 % value in this experimental table combines
the historical 92 % QE with 5.5 % post-cell loss. Current GABES exposes separate
after-cell optical efficiency and detector QE controls. Jasperse applies their
product to both arms after propagation through the cell.

## Deploy

- **Streamlit Community Cloud** (easiest), or Render/Railway/Fly/Cloud Run via Docker.
- Live app: https://gabes-app.streamlit.app (Streamlit Community Cloud, `Shake2313/GABES` `main`, `streamlit_app.py`, Python 3.14).
- The free tier has a weak CPU, so recomputes are slower than on a desktop. The
  bottleneck is CPU, not the host.
- Git remote: `github.com/Shake2313/GABES` (public). gh acct `Shake2313`.
  Repo name ≠ folder name. Research records and Grand Challenge evidence:
  `github.com/Shake2313/GABES-archive` (private), split from this repository on
  2026-11-11 (`docs/repo_restructure/README.md`).
