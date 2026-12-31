# SABES balanced-detector module

**User request · 2026-12-30 KST** — Design a balanced-detector (BPD) module for SABES by the same steps as the etalon, EOM, TA and beam modules: published sources, a design and DAG, review by the coordinator, agreement, then registration. Implementation waits for the user's decision.

## ⟦AI⟧ Design agreed with claude-coord, version 2.1

Base `origin/main 2bad02d`. Revised after two review rounds on 2026-12-30 (claude-coord memos 1805 and 1813); each point was recomputed or checked against its source before it was taken. Agreed by claude-coord after 2.1 and built the same day. No value, calibration or default is changed. What was built, what the work corrected here and the test of each constraint: section 12. Evidence: [balanced-detector reference database](../../references/balanced_detectors/README.md) and its [notes](../../references/balanced_detectors/NOTES.md). Patterns: [TA design](../sabes_ta/design.md), [beam design](../sabes_beam/design.md). The module starts at the light on the two photodiodes and ends at the voltage given to the analyser. Post-cell optics and the analyser keep their own modules.

### 1. What exists

| Item | Today | Verdict |
|---|---|---|
| `gabes/detection.py` | Responsivity, shot noise, the readout law S = 1 + 2u†Cu/I₀ + ε, `intensity_difference_weights`, `amplifier_noise_psd` (A + B f²), `delayed_arm_response`, `referenced_ratio`, a scalar balanced budget | **Keep and build on.** Every new operation lands here, beside the ones it composes with |
| `gabes/quantum/readout.py` `DetectorResponse` | Two transmissions (loss × QE), a complex current response per arm and frequency, a declared balance, an electronics PSD | **This is the output of the module.** Unchanged |
| FWM product path (`gabes/schemes/fwm/readout.py`, `gabes/fwm_experiment_noise.py`) | Unit response, zero electronics, η on both arms | Keep as the default of that path. The module offers a real detector as an option there |
| `sabes/detection.py` `readout()`, `power_for_clearance()` | Clearance from R × NEP, flat in frequency. R is the S3883 0.58 A/W | Keep the numbers. See D1 on the convention |
| `sabes/instruments/electrical.py` `Photodiode` and spectrum trace | R × NEP flat, one-pole 4 MHz power response on every term | Keep. The one-pole shape is a third convention, see D2 |
| `sabes/bridge.py` `sa_bench_reference` | Its own copy of R × NEP | One of four copies of the same product. Route all four through one function, numbers unchanged |
| `DetectionSettings.bpd_gain_v_per_a` = 1e5 | A knob owned by the BPD optic. **No calculation reads it**; `readout()` takes the calibration value `bpd_transimpedance_v_per_a` | Make the knob drive the gain table. At 1e5 the numbers stay |
| `gabes/spectrum_analyzer.py` RF and Monitor checks | Swing by gain, Monitor 18 868 V/A, difference-current limit | **Reuse** in the limit map |
| `sabes/beamstate.py` `clipping_transmission` | Gaussian power through a circular aperture with offset | **Reuse** for the spot on the 1.5 mm diode |
| `sabes/calibration_sim2025.json` | PDB450A data sheet values with "reference_only" applicability, S3883 1.5 mm and 0.58 A/W | Keep. Two notes are wrong or unsupported, see section 8 |

Nowhere in the code: the frequency response of the amplifier, any difference between the two arms other than a declared balance, the effect of the diode capacitance, a compression law, common-mode rejection as a function of frequency, a limit map against gain and power, or the inversion of bench traces.

### 2. One module, the route follows the inputs

The user's rule for the beam module applies here: one module, no selector. The route is chosen by what is known, and the result names it.

| Route label | Taken when | What it uses |
|---|---|---|
| `datasheet` | Only the gain setting and the diode are named | Gain table of the PDB450A (bandwidth, NEP, swing), flat or one-pole response as the caller uses today, equal arms |
| `declared` | Component values are given: capacitances, bias, op-amp noise and GBW, arm time constants, delays, compression | Second-order transfer and A + B f² from components, h_j(f), compression |
| `measured` | Bench traces are given: dark spectrum, one-arm sweeps, common-mode modulation | Tables from section 6, interpolated, nothing extrapolated outside their band |

Each quantity takes the most specific source available, so one result can mix routes (measured dark noise with a declared transfer). The record lists the route of each quantity. The screen shows one short label and no caveat text. Outside a measured band the result is "not available" rather than a value.

### 3. Core equations

**Planes.** Every power of this module is taken at the face of the photodiode window: P_j, the spot, the density, the Monitor and damage limits. Post-cell transmission belongs to the post-cell module and is applied there once; this module never multiplies it in again. The published 111 and 109 µW (Sim 2025) are used here as an example at that plane. The paper does not state the plane; it writes that the probe "is amplified to 111 µW" and the conjugate "is generated with a power of 109 µW".

**State per arm j ∈ {p, c} at analysis frequency f > 0.** Optical power P_j at the window, spot radius w_j and offset d_j on the diode.

    R_j = R_ext,j · τ_clip(w_j, d_j)                   τ_clip from sabes/beamstate.clipping_transmission, aperture 0.75 mm
    R_ext,j = 0.58 A/W (S3883 data sheet, external: contains window and chip reflection)
            or q_j (1 − ρ_j) e λ/(hc) only when an internal QE q_j is given
    η_j = R_j h c/(e λ),   I_j = R_j P_j                 DC current, also read by the Monitor

η_j is the detector part of `DetectorResponse.transmissions`; the caller multiplies its own post-cell transmission in once, as today. Every loss in η adds vacuum noise. ρ_j never enters next to a data-sheet responsivity, which already contains it.

**Arm response.** Each photodiode is a current source with its junction capacitance C_j to its bias rail and a series resistance R_s,j into the shared input node. The node is common, so only the series RC and the optical path differ between arms:

    h_j(f) = exp(2πi f τ_j) / (1 − 2πi f R_s,j C_j)          spectral sign as delayed_arm_response

h_j enters `DetectorResponse.current_response`. It adds no vacuum noise. A mismatch in h is an electronic weight; a mismatch in η is a loss. The two look alike on one trace and differ in squeezing (C07).

**Amplifier.** One transimpedance stage after the subtraction, after Masalov 2017 Eq. (1)–(5), with both diodes on its input node:

    Z(f) = R_F G(f),   G(f) = 1/(1 − f²/f*² − i p f/f*)
    f* = √(GBW/(2π R_F (C_in + C_F))),   p = (2π R_F C_F + 1/GBW) f*,   C_in = C_p + C_c + C_A
    A = i_A² + 4kT/R_F + e_A²/R_F²,   B = (2π (C_in + C_F) e_A)²                 input-referred, A²/Hz

Z is common to both arms. It cancels in every ratio to shot noise and sets the voltage, the swing and the clearance. A and B feed `amplifier_noise_psd` unchanged. Output voltage PSD of the difference:

    S_V(f) = |Z(f)|² [ S_i,light(f) + A + B f² ],   S_i,light = 2e (|h_p|² I_p + g²|h_c|² I_c) · S(f)

with S the readout law, g the declared balance (1 for the PDB450A, which has no electronic weight). A 50 Ω load halves the voltage as in the existing `current_psd_to_loaded_power_psd`.

**Compression.** A law I = R P (1 − ε(P)) with ε = (P/P_s)ⁿ gives

    DC loss ε,   RF loss r/R − 1 = −(n + 1) ε

so the RF response falls before the DC current shows it (C01). **Compression enters the limit map only, never h or η.** A DC loss means carriers are lost, so neither a factor in h (no vacuum) nor one η can carry it: the mean current falls by 1 − ε and the small signal by 1 − (n + 1) ε. A readout above the limit would need the form S = 1 − η + (η_s²/η) F for one arm, with η the mean efficiency, η_s = dI/dP in the same units, F the Fano factor of the light at the window, and η_s in the cross term between the arms as well. This module does not build that readout. A point whose declared compression exceeds the stated RF loss is flagged and its readout is "not available" (C22). Nothing usable is lost: at this gain the output swing comes first (C13). A bias sag that only slows collection without a DC loss is an RC effect and belongs to h_j through R_s,j C_j. Hamamatsu's P_sat = (V_Bi + V_R)/((R_S + R_L) S) with R_L ≈ 0 at the virtual ground gives hundreds of mW for 10–1000 Ω; at this gain the output swing comes first (C13).

**Common-mode rejection.** With a fractional power fluctuation δ common to both beams,

    i_cm(f) = δ (h_p I_p − g h_c I_c),   CMRR(f) = |h_p I_p| / |h_p I_p − g h_c I_c|   (one arm as the reference)

This is the manufacturer's definition: the 2019 edition of the PDB4xx manual (section 3.6, as read by claude-coord) takes the difference between the RF output of one path and the balanced output at the same frequency. Its path-length figure (40 dB at 1 MHz for about 480 mm) is the one-arm value: 0.01 rad, 477 mm. The sum-over-difference form of version 1 gives 6.0 dB more for the same mismatch and 954 mm for that figure. The residual laser noise and the loss of squeezing come from the same h and η, because a classical excess in the field covariance C passes through the same weights u = η w of the readout law. No second formula. The data-sheet CMRR (> 25 dB, typical > 30 dB) is a bound on the magnitude mismatch only (C05).

**Unequal arms.** Twin beams differ in power by the seed and by unequal path loss. Three things are kept apart:

1. Optical attenuation of one arm: lowers η_j, adds vacuum. Jasperse 2011 Eq. (5) is the exact case of the readout law (C06).
2. Electronic weight g or response mismatch |h_c| ≠ |h_p|: no vacuum. For ideal twin beams two optima differ (C08). The absolute difference variance is smallest at g = 2G/(2G − 1). The squeezing ratio S, referred to its own weighted shot noise as the screen shows it, is smallest at g = √(G/(G − 1)), with S = (√G − √(G − 1))². The PDB450A has no electronic weight (g = 1); a response mismatch acts as one.
3. The shot-noise reference. A coherent beam split 50:50 with the twin total gives exactly I₀ when |h_p| = |h_c|, for any power split of the twins. Otherwise I₀/ref = (|h_p|²I_p + |h_c|²I_c) / [(|h_p|² + |h_c|²)(I_p + I_c)/2] (C14). `referenced_ratio` takes this factor.

**Limits.** At gain G_T and arm currents I_p, I_c:

| Limit | Condition | Source |
|---|---|---|
| RF swing | \|I_p − I_c\| G_T + k σ_V < V_swing (4.6 V up to 1e6, 10 V at 1e7, high Z). The DC part does not apply to an AC-coupled version (D3) | manual p. 15 |
| Monitor | I_j × 18 868 V/A < 10 V, 0.91 mW per arm at 0.58 A/W | manual pp. 8, 15 |
| Damage | P_j < 20 mW | manual p. 5 |
| Density | peak intensity below the calibration value, unchanged | calibration |
| Compression | (n + 1) ε below a stated RF loss. Above it the readout is not available | declared |
| Clearance | shot over A + B f², at each f | above |
| Slew | 2π f V_peak < SR | dormant until an SR is known |

The map gives, for each gain, the window of total power between the clearance floor and the first limit, and names the limit met first (C15, C16).

### 4. Constraints the module must satisfy

Values from a prototype outside the repository and in [reference_values.json](../../references/balanced_detectors/reference_values.json). "Published" marks independent evidence. The rest checks the implementation. S3883 at 0.58 A/W (its 780 nm value, used at 795 nm), PDB450A data sheet, published Sim 2025 powers 111 and 109 µW.

| ID | Constraint | Domain | Numeric check |
|---|---|---|---|
| C01 | RF loss = (n + 1) × DC loss for ε = (P/P_s)ⁿ | small ε | n = 1: 0.0200 for 0.0100. One-pole law at P/P_s = 0.01: 0.01970 for 0.00990 |
| C02 | Amplifier current noise = NEP × the responsivity at which NEP is stated | data sheet | 3.3 pW/√Hz × 0.53 A/W = 1.749 pA/√Hz. Today's code: × 0.58 = 1.914 pA/√Hz, 0.78 dB higher (D1) |
| C03 | Clearance = 2e I_tot / (A + B f²) | f where B f² ≪ A (C21) | 10 dB at 165 µW total with 1.749, at 197 µW with 1.914. 220 µW: 11.26 and 10.48 dB. Low-frequency values only |
| C04 | Second-order transfer is the law of Masalov 2017. A stage tuned flat (Butterworth) turns into peaking when C_in → k C_in at fixed R_F, C_F | check of the law only, not this detector | k = 2: +1.25 dB at 2.0 MHz, −3 dB at 3.60 MHz. k = 4: +3.59 dB at 1.73 MHz, −3 dB at 2.83 MHz |
| C04b | Overdamped stage of the PDB450A at 1e5 V/A: dominant pole 4 MHz, second pole near 20 MHz (read off the 2019 manual's response plot by claude-coord). Doubling C_in gives no peak and moves −3 dB slightly up | this detector, 1e5 V/A | −3 dB 3.854 MHz. With C_in doubled: 3.91, 4.02, 4.13, 4.24 MHz for C_in/(C_in + C_F) = 0.1, 0.3, 0.5, 0.7, no peak in any case. The split is not published |
| C05 | CMRR of a magnitude mismatch δ_g, one arm as the reference: 1/δ_g | equal powers | 1 %: 40.00 dB. 5 %: 26.02 dB. 5.62 %: 25.0 dB, the data-sheet bound |
| C06 | Readout law with η_p ≠ η_c equals Jasperse 2011 Eq. (5) | published | 6 points, G 4 and 15, differences ≤ 3 × 10⁻¹⁵ |
| C07 | Response mismatch equals the same electronic weight. A QE change of the same current factor differs, in both directions | G = 15, η 0.9 | h_c = 1.05: 0.118186298669, identical to g = 1.05. Conjugate up 5 %: response 0.1182, QE 0.0964 (less loss is better). Down by 1/1.05: response 0.2057, QE 0.2235. Down 5 %: 0.2112, 0.2298 (the loss costs more). QE values equal Jasperse Eq. (5) |
| C08 | Two optimal weights of ideal twin beams | η = 1 | Variance: g = 2G/(2G − 1), 1.33333 at G = 2, 1.03448 at G = 15, variance G/(2G − 1) of the unit-weight value, S there 0.1765 and 0.01725. Squeezing ratio: g = √(G/(G − 1)), 1.41421 and 1.03510, S = (√G − √(G − 1))² = 0.17157 and 0.017247. Unit weight: 0.3333, 0.03448 |
| C09 | RC or delay mismatch τ, one arm as the reference: CMRR ≈ −20 log₁₀(2π f τ) | small | 1 ns: 44.04 dB at 1 MHz, 32.00 dB at 4 MHz. 0.1 ns: 64.04, 52.00 dB |
| C10 | Delay alone: 0.01 rad at 1 MHz is 47.7 cm of path, 40 dB one-arm CMRR | published | Hobbs 1997 Eq. (16) states 48 cm. The 2019 manual's figure gives about 480 mm for 40 dB (claude-coord); a published check for BD09 |
| C11 | Equal arms, any gain, any Z: ratio to shot noise unchanged | exact | identical floats with Z = 1 and the second-order Z |
| C12 | Electronic noise as loss: η_eq = (S − 1)/S | published | clearance 10 dB → 0.900, 15 dB → 0.968 |
| C13 | Swing before compression | 1e5 V/A | 46 µA difference, 79 µW of power difference. Hamamatsu P_sat with R_S 10–1000 Ω is far above |
| C14 | 50:50 coherent reference against I₀ | published powers | equal \|h\|: exact for 111/109 and 140/80 µW. \|h_c\|² = 0.95: +0.0010 dB at 111/109, +0.0303 dB at 140/80 |
| C15 | Power window per gain for 10 dB clearance and RF swing | published 111/109 µW | 1e5: 165 µW floor, 79 µW difference limit, DC output 0.116 V. 1e6: 18 µW, 7.9 µW, 1.16 V. 1e7: 30 µW, 1.7 µW, **11.6 V, above the 10 V swing** |
| C16 | Monitor limit independent of RF gain | 0.58 A/W | 0.914 mW per arm. Damage 20 mW |
| C17 | Today's callers unchanged by the module | defaults | SABES clearance, SA trace, bridge budget, `power_for_clearance`, FWM product detector: identical bits against a frozen snapshot (BD02) |
| C18 | Route label equals the source of each quantity | any | datasheet-only input returns `datasheet` for every quantity. A dark table switches only the electronics entry |
| C19 | Inversion of synthetic bench traces returns the parameters | section 6 | dark, four powers per arm with Monitor, common-mode modulation, swapped arms: \|Z h_j\|², R_j, \|h_p/h_c\|, \|Δφ\| within 1e−10 relative. Sign of Δφ is not returned |
| C20 | Nothing leaves the measured band | measured route | a request outside the table returns "not available" |
| C21 | The dark noise is not flat in the band: the data-sheet rms bounds B | 1e5 V/A | Flat A = (1.749 pA/√Hz)² gives 0.44 mV rms over a one-pole 4 MHz band and 0.40 mV over the 4/20 MHz stage; the manual states 1.0 mV rms (band not stated). If all of 1.0 mV is A + B f² through the 4/20 MHz stage, integrated from 0 to infinity, B ≤ 2.0 × 10⁻³⁷ A²/Hz³ (to 400 MHz: 2.1 × 10⁻³⁷; to 100 MHz: 2.4 × 10⁻³⁷; any narrower measurement band allows a larger B): B f² ≤ 0.065 A at 1 MHz, equal to A at 3.9 MHz for the infinite limit. The 2019 noise plot rises to a peak near 17 MHz (claude-coord, read off a plot). Clearance numbers hold below about 1 MHz |
| C22 | Compression only in the limit map: a point above the declared RF-loss limit is flagged and its readout is not available; below it h and η are unchanged | declared route | ε = (P/P_s)ⁿ with (n + 1)ε above the limit: flag set, readout absent. Below it: DetectorResponse identical to the uncompressed one |

### 5. What the numbers allow

**Gain.** At the published 220 µW total, taken at the window, only 1e5 and 1e6 V/A are usable. 1e4 and below need over 10 mW for 10 dB clearance. 1e6 has 0.3 MHz of bandwidth. 1e7 saturates its DC output with 2 µW of imbalance (C15).

**Noise convention.** The data-sheet NEP belongs to the stock diode and is a minimum. The amplifier noise is a property of the amplifier, so the low-frequency current noise is NEP × 0.53 A/W. Today's code multiplies by 0.58 and reports 0.78 dB less clearance (C02, C03). Neither is a measurement of this unit. Inside the band the dark noise rises: the data-sheet rms is more than twice the flat value (C21). Every clearance number below is a low-frequency number.

**The replaced diodes.** S3883 is 6 pF at 20 V reverse bias and more at lower bias. The PDB450A bias and the stock diode capacitance are not published. Masalov 2017 found effective capacitances about 2–3 times the data sheet. At 1e5 V/A the stage is overdamped, with its dominant pole set by R_F C_F. A larger input capacitance then does not make a peak and barely moves the −3 dB point (C04b). What it does change is the B f² term of the dark noise, by the square of the capacitance ratio. The ratio to shot noise stays the same as long as both arms see the same Z (C11). Clearance above about 1 MHz and the shape of the dark trace do not. Peaking is possible only in a stage tuned flat (C04), which this gain setting is not on the evidence of the manual's plot.

**Subtraction.** CMRR > 25 dB, one arm as the reference, means a magnitude mismatch below about 5.6 % (C05). An RC mismatch of 1 ns limits rejection to 32 dB at 4 MHz (C09). Both come from h, and the same h sets how much squeezing is lost (C07). A QE shortfall costs more than the same current shortfall in response, because it adds vacuum; a QE surplus of the same size is better than the response surplus, because less light is lost.

**Unequal arms.** The 50:50 reference is exact for equal responses whatever the twin powers. A 5 % response mismatch biases it by 0.001 dB at 111/109 µW and 0.03 dB at 140/80 µW (C14).

**No default changes without a measurement and a user decision (BD10).**

### 6. Which measurement separates what

| Trace | Fixes | Stays mixed |
|---|---|---|
| Dark, both inputs blocked, each gain | \|Z\|²(A + B f²), the output noise | Z and A, B separately |
| One arm, coherent light, ≥ 4 powers, Monitor voltage recorded | Slope \|Z h_j\|² 2e against I_j from the Monitor; intercept = dark. With the Monitor, h_j apart from q_j | Absolute q_j needs a power meter. Monitor gain is a data-sheet value |
| Same light on both arms, balanced | \|h_p\|²I_p + \|h_c\|²I_c, the 50:50 reference | Phase of h |
| Intensity modulation on both arms, then one blocked | CMRR(f), hence \|h_p I_p − h_c I_c\| and \|Δφ\| with the one-arm magnitudes | Sign of Δφ, delay against RC (both linear in f at small f) |
| Path delay changed by a known length | Delay part of Δφ | — |
| Arms swapped | Optical T_j against detector h_j, η_j | — |
| Power sweep of the twin beams (Sim 2025, McCormick 2008) | Slope ratio against the power-independent floor (electronics and pump scatter) | Electronics against pump scatter: separate with the dark trace |

Changing the photodiode bias is not possible from outside a PDB450A.

### 7. Interfaces

- **In** from post-cell optics (`sabes/detection.geometry`, beam module): P_j, w_j, d_j, T_j, pump leakage, EOM residual power. The module adds nothing upstream.
- **Out** to the analyser: `DetectorResponse` for the readout law, |Z(f)|² for voltage and dBm, the dark PSD, the limit map and the route record. The analyser keeps RBW, VBW, averaging and its own noise floor.
- **SA DAG.** SA02 is reused as is for backgrounds and the reference budget. SA02F (pending decision) is not touched. SA06 consumes this module's complex response and electronics. SA11 is not touched. SA12 can call the inversion of section 6 on real traces; its evidence stays external. SA13 is upstream optics and not touched.
- **Checklist.** `sabes-balanced-detection-and-sql-calibration` keeps its external block; BD06 gives it the inversion. `sabes-collected-mode-noise-and-filter-transfer` is upstream and left alone. `sabes-bpd-outputs-and-scope-2026-12-23` (done) supplies the swing and Monitor limits that BD05 reuses.
- **Files held by Codex for goal 1** are not touched: the module produces a `DetectorResponse`, which `gabes/fwm_zeeman_noise.py` already accepts.

### 8. Notes found on the way, not changed here

- `pd_responsivity_a_per_w` note: "matching the 90.47 percent quoted in the paper". The published text of Sim 2025 (PMC full text) names no detector, no photodiode and no QE. The FWM database records `detector_qe` as not reported. The value may come from another source; the wording should say which.
- `bpd_cw_saturation_w` is correctly marked as the 1e3 V/A case.
- The 4 W/cm² limit is in the 2019 manual (Attention on p. 5, note on p. 7, claude-coord). The text extraction of the 2014 edition did not show it. No change needed.
- The RF offset is ±15 mV in the 2019 manual and the current web table, ±3 mV in the 2014 edition.

### 9. Left out

Slew rate (no published op-amp), temperature dependence of responsivity (no source value), photodiode afterpulsing and diffusion tails (µs, below the band), reflections from the diode back into the beam path, pulsed operation, the analyser itself.

### 10. Decisions that stay with the user

| ID | Decision | Effect |
|---|---|---|
| D1 | Amplifier current noise: NEP × 0.53 (data-sheet basis) or keep × 0.58 | Default clearance +0.78 dB. Changes displayed values |
| D2 | One detector for all callers, or keep each caller's convention (unit response in the FWM path, flat in SABES, one-pole 4 MHz in the trace) | Display and FWM results. Only after a before/after table |
| D3 | Dark traces, one-arm sweeps and the PDB450A bias of the installed unit, whether it is the DC- or AC-coupled version, and whether such measurements may be public | Moves quantities from `datasheet` to `measured`. Lab numbers stay out of the repository unless the user says otherwise |
| D4 | Start of implementation, order and owner of BD07 (shared SABES files) | — |

### 11. Order of work

BD01 and BD02 have no predecessor. BD03 → BD04 → BD05 and BD06 → BD07 → BD08 and BD09 → BD11. BD10 is a dormant switch. See [dag.json](dag.json).

### 12. What was built

BD01–BD09 and BD11 are done. BD10 waits for bench traces of the installed unit and dated user decisions (D1–D3) and is not started. Every present number of SABES and of the FWM product path is the default as before.

| Part | Where |
|---|---|
| Arm response, common-mode rejection, 50:50 reference factor, second-order stage with its band integrals and noise coefficients, compression law, the one product of NEP and responsivity | `gabes/detection.py` |
| Gain table, diodes, routes, currents, clearance, `DetectorResponse`, limits and power windows | `sabes/balanced_detector.py` |
| Bench traces to tables, with the list of what stays mixed | `sabes/bpd_calibration.py` |
| SABES readout, power for a clearance, bench reference and trace on the same detector | `sabes/detection.py`, `sabes/bridge.py`, `sabes/instruments/electrical.py` |
| A given detector in place of the unit detector, argument `detector` | `gabes/schemes/fwm/readout.py`, `gabes/fwm_experiment_noise.py` |
| Balanced detector group of the Detection tab | `gabes_ui/sabes/balanced_detector.py` |

Corrected during the work:

- **C13 is about P_sat, not about a small loss.** The output swing comes before the saturation power of the diode. A declared limit of 1 % signal loss with n = 1 lies at P_sat/200 and can come first. The map compares both and names the earlier one.
- **A known path also fixes the sign.** Section 6 lists only the delay part of the phase. Two traces, without and with a known path, give the phase of the conjugate arm against the probe arm with its sign. A delay and an RC time stay mixed, because both are linear in f at small f.
- **A fifth copy.** The settings page formed NEP times responsivity on its own. All five copies are now one function.
- **`DetectorResponse` for a real detector.** The FWM ledger applied one efficiency to both arms. With a given detector it takes the efficiency of each arm. The noise figure of the light stays the quantum ratio, before the detector.

Points settled during the work:

- The gain switch of the settings drives the gain table. At the gain that the calibration describes, the row comes from the calibration, elsewhere from the data sheet. Changing the transimpedance in the calibration alone no longer moves the readout: the switch has to stand at that gain too.
- The bench sees only the product of the amplifier transfer and the arm response. The measured route keeps the product. The probe arm carries the transfer and has the response 1.
- A quantity that no source gives at a frequency is NaN in a spectrum, and `detector_response` raises `NotAvailable`.
- The power window holds the ratio of the two powers fixed. For the published 111 and 109 µW the first limit is the Monitor output up to 1e5 V/A and the RF output above. With the spots of the drawn table the power density comes first, as the existing warning says.
- A window is open only if the analysis frequency lies below the −3 dB frequency of that gain. At 1 MHz the settings 1e6 and 1e7 V/A are therefore too slow, whatever the power.
- The noise voltage of the swing check is the output noise of the data sheet plus the shot noise over the whole band, times 5.

**When something is measured.** `calibrate` returns a `MeasuredDetector`. Passed as `measured=` to `BalancedPhotodetector.from_calibration`, it replaces only the quantities that the traces fix. It enters no caller by default (BD10).

**⟦AI⟧ Published dark noise (2026-12-31).** `bpd_calibration.sim_2025_dark()` turns the Elec. trace of Sim et al. (2025) Fig. 3(a), read off the published figure, into a measured dark table through `calibrate`. Readings with their errors (0.3 to 0.6 dB) are in `references/balanced_detectors/papers/sim_2025_scirep.json`, experiment `fig3a_traces`; the figure itself is not stored. The trace holds the floor of the analyser, so a bench view that uses the table adds no analyser floor of its own. The table ends at 3.95 MHz; above it the route answers NaN. It enters no caller by default (BD10). What it shows, as evidence for D1 and D2 without deciding them:

- At 150 kHz Elec. is 0.85 pA/√Hz referred to the difference current, 6.3 dB under NEP × 0.53 A/W and 7.1 dB under NEP × 0.58 A/W. The D1 difference of 0.78 dB is small beside that gap.
- From 0.3 to 3.95 MHz SQL − Elec. falls 2.5 ± 0.5 dB, the one-pole 4 MHz response 2.9 dB. Elec. rises 10.4 dB over the same span, where the flat route stays flat and the one-pole trace falls with the shot noise.
- At the published 111 and 109 µW, the clearance at 150 kHz is 17.6 dB with SABES shot noise and the published dark, and 16.7 dB from the two read traces. Today's flat value is 10.5 dB.

**⟦AI⟧ Electronic noise law (2026-12-31, the user's request to correct a modelling error).** The data-sheet route used the NEP, a figure for DC to 4 MHz, as a flat density at every frequency, and the bench rolled it off with the signal. The published Elec. of Sim et al. (2025) Fig. 3(a) follows the transimpedance law A + B f² instead (white current and thermal noise, and the amplifier voltage noise across the input capacitance), within 0.33 dB rms through the one-pole response and the DSA875 floor, with the corner √(A/B) = 0.58 ± 0.03 MHz; its band integral matches NEP × R. Now, at the gain the calibration describes, the data-sheet route is A (1 + (f/f_c)²) with `bpd_dark_noise_corner_hz`, and A keeps the integrated output noise of DC to the −3 dB frequency equal to that of NEP × R, so D1 is unchanged. Other gains stay flat, since no published shape exists for them. Above 3.95 MHz the law continues and the output noise levels off with the response. The first screen and `power_for_clearance` judge the clearance at `ANALYSIS_FREQUENCY_HZ` = 1 MHz, where the Balanced detector group starts. The bench gets the same A and B through `electronic_dark_quadratic_a2_per_hz3` of `gabes.spectrum_analyzer` and adds the analyser floor once. The FWM path takes no electronic noise and is unchanged.

**Constraints and their tests.** In `tests/test_detection_bpd.py`, `test_sabes_bpd.py`, `test_sabes_bpd_limits.py`, `test_sabes_bpd_calibration.py`, `test_sabes_bpd_snapshot.py`, `test_sabes_bpd_published.py`. The callers and the screen have `test_sabes_bpd_callers.py` and `test_sabes_bpd_ui.py`.

| ID | Test |
|---|---|
| C01 | `test_c01_the_signal_is_compressed_before_the_direct_current` |
| C02 | `test_c02_both_noise_conventions_and_todays_default` |
| C03 | `test_c03_clearance_of_the_sim_2025_operating_point` |
| C04 | `test_c04_masalov_stage_peaks_when_only_the_input_capacitance_grows`, `test_c04_component_form_scales_as_the_design_states` |
| C04b | `test_c04b_an_overdamped_stage_neither_peaks_nor_slows_down` |
| C05 | `test_c05_c09_c10_common_mode_rejection_with_one_arm_as_the_reference`, `test_c05_thorlabs_rejection_bounds_the_mismatch_of_the_magnitudes` |
| C06 | `test_c06_jasperse_2011_equation_5_with_unequal_arms`, `test_c06_unequal_efficiencies_follow_jasperse_2011` |
| C07 | `test_c07_a_response_mismatch_is_a_weight_and_an_efficiency_mismatch_is_a_loss` |
| C08 | `test_c08_the_two_best_weights_of_ideal_twin_beams` |
| C09 | `test_c05_c09_c10_common_mode_rejection_with_one_arm_as_the_reference` |
| C10 | `test_c10_hobbs_1997_path_for_forty_decibels_at_one_megahertz`, `test_c05_c09_c10_common_mode_rejection_with_one_arm_as_the_reference` |
| C11 | `test_c11_the_amplifier_transfer_leaves_the_ratio_to_shot_noise_alone` |
| C12 | `test_c12_electronic_noise_as_an_equivalent_loss`, `test_c12_appel_2007_equivalent_efficiency` |
| C13 | `test_c13_the_output_swing_comes_before_the_photodiode_saturates` |
| C14 | `test_c14_reference_of_a_coherent_beam_split_in_half` |
| C15 | `test_c15_power_window_and_first_limit_of_every_gain`, `test_c15_gains_that_can_hold_the_sim_2025_operating_point` |
| C16 | `test_c16_monitor_and_damage_do_not_depend_on_the_gain` |
| C17 | `test_c17_every_detector_caller_keeps_its_values`, `test_the_snapshot_reaches_the_limits_and_notices_a_change` |
| C18 | `test_c18_every_quantity_names_its_own_source` |
| C19 | `test_c19_one_arm_sweeps_return_the_transfer_and_the_responsivity`, `test_c19_common_modulation_returns_rejection_ratio_and_the_size_of_the_phase`, `test_c19_the_measured_route_repeats_the_detector_that_made_the_traces` |
| C20 | `test_c20_a_measured_table_ends_where_the_bench_ended` |
| C21 | `test_c21_the_datasheet_voltage_noise_is_reported_beside_the_flat_value`, `test_band_integrals_match_quadrature_and_bound_the_voltage_noise` |
| C22 | `test_c22_compression_stops_the_readout_and_never_bends_it` |
