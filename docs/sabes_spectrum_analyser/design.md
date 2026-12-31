# SABES spectrum analyser and FWM noise versus analysis frequency

**User goal · 2026-12-22 KST** — At one optical setting, compare a balanced measurement with its shot reference, then ask which features the FWM source can explain.

## ⟦AI⟧ Proposed design for review

All choices, derivations and new tolerances below are proposals. Base `origin/main 7d4a7fc`. Paths starting with `Q/`, `B/` and `F/` expand to `gabes/quantum/`, `gabes/fwm_quantum/` and `gabes/schemes/fwm/`. Line references are to the base.

### Signal chain

| Stage | Owner | Input | Output | Noise added | Must not include |
|---|---|---|---|---|---|
| Source | F/ and B/ with Q/ | Pump, atoms, seed, vacuum, signed sidebands | Exit carriers and typed state, transfer or measured spectra | Internal reservoirs and injected drives when known | Windows outside the exit, detector loss, noise invented from gain |
| Optics | Q/ with SABES route data | Exit modes and paths | Fields at each diode | Vacuum at loss ports, stray light and extra modes | Internal absorption again, detector efficiency |
| Detector | `gabes/detection.py`, Q/readout.py | Incident light or measured currents | Arm currents, spectral matrix and shot reference | Detection loss vacuum or equivalent thinning, dark current tracked separately | Second shot term on a full covariance, repeated efficiency |
| Electronics | Q/readout.py and `gabes/spectrum_analyzer.py` | Arm signals, weights, transfer and load | Loaded voltage PSD | Input or output noise at its injection plane | Duplicate rejection, amplifier floor or voltage divider |
| Analyser | `gabes/spectrum_analyzer.py` | Loaded voltage PSD, lines and settings | Power per bin, statistics and markers | Pad, preamp and analyser floor, internal spurs | Refiltering measured bins, adding a floor already in dark |

**Traces.** The opt-in balanced view opens on **reference, dark and clearance**, with no squeezing number. Identify calculated shot and measured bypass separately. Add simultaneous difference, probe alone and conjugate alone when supplied. Optional overlays show pump background, detector output, terminated analyser, measured CSV, empirical scenario, β and a separately approved lower bound. Local beam reads one named tap. Balanced detector names both planes.

| Delivery | What the user sees |
|---|---|
| SA04 | Check shot versus dark at a marker and vary optical power, RBW, VBW and averaging without an atomic solve. |
| SA05 | Overlay a local analyser export and compare raw, dark-corrected and power-slope results. |
| SA06B | Internal calculation and tests only. The product remains unchanged. |
| SA06D | With approval, see and export the frequency-dependent lower bound under the stated transfer and noise assumptions. |
| SA07 | Try a noise scenario with adjustable depth, an initial frequency scale and delay, and their uncertainties. |
| SA08 | Obtain a reduced microscopic β trace with its own optical powers or the specific reason it is unavailable. |

### 1. What each source can claim

| Choice | Required inputs and domain | Allowed result and stop condition |
|---|---|---|
| Instrument only | Linear receiver, declared or calibrated currents, settings and floor | Shot, dark and clearance. A flat diagnostic stays labelled as such. A scalar NF has no RF samples. |
| Measured | SA capture at its settings, or currents and two autos plus complex cross PSD at one plane | Compare on common support. Only the matrix permits arbitrary reweighting. One difference and two singles miss a cross phase. |
| Transfer lower bound | Coherent bright probe, vacuum conjugate, independent reservoir, matched canonical carrier and both sideband matrices | Conditional inequality only. No predicted noise, best attainable covariance, squeezing interval or inferred reservoir. |
| Empirical | Declared carriers, depth, scale, phase, drives and operating range | Conditional scenario or fit. Flag assumptions and extrapolation. Refuse missing parameters and microscopic claims. |
| Microscopic β | Reduced ⁸⁵Rb D1 red pair, prescribed pump, common area, explicit reset, bright weakly perturbing seed, vacuum conjugate | Uniform collinear or converged thermal closed momentum with compatible mismatch. Refuse unsupported RIN, calibration, residual factors, common-loss closure, Zeeman substitution and failed gates. |
| Research | Same mean state, generator and ports for each supported line and geometry | Qualify finite seed, collection, Zeeman and moving atoms separately. No hot noncollinear claim from a stationary test. |

### 2. Axis, normalization and shot reference

Hold the optical controls fixed. Analysis frequency f in Hz is distinct from two-photon detuning and an EOM beat. Convert once with `AnalysisFrequencyAxis.from_hz`. Use the inverse Fourier factor exp(−iΩt), measure dΩ/(2π), both RF signs and one carrier solve at zero.

    Ω = 2πf                 S_Hz(f) = S_Ω(2πf)

A density per dΩ instead needs a factor 2π. Double positive two-sided real-current densities once, excluding DC and Nyquist. Order the two pairs as (probe+, conjugate−), (probe−, conjugate+), each mode in (x,p) with [x,p]=i. Keep the full real symmetrized covariance V, vacuum I₈/2. Preserve both ordered atomic spectra. Declare any block independence.

For arm j with coherent amplitude αⱼ in √(photons/s) after loss, e the elementary charge, stack the linear beat rows in A. The arm matrix C is one-sided in A²/Hz. Its pc entry uses probe times conjugated conjugate current.

    iⱼ(f) = e [αⱼ* aⱼ(Ω) + αⱼ aⱼ†(−Ω)]
    C = 2 A V A†

Let Iⱼ be the detected light current, Hⱼ the complex normalized RF response, w the subtraction weight and h the effective row after any mixer. Fold complex w into the second response with scalar balance one. Use absolute units at a zero reference.

    h = (a, −b) = (H_p, −w H_c)
    S = h C h† = |a|² C_pp + |b|² C_cc − 2 Re(a b* C_pc)
    Q = 2e (|a|² I_p + |b|² I_c)       R = S/Q   for Q > 0
    level relative to shot (dB) = 10 log₁₀ R

Only equal response magnitudes make the shot-noise limit (SQL) depend just on summed current. Equal watts also require equal responsivity. Weight 2 gives 2.5 times unit-weight shot for a 50/50 split and 1.6 for 80/20. DC null, minimum variance and minimum ratio can differ. Freeze any optimized weight independently of evaluation data.

### 3. Loss, technical noise and delay

Give every operation a unique ID, planes, modes, units, evidence and correlation group. A measured total replaces its component chain. An import skips all earlier operations. Include windows at one named boundary. Apply quantum efficiency (QE) once. With incident power Pⱼ, optical angular frequency ωⱼ and responsivity ℛⱼ,

    Iⱼ = e η_QE,j Pⱼ/(ℏωⱼ) = ℛⱼ Pⱼ

Measured currents already include QE. For flat independent vacuum losses ηⱼ use either quadrature loss with real map L or thinning of ideal currents with E = diag(ηⱼ).

    V′ = L V Lᵀ + (I − L Lᵀ)/2
    I′_light = E I_light       C′ = E C E + diag[2e ηⱼ(1−ηⱼ) Iⱼ]
    R′ = 1 − η + η R           (equal η, same weights, no added background)

Use complex sideband maps for dispersive filters. Count each unpaired mode in current, shot and overload. A coherent independent fraction s of final SQL gives (1−s)R+s. Unknown leakage split supports total shot only at equal response magnitude.

Fractional intensity noise (RIN) is a power PSD per Hz. Seed shot RIN is 2ℏω/P. For a common fractional drive with PSD U and general drive matrix U_d with coupling W, respectively,

    S_common = |a I_p − b I_c|² U       C_drive = W U_d W†

Combine complex paths of the same drive before squaring, including gain modulation and scattered pump. Avoid adding common-mode rejection or propagated RIN twice. Mark unknown correlations. Fixed fractional noise scales quadratically only at fixed split and linear response.

Each extra physical delay τ adds exp(+iΩτ). A difference in arrival time rotates the interference by Ω(τ_p−τ_c). Delay the earlier arm to compensate a linear phase. Dispersion and lost coherence remain. Track cell, optics and cables separately. A detector null can erase a usable reference. Loss of cross correlation alone can leave twice-shot autos and R=2.

### 4. Which transfer belongs at ±RF? · SA06B

Use Raman branch λ = ±1, angular hyperfine splitting ω_HF, probe offset δ and sideband sign σ = ±1. The conjugate takes the opposite offset about the pump.

    ω_p − ω_pump = λ ω_HF + δ
    νσ = λ ω_HF + δ + σΩ        |νσ| = ω_HF + λ(δ + σΩ)

Thus **δ + σΩ is exact on both branches** for the signed, stationary pump-only linear response in the same frame and modes, near that Raman resonance. The positive beat moves in opposite directions on the two branches. Red-seed lab TPD is −δ/(2π) Hz. The identity concerns the generator argument. A scan that changes state, geometry or propagation need not implement it.

Start with the direct weak response. At each sign and DC, keep pump, modes, velocity distribution and boundary planes fixed. Propagate the complex conjugate row in its own convention, restore the output phase gauge and convert field amplitudes to photon flux. Preserve dispersion and mismatch once. Appendix A gives the exact code paths.

| Path | Use and refusal |
|---|---|
| Existing scan | `T_canonical_small_signal` uses finite-drive susceptibility and undepleted propagation. Displayed gains may use depletion. Solve directly at δ and δ ± Ω. Reuse a refined grid only after the complex transfer and interpolation checks in Appendix A. Never splice in calibrated gains. |
| Segments | For prescribed profiles use the same ordered slices for carrier and sidebands. Do not solve a new depleted pump at each RF. |
| Finite seed | A strong seed changes the pumped state. Linearize the coupled dynamics about one operating trajectory with all relevant Floquet sectors and pump fluctuations. A scan or a depleted mean replay is insufficient. |
| Zeeman24 | The weak signed shift survives. Rebuild the canonical matrix from the matched generator, normalized couplings, modes and mismatch. Static gains alone fail the contract. |
| Noncollinear | Hold wavevectors and velocity shifts fixed in the frame identity. Re-evaluate frequency-dependent propagation consistently. Require spatial closure and branch support. The current stationary and minus-branch paths do not establish a hot moving channel. |

### 5. Transfer-only quantum lower bound · SA06B

**Assumptions.** A coherent seed of real amplitude √Φ, with photon flux Φ, is bright for detection and weak for the atoms. The conjugate input is vacuum. At one operating point the centered noise Fσ commutes with and is independent of both inputs. Use a closed, stationary sideband transfer Tσ. Denote the DC transfer by T₀ and the probe unit vector by e₁.

    ψσ = (a_p(σΩ), a_c†(−σΩ))ᵀ       J = diag(1,−1)
    ψout,σ = Tσ ψin,σ + Fσ
    Kσ = [Fσ,Fσ†] = J − Tσ J Tσ†      m = T₀ e₁

Here m contains the probe amplitude and the conjugated conjugate amplitude per √Φ. Include the known passive arm transmissions tⱼ, QE included once, and their independent vacuum ports. Use h from section 2 with any extra delays. Let ⊙ mean componentwise multiplication. With d the detected carrier in the same basis,

    Lσ = diag(t_p(σΩ), t_c*(−σΩ))     d = L₀ m
    r₊ = h ⊙ d*                       r₋ = h* ⊙ d*
    z = r₊ ψdet,+ + (r₋ ψdet,−)†      q = Σⱼ |hⱼ|² |dⱼ|²
    Q_pair = 2e² Φ q                  q > 0

The positive-frequency beat is e√Φ z. In the sum of the two noise orderings, nσ is coherent-input noise, ℓσ is known loss vacuum and kσ is the commutator of the projected unknown noise Xσ.

    uσ = rσ Lσ                 Xσ = uσ Fσ
    nσ = ‖uσ Tσ‖²              ℓσ = rσ (I − Lσ Lσ†) rσ†
    kσ = uσ Kσ uσ†             ⟨Xσ Xσ† + Xσ† Xσ⟩ ≥ |kσ|

The last step follows because both ordered powers are nonnegative and their difference is kσ. Coherent shot gives 2q in the same normalization. Keep known loss ports separate when taking absolute values.

**Phase-insensitive channel.** Invariance under opposite probe and conjugate phase rotations makes the anomalous cross moment between X₊ and X₋ vanish. This moment condition suffices. Correlated, active or thermal reservoirs within a pair are allowed. Average both signs.

    R ≥ B_PI = Σσ (nσ + ℓσ + |kσ|) / (2q)

**Arbitrary independent reservoir state.** The form of T alone need not impose that symmetry. Apply the ordered-power argument once to X₊ + X₋†, whose commutator is k₊−k₋ since distinct input and output sidebands commute.

    R ≥ B_any = [Σσ (nσ + ℓσ) + |k₊ − k₋|] / (2q)

A half-transmitting medium with a squeezed environment of relative amplitude noise 0.25 gives 0.625 for a probe alone. Here B_PI would give 1 and B_any gives 0.5. Input–bath correlations or unresolved couplings to the measured inputs require a new derivation.

### 6. What the inequality proves

Without receiver loss and with unit subtraction, both rows reduce to m†J. For T₊ = T₋ = T₀ = T define photon gains Gⱼ = |mⱼ|², total P_g, difference g and second-column projection x, using conjugate unit vector e₂.

    P_g = G_p + G_c       g = G_p − G_c       x = |m† J T e₂|²
    n = g² + x            k = g − g² + x
    B_PI = (g² + x + |g − g² + x|) / P_g
         ≥ { g / P_g                 if 0 ≤ g ≤ 1
           { (2g² − g) / P_g         otherwise

The piecewise expression minimizes over unknown x ≥ 0. Equality needs x=0 inside that range or x≤g²−g outside it. For the matrix with rows (1, 0.5) and (0, 1), the fixed-transfer bound is 1.5 while the gain envelope is 1. Equal gains permit a zero envelope. They imply neither a zero-noise device nor a finite RF width. DC gains alone impose no such curve at unrelated RF.

A lower bound need not be reached. For nonzero K u† with k=0, zero projected noise would force both positive ordered matrices to annihilate u†, a contradiction. The matrix completion |K| can give more noise than |u K u†| after projection. A common physical bath across frequencies may constrain the curve further. Extra classical noise has no finite upper bound here. Known autos alone give a two-sided envelope by Cauchy–Schwarz.

    (|a|√C_pp − |b|√C_cc)² ≤ S ≤ (|a|√C_pp + |b|√C_cc)²

**Limits.** A lossless aligned bright pair of gains G and G−1 gives K=0 and R=1/(2G−1). Apply section 3 for equal external loss and section 5 for unequal loss. Coherent light through known passive vacuum ports gives R=1, even with pump-off absorption. An empty medium gives unity at positive SQL. No light gives no ratio.

**The bound can exceed one.** In that band every compatible source is noisier than shot. A crossing of one need not be the last. The high-frequency return to one is guaranteed in the transparent, unitary sideband limit, even with unequal carrier gains. Actual noise also needs vanishing relative excess. Do not impose monotonicity or cap the curve at shot. See the preliminary Sim Gold example in Appendix A.

**Product boundary.** Label the separate object `TRANSFER_LOWER_BOUND` with PI or arbitrary-state scope. Passive L1 selected an annihilation-only vacuum completion on its eligible domain. Its coherent flat result can coincide where K is positive semidefinite. B8/XL retired that display. This inequality selects no bath and reopens no legacy field. SA06D alone gates display and export. Only matched β, more complete noise models or measurements can quantify a gap above it.

### 7. Starting the empirical scenario · SA07

Read an initial mixing scale from both converted probe sidebands. Estimate differential delay from the small amplitude-modulation response of the seed in the same exit planes. Subscript j1 selects row j of the first column.

    M(f) = (|T₊,c1|² + |T₋,c1|²)/2
    M(f_b) = M(0)/2
    Aⱼ(f) = mⱼ* T₊,j1 + mⱼ T₋,j1*
    Δτ_init = d unwrap[arg(A_p A_c*)]/dΩ   near zero

Use the first bracketed half-power point on a resolved, decreasing central lobe. With a displaced peak, missing bracket, gap or negligible conversion leave the scale unset. Fit the phase slope over a declared low-frequency window. Reject zeros, unwrap ambiguity or unstable slopes. Quote crossing brackets, grid and fit-window spread, curvature residuals and variation across uncertain controls. Unknown input errors stay unknown.

These are initial estimates of a scale and delay. The mixing response need not follow the noise, and the modulation phase need not equal the quantum cross phase. Pump power, temperature or detuning changes invalidate the old state. Recompute carriers, both transfers, support, scale, phase and uncertainty. Broadening, optical depth and dispersion can move in different directions. Keep pinned overrides visible with changed-condition flags. Recheck fitted depth against its domain. Never carry forward an unmarked old curve.

For a minimal scenario mix two displaced, phase-aligned squeezed sideband pairs with vacuum using fraction p. Declare or fit p₀ and squeeze parameter r independently of T. No assumption of bound saturation. Define D_I from ideal arm currents at the chosen plane, and Δτ as delay still absent from downstream stages.

    p = p₀ / [1 + (f/f_b)²]        0 ≤ p₀ ≤ 1, f_b > 0, r ≥ 0
    D_I = diag(√(2e Iⱼ))          C = D_I N D_I
    N_pp = N_cc = 1 + p [cosh(2r) − 1]
    N_pc = N_cp* = p sinh(2r) exp(iΩΔτ)

Convex mixing ensures pointwise physicality. It supplies no causal field model. The aligned excess halves at f_b relative to its zero-frequency extrapolation. This scale differs from a squeezing threshold width. Add measured technical drives or a declared white plus inverse-power law on a finite positive band. Keep spurs separate. Fit forward-filtered linear powers on calibration rows. Record residuals, law, provenance and validity. Continue requested extrapolation with flags. One difference trace generally leaves depth, delay, losses and technical noise confounded.

### 8. Bench procedure · SA02–05

1. Switch the **same balanced detector** between the coherent bypass and the generated pair. Match total detected power after route losses. Bypass attenuation is target divided by available power and must lie in [0,1]. Record split, arm currents and weighted Q. Mark ideal splitting as assumed. Require a shot-limited bypass and matched Q for squeezing. Proposed mismatch limits are 1% and two combined standard uncertainties together, or 10⁻¹⁰ relative in ideal fixtures.
2. Block both ports with electronics on for dark. Acquire bypass, difference, each arm blocked after generation, pump-only background and optionally terminated SA at identical settings. Check overload in each arm, amplifier and SA. Keep pump light out of dark. Each single uses its own current and applicable dark.
3. Sweep power at fixed split plus dark. Fit watts versus current by route with free intercepts. Check a quadratic term, uncertainties and residuals. Doubling gives +3.0103 dB for shot and +6.0206 dB for fixed fractional noise alone. A slope ratio needs a stable source ratio and gain.

Use subscripts k for powers integrated in bin k. Dₖ is independent common dark. The raw expression assumes an ideal shot reference plus dark.

    raw = (Sₖ + Dₖ)/(Qₖ + Dₖ)        corrected = Sₖ/Qₖ
    legacy loaded = (Sₖ + Dₖ)/Qₖ     clearance = 10 log₁₀(Qₖ/Dₖ) dB
    margin = 10 log₁₀(Sₖ/Dₖ) dB      light-on/dark = (Qₖ + Dₖ)/Dₖ
    measured corrected = (P_diff − D_diff)/(P_ref − D_ref)

Subtract in watts. Propagate shared dark and drift covariance. Keep residuals but withhold corrected dB for nonpositive nets, a reference within 2σ of zero or overload. Reserve IDEAL_ZERO for exact theoretical zero. Only the raw ratio tends to one as common dark grows.

### 9. From PSD to the screen · SA03/10

Use transimpedance Z loaded at real resistance R_L, unit-peak IF power kernel Wₖ and line powers Pₗ. Combine coherent coincident tones before squaring.

    S_W = |Z|² S/R_L               ENBWₖ = ∫ Wₖ(f) df
    Pₖ = ∫ Wₖ(f) S_W(f) df + Σₗ Pₗ Wₖ(fₗ)
    dBm = 10 log₁₀[Pₖ/(1 mW)]

SA04 requires explicit currents, simple bypass, optical background, overload, rectangular IF, declared floor, settled power averaging and first-order video statistics. In this case equivalent noise bandwidth (ENBW) equals resolution bandwidth (RBW). White noise gains 10 dB per ENBW decade. Divide by ENBW once for a noise density marker. Common scale cancels from a ratio of proportional spectra. Otherwise integrate each power first. A wider filter can mask a dip.

Video bandwidth (VBW) acts after detection. It changes scatter at settled linear mean. SA10 checks advanced filtering, log bias, pad and measured response before enabling those controls. Appendix C defines the statistics and calibration.

### 10. UI and records

Choose span, grid, scale, marker pair, light input method, wavelength, QE or responsivity, balance, delay, receiver response, loaded gain, floor, RBW, VBW, dwell and sweeps. Advanced settings include IF profile, detector mode, averaging order, input pad, preamp, reference level and overload limits. Show expectation or seeded sample.

Use one unit per axis. Markers show native RF, ENBW, levels, clearance, eligible ratios, uncertainty and flags. Distinguish evidence by text and line style. Keep the three summary cards and optical scan. Show all supported intervals, minimum and edge status. Export native samples with reasons. Appendix D defines local CSV, typed payloads and cache keys.

### 11. Validation and runtime decisions

**Every result.** Check axes, units, plane and loss history, positive SQL, finite support, convergence, Hermiticity and positive semidefinite C. Use 10⁻¹⁰ relative to spectral norm with an exact-zero branch. Preserve invalid measured data with flags. Apply uncertainty and complete positivity checks only where the necessary quantum objects exist. Appendix E separates these from independent solver and data tests.

**Bound comparison.** Match input statistics, carrier basis, transfer, reservoir scope, bandwidth, mode, response, delay and reference. Use B_any when phase symmetry is unknown but independence holds. A measured comparison is statistical, never a single-sweep veto. Otherwise mark missing assumptions untestable. For independent coherent extra light add its shot to both powers. Compare at the same plane. With common load and gain folded into W̃ₖ,

    Bₖ = ∫ W̃ₖ Q B df / ∫ W̃ₖ Q df

Add matched dark to both integrated powers for raw comparison. Include joint transfer, reference and measurement uncertainty in the residual. Flag a shortfall exceeding both 3 combined standard uncertainties and 10⁻¹⁰ times max(1,R,B), using only numerical tolerance for exact fixtures. Missing uncertainty permits a diagnostic residual only. Retain the trace. Check for incorrect gains or reference, lost phase, repeated loss and failed assumptions before blaming the source. No clipping, fit constraint or automatic certification.

### 12. Delivery and decisions

SA01 → SA02 → SA03 → SA04 delivers the bench. SA05 and SA09 can follow independently. SA06 starts after SA02. With SA04 and SA06 complete, SA06B can proceed without a decision. SA06D, SA07 and SA08 each depend only on SA06B. SA07 uses transfer diagnostics when available. SA08 must check β noise against the bound from β’s own transfer at every RF (Appendix E). Neither waits for the display switch.

Appendix F lists the 19 work nodes, the separate dormant SA17 switch, all user decisions and the G-series interfaces.

## Appendix A · Source audit at 7d4a7fc

| Source | Reuse and limits |
|---|---|
| `README.md:571–635,730–788` | Keep medium entrance/exit gains, red-seed sign, separate Raman branches, one-sided seed RIN, external efficiency and the finite-seed caveats. A pump-on/off detector ratio requires a documented plane conversion. |
| `sabes/instruments/electrical.py:27–41,65–67,129–169,185–210,275–290` | Useful detector-headroom illustration. It has a real RF axis, shot ASD, a single pole in power, nominal 50 Ω load, flat input electronics and a synthetic label. It samples 0.1–5 MHz in 401 points with 30 kHz RBW. It approximates power by local PSD × nominal RBW and presumes loaded gain. IF integration, video statistics, analyser floor and load calibration are missing. |
| `sabes/instruments/electrical.py:171–208,211–274` | Independent powers add linearly. Leakage shot and optional RIN enter “noise floor” with electronics while clearance excludes leakage. The plotted SQL omits leak shot. The offset references pure shot, sample 0 drives the quantities, and subtracting an absolute dB offset gives the wrong margin for positive offsets. A finite floor hides zero. Multiplying a dB offset by a corner function cannot model additive noise. |
| `sabes/detection.py:135–148,189–200,234–289,307–386`, `sabes/noise.py:63–97,166–241` | Keep route totals versus located losses, arm powers, saturation warnings and the independent unwanted EOM mode ledger. The legacy solver gets mean transmission. Responsivity assumes 795 nm. One leakage setting is stored on both arms outside the total but used once by the SA. Resolve aggregate versus per-arm explicitly. The EOM RMS bandwidth is separate. Its SQL already includes unwanted-mode shot. |
| `sabes/layout/parts.py:297–315,389–402`, `sabes/layout/probe.py:77–125`, `gabes_ui/sabes/page.py:659–716,747–798,952–964,1011–1024,1244–1271` | Reuse the bypass, plane guard, selector, warning and plot renderer. Selecting either twin reads the pair while the caption names a local beam. The page forwards leakage power but omits pump RIN. Bypass power precedes attenuation. The Spectrum tab scans optical detuning. |
| `sabes/bridge.py:101–130,145–191,208–235,423–475`, `sabes/calibration.py:37–81,170–213`, `sabes/session_export.py:65–119` | Keep selected versus raw gains, evidence, solve key and export. The selected scalar NF already includes detection loss. Product gains can differ from β's own coherent powers. Never normalize β by detector totals from a different gain basis. |
| `gabes/detection.py:36–71,150–201`, `gabes/jasperse.py:14–24,51–67`, `gabes/fwm_experiment_noise.py:456–521,563–585,664–700` | Reuse photon flux, QE, shot PSD, white ASD integration, Fano and loss provenance. The balanced helper takes RIN amplitude. Jasperse supplies a uniform distributed-loss reference. Its fitted inverse and the ordered static paths are conditional checks only. |
| `B/eligibility.py:22–66`, `B/passive_noise.py:63–70,106–147`, `B/active_channel.py:39–52,99–151`, `B/noise_sources.py:114–184`, `Q/readout.py:190–216` | Keep flux conversion, segment order, source checks and refusal reasons. Static repetition at ±RF has no dispersion. Active replay needs a derived bath consistent with every drift. |
| `Q/contracts.py:25–85`, `Q/sidebands.py:16–48,95–116,146–170`, `Q/channels.py:40–46,85–144`, `Q/readout.py:19–65,97–181` | Typed axes, paired channels, vacuum loss, complete positivity (CP), complex response, real balance and one-sided SQL exist. Optical wavepacket averaging projects modes. The SA integrates electrical power. The existing total ratio includes electronics only in the numerator. |
| `Q/photocounting.py:19–49,117–136,161–196`, `Q/spectrum_analysis.py:41–104,253–350`, `Q/uncertainty.py:116–146,361–383,433–453` | Reuse Gaussian count corrections under their optical-bin assumptions, connected bands, gap/censor flags, threshold roundoff and correlated input propagation. The band routine accepts source/detected layers and performs no RBW filtering. |
| `F/readout.py:116–193,657–677,695–761,1106–1114`, `B/inputs.py:133–188`, `B/readout.py:39–68,80–144,200–301`, `B/kinetic.py:249–283` | β already solves multiple RF pairs at a fixed optical point. The default β query is 1 MHz and the scalar field takes element zero. Its product detector uses equal efficiency, unit response and zero electronics. Expose the pre-detection state including thermal mode permutation. Preserve the full vector and refusal gates. |
| `B/model.py:13–56`, `B/field.py:38–76`, `B/normalization.py:63–96`, `Q/reservoirs.py:112–137,159–185`, `Q/diffusion.py:57–75,159–193`, `Q/traveling.py:87–103,172–180,229–246,258–326` | Reuse the reduced pump state, companion, dipoles, jump products, resolvent, density-weighted covariance sums and constant segments. The latter use a Kronecker exponential. A block exponential or direct integration is an independent check. |
| `B/seed_validity.py:31–88`, `B/periodic_cell.py:81–140`, `Q/periodic.py:217–233,288–314`, `Q/periodic_field.py:95–168` | Local back-action, periodic stability, both orderings, paired fields and finite-seed propagation exist in restricted models. The two-band cell keeps a prescribed pump. |
| `B/spatial_cell.py:209–224,271–279`, `Q/spatial_modes.py:1–5,54–74`, `Q/segmented_transport.py:29–39,163–182`, `B/transport_ensemble.py:328–354,402–418` | Stationary noncollinear checks, mode projection and moving-atom noise packets are useful components. They do not close a propagating hot noncollinear optical channel. |

### Preliminary feasibility · Sim Gold

**Reviewer observation, 2026-12-22 (scripts kept outside the repository, `runs/sabes_sa_design/`).** The reviewer’s `reviewer_bound_curve.py` sampled the product default at δ/(2π) ≈ −46.7 MHz. The interpolated carrier column gave probe/conjugate photon gains of about 14.46/13.55. The calculation used unit subtraction, no extra delay and either no external loss or equal efficiency η=0.87. Values below are the reviewer’s rounded 10 log₁₀ B_PI in dB relative to the matched SQL.

| Analysis frequency (MHz) | 0.04 | 1 | 5 | 12 | 20 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| No external loss | −14.8 | −14.5 | −10.2 | −4.1 | −0.06 | +4.4 |
| Equal η=0.87 | −7.99 | −7.93 | −6.70 | −3.28 | ≈0 | +4.0 |

**⟦AI⟧ Interpretation.** The low-frequency estimate is near the independent equal-loss floor, 10 log₁₀(1−0.87) ≈ −8.86 dB. The line approaches shot around 20 MHz and lies above it at 40 MHz without assuming f_b. Those samples establish neither a precise crossing nor an asymptote. A qualified value above one would rule out sub-shot noise there under the stated assumptions.

**Unqualified.** The calculation interpolated real and imaginary entries of the existing finite-drive `T_canonical_small_signal` linearly on a 2.75 MHz optical grid. This is too coarse for the 0.1–5 MHz bench band and the separate 40 kHz check. The weak-response comparison is outstanding. These figures are feasibility evidence only. Exclude them from fixtures, fits, baselines, bandwidth extraction and release gates. B8/XL display and export remain unapproved.

### Qualifying RF sampling · SA06B

Solve T₀ directly at δ and both signed responses at δ ± Ω for every requested RF, including filter padding. For a shortcut, first pass the fixed-state direct weak-response test for the underlying model. Refining a finite-drive scan does not remove a change of state.

On a refined grid, compare interpolated complex matrices in the common phase convention with independent direct solves at withheld quarter, midpoint and three-quarter points in each used interval, plus candidate extrema and near-unity crossings. Check both signs and the final projected bound at the requested weights and losses. Use Frobenius norm for matrices. Require both proposed errors to pass at every check.

    ‖T_interp − T_direct‖ / max(1, ‖T_direct‖) ≤ 10⁻⁷
    |B_interp − B_direct| / max(1, B_direct) ≤ 10⁻⁵

Record the grid, control state, holdouts and worst errors. Refine failing intervals or use direct solves. Mask unresolved bins and gaps. Recompute directly when the error could change a claim above unity. The interpolation test cannot certify β Langevin noise.

### Signed transfer and the retired display

| Source | Reuse and checks |
|---|---|
| `F/common.py:693–707`, `F/seeded.py:39–42,69–71`, `F/seeded_response.py:108–133,151–197` | Keep signed pump-frame offsets for each velocity. Use `pump_only_weak_response_reference` as the direct weak-response anchor. Compare any shortcut with independent generator solves at both signs. |
| `F/seeded.py:368–375,390–448,455–467,633–668,680–689,824–836`, `F/seeded_response.py:518–545` | Audit the two finite drives, pole path and canonical matrix output. The name “small signal” does not establish the pump-only susceptibility. Require native coverage of both signs and DC, including IF padding. Never extrapolate a matrix across a gap. |
| `F/seeded.py:155–199`, `gabes/kernels.py:919–965` | Depleted power replay is a mean propagation. Its result lacks the tangent transfer about the same trajectory. |
| `gabes/observables.py:17–59,91–113,157–216`, `F/phase_matching.py:246–267` | Reuse Maxwell propagation, photon normalization and mismatch. The recorded commutator defect has the opposite sign from K in section 5. Test this with passive attenuation. |
| `gabes/fwm_zeeman_response.py:121–138,816–858`, `gabes/fwm_zeeman_gain.py:158–217` | Keep branch-dependent beat, velocity and frequency units. Preserve the second-row conjugation and 1/3 convention in the response path. Use the Zeeman pump and mismatch. A dynamic output snapshot cannot stand in for a signed matrix. |
| `F/seeded_response.py:252–270,340–348` | The noncollinear path uses the minus branch with a specific lab beat and Raman velocity shift. A new detuning scan can alter wavevectors. Check the same moving-atom generator before extending to either geometry or branch. |
| `gabes/passive_readout.py:1–8,25–44`, `F/seeded.py:947–952`, `docs/product_review_dag.md:206–216` | Preserve retirement of Passive L1 under B8/XL. Its vacuum choice required annihilation-only reservoir support. SA06B tests ordered positivity in the measured direction and leaves the noise sum unspecified. |

**Phase reference test.** In each uniform slab of length l with mismatch Δk the rotating variables are the field pair multiplied by opposite half-mismatch phases. With global entrance at z=0, undo the gauge at the output. For segments carry matching boundary rotations or use one continuous phase integral. Restore relative free-propagation phase to common physical planes. A common retarded-time shift cancels in current power.

    E_rot(z) = diag(exp(−iΔkz/2), exp(+iΔkz/2)) (E_p, E_c*)ᵀ
    T_field = diag(exp(+iΔkl/2), exp(−iΔkl/2)) T_rot
    T = U_out⁻¹ T_field U_in

U maps photon-flux amplitudes to field units for the chosen modes. Use the two sideband optical frequencies, conjugate sign and one pump index contribution. Test against integration in the unrotated frame. Absolute power agreement alone cannot detect a reversed delay.

## Appendix B · Existing SA corrections and reproducible cases

Use the base `SpectrumAnalyzer.analyze` at sample 0 (100 kHz) of the default 401-point 0.1–5 MHz sweep, nominal 30 kHz RBW, 50 Ω, 4 MHz detector bandwidth, loaded 10⁵ V/A and 0.5 A/W. Set `total_power_w` to 0.001 excluding the leak, `electronic_noise_a_per_rthz` to 4.002719867789901 × 10⁻¹². Leave EOM, pump RIN and noise model absent and the technical corner zero. Use one aggregate independent leak, never a copy per arm.

Let W₀ be wanted shot power at the first bin. Use the current point-sampling convention to isolate these defects.

    I_wanted = 0.5 mA
    W₀ = 2e I_wanted × (10⁵)² × 30000 / [50 (1 + (0.1/4)²)]
    D = 0.1 W₀                  leak shot at 0 dBm = W₀

| Defect and input | Base behaviour | SA02F after decision |
|---|---|---|
| Missing shot, `pump_leakage_dbm=0`, no diagnostic | “Shot-noise level” −60.174097 dBm uses W₀ alone. | All-light shot 2 W₀ is −57.163797 dBm. Dark alone is −70.174097 dBm. |
| Inconsistent clearance, same run | “Noise floor” is −59.760170 dBm from 1.1 W₀. “Clearance” says 10 dB although the plotted separation is −0.413927 dB. | All-light shot/dark is 13.010300 dB. Wanted shot/(dark + independent leak noise) is −0.413927 dB. The old 10 dB describes wanted shot/dark only. |
| Wrong offset sign, leak absent (`None`), `gain_referred_noise_db=+6` | Diagnostic −54.174097 dBm. Subtracting the absolute offset reports 4 dB and warns below 6 dB. | Signed margin is 16 dB, no warning. Repeat with −6 dB for 4 dB and a warning. |

For nonzero leakage apply the diagnostic factor only to the wanted twin shot. Combine unpaired EOM and leak shot once and add their classical terms at the proper plane. Recompute the margin from the actual linear signal and named background at the marker. Use the signed shortcut only for a pure multiplicative offset. Keep electronics and optical background separately visible. Unknown background correlation precludes a unique decomposition. At zero current show absolute dark and withhold ratios.

## Appendix C · Analyser accuracy and acquisition statistics

**Load and floor.** An open-circuit voltage needs the divider R_L/(R_out+R_L). Equal 50 Ω terminations give −6.0206 dB relative to misusing that voltage as loaded. Unknown gain permits ratios only when it cancels. Input NEP converted by responsivity can share front-end filtering. Count a balanced amplifier once. A measured output floor has already traversed upstream response. A measured detector-plus-SA dark replaces both floors in its domain.

For attenuation A_pad in dB let u be the transmitted power fraction. Include pad noise in N_after at the correct plane. Record any input-referred displayed average noise level and its averaging correction. Changes to pad or preamp invalidate incompatible dark traces.

    u = 10^(−A_pad/10)
    internal density = u S_W + N_after      input-referred density = S_W + N_after/u

**Filter.** Use the full −3 dB width for the Gaussian power response. ENBW alone suffices only for locally white noise. Prefer measured kernels. Request padded positive RF, refine to <0.001 dB change and mask missing support, including DC unless explicitly handled. Never renormalize a truncated edge. For the Gaussian test truncate at ±4 RBW, tail fraction <10⁻¹⁹.

    Wₖ(f) = exp[−4 ln(2) ((f−fₖ)/RBW)²]      ENBW/RBW ≈ 1.064467

**Statistics.** For settled stepped measurements and stationary circular complex Gaussian IF noise, one squared envelope is exponential. For m independent looks averaged in linear power before taking logs, ψ denotes the digamma function.

    relative standard deviation = 1/√m
    mean dB bias = (10/ln 10) [ψ(m) − ln m]

Averaging individual logs retains −2.5068 dB for such single looks. Avoid blanket correction of tones, max-hold, partially averaged data and firmware noise markers. For normalized linear video weights vᵢ, normalized field autocorrelation ρ from the filtered PSD and n independent sweeps,

    τ_video = 1/(2π VBW)
    relative variance = Σᵢⱼ vᵢ vⱼ |ρ(tᵢ−tⱼ)|² / n

Use the effective count only for scatter. Generate correlated complex samples, square, video-filter and average in acquisition order. Reuse realizations across overlapping bins if claiming correlations. A gamma approximation for correlated looks is conditional. Flag dwell shorter than IF settling plus seven video time constants, sweep smearing and unknown firmware.

## Appendix D · Data, import and cache contract

**Ownership.** SABES supplies routes, calibration, parsing and adapters. F/readout.py exposes optional RF observables at a selected point. Keep physics and instrument numerics in `gabes/`. Render in the UI with theme tokens, keyboard controls, Unicode labels and ASCII plot axes. Extend `sabes/instruments/base.py:57–91` alongside the legacy Reading. Preserve imported evidence independently. Reuse `gabes_ui/export.py:260` and session export.

- **Source record** carries version, provider and evidence IDs, settings digest, isotope/line/branch, optical coordinates and plane, calibration and model domain, mode order, signed axis, coherent amplitudes [2], V [N,8,8] or C [N,2,2] with means [2] for N positive RF samples. Complex arrays use separate real and imaginary fields. Require one authoritative payload. Link derived projections to parents. A scalar lacks the spectrum capability. A transfer-only provider returns the bound record instead of V or C.
- **Bound record** carries the transfer version and digest, T₀ and T± or immutable references, modes, phase planes, carrier flux, linearization, supported signs, receiver, reservoir scope, q, both projected commutators, bound and uncertainty per bin. Keep a distinct capability with no spectrum or width conversion.
- **Trace record** carries positive rf_hz[N], run/group, mode, plane, light currents, operation ledger, units, component linear PSDs, integrated powers, kernel, settings, reference/dark IDs, per-bin validity, convergence, evidence and reasons, statistical and systematic uncertainty with correlations. Record source/detected/filtered scope, raw/calibrated/extrapolated status and normalization with each ratio. JSON uses null plus a reason for nonfinite or unavailable values. Preserve linear zero. Export native samples and conditional widths.

**Local CSV** maps frequency and value columns, delimiter, decimal convention, headers and optional standard uncertainty. Collect metadata by form or sidecar. Accept Hz/kHz/MHz and W, dBm per RBW, W/Hz or dBm/Hz. Voltage needs RMS convention and load. Arm spectra require real and imaginary C_pc.

Record capture ID, digest, native grid, detector, load, gain, attenuation and input correction, RBW/filter/ENBW, VBW, dwell, averages/method, noise-marker correction, dark convention, powers, optical conditions and calibration role.

Keep captures local. Reject ambiguous units, duplicate/nonpositive RF and mixed settings for quantitative comparison. Keep raw overlay, original order and exclusions. Sort only an indexed copy. Do not re-filter measured SA bins. Forward-filter models onto measured centres. Match trace pairs by native bins or documented common coarser integration with compatible responses. No bridging gaps or inventing resolution. Unknown settings permit visual comparison only.


**⟦AI⟧ Built 2026-12-31 (SA03 import).** A measured set holds four traces with the lab's names: Pump (pump on, seed off), Elec., SQL and FWM. `sabes/instruments/trace_import.py` reads one native `frequency_hz,power_dbm` file per trace or one file with `Pump_dbm`, `Elec._dbm`, `SQL_dbm` and `FWM_dbm`; a missing or blank trace is absent, not an error. RBW, VBW and input attenuation are stated at import for the set; a set missing any of them is drawn but takes part in no comparison. The validated copy of each trace is a `SATraceRecord` at `sa_displayed` with a measured evidence ID. Its ledger already holds the IF filter and the analyser floor, so neither can be applied again, and a noise-marker correction is accepted once. The 0 Hz bin is drawn and left out of every comparison. FWM compares with SQL in watts on identical native bins and settings: raw = FWM/SQL and corrected = (FWM − Pump)/(SQL − Elec.), withheld where a net is not positive. Pump is the measured pump-scatter spectrum and already holds Elec. SQL comes from pump light taken before the cell, split 50:50 and sent to the same detector (Sim et al. 2025, experimental schematic; `sabes/apparatus_20261016.json`), so it holds no pump scatter. Without a Pump trace FWM loses Elec. and the result says that the pump scatter is still in it. With one common floor for both traces the fixture above holds. For comparison, Sim et al. 2025 give −7.8 dB directly and −8.7 dB from the slope ratio at 150 kHz (Fig. 3(a), RBW 30 kHz, VBW 300 Hz). The Bench view's "Measured traces" panel loads one set at a time and draws its raw levels on their own bins over the calculated lines, which fade behind them; bins below 0.1 MHz do not set the scale. In dBm/Hz it divides by the stated RBW once. Files stay in session memory, outside the export and every cache. The screen shows no ratio until SA05.

**Cache** the optical solve through `sabes/bridge.py:430–441` and `gabes_ui/sabes/page.py:1217–1228`. Source key includes physical inputs, provider version, model domain, optical state, driving seed content, signed RF support and numerical orders. Reuse covered samples. A wider IF requests missing support and renews band checks. Post-cell loss, weight, response, electronics and SA settings invalidate only downstream results on unchanged grids. Backgrounds driving atoms invalidate the source. Use explicit Run for new heavy solves. Reject stale results and keep imported data isolated per session.

## Appendix E · Validation by evidence level

### Runtime physics checks

For optical quadratures let J_q be the real symplectic form, X the real channel map and Y the added covariance. Check uncertainty and complete positivity, including mirrored sectors and output current commutation.

    V + i J_q/2 ⪰ 0
    Y + i (J_q − X J_q Xᵀ)/2 ⪰ 0

Use the shared scaled 10⁻¹⁰ tolerance on these tests and ordered-noise positivity. Keep the existing transfer residual audit (default 10⁻⁸ relative) distinct from the microscopic-core requirement <10⁻¹⁰. For a single phase-insensitive mode with gain G, isotropic added quadrature variance must be at least |1−G|/2. Such a scalar cannot close a two-arm noise model. Bare T has no Y to certify. Distinguish unsupported input, absent evidence, clipped support, failed convergence and experimental disagreement.

**Brightness.** Retain A12's sampled-band per-arm screen ≥10³. Record optical passband and check broader support, fluorescence, back-action and omitted quadratic terms. For a stronger bright claim propose ≤0.01 dB change including Gaussian counts and ≤1% driven-harmonic departure from linear response where resolved. Otherwise keep the result conditional. Refuse bright projection with no bright carrier. For an active vacuum-seeded pair use Q/photocounting.py only under its finite-band Gaussian assumptions. Include spontaneous flux in both noise and reference and check optical-band convergence.

### Independent transfer tests

- Check signed susceptibility using direct pump-frame linear systems and independently integrate the unrotated field equations. Compare complex transfer, including a nontrivial mismatch, at the six signed frequencies per branch in SA06B. Near zero norm use error normalized by max(1, reference norm). Test a prescribed two-slice profile in both orders, then deliberately swap one conjugate sign. The bad phase must fail even if the powers match.
- Independently diagonalize each K. Couple its positive eigenvalues to auxiliary annihilation ports and its negative eigenvalues to creation ports with amplitude √|eigenvalue| in the eigenbasis. Form output beats from these modes and explicit known loss vacua. Test both orderings, then add independent classical or thermal fluctuations. Sweep complex unitaries, unequal arm transmission, phase ramps and asymmetric RF. This validates the inequality for physical examples. The ordered-power argument proves it.
- Test the squeezed-environment exception using a beam splitter and the squeezed quadrature variance directly. Compare the static gain envelope with the full bound, including the strict-gap example in section 6. Checking positivity of one completion alone cannot establish attainability. Test IF integration with unequal SQL across a dip, an out-of-domain transfer and a deliberately mismatched reference.

- As a synthetic single-bin check use T₀=I, T₊=T₋=diag(√1.5,1), unit subtraction and no outside loss. The probe gain contributes 1.5 and its commutator requires at least 0.5 more, so B_PI=2. Treat this as a test of projection, with no inferred continuous atomic line shape.

### Independent Langevin check · SA08

SA08 needs SA06B because ordered-force diffusion and deterministic propagation provide two independent ways to constrain the same observable. Take β’s own T₀ and T₊, T₋ from its deterministic propagation, before adding Langevin noise. Respect β’s thermal mode permutation, carrier amplitudes, phase planes and canonical normalization. Verify the phase-insensitive pair closure. Compute B_PI,β by section 5 using only these transfers and the known receiver. Compute Rβ separately from the full β covariance including ordered reservoir noise. Never infer the transfer from that covariance or substitute the product scan.

Check every supported positive RF before IF integration, first at the source and then with identical outside loss, response, delay, subtraction and SQL on both sides. Exclude electronics and extra light from this intrinsic test. DC supplies the carrier. Test on linear power ratios.

    Rβ(f) ≥ B_PI,β(f) − 10⁻¹⁰ max(1, Rβ(f), B_PI,β(f))

Require coverage of every eligible bin. A missing transfer, incompatible symmetry, invalid reference or failed check withholds the affected result and records the reason. Report the worst residual and RF. Retain every requested bin in the coverage audit. Inject a scaled 10⁻⁶ shortfall at one RF and require detection even if neighbouring bins would hide it after filtering. Never clip or lift a failed result to the bound. Passing is necessary but cannot validate excess diffusion on its own. SA06D approval has no bearing on this test.

### Independent current and time-domain tests

At zero length, zero density and pump-off passive coherent transmission require R=1 to 10⁻¹² at positive SQL. Check vacuum invariance. Ideal pair production preserves the input difference variance while increasing the total flux by 2G−1. Independently project shot-normalized autos 2G−1 and cross 2√[G(G−1)] using currents proportional to G and G−1. At G=2 with 60/100 delivery,

    R = (2.64 + 3 − 4.8)/2.2 = 21/55

In the ideal SA07 fixture alone use r = acosh(√G) and p=1 at the test bin. For equal efficiency η and residual delay Δτ,

    R(Δτ) − R(0) = 4ηG(G−1) [1 − cos(ΩΔτ)]/(2G−1)

- Reconstruct C using powers of p, c, p+c and p+i c. Swap arms to conjugate the cross term. Check an imaginary cross power with a known signed ramp. For R=0.5 and dark 10% of shot, raw, corrected and legacy ratios are 0.54545…, 0.5 and 0.6.
- Check a causal single pole against its impulse response to 0.001 rad. For a process with exponential autocovariance verify the Fourier pair below and integrate the positive PSD to variance σ_t² within 0.5%. Magnitude in a finite band cannot determine delay. A Kramers–Kronig check needs stated tails. Use it on causal fixtures, never to reject a finite measurement with unknown tails.

      H = 1/(1−iΩτ)
      autocovariance = σ_t² exp(−|t|/τ)      PSD = 4σ_t² τ/[1+(2πfτ)²]

- Test a high-frequency vacuum tail only where implied. With zero technical noise, aligned arms and zero-frequency extrapolation R=1/3, the empirical scenario differs from unity by <10⁻⁸ at 10⁴ f_b. A low-frequency RIN rise and a mid-band minimum are plausible outcomes. Neither is mandatory.

### Microscopic work and convergence

At each position and velocity derive drift A_at and ordered diffusion D_at from one pumped state and explicit jumps. Include dephasing, reset, decay and justified collisions consistently. For mixing stationary dynamics on the stable subspace use a resolvent and test moment balance with ordered covariance Σ.

    R_at = (−iΩI − A_at)⁻¹                S_at = R_at D_at R_at†
    A_at Σ + Σ A_at† + D_at = 0

Compare the generalized Einstein relation from jumps against independent two-time quantum regression in both orderings. Periodic states need the covariance derivative and harmonic couplings. Project onto photon-flux ports and sum independent class covariances with density weights. Shared reservoirs need cross terms. Propagate the complex ordered field covariance V_f with local drift M_f and diffusion D_f along the same mean trajectory.

    dV_f/dz = M_f V_f + V_f M_f† + D_f

Keep the companion and commutator at every RF. A static susceptibility cannot supply D_f. Compare constant-segment Kronecker propagation with direct integration and a doubled-dimension Van Loan block exponential. Generated noise vanishes at zero length and can remain finite at zero frequency. Vary velocity cutoff, quadrature order, harmonics, spatial steps, optical passband and RF spacing independently. Apply each node's tolerances in `dag.json`.

### Bands and uncertainty · SA09

Predeclare threshold and layer. Report all connected intervals below unity or a named target, the raw minimum and both crossings. Half depth uses (1+R_min)/2 in linear units. Preserve the shared 16-ulp equality rule. Refine with the same provider only. Keep displayed data in SpectralTrace's detected layer with explicit filter scope. Never extract a squeezing width from the bound, a scalar or a flat fixture.

Halve RF spacing until supported minima move ≤0.01 dB and resolved model edges ≤1 kHz twice. Include feature-specific samples. Local root finding cannot prove discovery of a narrow interval. Censor scan ends, gaps, unresolved brackets and failed bins. Propagate shared dark, response and model draws jointly. Report absent or split intervals, crossing probability and uncertainty conditional on existence. Avoid optimizing on one noisy minimum.

### Literature and holdout · SA10/16

- **Public arithmetic and shape checks.** [McCormick et al., arXiv:physics/0607254, Fig. 2](https://arxiv.org/pdf/physics/0607254) reports 300 kHz RBW, 100 Hz VBW, 180 µW total, about −68 dBm SQL and −71 dBm for half power. Compare the predicted −3.0103 dB change against the rounded difference within 0.05 dB. Overlay singles and direct difference on native axes only with adequate digitization and settings. The detector roll-off above 3 MHz and sub-SQL region extending to roughly 4 MHz are distinct observations.
- [McCormick et al., arXiv:quant-ph/0703111, Fig. 2](https://arxiv.org/pdf/quant-ph/0703111) uses 30 kHz RBW and 300 Hz VBW with delay compensation. At 1 MHz the slope ratio 0.131 converts to −8.8273 dB, within 0.05 dB of the rounded −8.8 dB. The direct −8.0 dB and unequal intercepts demonstrate the observable distinction. Check the delay trend qualitatively. Neither arithmetic check reproduces an atomic spectrum.
- [Glorieux et al., arXiv:1007.1610, Appendix B](https://arxiv.org/pdf/1007.1610) offers a double-Λ ordering comparison after matching levels, reservoirs and normalization.
- [Keysight AN 1303](https://www.keysight.com/content/dam/keysight/en/doc/gate/application-notes/5966-4008.pdf) documents ENBW and averaging corrections.
- **Holdout.** Freeze acquisition groups, power and gain basis, profiles, model order, parameters, RF range, uncertainties, masks and score before revealing independent settings. Require coverage of at least 0.1–4 MHz for the registered initial comparison, including the 150 kHz region, a possible 2 MHz feature and the vicinity of 3.5 MHz. These are test windows, never injected peaks or widths. Wider claims require wider data.

Compare both gains and full power residuals using joint covariance and its independent rank as degrees of freedom when no holdout parameters are fitted. Require resolvable uncertainties and predeclared SA16 criteria per observable. Keep direct, corrected, slope, source, detected, extrapolated and censored cases separate. Public plots cannot supply the installed receiver, mode overlap, laser correlations, raw repeats or an independent apparatus holdout.

## Appendix F · Interfaces and release checks

### User decisions

The same-detector bypass procedure is already confirmed (`docs/checklist.json:6129`). SA06B requires no approval. Each other adoption or value change needs its own recorded scope and evidence.

| Question | ⟦AI⟧ Recommendation | When needed | If postponed |
|---|---|---|---|
| SA02F · Correct the existing shot reference, clearance labels and signed warning? | Approve the three corrections together after reproducing Appendix B. | After SA02, before changing existing displayed values. | Legacy defects remain documented and pending. SA04 proceeds independently. |
| SA06D · Show and export the bound under B8/XL? | Allow an opt-in overlay only after SA06B passes. Include reservoir scope, refusal reasons and values above shot. Keep Passive L1 retired. | Before the first user-visible bound or export. | Keep the bound internal. SA07 and SA08 proceed. |
| SA17 · Open the new bench view by default? | Keep opt-in until coverage, timing, migration, rollback and before/after values are reviewed. | After SA10, before changing the initial view. | Preserve the current entry view. |
| Adopt an empirical law or parameter profile for routine use? | Retain an explicit scenario until independent evidence supports the proposed domain. | Before making an SA07 scenario a shared preset or default. | Users may still run labelled assumptions, fits and overrides. |
| Adopt or change a calibration? | Review each source, plane, formula, range, extrapolation and holdout separately. | Before replacing a gain, receiver or analyser calibration. | Keep existing calibrations and identify assumed settings. |
| Change a physical value or convention? | Pin both results and review the numerical differences separately. | Before selecting a replacement value, normalization or convention. | Preserve the recorded basis and report mismatches. |
| Recapture the baseline? | Preserve it unless a separately approved value change warrants recapture. | After that decision and before any baseline write. | Leave the baseline intact and report differences. |
| Promote an FWM provider or default? | Use the existing A17/G16 process with domain-specific evidence. | Before changing FWM selection or defaults. | Keep the existing provider and all current refusal gates. |

### Execution order and interfaces

One topological order for the **19 work nodes** follows. A pending switch holds only its own change. Research and external verification retain their original triggers.

1. SA01 → SA02 → SA03 → SA04. SA02F branches after SA02.
2. SA05 after SA04 and SA06 after SA02. SA06B joins SA04 and SA06.
3. SA06D, SA07 and SA08 branch independently from SA06B.
4. SA09 after SA04. SA10 needs SA05, SA06 and SA09. SA11 needs SA06 and SA09. SA12 needs SA05 and SA06.
5. SA13, SA14 and SA15 each need SA06. SA16 needs SA10 and SA12.

SA17 is a separate dormant switch after SA10. SA16 and SA17 can proceed without waiting for unrelated research.

`docs/product_review_dag.md:34–44,48–59,63–74,78–90` owns A1 provenance, A2 ordered eligibility, A3 conditional β and A4 promotion/retirement. Keep gain basis and exclusions (A01/A07/A08), use A03–A10 in their recorded scope and retain A11–A15 checks. `gabes_lab/tools/beta_validation.py:38–53,144–176,219–285` supplies A16 comparisons. No work here authorizes A17, XJ or XJR. Unrelated research does not gate practical release.

| Start or dependency | Work and interface |
|---|---|
| Today | Prepare SA01, analytic fixtures and CSV mappings independently of G2/G3. `dag.json` records local predecessors and external gates. `checklist_items.json` proposes one new workflow and six amendments. |
| G2/G3 in progress, `docs/checklist.json:326–344` | G2 owns the atom builder and allowed legs. G3 owns signed carriers and detuning conversions. Consume their IDs and maps with independent RF. Do not fork a D2 model, use D1 responsivity for D2 or mix Raman branches. Serialize shared-file work with its owner. |
| G12/G13/G20/G21, `docs/checklist.json:432–453,517–536` | G12 follows G9/A12/A15 and owns matched state, ±RF reservoirs and normalization. SA11 consumes those products and G11 provenance to help G13 test 100/100 and 60/100 delivery and an independent 40 kHz IF. Add this bin explicitly outside the initial band. Until G13 passes, Ju is UNVERIFIED with reasons and no squeezing value. Optional G20 takes calibrated IF noise and a coherent comparison after G13. It owns RF slope and sensitivity. Contrast differs from transmission, laser linewidth from RF bandwidth. G21 gates hot moving noncollinear claims. |
| Evidence and research | SA12 and SA16 stay with calibration and holdout owners. SA13–15 each begin with one study under the original trigger. A pilot does not close the parent item. SA17 stays optional and inactive. |

Run focused instrument, detector, selector, band and export tests per node. For R work compare frozen outputs before and after, preserving G0 gate L for all registered defaults, Zeeman outputs, five calibration records and baseline. Hand off affected engine paths for archive pin review. Run the full suite once after broad shared changes settle.

Audit `?app=sabes`, keyboard, both themes and 390/1440 px before screen release. Time one cold and ten warm runs separately, recording machine, grid, support, wall time and peak memory. Proposed instrument target is <200 ms median warm backend time at 401 points without a source solve. Fix heavy-solve budgets per domain before qualification.

## Weakest points

1. A physically valid lower bound can be loose or unattainable. The existing finite-drive scan still needs signed complex comparison against the weak operating point.
2. Mixing power and modulation delay are proxies. A single empirical scale can miss asymmetry, multiple features and correlated technical noise. A difference trace alone cannot identify the cause.
3. Absolute levels depend on the installed gain, filter, acquisition statistics and independent dark and holdout data. β may fail brightness, geometry or convergence tests. Moving, finite-seed Zeeman noise remains research.
