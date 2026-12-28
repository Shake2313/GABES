# SABES EOM module

**User request · 2026-12-29 KST** — Design an EOM module for SABES by the same steps as the etalon module: prior research, references and long-term notes, mathematical constraints first, an audit of the code already there, a design DAG reviewed by the coordinator, and registration after two-party agreement.

## ⟦AI⟧ Proposed design for review, version 2

Base `origin/main b71c562`. Revised after one review round on 2026-12-29 and built the same day. No value, calibration or default is changed. What was built, what the work corrected here and the test of each constraint: section 11. Evidence: [EOM reference database](../../references/eom_modulators/README.md) and its [notes](../../references/eom_modulators/NOTES.md). The [etalon design](../sabes_etalon/design.md) is the pattern.

### 1. What exists

| Item | Today | Verdict |
|---|---|---|
| `sabes/devices.py` `PhaseModulator` | One ideal phase tone, β = πV/V_π, line powers J_n(β)² with an adaptive order limit | **Keep** the class, its arguments and every returned bit. The Bessel arithmetic moves to a shared core that it calls |
| Field amplitudes | Powers only | The core returns complex c_n. Needed for a second harmonic, for two arms and for later mode noise |
| `eom_v_pi_v` = 4.4 V | Nominal. Meant for the AZ modulator of the paper | Keep as the default. The installed modulator is another device |
| `eom_rf_dbm` = 18 | Effective input of the model | Keep. A generator display cannot be typed in here without its own V_π (section 5) |
| `eom_insertion_loss_db` = 5.3 | Solved so that J₁² times the loss gives 10 %. The paper quotes 10 % as a general size from another experiment and gives no efficiency, loss or EOM input power of its own | Keep until measured. Correct the note. It is tied to the assumed β (section 5) |
| `eom_orthogonal_leakage` = 0 | Misaligned light is lost. A nonzero value leaves as **unmodulated** carrier **on the modulated axis** | Default stays. Real light of the other polarisation is modulated about one third as deeply and stays in its own polarisation. Correct the docstring, model it in the opt-in route |
| `eom_max_input_w` = 10 mW | Warning above the limit | Keep. The page of the manufacturer gives no optical rating |
| Device type | Always a phase modulator | Add the two-arm intensity modulator as an opt-in type. The AZ in the paper is one |
| Drive noise | None. The RIN of unwanted lines is one typed number | Add as an opt-in contribution to existing inputs |

V_π against frequency, cable loss, RF harmonics, bias, extinction, a second polarisation and a way to calibrate β from a measurement appear nowhere in the code.

### 2. Two routes, one core

`gabes/electro_optic.py` owns the optics (NumPy and SciPy, no SABES import). SABES owns the apparatus: which device, which generator, which numbers are measured.

| Route | Inputs | Use |
|---|---|---|
| `effective` (default) | RF power, V_π, insertion loss, limits | Today's numbers, bit for bit |
| `physical` (opt-in) | Device type, a **calibrated drive**, second harmonic, bias and extinction, polarisation, loss with RF off | Bench questions |

The physical route needs a calibrated drive, one of these. It never combines a generator display with a V_π from a data sheet silently.

| Drive input | What is measured | Needs the port power |
|---|---|---|
| `marker` | Generator setting of the first-order maximum, or of the carrier null | No |
| `ratio` | Carrier over seed at one setting, with the side of the null stated | No |
| `scan` | Seed power against generator setting (EO09) | No |
| `port` | RF power at the connector and V_π at that frequency | Yes |

The first three return one number, V_π **referred to the generator**, which contains cable, connector and mismatch loss. Its scale is stored with the frequency and the cable it belongs to. On the screen only an assumed β or a line ratio is offered. Marker, port and scan calibrations stay in the backend, because the page shows the Sim profile alone.

### 3. Core equations

Field at the output for a carrier ν and a tone Ω, single-path phase β sin Ωt:

    E = E₀ e^{−2πiνt} Σ_n c_n e^{−inΩt}        P_n = |c_n|²        c_n = J_n(β)        β = πV_pk/V_π        V_pk = √(2ZP)

A second harmonic of the drive with index β₂ and phase φ breaks the equality of +n and −n:

    c_n = Σ_m J_{n−2m}(β) J_m(β₂) e^{imφ}                 carrier left at the null: 4 J₂(β)² J₁(β₂)² sin²φ

A two-arm (Mach–Zehnder) modulator, arm indices β_a and β_b, static phase difference θ, extinction ε = 10^{−ER/20}:

    c_n = ½(1+ε) e^{iθ/2} J_n(β_a) + ½(1−ε) e^{−iθ/2} J_n(β_b)
    β_b = −β_a = −β, ε = 0:   P_n = J_n(β)² cos²(θ/2) for even n,   J_n(β)² sin²(θ/2) for odd n

It is normalised to 1 at maximum transmission, where the insertion loss is defined. Its V_π refers to the phase **difference**, so opposite arms have β = πV/(2V_π). The core takes the arm indices, because papers define them differently.

Frequency response of a travelling-wave electrode, end-to-end amplitude loss a (neper) and walk-off phase b:

    V_π(0)/V_π(f) = |(1 − e^{−(a+ib)})/(a+ib)|

This is offered for planning. Published values of one device go 3.32, 4.17 and 3.80 V at 2.7, 5.6 and 6.8 GHz, so no smooth loss law replaces a value taken at the operating frequency.

The other polarisation is modulated with κβ, κ = (n_o/n_e)³ r₁₃/r₃₃ = 0.35 when the guide carries it. It is a separate set of lines in its own polarisation and is cut by the next polariser.

**Drive noise.** With S_α the one-sided relative amplitude noise of the RF, before the noise eater:

    S_RIN,n(f) = (d ln P_n/d ln β)² S_α(f)      d ln P_1/d ln β = 0 at the maximum      d ln P_0/d ln β = −2β² = −6.78 there

All lines follow the same drive, so their power changes add **with sign**. With s_n = d ln P_n/d ln β and P_n the powers at the detector:

    S_RIN,unwanted(f) = (Σ s_n P_n / Σ P_n)² S_α(f)      n over the unwanted lines

A power-weighted mean of per-line RINs is wrong. For the default chain at the first-order maximum it gives 3.55² S_α instead of 0.27² S_α. The seed part goes to `seed_classical_rin_scaled`. The unwanted part goes to the existing `eom_unwanted_rin_db_per_hz`, which the budget applies to every mode as if the modes were independent. The value entered there is therefore (Σ s_n P_n)²/Σ P_n² · S_α, which returns the current noise of the summed light. The budget adds the two as independent, so the omitted cross term is printed. The table per line stays in the export. RF phase noise appears on order n as n² S_φ. The adopted law `S = 1 + 2u†Cu/I₀ + ε` gains no term.

### 4. Constraints the module must satisfy

Values from a prototype outside the repository. "Published" marks independent evidence. The rest checks the implementation.

| ID | Constraint | Domain | Numeric check |
|---|---|---|---|
| C01 | ΣP_n = 1 and Σ_n c_{n+k}c_n* = 0 for k ≠ 0 (no intensity modulation) | one or two phase tones | 10⁻¹² |
| C02 | c_{−n} = (−1)ⁿ c_n, equal powers of +n and −n | single tone | 10⁻¹⁵ |
| C03 | First-order maximum β = 1.841184. There P₀ = P₂ = P₁/β² | phase | P₁ 0.338567, P₀ 0.0998736 |
| C04 | Carrier null β = 2.404826, always 2.3197 dB above C03 | phase, any V_π, Z, cable | P₁ 0.269514, P₂ 0.186412 |
| C05 | P₀/P₁ gives β uniquely only below the null | 0 < β < 2.4048 | round trip 10⁻¹⁰. β = 1.5 and 3.076 share a ratio |
| C06 | Published drive | 50 Ω | 3.32–4.17 V put the first-order maximum at 15.8–17.8 dBm. About 18 dBm and 30 % per sideband are reported, frequency not stated: a weak check, within 2.5 dB |
| C07 | V_π referred to the generator does not change when cable loss is moved between display and V_π | any loss | 10⁻¹² |
| C08 | Electrode factor is 1 without loss and walk-off, sin(b/2)/(b/2) without loss, never above 1 | any a, b | 3 dB end to end raises V_π by 1.183 |
| C09 | Second harmonic equals the Fourier transform of the phase | any β, β₂, φ | 10⁻¹² |
| C10 | At −25 dBc the −1 line lies between 0.876 and 1.120 of its value, carrier left at the null up to 1.26 % of the seed. At −55 dBc 0.996–1.004 and 0.0013 % | equal V_π at both tones | 10⁻³ relative |
| C11 | Index ratio of the two polarisations | bulk constants, equal overlap | 0.35. Published 0.31 (fibre device), 0.36 (bulk crystal) |
| C12 | Two-arm lines equal the Fourier transform of the two-arm field | any arms, θ, ε | 10⁻¹² |
| C13 | Opposite arms at half transmission have the phase-modulator ratio P₀/P₁ | θ = π/2 | exact |
| C14 | Opposite arms at minimum transmission leave P₀/P₁ = ε² J₀²/J₁² | θ = π | 0.295 % at 20 dB, 0.0295 % at 30 dB. 0.05 V_π of bias error at 30 dB gives 0.21 % |
| C15 | Best first order is 0.3386 at minimum and 0.1693 at half transmission | opposite arms, ε = 0 | 10⁻⁶ |
| C16 | P₂/P₀ gives β, then (P₁/P₀)/(J₁²/J₀²) = (s² + ε²c²)/(c² + ε²s²) with s, c = sin, cos(θ/2), which is tan²(θ/2) for equal arms. It is 1 for a phase modulator | opposite arms, below the null, ε known | 10⁻⁹. Without ε the angle is apparent: at 20 dB, 0° reads as 11.4° |
| C17 | d ln P₀/d ln β = −2β², d ln P₂/d ln β = 2(β² − 2), d ln P₁/d ln β = 0 | at C03 | −6.780, 2.780, 0 |
| C18 | ±0.8 dB of drive at the maximum costs at most 2.2 % of the seed | phase | second order −(β² − 1)(δ ln β)² |
| C19 | RF phase noise on order n is n² S_φ | small noise | −124 dBc/Hz at 100 kHz is 0.008 Hz²/Hz, −195 dB/Hz on an etalon flank of 2.1 GHz⁻¹ |
| C20 | Etalons centred on −1 treat the carrier and −2 alike, so P₋₂/P₀ keeps its EOM value | equal stages | exact |
| C21 | Published 80:10:10 and 88:6:6 | phase | β 0.667 and 0.505, first orders 9.94 and 5.99 % |
| C22 | Seed power fixes only loss times J₁² | phase | An assumed 10 % follows from 5.29 dB at β = 1.79 and from 1.49 dB at β = 0.82 |
| C23 | Shared core returns today's `PhaseModulator` values | all inputs | identical bits |
| C24 | Shipped chain | defaults | β 1.7934827181550856, carrier ratio 0.0005986926253098959, purity 0.9974382099643385 |
| C25 | A scan fixes V_π only if it reaches the turn | 9 points, 2 % noise | σ = 2.8 % for −10 to −3 dB below the maximum, 0.46 % for −6 to +3 dB |
| C26 | Beat of two fields from one laser with delay τ | fτ ≪ 1 | S_I = 4R²P_aP_b sin²φ₀ (2πτ)² S_ν. 1.003 of a simulated value |
| C27 | Unwanted light follows (Σ s_n P_n/ΣP_n)² S_α, signed. Over all lines Σ s_n P_n = 0 | one drive | all lines, three default stages: 0.265 at the first-order maximum, 0.355 at the default drive. Cut after ±2 it would be 0.462 and 0.527. Equal to a drive record within 10⁻⁵ |
| C28 | With equal first orders, +1 over seed behind the stages is T(+1)/T(−1), whatever the drive | any modulator with P₁ = P₋₁ | one centred stage: 0.94 % ideal, 10.4 % with the fitted floor, never below 10.4 % with it |
| C29 | Largest first order at a fixed carrier-to-seed ratio | before any loss | 4.7: phase 0.147, opposite arms 0.076, single arm 0.085. 7.1: 0.109, 0.059, 0.079. Single arm never above 0.0846 |

### 5. What the numbers of the paper allow

SABES assumes a phase modulator near the first-order maximum: 0.35 carrier over seed at the EOM output, 5.3 dB of loss. It needs the fitted etalon floor to reach the published 0.5 % after two stages. **The paper states neither the ratio at the EOM output nor drive, bias, loss or shift efficiency of its modulator.** Its remark that the carrier exceeds all other modes describes the filtered spectrum and compares unwanted modes with each other. It says nothing about 0.35.

What the paper does show is one etalon with 12.5, 25 and 50 % carrier over seed, about 0.5 % with two, much less with three, and spectra from −6 to +6 GHz. Prediction for stages on the seed, or shifted toward the carrier where a one-stage ratio requires it:

| Carrier over seed at the EOM output | One stage | Two stages | Three stages | +1 over seed at the 12.5 % point | at the 25 % point |
|---|---|---|---|---|---|
| 0.35, fitted floor (shipped) | 4.2 % | 0.50 % (fitted) | 0.060 % | 28 % | 49 % |
| 0.35, no floor | 0.93 % | 0.024 % | 0.0007 % | 7.4 % | 12 % |
| 2, no floor | 5.3 % | 0.14 % | 0.004 % | 1.8 % | 3.3 % |
| **4.7**, no floor | 12.4 % | 0.33 % | 0.009 % | 0.9 % | 1.6 % |
| **7.1**, no floor | 18.8 % | 0.50 % | 0.013 % | not reachable | 1.1 % |
| Published | 12.5, 25, 50 % | about 0.5 % | ≪ 0.5 % | nothing visible, below about 1.6 % | nothing visible, below about 1.6 % |

The last two columns rest on Fig. 6(b), where no line is seen at +3 GHz. They speak **against the shipped pair**, and separately against a frequency-flat floor of this size in one stage whatever the drive was (C28). They favour a carrier several times the seed. If the one-stage ratios were set by the drive and not by the etalon, the stage stays centred and +1 is 0.94 % without a floor and 10.4 % with it, which leads to the same conclusion.

**⟦AI⟧ Hypothesis: the fitted etalon floor stands in for a carrier-to-seed ratio that was assumed too small.** Two caesium experiments with the same seed method publish 8 and 14.7. Limits of the claim:

- The +1 bound is a reading of a 669-pixel figure by the reviewer: a seed peak about 64 pixels high, one pixel as the limit, a linear scale and equal first orders. It was not re-read here. The predictions beside it were computed twice, independently.
- It fixes the ratio and not its cause. A weak drive, the bias of a two-arm modulator and unmodulated carrier in the other polarisation all give the same ratio.
- Two published ratios are approximate, one is a bound, and how the one-stage ratios were set is not stated.
- Light returning between stages, the hypothesis of the etalon design, is not excluded. Both can contribute.

**The loss does not follow.** Only if the borrowed 10 % is taken as the efficiency of this device does a phase modulator need 5.3 dB at 0.35, 1.7 dB at 4.7 and 0.4 dB at 7.1. A two-arm device could not reach 10 % at these ratios at all: at 4.7 and 7.1 opposite arms give at most 0.076 and 0.059 and a single driven arm 0.085 and 0.079, before any loss (C29). Nothing is concluded from this, since 10 % is not a value of this device.

**What decides it.** Line powers at the EOM output, with any scanning cavity. It needs no etalon, no V_π and no loss. Next best and with no new hardware, the +1 line behind one stage: near 0.9 % the floor is not real, near 10 % it is.

If a ratio of 5 were adopted later without a floor and with the seed power kept, the carrier ratio at the cell would fall from 0.060 to 0.009 %. **No default changes without a measurement and a user decision (EO10, decided together with ET11).**

**The installed device.** Its public record is a phase modulator (PM-…-UL) with a display of 11.8 dBm and unknown port power. Typing 11.8 dBm into today's model with 4.4 V gives β = 0.88, half the seed and a carrier ratio 12 times larger. That is an artefact of the wrong V_π and not a prediction. Another PM-…-UL is specified at 2.3 V at 1 GHz for an 850 nm part, which scales to 2.15 V at 795 nm. No node depends on this number.

### 6. What it gives the bench

- **Self-check.** First-order maximum and carrier null must be 2.32 dB apart on the generator. A different distance means a compressed amplifier, a harmonic or a single driven arm. Opposite arms show the same distance.
- **Carrier test.** From the maximum to the null the carrier vanishes, the seed drops by 20 % and the sum of unwanted lines goes from 0.59 to 0.69 of the seed. If excess noise follows the carrier it falls. If it follows unwanted light in general it does not.
- **Floor test.** Behind one etalon the +1 line against the seed separates a real floor (10 %) from a strong carrier (0.9 %).
- **Low noise at the maximum.** RF amplitude noise reaches the seed only in second order there.
- **⟦AI⟧ Hypothesis, beat noise.** Residual carrier has exactly the pump frequency. Where leaked pump overlaps it on a detector the two fields interfere, and a path difference turns laser phase noise into intensity noise. For a 100 kHz linewidth, 50 ns delay, full overlap and the worst phase, a geometric mean of 0.09 µW of the two powers equals the shot noise of 200 µW. Neither beam alone shows it. Both fields must share polarisation and spatial mode, which the overlap factor carries. The estimate stays in the backend and the notes until its inputs are measured. It is not shown on the page and never enters a squeezing result.

### 7. SABES after the module

| | Now | After, default | After, physical route on |
|---|---|---|---|
| Inputs | RF power (model) | Same | On screen an assumed β or a line ratio. In the backend device type, markers, port power, scan, harmonic, bias, extinction, polarisation, loss with RF off |
| Lines | J_n², ± symmetric | Same bits | Complex amplitudes, ± can differ |
| Carrier ratio, purity | 0.05987 %, 0.99744 | Same bits | Recomputed, with `assumed` or `ratio` beside the number |
| Power budget tab | Power per mode at the EOM | Adds β and the distance in dB to the first-order maximum and to the carrier null | Also the line powers a scanning cavity would show. The other polarisation as a row in the export |
| Noise | Typed RIN of unwanted lines | Same | Optional contribution of the RF amplitude noise, signed over the lines. Beat estimate in the backend only |
| Warnings | Optical input above 10 mW | Same | Also: display used without calibration, ratio beyond the null, RF above the rating, input polarisation below 20 dB, scale used at another frequency |

### 8. Left out

Photorefractive damage as a predicted number (it depends on polarisation, temperature and history, so only a warning with its source), DC drift in time, residual amplitude modulation of a phase modulator (about 10⁻⁴, far below the harmonic), acoustic resonances, pulsed or serrodyne drive, IQ modulators, heating, and quantum covariance between lines (owned by `sabes-collected-mode-noise-and-filter-transfer`). Named in the module docstring, no placeholder parameters.

### 9. Decisions that stay with the user

1. Start of implementation. Given on 2026-12-29 for EO01–EO09 and EO11.
2. Any change of `eom_v_pi_v`, `eom_rf_dbm`, `eom_insertion_loss_db` or `etalon_leak`. They are decided together (EO10 with ET11).
3. Whether the Sim profile becomes a two-arm modulator or a weakly driven phase modulator. The published data fix neither.
4. Whether measured V_π, sideband ratios and the test sheet of the installed device may be public.
5. A source for the RF amplitude noise. No default is proposed.

### 10. Order of work

EO01 adds the evidence. EO02 freezes today's lines and adds the core. EO03 (drive), EO04 (harmonic and polarisation) and EO05 (two arms) build on it independently. EO06 is the SABES route. EO07 shows it and EO09 fits scans. EO08 adds noise and nothing waits for it. EO10 is dormant until a decision. EO11 closes documentation. See [dag.json](dag.json).

### 11. What was built

EO01–EO09 and EO11 are done. EO10 waits for measured line powers and a user decision and is not started. EO08 exists as code without any value: the source of the RF noise, the laser frequency noise, the delay and the leaked pump stay open.

| Part | Where |
|---|---|
| Optics: lines of one or two tones, of two arms and of a second polarisation, drive scales, sensitivities, beat estimate | `gabes/electro_optic.py` |
| Physical modulator, its inputs, warnings and export record | `sabes/eom_stage.py` |
| Route switch `eom_model` | `sabes/beamline.py` |
| Fits of drive scans and line powers | `sabes/eom_scan.py` |
| Drive noise | `sabes/noise.py`, `drive_noise` |
| Modulator rows and the Physical EOM group of the Power budget tab | `gabes_ui/sabes/eom.py` |

Corrected during the work:

- **Noise of the unwanted light (C27).** Version 2 gave 0.460 and 0.525, summed to order ±2 at 3.036 GHz. The third order holds only 3 % of the unwanted power, but its sensitivity is 5.1 and of the opposite sign to the carrier's. All lines give 0.265 and 0.355.
- **How that number enters the budget.** The budget adds one RIN per mode in quadrature. Entering the RIN of the summed light there would understate the noise by a factor 3.4 in power. The code converts it.
- **Bias from three lines (C16).** The odd and even lines give tan²(θ/2) only for equal arms. With a stated extinction the full formula is inverted. Without it the angle is marked as apparent.
- **Marker distance.** Opposite arms have the same 2.3197 dB as a phase modulator. Only a single driven arm departs from it.
- **Second harmonic.** Reversing the harmonic (φ + π) or the whole phase mirrors the lines. φ → −φ changes no power, because the amplitudes become their complex conjugates.

Points settled during the work:

- The drive is stated once: an index with its origin, or an RF reading with a scale measured for it. A reading alone is refused.
- A carrier ratio, a second harmonic and a guided second polarisation are refused for two arms. Each would depend on a bias that the inputs do not hold.
- Orders 0, 1 and 2 cannot tell opposite arms from a single driven arm. The third order can.
- The polarisation warning appears only when the guide is said to carry the other polarisation. The fraction of the input on the modulator axis is in the export record for both routes. At the default settings it is 0.888, because the half-wave plate before the EOM does not undo the angle of the seed polariser. That loss is part of today's seed power.
- The optic note no longer names the installed modulator, and the control help no longer quotes its generator display (D40).

One example, not the installed modulator: a phase modulator with 5.3 dB of loss and the shipped etalons.

| Drive | Carrier over seed at the EOM output | At the cell, fitted floor | At the cell, no floor |
|---|---|---|---|
| Default drive, β = 1.793 | 0.35 | 0.0599 % | 0.000655 % |
| First-order maximum | 0.295 | 0.0505 % | 0.000552 % |
| Ratio 5 at the EOM output, β = 0.818 | 5 | 0.856 % | 0.00936 % |
| Carrier null | 0 | 0 | 0 |

**Constraints and their tests.** In `tests/test_electro_optic.py`, `tests/test_sabes_eom.py`, `tests/test_sabes_eom_drive_noise.py`, `tests/test_sabes_eom_scan.py` and `tests/test_sabes_optics.py`.

| ID | Test |
|---|---|
| C01 | `test_c01_one_tone_conserves_power_and_adds_no_intensity_modulation` |
| C02 | `test_c02_one_tone_has_equal_powers_on_both_sides` |
| C03 | `test_c03_c21_line_powers_agree_with_30_digit_references`, `test_c03_first_order_maximum` |
| C04 | `test_c04_carrier_null_is_a_fixed_distance_above_the_maximum`, `test_c04_both_markers_of_one_device_give_one_scale`, `test_c04_markers_at_a_wrong_distance_are_reported` |
| C05 | `test_c05_carrier_ratio_gives_the_index_back_below_the_null`, `test_c05_the_side_of_the_null_must_be_stated` |
| C06 | `test_c06_published_half_wave_voltages_and_drives` |
| C07 | `test_c07_loss_may_sit_in_the_reading_or_in_the_half_wave_voltage` |
| C08 | `test_c08_electrode_factor_limits` |
| C09 | `test_c09_two_tones_equal_the_transform_of_their_phase` |
| C10 | `test_c10_harmonic_moves_the_seed_and_fills_the_carrier_null` |
| C11 | `test_c11_index_ratio_of_the_other_polarisation` |
| C12 | `test_c12_two_arms_equal_the_transform_of_their_field` |
| C13 | `test_c13_half_transmission_has_the_ratio_of_a_phase_modulator` |
| C14 | `test_c14_minimum_transmission_leaves_the_extinction` |
| C15 | `test_c15_best_first_order_of_opposite_arms` |
| C16 | `test_c16_three_lines_give_index_and_bias`, `test_c16_bias_with_a_finite_extinction`, `test_c16_the_three_line_test_knows_its_limits`, `test_c16_line_powers_tell_two_arms_from_one_path` |
| C17 | `test_c17_power_slopes_equal_a_numerical_derivative`, `test_c17_sensitivities_at_the_first_order_maximum`, `test_c17_seed_noise_vanishes_at_the_first_order_maximum` |
| C18 | `test_c18_drive_error_at_the_maximum_is_second_order` |
| C19 | `test_c19_rf_phase_noise_becomes_frequency_noise` |
| C20 | `test_c20_stages_on_the_seed_keep_the_second_order_over_the_carrier` |
| C21 | `test_c03_c21_line_powers_agree_with_30_digit_references`, `test_c21_published_line_splittings` |
| C22 | `test_c22_seed_power_fixes_only_loss_times_the_first_order` |
| C23 | `test_modulator_equals_its_original_formula`, `test_eom_lines_keep_the_recorded_floats` |
| C24 | `test_c24_default_route_is_effective_and_exact`, `test_eom_lines_keep_the_recorded_floats` |
| C25 | `test_c25_pulls_and_error_of_the_half_wave_voltage` |
| C26 | `test_c26_beat_vanishes_without_any_one_of_its_causes`, `test_c26_beat_agrees_with_a_simulated_frequency_noise_record`, `test_c26_example_of_the_design_reaches_the_shot_noise` |
| C27 | `test_c27_unwanted_lines_add_with_sign`, `test_c27_a_pure_phase_modulator_moves_no_total_power` |
| C28 | `test_c28_plus_one_line_behind_one_stage_does_not_ask_for_the_drive` |
| C29 | `test_c29_largest_first_order_at_a_fixed_carrier_ratio` |
