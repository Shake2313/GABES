# SABES etalon module

**User request · 2026-12-28 KST** — Research etalon filters in vendor documents, papers and textbooks, record them in the reference database, fix the mathematical constraints first, then plan how the etalon model already in SABES should be carried into a proper module. The design DAG is reviewed by the coordinator and registered after two-party agreement.

## ⟦AI⟧ Proposed design for review

Sections 1 to 9 are the design agreed at `origin/main 4aca3a2`. Section 10 says what was built. No value, calibration or default is changed. Evidence: [etalon reference database](../../references/etalon_optics/README.md) and its [notes](../../references/etalon_optics/NOTES.md).

### 1. What exists

| Item | Today | Verdict |
|---|---|---|
| `sabes/devices.py` `EtalonFilter` | Airy power transmission from FSR, FWHM, peak and a constant floor. `F = 1/sin²(π·FWHM/2FSR)` is exact | **Keep** the class, its arguments and every returned bit. Move the Airy arithmetic to a shared core that it calls. The scalar path keeps `math.sin`, since a NumPy scalar need not return the same bits |
| `EtalonFilter.field_amplitude_transmission` | √T, no phase | Keep as magnitude. The core returns the complex field separately |
| `tune_offset_hz` in the docstring | Does not exist | Correct the text |
| `sabes/beamline.py` `_etalon`, three-stage loop | Every stage centred on the seed plus `etalon_detune_ghz` | Keep as the `effective` route and default |
| `EtalonModeTransfer`, `carrier_ratio`, `seed_purity` | Product of stage transmissions per EOM line | Keep. State that the product assumes no light returns between stages |
| `etalon_leak = 0.0765` | One floor per stage, solved from one published two-stage ratio | Keep until measured. Name it as a fitted lump. Retire only by decision (ET11) |
| `leak_from_carrier_ratio` | Solves that floor | Keep while the fitted floor is the default, retire with it |
| Seed noise from the etalons | None | Add as an opt-in contribution to the existing seed RIN input |
| Reflected and absorbed power | Not recorded | Add to the per-stage record |

Material, thickness, mirror reflectivity, temperature, tilt, beam size and polarisation appear nowhere in the code.

### 2. Two input routes, one core

`gabes/etalon.py` owns the optics (NumPy only, no SABES import). SABES owns the apparatus: how many stages, what they are tuned to, which numbers are measured.

| Route | Inputs | Use |
|---|---|---|
| `effective` (default) | FSR, FWHM, peak transmission, floor, detuning in GHz | What data sheets and the paper give. Today's numbers, bit for bit |
| `physical` (opt-in) | Material, thickness, R₁, R₂, mirror and bulk loss, temperature, external tilt, beam radius, defect phase spread, one measured reference peak | Tuning, tolerance and walk-off questions |

The physical route must be given a **reference peak**: a temperature at which a transmission maximum was seen at a known frequency. A 1 % thickness tolerance spans tens of orders, so material and thickness cannot place a peak. Without a reference the route reports shifts and widths, and refuses an absolute transmission at the seed.

A measured tuning coefficient replaces the calculated one and is labelled as measured.

### 3. Core equations

Power reflectivities, external angle θ, phase index n, group index n_g, single-pass phase φ.

    φ = 2πνnd cosθ′/c          sinθ′ = sinθ/n          FSR = c/(2 n_g d) near normal incidence
    t = t₁t₂ a e^{iφ}/(1 − r₁r₂a²e^{2iφ})             r = −r₁ + t₁²r₂a²e^{2iφ}/(1 − r₁r₂a²e^{2iφ})
    dν/dT = −ν(nα + dn/dT)/n_g                         Δν(θ) = +νθ²/(2 n n_g)

Phase spread is applied exactly, by harmonics, instead of by adding finesses in quadrature:

    ⟨T⟩ = T̄ [1 + 2 Σ_k ρ^k M(2k) cos 2kφ]             T̄ = (1−ρ)/(1+ρ),  ρ = √(R₁R₂)  (lossless, equal mirrors)

`M` is the characteristic function of the phase error: sinc for a uniform spread, a Gaussian for random figure error. Unequal mirrors and loss change only the prefactor and ρ.

Two outputs are kept apart everywhere, for phase spread as well as for tilt: the **total transmitted power**, which averages |t|², and the **fibre-mode power**, which averages the field first. A delivery fibre follows the stages in SABES.

    |⟨t⟩|² = (1−ρ)² |Σ_k ρ^k M(2k+1) e^{i(2k+1)φ}|²     k ≥ 0, equal lossless mirrors

At R = 0.85 and 0.03 rad rms the peak is 0.899 in total power and 0.808 in the fibre mode. The seed-fibre efficiency in the calibration may already contain this loss, so the fibre-mode factor is never multiplied onto it silently. The local-phase average assumes defects much wider than the walk-off per round trip. A linear wedge term can be realigned away and is treated with tilt.

A finite or tilted beam is the sum over its plane waves.

**Cascade.** Stages multiply only when light reflected by one stage cannot return to it. The core offers four explicit rules: `isolated` (product, default), `incoherent_power` (powers add, gap longer than the coherence length), `phase_averaged` (coherent light, mean over independent gap phases) and `coherent_bounds` (smallest and largest value over the gap phases). The second and third agree for two stages and differ from three stages on.

    two stages: T₁T₂/(1 − R₁′R₂′)  mean and power sum          T₁T₂/(1 ± √(R₁′R₂′))²  bounds          primes: reflectivity of the stage

**Seed noise.** On the flank, laser frequency noise becomes intensity noise.

    S_RIN(f) = [Σ_j d ln T_j/dν]² S_ν(f)

This is a one-sided PSD at the seed input and adds to `seed_classical_rin_scaled`. A RIN measured after the etalons already contains it, so the input asks where the entered value was measured and never adds both. S_ν is taken at the stated analysis frequency, and the result is before any suppression by the noise eater, which SABES models as throughput only. The adopted law `S = 1 + 2u†Cu/I₀ + ε` is unchanged and gains no term.

### 4. Constraints the module must satisfy

Values from a prototype outside the repository. C23 and C25 were added in review. The vendor comparisons in C08–C11 use the vendor's own dn/dT and expansion, so they check the implementation. The independent evidence for tuning is the published measured coefficient.

| ID | Constraint | Domain | Numeric check |
|---|---|---|---|
| C01 | Airy extremes 1 and ((1−R)/(1+R))² | lossless, equal mirrors | 10⁻⁹ relative |
| C02 | T+R=1 without loss, ≤1 with loss | any mirrors | 10⁻¹² |
| C03 | FSR/FWHM = π/(2 arcsin((1−R)/2√R)) | R > 17.16 % | R=0.85 gives 19.288 |
| C04 | Refuse a FWHM below R=(√2−1)² | equal mirrors | 0.171573 |
| C05 | Mean over one FSR is (1−R)/(1+R) and survives any phase spread | lossless | 10⁻⁶ relative |
| C06 | Airy equals the sum of all Lorentzian orders | all R | 10⁻⁴ with 40 001 orders |
| C07 | Fused silica n=1.45333, n_g=1.46731 at 794.979 nm | 20 °C | Leviton-Frey within 5×10⁻⁴ |
| C08 | Peak spacing equals c/(2n_g d), not c/(2nd) | local | 6 mm gives 17.026 GHz, vendor 17.022 |
| C09 | Temperature shift is negative | n, α, dn/dT > 0 | −2.391 GHz/K, vendor −2.390, a published 795 nm filter −2.4 |
| C10 | Tilt shift is positive and quadratic | θ < 1° | 26.93 GHz/deg², vendor 26.92 |
| C11 | Vendor finesse budget | 6 mm, R 80.5 % and 90 % | net 14.0 and 26.4 |
| C12 | Quadrature finesse is a check, not the model | uniform / Gaussian spread | within 0.1 % / 9–16 % too high |
| C13 | Phase spread lowers the peak and raises the trough | any spread | never below the ideal trough |
| C14 | Spread cannot create the fitted floor while the width stays 0.95 GHz | Gaussian spread | at most 0.027 of peak at the carrier, model has 0.120 |
| C15 | Wide beam returns the plane-wave result | w = 5 mm, d = 6 mm | 10⁻⁴ |
| C16 | Walk-off loss Rδ²/(1−R)², δ = 2dθ/(nw) | δ ≪ (1−R)/√R | 0.5 % relative at 0.1°, 2 mm. Closed form refused outside |
| C17 | N equal isolated stages narrow by √(2^{1/N}−1) | R → 1 | 0.6436, 0.5098 |
| C18 | Incoherent powers, N lossless stages: t/(N−(N−1)t) | equal stages, gap beyond the coherence length | t=0.026555 gives 0.013456 and 0.009011 |
| C19 | Phase slope at the peak is (1+R)/(1−R) | lossless | 10⁻⁶ relative |
| C20 | Log slope is zero at the peak, about 2/FWHM at half maximum | F ≫ 1 | 2.10 GHz⁻¹ at 0.95 GHz |
| C21 | Quasi-static noise conversion | f ≤ 10 MHz | 0.04 % error at 100 MHz offset, 14 % at f = 200 MHz |
| C22 | Shared core returns today's `EtalonFilter` values | all inputs | identical bits |
| C23 | Coherent light, mean over independent gap phases. Mean of ln T equals the isolated product | lossless | N=2 0.013456, N=3 0.0021856 on a phase grid |
| C24 | Shipped chain | defaults | carrier ratio 0.0005986926253098959, purity 0.9974382099643385 |
| C25 | Fibre-mode peak never exceeds total-power peak | phase spread | R=0.85, 0.03 rad: 0.808 and 0.899 |
| C26 | FWHM, FSR and entered peak bound √(R₁R₂) | passive etalon | 0.95 and 17 GHz: 83.9–87.1 % at the published 85 %, 83.9–88.1 % at the default 80 %. Equal mirrors: the same bound on R |

### 5. What the fitted floor could be

Paper values: about 0.5 % residual carrier after two stages, much less than 0.5 % after three. The EOM model gives q = 34.96 % carrier over seed before the stages. That number rests on the nominal `eom_v_pi_v` = 4.4 V.

| Model, carrier over seed | 1 stage | 2 stages | 3 stages |
|---|---|---|---|
| Ideal Airy, isolated | 0.93 % | 0.025 % | 0.0007 % |
| Fitted floor (current) | 4.18 % | 0.50 % (fitted) | 0.060 % |
| Ideal Airy, light returns, mean over gap phases | 0.93 % | 0.47 % | 0.076 % |
| Ideal Airy, light returns, median over gap phase | 0.93 % | 0.013 % | not computed |

**Light returning between stages is a possible contribution to the floor, of unknown size.** It is a labelled hypothesis and not an explanation of the published number:

- The mean is carried by rare gap resonances. Only 1.5 % of gap phases give 0.4–0.6 % and 8 % exceed 0.4 %. The mean of ln T is exactly the isolated product.
- It needs many aligned round trips. Summing powers, 1 return gives 0.05 %, 9 give 0.20 %, 39 give 0.42 %. For the light that still enters the delivery fibre, a relative tilt of only 0.03 mrad between the stages (beam radius 0.5 mm) already lowers the sum to 0.16 %, and 0.3 mrad to 0.03 %.
- Loss lowers it. If mirror absorption alone set the 0.80 peak, the mean would be 0.29 %.
- It depends on q. At V_π = 4.0 V the mean is 0.23 %, at 5.0 V it is 0.91 %.

**Published one-stage data fit neither model.** The paper also reports 12.5, 25 and 50 % with a single etalon, far above 0.93 % and 4.18 %. With q = 0.35, 12.5 % needs the stage moved about 1.1 GHz toward the carrier (ideal) or 0.7 GHz (fitted floor). The paper does not say how these ratios were set.

**What would decide it.** Measure T(carrier)/T(peak) of one stage directly: 0.027 for an ideal stage, 0.120 for the fitted floor. This ratio does not depend on q. One stage can reject a per-stage floor and cannot confirm returning light. That needs two stages with the gap or the relative tilt changed, or an isolator inserted, and the noise floor of the instrument recorded. A published 795 nm filter places an isolator between its two etalons to prevent this interference (Wang 2022).

**⟦AI⟧ Note of 2026-12-29, from the [EOM design](../sabes_eom/design.md), section 5.** A second hypothesis for the floor: q was assumed too small. The paper states no ratio at the EOM output. With q near 5 to 7 and no floor, one stage gives 12 to 19 % and two give 0.33 to 0.50 %, close to the published 12.5 % and 0.5 %, which q = 0.35 without a floor does not. The two can be told apart without knowing q: behind one centred stage the +1 line is 0.94 % of the seed for an ideal stage and 10.4 % with the fitted floor, whatever drives the EOM. The published one-stage spectra show no +1 line. `etalon_leak` and the drive of the EOM are therefore decided together (ET11 with EO10).

Consequence for the design: the floor stays a separate named calibration number, the cascade rule becomes explicit, and neither is allowed to hide in the other.

### 6. SABES after the port

| | Now | After, default | After, physical route on |
|---|---|---|---|
| Inputs | Detuning per stage in GHz | Same | Temperature and tilt per stage, reference peak, material, thickness, beam radius |
| Tuning | Follows the EOM automatically | Same | Peaks stay where temperature puts them. Changing the EOM frequency moves the seed off the peak |
| Transmission | 0.8 per stage at the seed | Same | From mirrors, loss, spread and walk-off |
| Carrier ratio, seed purity | 0.05987 %, 0.99744 | Same bits | Recomputed. Cascade rule named beside the number |
| Table | T per EOM mode and stage | Adds the stage slope d ln T/dν, and the temperature equivalent of a detuning once a material is chosen | Also reflected and absorbed power, fibre-coupled transmission |
| Seed noise | None from the etalons | None | Optional RIN from an entered frequency-noise density (ET08, separate from the rest) |
| Warnings | None | Fitted-floor label | No reference peak, closed-form limit exceeded, two FSRs open together, √(R₁R₂) inconsistent with width and entered peak |

Checked by the constraint tests, a bit-exact snapshot of the default chain, and a side-by-side run of `effective` against `physical` at matched FSR, FWHM and peak.

### 7. Left out

Loading of saved sessions (SABES only writes an export record today), curved mirrors and transverse modes, stress birefringence, laser self-heating, coating dispersion, quantum covariance through a dispersive filter (owned by `sabes-collected-mode-noise-and-filter-transfer`). Each is named in the module docstring as outside the model. Birefringence and curvature get no placeholder parameters.

### 8. Decisions that stay with the user

1. Material, thickness and coating of the installed etalons, and whether their record may be public.
2. Replacing `etalon_leak`, the 80 % peak transmission or the cascade rule in the default chain (ET11).
3. Opening the physical route by default.
4. A laser frequency-noise density for the seed-noise estimate. No default is proposed.

### 9. Order of work

ET02 adds the evidence. ET03 freezes today's chain and then adds the shared core, ET04 the tuning. ET05–ET07 add real beams, the cascade rule and the SABES route. ET09 exposes them. ET08 adds seed noise when a frequency-noise source exists, and nothing waits for it. ET10 imports scans. ET11 is dormant until a decision. ET12 closes documentation. ET01 was merged into ET03 in review and its number is not reused. See [dag.json](dag.json).

### 10. What was built

ET02–ET07, ET09, ET10 and ET12 are done. ET08 waits for a laser frequency-noise density and ET11 for measured scans and a user decision. Neither is started.

| Part | Where |
|---|---|
| Optics: fields, widths, materials, tuning, real beams, cascade rules | `gabes/etalon.py` |
| Physical stages, reference peaks, warnings, export record | `sabes/etalon_stage.py` |
| Route switch `etalon_model`, per-mode record | `sabes/beamline.py` |
| Fits of transmission scans, one-stage and two-stage tests | `sabes/etalon_scan.py` |
| Etalon section of the Power budget tab | `gabes_ui/sabes/etalons.py` |

Points settled during the work:

- The temperature equivalent of a detuning appears only after the user chooses a material. A fused-silica number on the default view would suggest that the installed glass is known. This narrows the exit check of ET09.
- "Bit for bit" means the same machine before and after. The stored record of the default chain is compared at 10⁻¹⁵ relative, because the sine of another platform moves its last place.
- `phase_averaged` needs one complex field per stage. A stage with figure error or a real beam has none, so the two are never combined.
- Reflected power is linear in transmitted power as the phase varies. The split of an averaged stage follows from that, separately from the front and from the back.
- The small-angle rate places a tilted peak within 1 MHz up to 2°. Beyond that the stage follows one order exactly. Tilts above 30°, a thickness below 0.01 mm and reflectivities above about 99.9 % together with a real beam are refused.
- The fibre-mode loss of several stages is a product of separate values, which is an approximation.
- The published −2.88 GHz/K of a BK7 cavity does not state its wavelength.

One example, not the installed etalons: fused silica, no floor, equal mirrors matched to 17 GHz, 0.95 GHz and 0.80.

| Carrier over seed after three stages | |
|---|---|
| Default route, fitted floor, no light returns | 0.0599 % |
| Physical, no light returns | 0.00065 % |
| Physical, returning light, mean over gap phases | 0.035 % |
| Physical, returning light, powers add | 0.099 % |

**Constraints and their tests.** In `tests/test_etalon.py`, `tests/test_sabes_etalon.py` and `tests/test_sabes_optics.py`.

| ID | Test |
|---|---|
| C01 | `test_c01_extremes_and_general_field_agree_with_the_airy_profile` |
| C02 | `test_c02_lossless_etalon_conserves_energy`, `test_c02_loss_absorbs_and_sets_the_peak` |
| C03 | `test_c03_finesse_is_the_width_of_the_exact_profile` |
| C04 | `test_c04_width_is_refused_where_no_half_maximum_exists` |
| C05 | `test_c05_mean_over_one_free_spectral_range`, `test_c05_c13_spread_keeps_the_mean_lowers_the_peak_and_raises_the_trough` |
| C06 | `test_c06_airy_is_the_sum_of_all_lorentzian_orders` |
| C07 | `test_c07_fused_silica_index_agrees_with_an_independent_measurement` |
| C08 | `test_c08_to_c10_reproduce_the_vendor_calculator`, `test_c08_spacing_uses_the_group_index_not_the_phase_index` |
| C09 | `test_c08_to_c10_rates_track_the_exact_peak`, `test_c09_published_measured_rates` |
| C10 | `test_c08_to_c10_reproduce_the_vendor_calculator` |
| C11 | `test_c11_vendor_finesse_budget` |
| C12 | `test_c12_quadrature_finesse_is_a_diagnostic` |
| C13 | `test_c05_c13_spread_keeps_the_mean_lowers_the_peak_and_raises_the_trough` |
| C14 | `test_c14_spread_cannot_make_the_fitted_floor_at_the_same_width` |
| C15 | `test_c15_wide_beam_is_a_plane_wave` |
| C16 | `test_c16_walk_off_and_the_domain_of_its_closed_form` |
| C17 | `test_c17_isolated_stages_narrow_the_line` |
| C18 | `test_c18_powers_add_between_stages_beyond_the_coherence_length` |
| C19 | `test_c19_phase_slope_at_the_peak` |
| C20 | `test_c20_log_slope` |
| C21 | `test_c21_slope_describes_slow_frequency_noise` |
| C22 | `test_c22_sabes_filter_uses_this_core`, `test_etalon_filter_equals_its_original_scalar_formula` |
| C23 | `test_c23_agrees_with_a_grid_over_both_gap_phases`, `test_c23_mean_logarithm_is_the_isolated_product` |
| C24 | `test_c24_default_carrier_ratio_and_seed_purity_are_exact`, `test_etalon_chain_equals_the_frozen_record` |
| C25 | `test_c25_total_and_fibre_peak_for_random_figure_error` |
| C26 | `test_c26_width_spacing_and_peak_bound_the_reflectivity`, `test_c26_reflectivity_must_fit_the_calibrated_width_and_peak` |
