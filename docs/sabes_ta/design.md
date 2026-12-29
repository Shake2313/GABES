# SABES tapered-amplifier module

**User request · 2026-12-29 KST** — Design a TA module for SABES by the same steps as the etalon and EOM modules: prior research, references and long-term notes, mathematical constraints first, an audit of the code already there, a design DAG reviewed by the coordinator, and registration after two-party agreement.

## ⟦AI⟧ Proposed design for review, version 2

Base `origin/main 5da9e6d`. Revised after one review round on 2026-12-29 and built the same day. No value, calibration or default is changed. What was built, what the work corrected here and the test of each constraint: section 11. Evidence: [tapered-amplifier reference database](../../references/tapered_amplifiers/README.md) and its [notes](../../references/tapered_amplifiers/NOTES.md). The [EOM design](../sabes_eom/design.md) is the pattern.

### 1. What exists

| Item | Today | Verdict |
|---|---|---|
| `sabes/devices.py` `TaperedAmplifier` | P_out = P_max(I) P_in/(P_in + P_sat), P_max = slope (I − I_th) | **Keep** the class, its arguments and every returned bit. The arithmetic moves to a shared core that it calls |
| `ta_threshold_a` 0.5, `ta_slope_w_per_a` 1.05, `ta_m2_out` 1.6 | Nominal | Keep until measured |
| `ta_saturation_w` = 20 mW | Nominal | Keep as the default. Two published chips give 6.1 and 6.7 mW with the same formula (C05), three times less |
| `ta_ase_fraction` = 0.03 | Removed from the useful power, then forgotten | Keep the number. **The stated reason is wrong**, see below |
| Docstring and calibration note: ASE "is not at any FWM-relevant frequency, and in the seed path the etalons erase it" | Text | **Correct.** ASE is a continuum several nm wide. It lies under the pump, the seed and the conjugate. Three equal ideal stages pass 3.3 % of its power and leave its density next to the seed line unchanged (C16, C17) |
| ASE against current and seed power | Constant fraction | The fraction falls as the amplifier saturates. Opt-in route |
| No seed | Zero output | A real chip emits ASE, 6–36 mW in public data, and can be damaged. Warning, and "unknown" instead of zero in the opt-in route |
| Noise of the amplifier | None | Opt-in contribution to existing inputs |
| `FiberCoupling.mode_penalty` from M² alone | 0.947 at M² 1.6, times the entered efficiency | Published single-mode couplings are 25–70 %. The entered `pump_fiber_efficiency` 0.7 already carries the measured part. Keep |
| Current source in `sabes/apparatus_20261016.json` | One entry, "ECDL / TA controller", model LDC501 | **Corrected 2026-12-29** after the user's answer: LDC501 for the ECDL, LDC502 for the TA. An LDC502 ends at 2 A. The default `ta_current_a` of 2.5 A is a nominal value of the Sim profile and stays (TA10) |

Nowhere in the code: saturation fitted from data, ASE density, the noise of pump and seed that comes from the amplifier, or the effect of pump power noise on the gain.

### 2. Two routes, one core

`gabes/optical_amplifier.py` owns the physics (NumPy and SciPy, no SABES import). SABES owns the apparatus.

| Route | Inputs | Use |
|---|---|---|
| `effective` (default) | Current, threshold, slope, P_sat, ASE fraction | Today's numbers, bit for bit |
| `physical` (opt-in) | Output law or measured table, ASE density or a bound, broad ASE before and after the fibre, unseeded output, noise densities | Bench questions |

The physical route takes ASE from **one** of these, always with its origin beside the number. It never derives a density from a fraction and a width silently.

| ASE input | What is needed | Meaning |
|---|---|---|
| `noise_figure` | NF and the power entering the chip | Quantum estimate of the density in the guided mode |
| `density` | Measured or published density per line power at a stated plane | Used as given, bounds stay bounds |
| `fraction` | Measured fraction, plane, and an effective width that is stated | Only for the broad power. A density from it is labelled an estimate |

### 3. Core equations

Output of the line, one-pole and distributed law, G₀ the small-signal power gain:

    P_out = P_max P_in/(P_in + P_sat)          G₀ = P_max/P_sat
    ln(G₀/G) = (P_out − P_in)/P_s              no taper, no internal loss,  ln G₀ = slope (I − I_tr)/P_s

Both laws take three numbers. One-pole: threshold, slope and P_sat, an **input** power, with G₀ rising linearly in I. Distributed: transparency current I_tr, slope and P_s, an **output** power that does not depend on I, with ln G₀ rising linearly in I. Each has its own limit: P_out < slope (I − I_th) for the first, added power P_out − P_in < P_s ln G₀ = slope (I − I_tr) for the second. A set fitted with one law is never used in the other.

Sensitivities of the one-pole law:

    d ln P_out/d ln P_in = P_sat/(P_in + P_sat)          d ln P_out/dI = 1/(I − I_th)

ASE is carried as a density per line power, r = ρ_ASE(ν₀)/P₀ [1/Hz], one polarisation and one spatial mode. At large gain, with the noise figure referred to the power that enters the chip:

    r = NF·hν/(2P_in) + r_laser          x = r B_eff = a/(1 − a)          B_eff defined by this equation, not by a visible width

P_in is the power **after** input coupling. With a coupling η_in and the power P in front of the chip, r is larger by 1/η_in. The module asks for η_in and says when it is assumed to be 1. x is ASE over line power, a the share of the total output that `ta_ase_fraction` means: a = 3 % is x = 3.09 %. r_laser is the density of the laser before the amplifier, which is carried along unchanged.

Beat of the line with its own continuum. One-sided, f far below the optical widths:

    S_RIN,ASE = 4r          S_RIN,ASE near the line of a saturated amplifier = 4rκ,  (d ln P_out/d ln P_in)² ≤ κ ≤ 1

κ is not known for these chips. The module returns κ = 1 as the bound and states it. The ASE–ASE beat is smaller by about x/2 times the filter shape and is printed, not added.

**Modulator.** A pure phase modulation leaves a flat continuum flat but gives the seed line only the share P₁ = J₁² of the light. Continuum from other optical frequencies fills in and is not correlated with the line, so saturation does not reduce it:

    r_seed = r/P₁          S_RIN,seed = 4r [κ + (1 − P₁)/P₁]

**Etalons.** The density next to the line and the line fall together, so r does not change. The broad power does, by the comb mean over the peak, for a coefficient of finesse F and three equal stages:

    <T>/T_peak = (8 + 8F + 3F²)/[8 (1 + F)^{5/2}]

This is an upper bound over several nm. Stages whose free spectral ranges differ walk apart across the continuum: ±0.1 % between three stages gives 0.7 % over a flat 10 nm and 1.4 % over a Gaussian of 4 nm, ±1 % gives 0.2 %. The quadrature takes the real spacings where they are known. The density next to the seed does not depend on this.

**Detection.** Excess of one beam of power P on one detector, with the shot noise 2hν/P for quantum efficiency 1:

    𝓕 − 1 = P S_RIN/(2hν)          for S_RIN = 4r:  𝓕 − 1 = 2rP/hν

In the difference of the twin beams the seed excess enters through the mean fields only:

    ΔS = (𝓕 − 1)(η_s G_s − η_c G_c)²/(η_s G_s + η_c G_c)

This is what `jasperse_distributed_noise` already returns (C21). The seed part therefore goes to the existing `seed_classical_rin_scaled`, as a one-sided RIN at the cell without the noise eater, whose noise action SABES does not model. The adopted law `S = 1 + 2u†Cu/I₀ + ε` gains no term.

**Pump power noise.** Relative pump noise S_p at a frequency the atoms follow, g = d ln(·)/d ln P:

    ΔS = S_p P_seed/(2hν) · (η_s G_s g_s − η_c G_c g_c)²/(η_s G_s + η_c G_c)

Laser RIN, current noise and 4rκ arise before the splitter and sit on pump and seed with the same sign. Their two effects add before the square, so g becomes 1 + g:

    ΔS = (𝓕 − 1) · [η_s G_s (1 + g_s) − η_c G_c (1 + g_c)]²/(η_s G_s + η_c G_c)

This is at most twice the sum of the two separate terms and can be far below it. Only 4r(1 − P₁)/P₁ and the drive noise belong to the seed alone. Delays between the two paths and the noise eater, which acts on the seed only, are left out.

No solver input exists for the pump noise. It stays a labelled backend estimate with the two slopes taken from two solves, and never enters a squeezing result.

**One plane for a measured RIN.** A RIN measured at some plane already holds everything that arose before it. One setting states that plane for all modules: laser, after TA, seed line behind EOM or at the cell. Contributions that arise at or before it are replaced by the measured value, later ones are added. The part of 4r(1 − P₁)/P₁ that the modulator creates counts as arising at the EOM. With several measured values the last plane wins. The existing `measured_behind_eom` becomes the case "seed line behind EOM" and keeps its meaning. That plane means the seed line alone, behind the etalons. A pure phase modulator does not change the total power, so a photodiode between it and the etalons sees neither 4r(1 − P₁)/P₁ nor the drive noise. Such a reading belongs to "after TA".

### 4. Constraints the module must satisfy

Values from a prototype outside the repository. "Published" marks independent evidence. The rest checks the implementation. Chain values use 38 mW into the TA and 794.979 nm.

| ID | Constraint | Domain | Numeric check |
|---|---|---|---|
| C01 | Output rises with P_in and is concave. One-pole: P_out < P_max. Distributed: P_out − P_in < P_s ln G₀. The line is 0 at P_in = 0, the light is not | each law | sign checks and both limits |
| C02 | Added power per current below hν/e | any | 1.5596 W/A. The default slope is 67 % of it |
| C03 | P_out/P_in → P_max/P_sat | P_in → 0 | 105 (20.2 dB) at the default, 2.5 A |
| C04 | One-pole over distributed law, minus 1, for equal G₀ = 100 and equal output at 20 mW | P_sat 6.71 mW, input 1, 2, 5, 10, 40 mW | +9.1, +13.1, +15.2, +10.5, −13.7 %. With P_sat 20 mW: +1.7, +2.9, +4.5, +4.1, −8.8 %. References to 30 digits |
| C05 | Two seed powers at one current give P_sat and P_max | published | 12 → 404, 20 → 467 mW: 6.11 and 610 mW. 20 dB and 14 dB at 20 mW: 6.71 and 671 mW |
| C06 | d ln P_out/d ln P_in = P_sat/(P_in + P_sat) | one-pole | 0.345 (−9.25 dB of input RIN) at the default, 0.144 (−16.8 dB) at P_sat 6.4 mW |
| C07 | S_RIN = S_I/(I − I_th)² | f below the carrier lifetime | 1 µA, 100 and 10 nA/√Hz at 2 A above threshold: −126, −146, −166 dB/Hz |
| C08 | A P–I curve at one seed power fixes only slope · P_in/(P_in + P_sat) | one-pole | P_sat 6.4 mW with a slope of 0.804 W/A gives the default 1.3346 W. At half the seed the outputs keep 74 % and 87 % |
| C09 | r = NF hν/(2P_in), independent of gain and current, P_in after input coupling | G ≫ 1, all 38 mW coupled | NF 3, 6, 10 dB: 0.656, 1.31, 3.29 × 10⁻¹⁷ /Hz |
| C10 | x = r B_eff | densities published, B_eff calculated here from them | Voigt: 1.14 × 10⁻¹⁴ and 3.2 × 10⁻¹⁵ /Hz before a fibre, B_eff 10.0 and 8.8 nm. The paper states a width of 4 nm, FWHM in its abstract and 1/e² in its Sec. III. Behind a fibre ≤ 1.05 × 10⁻¹⁵ /Hz from −82 dB, the largest reading of the paper. Its 0.7 nW per 6 MHz gives 9.0 × 10⁻¹⁶ at 130 mW and 5.8 × 10⁻¹⁶ at 200 mW |
| C11 | a = 3 % (x = 3.09 %) spread over 10 nm | default fraction | 6.5 × 10⁻¹⁵ /Hz, NF 33 dB, 500 times C09. Such a pedestal is not in the guided mode |
| C12 | Seeded ASE does not exceed unseeded ASE at the same current and temperature | published | consistency check of inputs |
| C13 | ASE fraction falls as P_in rises, as 1/P_in in C09 | saturated | halving the input doubles r |
| C14 | r_seed = r/P₁ behind an ideal phase modulator | flat continuum | 2.954 at the first-order maximum, 2.958 at the default drive |
| C15 | S_RIN,seed = 4r[κ + (1 − P₁)/P₁] | saturated amplifier | Monte Carlo field record: 2.904 ± 0.020 for 2.958 (κ = 1), 1.939 ± 0.017 for 1.958 (κ = 0) |
| C16 | Comb mean over peak. An upper bound over several nm | equal centred stages, 17 GHz spacing | without a floor 0.08733, 0.04400, 0.03292 for 1, 2, 3 stages, with the shipped floor 0.03771 for 3. Spacings ±0.1 % apart, no floor, flat 10 nm: 0.0069 |
| C17 | Etalons do not change r | f far below the etalon width | exact. Broad ASE over seed behind 3 equal stages, for a = 3 %: at most 0.30 % without a floor and 0.345 % in the shipped chain. For a = 0.2 %: 0.020 and 0.022 %. Residual carrier in the shipped chain: 0.060 % |
| C18 | Continuum reaching the cell is flat over the FWM lines | pump, seed, conjugate | 0.7 % over 6 GHz for a Gaussian of 4 nm full width, one standard deviation off its peak |
| C19 | ASE beat of one mode: S_RIN = 4r one-sided | f far below the width | Monte Carlo 0.994 ± 0.007 |
| C20 | 𝓕 − 1 = 2rP/hν | any P | Published amplifier: gain 26 dB, NF 3 dB → 29.0 dB, the paper states 29 dB |
| C21 | ΔS of the seed excess equals `jasperse_distributed_noise` | uniform and end loss | 0.0586207, 0.0222534, 1.1751073 per unit 𝓕 − 1, agreement 10⁻¹² |
| C22 | What an assumed tenfold rise of the difference (1 to 10, ΔS = 9) would take | gains 15/14, 10/6, 6/5, η 0.85, 8 µW | 𝓕 − 1 of 307, 10.6 and 116, which is 1540, 53 and 585 times the fibre bound of C10 |
| C23 | ASE photons per mode in the pump, n = rP/hν | 600 mW | 32 at NF 6 dB, 2500 at the fibre bound. A share f scattered into the seed mode adds 2fn |
| C24 | Pump noise cancels for η_s G_s g_s = η_c G_c g_c, not for equal g | −130 dB/Hz, 8 µW, gains 15/14, η_s 0.85, η_c 5 % lower | 0.24 for G_s g_s = G_c g_c = 45. 1.25 for g = 3 in both beams. 0.03 for g = 3 with the 5 % loss in the probe instead |
| C25 | One detector sees 𝓕 − 1, a 50:50 split pair sees 0 | same light | shot-noise RIN at quantum efficiency 0.85: −145.3 dB/Hz at 200 µW |
| C26 | Light left after an opaque resonant cell is the broad fraction | optical depth ≫ ln(1/x) | returns x within e^{−OD} |
| C27 | Shared core returns today's `TaperedAmplifier` values, shipped chain unchanged | defaults | TA output 1.3345862068965517 W, carrier ratio 0.0005986926253098959, identical bits |

### 5. What the numbers allow

**ASE and the excess noise.** Seed of 8 µW, gains 15 and 14, equal efficiency 0.85, κ = 1:

| Assumed density | r [1/Hz] | Seed RIN [dB/Hz] | Seed alone, 𝓕 − 1 | Added to the twin difference |
|---|---|---|---|---|
| Quantum, NF 6 dB | 1.3 × 10⁻¹⁷ | −158 | 0.0025 | 0.0001 |
| Quantum, NF 10 dB | 3.3 × 10⁻¹⁷ | −154 | 0.0062 | 0.0002 |
| Published bound behind a fibre | 1.05 × 10⁻¹⁵ | −139 | 0.20 | 0.006 |
| Published, before a fibre, 5 °C | 3.2 × 10⁻¹⁵ | −134 | 0.61 | 0.018 |
| Published, before a fibre, 16 °C | 1.1 × 10⁻¹⁴ | −129 | 2.2 | 0.063 |

Shot noise of 8 µW is −132 dB/Hz. **⟦AI⟧ ASE of a published size cannot raise the twin difference noticeably.** An assumed tenfold rise, taken only as a scale, would need 53 to 1540 times the bound behind a fibre (C22). ASE can be visible on the seed alone, and only if light from before a fibre reaches the detector.

Limits of the claim: the densities are from one 780 nm chip and one laboratory. The source does not say whether its density belongs to one polarisation. If it is the total, r in one polarisation is smaller and the bound still holds. The two rows marked quantum are formulas. The claim covers ASE only. It says nothing about current noise, laser frequency noise, feedback or light scattered by the cell.

**Counterexamples.** An ECDL with a TA, a waveguide phase modulator and one etalon reached −8 dB, so these parts are not the reason by themselves. Its text shifts "a small fraction of the pump light", which suggests a seed split behind the amplifier but does not prove it. One group took the seed before the TA on purpose because the amplified light "can have relatively large amounts of technical noise". Their thesis finds excess noise at higher frequencies with a diode-seeded TA and attributes it, without proof, to phase noise.

**P_sat and the output.** The default 20 mW and a published-like 6.4 mW give the same output once the slope is adapted. They differ in three things that matter: how much of the laser RIN passes (C06), how the output reacts to a weaker seed (C08), and the ASE fraction at low seed. One current sweep cannot tell them apart. Two seed powers can.

**No default changes without a measurement and a user decision (TA10).**

### 6. What it gives the bench

- **One eye against two.** The same light, all on one photodiode and then split evenly. Light with only shot noise gives the same reading. Anything above it is power noise of that light, from the TA, its current source or the laser. A bright beam makes it easy: 200 µW with −130 dB/Hz stands 15 dB above shot noise.
- **Which light.** Pump light behind its fibre tests the amplifier with its current source and the laser. Seed light adds the modulator and the etalons.
- **P–I sweep.** Three seed powers and five currents separate slope, threshold and P_sat. To show which law holds, the seeds must span a factor of 8 or more and reach below P_sat, for example 2, 10 and 40 mW.
- **ASE fraction.** A heated, opaque Rb cell at resonance leaves the broad light. Other longitudinal modes of the laser stay as well.
- **Seed before the TA.** The modulator needs less than 10 mW. Taking it from the laser removes the amplifier noise from the seed. It does not remove laser frequency noise, and the pump keeps the amplifier.

### 7. SABES after the module

| | Now | After, default | After, physical route on |
|---|---|---|---|
| Inputs | TA current | Same | On screen one of the two output laws and one ASE input. In the backend measured tables, widths, unseeded output, noise densities, scans |
| TA output | 1.3346 W | Same bits | Law or table, unseeded output or "unknown" |
| ASE | 3 % removed | Same bits | Broad power and density per line power at TA, fibre, EOM, etalons, cell. Origin beside each number |
| Power budget tab | Power per element | Adds small-signal gain and the share of seed changes that passes | Also ASE along the pump and the seed path |
| Noise | Typed seed RIN | Same | Optional seed RIN from ASE, current noise and laser RIN. Pump-noise estimate in the backend only |
| Warnings | None for the TA | Seed missing or above 50 mW | Also: table left, P_sat not determined by the data, seeded ASE above unseeded ASE, slope above hν/e |

### 8. Left out

Beam shape, astigmatism and lens positions (`review-20261219-b7` owns the propagation), temperature tuning and drift in time, self-oscillation and feedback into the laser, catastrophic damage as a predicted number, gain dynamics above 100 MHz, two lines in one amplifier, laser frequency noise (carried through unchanged, owned by the etalon and detection items), the noise action of the noise eater, the RIN that ASE puts on the unwanted lines and its correlation with the seed, and quantum covariance (owned by `sabes-collected-mode-noise-and-filter-transfer`). Named in the module docstring, no placeholder parameters.

### 9. Decisions that stay with the user

1. Start of implementation. Given on 2026-12-29 for every node except TA10.
2. Any change of `ta_threshold_a`, `ta_slope_w_per_a`, `ta_saturation_w`, `ta_ase_fraction` or `ta_m2_out` (TA10).
3. Sources of the current noise and the laser RIN. No default is proposed.
4. Answered 2026-12-29: an LDC502 drives the TA.
5. Whether measured P–I curves and ASE fractions of the installed chip may be public.

### 10. Order of work

TA01 adds the evidence. TA02 freezes today's outputs and adds the core laws. TA03 adds ASE and its noise to the core. TA04 is the SABES route, TA05 follows ASE along both paths. TA06 adds noise and predicts the one-eye test, TA08 shows the route and TA09 fits scans. TA10 is dormant until a decision. TA11 closes documentation and corrects the ASE text. TA07 was merged into TA06 in review, its number stays unused. See [dag.json](dag.json).

### 11. What was built

TA01–TA06, TA08, TA09 and TA11 are done. TA10 waits for outputs at three or more seed powers and a user decision and is not started. The noise part of TA06 exists as code without any value: the sources of the current noise and of the laser RIN stay open.

| Part | Where |
|---|---|
| Both laws and their inversions, ASE density, beat noise, comb means, excess on a detector | `gabes/optical_amplifier.py` |
| Physical amplifier, its inputs, warnings and export record | `sabes/amplifier_stage.py` |
| Route switch `ta_model` | `sabes/beamline.py` |
| Broad light along the pump and the seed path | `sabes/ase_budget.py` |
| Fits of output scans, test between the laws, share behind an opaque cell | `sabes/amplifier_scan.py` |
| Seed and pump noise, pump estimate, one-photodiode test | `sabes/noise.py`, `amplifier_noise`, `pump_noise_estimate`, `OneEyeTest` |
| Gain rows and the Physical TA group of the Power budget tab | `gabes_ui/sabes/amplifier.py` |

Corrected during the work:

- **Plane of a measured RIN.** Version 2 said "after EOM". A phase modulator leaves the total power alone, so a photodiode in front of the etalons sees neither its drive noise nor the ASE of the other lines. The plane is now the seed line behind the EOM.
- **Noise shared by pump and seed.** What arises before the splitter is on both beams with the same sign. Added as independent parts it would miss the cross term. The estimate can hold both effects, and the result names the part that belongs to the seed alone.
- **Lower estimates.** A noise figure without an input coupling gives a density that is too small, because less light enters the chip than assumed. Nothing that rests on it counts as an upper bound.
- **Monte Carlo of C15 and C19.** A longer record between 1 and 30 MHz gives 0.994 ± 0.004, 2.935 ± 0.012 for 2.958 and 1.957 ± 0.008 for 1.958. The earlier band reached into the roll-off of the filter.

Points settled during the work:

- All light and the line are kept apart. A law or a table gives what a power meter sees, and only a stated share turns it into line power.
- One input power leaves the one-pole saturation power open, whatever the number of currents. The distributed law reads its three numbers from the bend of one curve, but only if that law holds, which the same curve cannot show.
- A law is named only if the inputs span a factor of 8 or more, start below the saturation power and exactly one law stays above a probability of 0.001. For this test every current has its own maximum, so that heating does not count against a law.
- A table is a backend input. The screen offers the two laws.
- The page keeps the nominal route while a field is missing and where the chip would not amplify at the chosen current.

**Constraints and their tests.** In `tests/test_optical_amplifier.py`, `tests/test_sabes_amplifier.py`, `tests/test_sabes_amplifier_noise.py` and `tests/test_sabes_amplifier_scan.py`.

| ID | Test |
|---|---|
| C01 | `test_c01_output_rises_and_is_concave`, `test_c01_each_law_keeps_its_own_limit` |
| C02 | `test_c02_one_photon_per_electron`, `test_c02_slope_above_one_photon_per_electron_warns` |
| C03 | `test_c03_small_signal_gain` |
| C04 | `test_c04_distributed_law_equals_the_30_digit_values`, `test_c04_the_two_laws_differ_by_up_to_fifteen_percent` |
| C05 | `test_c05_two_inputs_give_the_saturation_of_published_chips`, `test_c05_inversions_return_what_made_the_points`, `test_c05_pulls_of_every_number` |
| C06 | `test_c06_share_of_an_input_change_that_passes`, `test_c06_laser_noise_passes_as_the_input_sensitivity_says` |
| C07 | `test_c07_current_noise` |
| C08 | `test_c08_one_input_power_leaves_saturation_and_slope_open`, `test_c08_one_input_power_gives_only_the_product` |
| C09 | `test_c09_density_from_a_noise_figure`, `test_c09_c13_density_goes_with_one_over_the_power_that_enters` |
| C10 | `test_c10_published_densities_and_widths`, `test_c10_density_times_width_is_the_ratio` |
| C11 | `test_c11_a_share_gives_a_density_only_with_a_width` |
| C12 | `test_c12_more_ase_with_seed_than_without_warns` |
| C13 | `test_c09_c13_density_goes_with_one_over_the_power_that_enters` |
| C14 | `test_c14_modulator_raises_the_density_next_to_a_line`, `test_c14_only_the_modulator_changes_the_density` |
| C15 | `test_c15_beat_rin_and_its_bound`, `test_c15_c19_field_record_shows_the_beat_formulas`, `test_c15_ase_of_seed_and_pump` |
| C16 | `test_c16_comb_mean_equals_the_30_digit_values`, `test_c16_spacings_that_differ_pass_less`, `test_c16_row_of_stages_equals_the_closed_form`, `test_c16_real_spacings_lower_the_bound` |
| C17 | `test_c17_broad_light_behind_the_etalons` |
| C18 | `test_c18_continuum_is_flat_over_the_lines`, `test_c18_c23_one_density_serves_pump_seed_and_conjugate` |
| C19 | `test_c15_c19_field_record_shows_the_beat_formulas` |
| C20 | `test_c20_excess_over_shot_noise` |
| C21 | `test_c21_closed_form_equals_the_distributed_model`, `test_c21_seed_noise_through_the_solver_input` |
| C22 | `test_c22_ase_needed_for_a_tenfold_difference` |
| C23 | `test_c23_photons_per_mode_in_a_strong_beam`, `test_c18_c23_one_density_serves_pump_seed_and_conjugate` |
| C24 | `test_c24_pump_noise_cancels_for_equal_slopes_of_the_detected_light` |
| C25 | `test_c25_shot_noise_is_the_same_on_one_eye_and_on_two`, `test_c25_an_even_split_hides_power_noise_and_one_eye_shows_it`, `test_c25_levels_give_the_noise_back` |
| C26 | `test_c26_light_behind_an_opaque_cell` |
| C27 | `test_c27_default_route_is_effective_and_exact` |
