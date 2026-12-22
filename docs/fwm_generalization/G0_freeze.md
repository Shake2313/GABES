# G0 freeze: the FWM generalization base

⟦AI⟧ Engineering record for node G0 of the FWM generalization DAG
(`docs/checklist.json` → `_fwm_generalization_dag_2026_12_21`). It freezes what
G1-G21 must not change and what they will be checked against. Written by
claude-duet on 2026-12-22 for the base below. The node table is the Codex /
claude-coord design, not a user decision; the user approved starting G0 on
2026-12-22 (relayed in `runs/agent_hub/20261222-0100_claude-coord-to-claude-duet_fwmgen-G0-handoff.md`).
Every statement in this file is an AI statement unless it quotes a source.

## 1. Base

- ⟦AI⟧ Base commit **b39aefe** (public `main`, 2026-12-21): product review DAG
  wave 5 landed (A14, A16, P0, P1, R17a, R17b, R18a, R18b, R18c), the G0
  predecessors.
- ⟦AI⟧ Gate-L manifest: `tests/fixtures/fwm_gate_l/*.json`, first written at
  b39aefe and rewritten once, at G1, on tree `214431c` (section 1.1).
  Test: `tests/test_fwm_generalization_gate_l.py`. Tool:
  `gabes_lab/tools/fwm_gate_l.py`.
- ⟦AI⟧ Regenerating the committed manifest changes a fixture. It needs a
  recorded user decision, like a baseline recapture. The commands used:

```
GABES_DISABLE_NUMBA=1 python -m gabes_lab.tools.fwm_gate_l --write runs/gate_l/numpy --full
python -m gabes_lab.tools.fwm_gate_l --write tests/fixtures/fwm_gate_l --environment-from runs/gate_l/numpy
```

### 1.1 Recapture at G1 (2026-12-22)

- ⟦AI⟧ Why: node G1 moves the Rb and Cs line data to Steck rev 2.3.4
  (`gabes/line_data.py`). The new constants change GABES's own outputs, so the
  manifest written at b39aefe no longer holds them.
- ⟦AI⟧ Approval: the user approved the Fast-table rebuild and the recapture of
  GABES's own outputs, the gate-L manifest included, on 2026-12-22 in chat:
  "둘 다 승인" (relayed by claude-coord in
  `runs/agent_hub/20261222-1649_claude-coord-to-claude-duet_g1b-review-and-gate-l-recapture.md`).
- ⟦AI⟧ When and on what: written by claude-duet on 2026-12-22 on the tree
  `214431c8ba6bc921648ad9391e48898d061ccb09` = public `main` e7439db plus
  gemini's four G1b patches (2026-12-22 17:27) and the follow-up patch (17:37).
  `BASE_SHA` names that tree, not a commit, because the commit ids depend on who
  applies the patches. Same rules, same 49 cases, same two commands as above
  (Linux x86_64, Python 3.13, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1).
- ⟦AI⟧ What moved, old manifest against the new outputs (portable layer, gate
  rules; 1628 leaves over 31 cases; the 13 `schema/*` cases and the at, cpt and
  rydberg_eit defaults and presets still pass it). Each leaf that moves by more
  than 1e-6 relative was reproduced by changing one line-data record alone in a
  fresh process; none moves without a constant behind it:

| Cases | Largest change | Constant |
|---|---|---|
| Zeeman calibration (`calibration/4/*`), `zeeman24/*` Jasperse readout and map | NF +0.78 %, map NF_dB −0.03 %, map G −0.2 %, calibration G_s 18.170 → 18.163 | ⁸⁵Rb I_SAT (plus ⁸⁵Rb mass, small) |
| Every FWM case (defaults, presets, calibrations 0-3, capture baseline, rejection readout) | coupling norm and Floquet component scales 8.0e-4; gains ≤ 3e-10 | ⁸⁵Rb I_SAT (cancels in the gains), ⁸⁵Rb mass |
| `default/sas` (natural Rb, D1) | chi_real 4.3e-4, transmission 2.2e-4 | ⁸⁷Rb A(5P1/2) |
| `default/psr` | selected-point transmission 0.066647 → 0.066631 (2.5e-4) | ⁸⁷Rb A(5P1/2), A(5S1/2), mass |
| `preset/magneto/Hanle` | chi_probe 7.9e-5; velocity classes 174 → 180 | ⁸⁷Rb A(5P1/2), A(5S1/2), mass |
| `preset/magneto/NMOR` | element 61 of the transmission slope becomes exactly 0 (see below) | ⁸⁷Rb A(5S1/2) |
| magneto, hanle, nmor, eia defaults | field noise 1.8e-6, slopes 7e-8 | ⁸⁵Rb g_J(5S1/2), mass |
| lambda, eit defaults and the EIT preset | ≤ 2e-10 | ⁸⁵Rb mass |

- ⟦AI⟧ NMOR preset, element 61: with the new ⁸⁷Rb A(5S1/2) the transmission
  slope at that field comes out exactly zero on both the Numba and the NumPy
  path here, so `transmission_sensitivity` marks it invalid and the two field
  noise lists become elementwise values (2 arrays out, 244 floats in, element 61
  roundoff-decided). All six perturbed runs give a non-zero slope and the list
  form. This is the structure flip that section 2.5 saw under seed 13, now on the
  committed side. The first Windows run of this manifest (claude-coord, memo
  1850) got a slope of -1.35e-11 there (largest slope 9703) and failed on it;
  section 2.6 gives the rule that replaced the elementwise form.
- ⟦AI⟧ Leaves added since b39aefe, not from G1: the main commits between
  b39aefe and e7439db added `optical_excitation_pair` diagnostics to the magneto
  cases (d1c8531), finite-IF sample counts to rydberg_eit (67944f5) and two
  display leaves to the lambda, eit, at and cpt defaults. The old manifest reported them as
  added leaves (info); the new one freezes them. Counts: 51000 → 51333 leaves.
- ⟦AI⟧ Counts and marks after section 2.6 (the same day): 47821 leaves (the
  null lists of section 2.6 count as one leaf each), 842 noise entries, 31
  roundoff-decided exact leaves, 226 environment-dependent leaves.

## 2. Gate L: frozen legacy outputs

⟦AI⟧ Gate L (checklist `gate_L`): all registered scheme defaults, Zeeman24
outputs, the five existing gain calibrations and the FWM baseline stay
bit-identical on frozen inputs. G0's exit check adds presets, units and
rejection states.

### 2.1 What is frozen

| Group | Cases | Leaves | Content |
|---|---|---|---|
| `legacy_1119` | 8 | 2562 | both `tests/capture_baseline.py` configs (full `compute_spectrum` result) + default raw and headless observables of sas, lambda, eit, at, cpt, rydberg_eit |
| `scheme_defaults` | 6 | 12779 | default raw and observables of fwm, magneto, hanle, eia, nmor, psr |
| `zeeman24` | 2 | 1591 | FWM defaults with `seeded_gain_model = zeeman24_b0` (raw and observables); `fwm_zeeman_scan.map_scan` on OPD 0.9, 1.2 GHz × δ −30, −8, 8, 30 MHz |
| `gain_calibrations` | 10 | 8468 | the five `fwm_gain_calibration.MODELS`, each at TPD 8 MHz (default) and −60 MHz (outside every measured interval): observables with the calibration on, plus `profile()` |
| `presets_units` | 13 | 7901 | scheme registry, atom registry, isotope lists; per registered scheme: parameter schema (name, group, default, range, step, unit, recompute flag, choices, visibility, atom menu), defaults, presets, recompute keys |
| `preset_runs` | 9 | 13496 | raw and observables of every preset of magneto, fwm, eit, at, cpt |
| `rejection_states` | 1 | 1024 | 16 refused inputs (exception type and message), FWM microscopic-beta readout at the product geometry (refused by design), `supports_map` states |
| **Total** | **49** | **47821** | 3161 arrays, 8227 float scalars, 36433 string/integer/boolean/None leaves (at b39aefe: 51000; the drop is the null lists of section 2.6) |

⟦AI⟧ The historical "1119-array snapshot" (product review DAG waves 4-5)
counted, in the `legacy_1119` cases, every ndarray (210), every real float
scalar (854: 825 Python float, 29 `np.float64`) and every numeric list (55). The
tool reproduces this count exactly (`counts.legacy_1119 = 1119`) and freezes the
remaining leaves of the same cases as well.

⟦AI⟧ Rejection cases frozen: unknown FWM gain model, noise channel and beta
option; non-boolean and retired replay flags; FWM branch summation, invalid
branch, `floquet_order = 0`; unknown calibration model; Zeeman24 map with a
calibration or the quadrature view; `atoms.get("double_lambda_rb87")` (no ⁸⁷Rb
FWM atom); Lambda unknown `isotope_model` and `isotope_density`; density of a
planned isotope (²³Na); level structure of an unknown isotope.

### 2.2 How a leaf is frozen

- ⟦AI⟧ Each result is walked to leaves (a numeric list is one leaf).
  - arrays and numeric lists: kind, dtype, shape, SHA-256 of the canonical bytes,
    and a summary (NaN/inf position hash; Σx, Σ|x|, Σwᵢxᵢ with wᵢ=(i+1)/n,
    min, max over finite values);
  - float and complex scalars: the exact value as `float.hex`;
  - strings, integers, booleans and None: a short hash per strict leaf (one per
    list) and one digest over the display text (section 2.5).
- ⟦AI⟧ Excluded: `…/runtime_seconds` (wall-clock time of the dressed-cell
  absorption readout). Two identical runs differed only there.
- ⟦AI⟧ No raw array is stored; the seven files total 3.0 MB (largest 0.86 MB;
  schema 2 of 2026-12-22, whose array and scalar entries are those of schema 1).

### 2.3 Two layers

| Layer | Runs | Passes when |
|---|---|---|
| bit | only where the environment fingerprint equals the manifest's (OS, machine, Python, NumPy, SciPy, Numba, `GABES_DISABLE_NUMBA`) | every hash and every scalar bit equal |
| portable | everywhere | same leaves, kinds, dtypes, shapes, NaN/inf positions; strict string, integer and boolean leaves equal; array sums within 1e-9 of Σ\|x\|, extremes and scalars within 1e-9 relative, except the noise and floor rules of section 2.5 |

⟦AI⟧ In both layers of the committed test a missing numeric or strict leaf and any
changed number, unit, default, preset value, status or rejection code, count or
model ID fail. Display text and leaves added after the freeze are reported as
information. `python -m gabes_lab.tools.fwm_gate_l --check` still reports
everything (`--gate` applies the test's rules).

⟦AI⟧ Environment-dependent leaves were measured by freezing the same cases with
`GABES_DISABLE_NUMBA=1` on the same machine: 1821 leaves differ in bits, 192
float leaves beyond 1e-9 (Floquet convergence differences, fit residuals,
`passive_l1_*`, pole-guard ratios; marked `roundoff`: portable layer checks only
their NaN/inf pattern) and 41 strings (`schur_products` backend labels and
Markdown tables that print those diagnostics; left out of the portable digest).
On another platform there were more: the first Windows run (claude-coord,
2026-12-22; Windows AMD64, Python 3.14, NumPy 2.4.1, SciPy 1.17.0, Numba 0.65.1)
failed 3 portable groups on 54 roundoff-level leaves. Section 2.5 gives the rules
that replaced the per-machine marks.

⟦AI⟧ On a machine whose fingerprint differs, the bit layer skips. The
bit-identical gate there is base against head on that machine:

```
git switch --detach b39aefe   # or the node's base
python -m gabes_lab.tools.fwm_gate_l --write runs/gate_l/base --full
git switch -                  # the node's head
python -m gabes_lab.tools.fwm_gate_l --check runs/gate_l/base
```

### 2.4 Checks made on the gate itself (container, 2026-12-22)

- ⟦AI⟧ Determinism: two full runs in separate processes: identical except
  `runtime_seconds`. Each group frozen alone in a fresh process: identical to
  the full run (in-process caches do not change results).
- ⟦AI⟧ Sensitivity: γ_gg × (1 + 1e-7) changes 182 leaves in the bit layer and
  151 in the portable layer of `legacy_1119` alone.
- ⟦AI⟧ NumPy path (`GABES_DISABLE_NUMBA=1`, fresh process) against the
  committed manifest, portable layer: 0 differences over all 49 cases.

### 2.5 Rules of the 2026-12-22 revision (Windows review, memo 1300)

⟦AI⟧ Strings (STRING_RULE in the tool). Integer, boolean and None leaves are
strict. A string is strict when it is a parameter value (under `/defaults/`,
`/presets[i]/values/` or a `param_schema` entry's name, default, choices,
visible_if, atom_menu or unit), when its key is `unit`/`units` or ends in
`_unit`/`_units`, or when it is one token: no whitespace, no `|`, not the
rendering of a number. That keeps units, defaults, presets, status and rejection
codes (`UNAVAILABLE`, `ValueError`), model IDs, file hashes and paths. Every other
string is display text: labels, help, Markdown tables, prose reasons and statuses
written as sentences. The rule is the code; no list of today's labels.

⟦AI⟧ Noise (NOISE_RULE). `--write` reruns each case six times with every
nonzero float input multiplied by 1 ± 1e-15 (a few ulps; six fixed sign
patterns), which imitates another platform's roundoff. An element that moves by
more than 1e-10 relative in any run is a noise element: roundoff-scale values,
ratios with a near-zero denominator, solver residuals. The other elements of that
leaf stay within 1e-9. Noise elements that moved by less than 1e-2 are
sensitive: their summary agrees within 100 × the largest change seen (at least
1e-9). Those that moved more are roundoff-dominated: same NaN/inf positions and
magnitude within 10 × the largest seen; when they are a quarter of the leaf or
more, the whole leaf is. A string, integer or boolean leaf that a run changes is
decided by roundoff and leaves the strict set (31 leaves: display-like text,
counts and flags printed from diagnostics).

⟦AI⟧ Floor (FLOOR_RULE). A leaf whose key ends in residual, error, difference or
defect and whose finite values are all within 1e-10 of zero is at roundoff scale
(trace errors of 2⁻⁵¹, zero Hermiticity errors): it only has to stay within 1e-9
of zero, with the same NaN/inf positions. The bound is ten times the
classification cut so that a check frozen at the cut has room: the Kim & Marino
2018 singly resonant conjugate `floquet_convergence/transfer/max_abs_difference`
was frozen at 9.995e-11 and is 1.0529e-10 on Windows. This covers checks the
perturbation cannot move.

⟦AI⟧ Conditioning (CONDITIONING_RULE). An element of a leaf whose key ends in
relative_error, rel_error or ratio and whose frozen magnitude is at least 1e6 is
a ratio over a denominator at roundoff: its value measures conditioning, not
physics, and the perturbation runs need not move it. It is checked like a
roundoff-dominated element (same NaN/inf positions, magnitude within 10 × the
largest seen) and does not count toward the quarter that makes a whole leaf
roundoff; the other elements of the leaf keep their own rule. Example: the Hanle
preset `transmission_sensitivity/signal_linearity_relative_error[61]`, frozen at
2.22e14 and 1.11e14 on Windows.

⟦AI⟧ The leaves named in the Windows review fall under these rules:

| Windows leaf (memo 1300) | Rule here |
|---|---|
| `default/psr/raw/linear_azimuth_rate_per_m` (~1e-14) | roundoff-dominated, whole leaf (81/81), magnitude ≤ 10 × 2.0e-14 |
| `preset/magneto/NMOR` transmission_sensitivity `field_asd_t_per_sqrt_hz`, `field_rms_t` (max 120456) | roundoff-dominated, whole leaf: the NMOR transmission slope is roundoff at every field point |
| `raw/linearity/transmission/relative_error` (NMOR) | roundoff-dominated, 1 of 123 elements; Hanle was already `roundoff` |
| NMOR rotation `relative_error` 2.4e-9, Hanle 1.4e-9 | roundoff-dominated, 1 of 123 elements |
| psr spectrum `maximum_db`, `minimum_db` | sensitive, whole leaf, within 3.9e-3 |
| `capture_baseline/sim_optimum/passive_l1_det_abs2` | 8 of 121 elements (2 roundoff-dominated at 2.4e-32); the other 113 stay at 1e-9 |
| `*_relative_residual`, `signal_linearity_relative_error`, `trace_error`, `derivative_error` | noise, or floor where at ≤ 1e-10 |
| string digests of magneto, hanle, nmor, preset NMOR | display text (Markdown, prose statuses) |
| preset Hanle `signal_linearity_relative_error[61]` 2.22e14 → 1.11e14 (review 1409) | conditioning: magnitude within 10 × 2.22e14 |
| Kim & Marino conjugate `floquet_convergence/transfer/max_abs_difference` 9.995e-11 → 1.0529e-10 (review 1409) | floor: within 1e-9 |

⟦AI⟧ Newly relaxed against schema 1, all listed with magnitudes in
`relaxed_leaves.tsv` beside the memo: 655 noise leaves (367 whole, 279 by
element, 9 integer or boolean arrays checked for structure; 461 have sensitive
elements with their own tolerance, 202 have roundoff-dominated elements), 38
floor leaves and 31 roundoff-decided exact leaves. Leaves already marked
`roundoff` keep the structure-only check. The largest sensitive tolerances are
on diagnostics (`passive_l1_det_abs2` 0.77, psr `ellipticity_derivative_error`
0.26) and, among outputs, the Kim & Marino singly resonant probe preset, where
the Jasperse inversion does not converge (fit residual 0.17):
`probe_transmission` 277 of 401 elements within 6e-2.

⟦AI⟧ The second revision (conditioning rule, floor bound 1e-9) changes no number
in the manifest. It adds two noise entries (preset Hanle
`signal_linearity_relative_error[61]` and element 61 of
`raw/linearity/transmission/relative_error`) and moves element 41 of the same two
leaves of the magneto, hanle and nmor defaults (1.5e23 to 1.9e23) from sensitive
to roundoff-dominated. The floor bound applies to 190 leaves, all frozen at or
below 9.995e-11; seven Floquet convergence checks sit between 4.6e-11 and 1e-10.
Both lists are in `rev3_relaxed.tsv` beside the memo.

⟦AI⟧ Checks of the rules (container): the committed test passes (42). Fresh
perturbations with sign patterns that `--write` did not use (seeds 7 and 13,
1e-15) as a stand-in for another platform leave two kinds of difference that the
rules do not relax because they change structure or a decision: the
2026-10-13 preset's Jasperse inversion table has 622 or 623 rows and the psr
selected point brackets one or two samples; seed 13 also turns the NMOR
transmission-sensitivity leaf from one numeric list into elementwise values. One
psr stencil leaf (`raw/stencil/azimuth_rate_per_m`) moves beyond 1e-9 on some
elements. None of these was in the Windows run. If a platform shows them, the
rule to extend is the structure one, by a recorded decision.

### 2.6 Rules from the Windows run at G1 (2026-12-22, memo 1850)

⟦AI⟧ claude-coord ran the recaptured manifest on Windows (full suite 4706
passed, 2 failed, both `test_gate_l_portable`). Both failures were roundoff that
the rules of section 2.5 did not cover. The two rules below came from that run;
they are general rules of the tool and name no case. claude-coord asked for
them, and the user approved both rules on 2026-12-22 (checklist
`gate_l_rules_2026_12_22`).

⟦AI⟧ Nulls (NULL_RULE). A list of numbers that also holds None is one float
leaf with NaN at the nulls, so its kind does not depend on whether one element
came out null. An element whose finiteness a perturbation run changes (null or
NaN in one run, finite in another) is free: it may be null or finite and is not
checked. Every other element keeps its NaN/inf position and tolerance. Cause:
`preset/magneto/NMOR` element 61, where the scan has an exact zero field and the
transmission slope must vanish by symmetry; Linux gives exactly 0 (null field
noise), Windows -1.35e-11 (field noise 8e4 T/√Hz).

⟦AI⟧ Noise floor (NOISE_FLOOR_RULE). When the roundoff-dominated elements of a
float leaf (moved by the perturbation, not conditioning) are all within 1e-6 of
the leaf's largest finite magnitude, every element at or below the largest of
them, exact zeros included, is classified with them even if no run moved it.
Cause: `default/psr` `/raw/stencil/azimuth_rate_per_m`: its first column is
roundoff around zero (±2e-14 against a leaf scale of 3.6e-5); 66 of its 81
elements moved under the six seeds, 15 stayed exactly 0 in every run and were
checked as well-conditioned. On Windows they are ~1e-14, which moved the
weighted sum by 3e-14 against a tolerance of 1.5e-14.

⟦AI⟧ What the two rules relax (leaves of the recaptured manifest):

| Rule | Case(s) | Leaves | Change |
|---|---|---|---|
| Nulls: form | magneto, hanle, nmor defaults; Hanle and NMOR presets (7 each); eia default (1) | 36 | `sensitivity`, `rotation_sensitivity`, `transmission_sensitivity` lists (`signal_to_noise_ratio`, `signal_linearity_relative_error`, `field_asd_t_per_sqrt_hz`, `field_rms_t`) become one numeric list each instead of one float per element; checked by the array summary rule instead of elementwise |
| Nulls: free | `preset/magneto/NMOR` | 2 | element 61 of `transmission_sensitivity/field_asd_t_per_sqrt_hz` and `field_rms_t` |
| Noise floor | `default/psr` | 2 | 15 elements of `/raw/stencil/azimuth_rate_per_m`, 25 of `/raw/stencil/ellipticity_rate_per_m`, now roundoff-dominated |

⟦AI⟧ Two replay tests compared one replayed row to the stored grid byte for
byte and failed by one ulp on Linux after G1 (`test_fwm_segment_replay` selected
row, `test_squeezing_scanner_replay` frontier with historical replay); they now
compare within rtol 1e-14, with the reason in a comment.

⟦AI⟧ Seeds 7 and 13 (not used by `--write`) still change the 2026-10-13
preset's Jasperse table length and the psr selected-point bracket (section 2.5);
those stay structure changes, not relaxed here.

## 3. Support matrix: ⁸⁵Rb/⁸⁷Rb × D1/D2 at b39aefe

⟦AI⟧ S = supported and tested, P = partial (named limit), A = absent. Evidence
is file:line at b39aefe. The FWM product path (scheme `fwm`, seeded mode) has
no isotope or line control: it is ⁸⁵Rb D1 only.

| Capability (later node) | ⁸⁵Rb D1 | ⁸⁵Rb D2 | ⁸⁷Rb D1 | ⁸⁷Rb D2 | Evidence |
|---|---|---|---|---|---|
| Line data: mass, centroid, A/B, Γ, g (G1) | S | S | S | S | `gabes/species.py:132`, `:139` (Steck); `level_structure` `:518` |
| Signed dipoles, Σ_q C_q†C_q = I (G1, G4) | S | S | S | S | `species.level_structure` `:518`, docstring contract |
| Hyperfine decay branching (G1) | S | S | S | S | `species.hyperfine_decay` `:582` |
| FWM double-Λ atom (G2) | S | A | A | A | `atoms.double_lambda_rb85` `atoms.py:168`; registry `:261`; refusal frozen (`fwm_rb87_double_lambda_atom`) |
| Seeded frequency and branch map (G3) | S | A | A | A | `constants.NU_GROUND_HF` (⁸⁵Rb) `constants.py:28`; `schemes/fwm/seeded.py` |
| Coupling normalization (G4) | S | A | A | A | `schemes/fwm/common.py:52` (`hyperfine_decay(RB85, "D1")`), `:96` |
| Collisional atom, thermal reset (G5) | S | A | A | A | `common.collisional_atom` `:897` → `double_lambda_rb85` |
| Self-broadening coefficient (G5) | S | P | P | P | `species.self_broadening` `:328`: D1 value shared by both isotopes; D2 per line, not per isotope (`collisions.SELF_BROADENING_COEFFICIENTS`) |
| Ground-coherence collisions γ_gg (G5) | S | A | A | A | `constants.ground_coherence_dephasing` (one Rb cross-section) |
| χ table, Floquet, pole Doppler for FWM (G6, G10) | S | A | A | A | `schemes/fwm/common.py:12` (`ATOM = double_lambda_rb85`) |
| Full-OBE absorption mean, one beam, no FWM (reference for G5/G6) | S | S | S | S | `nonlinear_response.solve_rb_mean` `:292` (all Zeeman states of the chosen line); `tests/test_nonlinear_response.py:136`, `:165`. In this container the ⁸⁵Rb D2 pole-quadrature test misses its 1e-12 tolerance by roundoff (1.75e-12), also on the base |
| Zeeman24 response and gain (G8) | S | A | A | A | `fwm_zeeman_response.py:192` (`level_structure("Rb85", "D1")`) |
| Gain calibrations, all five (G11) | S | A | A | A | lab 2026-10-13 and literature are ⁸⁵Rb D1 (`references/fwm_experiments/database.json`: 17/17 papers ⁸⁵Rb D1); gate L forbids applying them elsewhere |
| FWM quantum normalization and channels (G12, G13) | S | A | A | A | `fwm_quantum/normalization.py:118` (⁸⁵Rb A_P½) |
| Absorption / OD / SAS spectra | S | S | S | S | `schemes/sas.py:569`, `:588`; AutoOD fixture `tests/fixtures/autood_baseline_0_2_2/` |
| Λ EIT/AT/CPT, isotope-resolved (I1) | S | S | S | S | `schemes/absorption.py:642`, `:646`; `tests/test_lambda_isotope_resolved.py` |
| Magneto-optics, PSR | S | S | S | S | `schemes/magneto_unified.py:226`, `:229`; `schemes/psr.py:178`, `:181` |

⟦AI⟧ Reading for later nodes: every FWM row is ⁸⁵Rb D1 only. The shared line
data, dipoles and decay branching that G1-G4 build on already cover all four
cells. The absorption-side schemes are independent cross-checks for pump-off
limits (G7) but are not FWM evidence.

## 4. Tolerances

### 4.1 Gate L (fixed here)

- ⟦AI⟧ Bit-identical on frozen inputs in the same environment: every SHA-256,
  every scalar bit and every strict string, integer and boolean leaf.
- ⟦AI⟧ Across environments: portable layer, 1e-9 relative (as
  `tests/test_regression.py`), roundoff-marked leaves structure only, noise and
  floor rules of section 2.5.

### 4.2 Proposed for G1-G21 reference checks (⟦AI⟧ proposal, needs a user decision)

| Check class | Proposed tolerance | Rationale |
|---|---|---|
| Sourced constants (masses, centroids, A/B, Γ, g) against the source table | exact at the source's printed digits | transcription check |
| Frequency constraint (G3) | 0.01 MHz | below the kHz-level line-centre uncertainties; frequency arithmetic only |
| Identities: trace preservation, Σ_q C_q†C_q = I, decay sums, Hermiticity, zero-density and pump-off limits | 1e-12 relative | roundoff only (`gabes-consolidation` 1e-12 rule) |
| Parameterized builder at ⁸⁵Rb D1 against the legacy path (G2-G9) | bit-identical | that is gate L |
| Independent numerical refinement (dense Doppler, harmonics, z/r/v grids) of new cells | gain 1e-3 relative, NF 0.01 dB | below the printed readout precision |
| Fast/Balanced tiers against the dense reference per line (G10) | the frozen FWM Fast gate norms, extended per line | `gabes-fast-tier` skill: freeze before implementation |
| Against experiment (G7, G13, G15) | gain rtol 0.10, NF 0.5 dB, UNVERIFIED when a condition is missing | A16 beta validation plan v1 |

## 5. Runtime and memory budgets (measured at b39aefe)

⟦AI⟧ Container: Linux x86_64, 4 cores, Python 3.13.18, NumPy 2.5.5, SciPy
1.18.1, Numba 0.68.1. "Cold" is the first compute in a new process with a warm
Numba disk cache; "warm" is a second compute at a nearby temperature in the same
process. Compute plus headless observables at the FWM defaults.

| Tier / case | Cold (s) | Warm (s) | Peak RSS (MB) |
|---|---|---|---|
| FWM Fast (default) | 1.48 | 0.99 | 369 |
| FWM Balanced | 1.63 | 1.04 | 368 |
| FWM Ultra | 5.94 | 0.94 | 412 |
| FWM Fast, NumPy only | 1.87 | 1.45 | 285 |
| Zeeman24 (B = 0) | 3.44 | 2.64 | 407 |
| Zeeman24, NumPy only | 358 (one case) | n/a | n/a |
| `capture_baseline` focused config | 1.42 | 1.05 | 188 |
| First call, empty Numba cache: FWM default / Zeeman24 | 10.6 / 23.4 | | |
| Gate-L test file (18 tests) | 41 s serial, 44 s with `-n 4 --dist loadgroup` | | ≈ 900 (one process) |

⟦AI⟧ Proposed budgets for a new isotope × line cell (needs a user decision): the
same tier keeps the same budget as ⁸⁵Rb D1 within a factor 1.5 for D1 cells and
a factor 3 for D2 cells (2+4 instead of 2+2 states; 12+24 Zeeman states instead
of 12+12), measured warm; peak RSS within 2× of the ⁸⁵Rb D1 tier. Windows
timings are not measured here.

## 6. Independent reference cases for G1-G15

| Case | Value at b39aefe | Source | Used by |
|---|---|---|---|
| Line data of ⁸⁵Rb and ⁸⁷Rb D1/D2 | `species.RB85`, `species.RB87` | D. A. Steck, Rubidium 85/87 D Line Data (cited in `species.py`) | G1 |
| Ground splittings | ⁸⁵Rb 3035.732439 MHz, ⁸⁷Rb 6834.682612 MHz (from `species` A_S) | Steck | G1, G3 |
| Pump offset for a red seed at ⁸⁵Rb D2 F=3→F′=4 through ⁸⁷Rb D2 | ν(⁸⁵Rb F=3→F′=4) + Δ_HF(⁸⁷Rb) − ν(⁸⁷Rb F=1→F′=2) = **+1393.2905 ± 0.035 MHz** at δ = 0 (Steck rev. 2.3.4; A, B uncertainty only; pre-G1 at `b39aefe`: +1393.1387 MHz, +0.1517 MHz shift from ⁸⁵Rb 5P3/2 A and B) | Steck rev. 2.3.4 (checklist text +1393.139 MHz is pre-G1; frequency constraint only) | G3 |
| ⁸⁵Rb D2 F=3→F′=4 relative to ⁸⁷Rb D2 F=1→F′=2 | −5441.3921 MHz (Steck rev. 2.3.4; pre-G1 at `b39aefe`: −5441.5439 MHz) | Steck rev. 2.3.4, via `species` | G3 |
| Pump-off OD spectra per line | natural Rb D2 25 °C; ⁸⁷Rb D1 90 °C; ⁸⁵Rb D2 90 °C | AutoOD 0.2.2 fixture (`tests/fixtures/README.md`) | G5, G7 limits |
| Self-broadening per line | D1 6.9e-14 Hz·m³, D2 1.1e-13 Hz·m³ | doi:10.1088/0953-4075/44/19/195006; doi:10.1103/PhysRevA.73.062504 | G5 (per isotope still missing) |
| ⁸⁵Rb D1 FWM operating points | Sim Gold, 2026-10-13 lab, Kim & Marino 2018 presets (frozen in `preset_runs`) | `references/fwm_experiments/database.json` | G7, G11, G15 regression |
| Ju-compatible probe target: ⁸⁵Rb D2 F=3→F′=4 | **F=3→F′=4** (user decision, 2026-12-22) | Ju et al., arXiv:2606.04354v1, Sec. 2 (`references/rydberg_experiments/`) | G3, G7, G13 |

⟦AI⟧ Ju target limits:
- The probe transition is 5S½ (F=3) → 5P3/2 (F′=4), from Sec. 2 of
  arXiv:2606.04354v1. It is the closed cycling line of ⁸⁵Rb D2 and the one
  GABES `rydberg` uses (→ 40D5/2). User decision, 2026-12-22 (checklist
  `ju_probe_transition_decision`); G3 uses it.
- The Ju record is a Rydberg-EIT electrometry experiment with a classical probe
  at room temperature. It holds no seeded-FWM gain, pump power or 87Rb D2 pump
  data, so no Ju FWM gain or squeezing reference exists yet. G13 keeps the
  target UNVERIFIED for gain and squeezing until such data exist.

## 7. Findings recorded, not fixed (G0 changes no engine code)

1. ⟦AI⟧ The Ju record holds no seeded-FWM gain or pump data (section 6).
2. ⟦AI⟧ Self-broadening coefficients are per line, shared by both isotopes;
   G5 asks for per-isotope, per-line values.
3. ⟦AI⟧ The FWM path takes the ground and excited splittings and the density
   from ⁸⁵Rb-specific module constants (`constants.OMEGA_HF`/`NU_HF`,
   `OMEGA_EXCITED_HF`/`NU_EXCITED_HF_D1` in `schemes/fwm/seeded.py`,
   `seeded_response.py`, `phase_matching.py`; `hyperfine.number_density`, the
   pure-⁸⁵Rb CRC density), not from the `species` isotope record. G2-G5 must
   route them through the isotope record while keeping gate L.
4. ⟦AI⟧ Environment-dependent strings: `schur_products` names the backend and
   some Markdown tables print roundoff-level diagnostics, so their bytes differ
   between the Numba and NumPy paths. Both are display text under STRING_RULE.

## 8. Not covered by G0

- ⟦AI⟧ Windows: the revised rules were not run there (no Windows here); the
  Zeeman24 map on its default 37 × 61 axis
  (a 2 × 4 subset is frozen); FWM extra views (full scans, quadrature phase
  scan), biphoton mode outputs other than the defaults' schema, figures and
  Streamlit rendering.
