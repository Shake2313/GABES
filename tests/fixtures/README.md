# Test fixtures

⟦AI⟧ Copies of archive-side records that main tests still need after the repository split
(docs/repo_restructure/README.md, S2). User decision 2026-11-09: keep the magneto frozen-reference
regression tests in main by copying their reference code. The sources remain unchanged in the
archive repository at tag `pre-split-2026-11-09`; the record folders there are the authority.

Rules: copy, do not edit, unless the table names the adaptation; `.gitattributes` keeps bytes.
Record-generation entry points in the copied `validation.py` modules still name archive paths and are
not used by the tests.

| Fixture | Source at `pre-split-2026-11-09` | Source SHA-256 | Copy | Used for |
|---|---|---|---|---|
| `atomic_qrt.py` | `analysis/grand_challenge/reference/atomic_qrt.py` | `517f7abbb9b45d40…` | byte copy | tests/test_psr_spectrum.py: independent QRT ordered-spectrum reference |
| `fwm_experiment_20261022/gain_profile.json` | `analysis/fwm_experiment_20261022/gain_profile.json` | `837d13630d1ff2eb…` | byte copy | tests/test_fwm_experiment_gain.py: reference model and fitted arm coefficients |
| `magneto_speed_20261030/before_magneto_multilevel.py` | `analysis/magneto_speed_20261030/before_magneto_multilevel.py` | `c4c647b0792ef9dd…` | byte copy | frozen pre-speed-patch backend |
| `magneto_speed_20261030/before_magneto_unified.py` | `analysis/magneto_speed_20261030/before_magneto_unified.py` | `8df979dd13c06001…` | byte copy | frozen pre-speed-patch scheme |
| `magneto_speed_20261030/validation.py` | `analysis/magneto_speed_20261030/validation.py` | `a1365d698de6cca1…` | byte copy | loader and comparison helpers |
| `magneto_optical_assembly_20261030/before_magneto_multilevel.py` | `analysis/magneto_optical_assembly_20261030/before_magneto_multilevel.py` | `bf50907543b272bf…` | byte copy | frozen pre-assembly backend |
| `magneto_optical_assembly_20261030/before_magneto_unified.py` | `analysis/magneto_optical_assembly_20261030/before_magneto_unified.py` | `234092eeaeec29e9…` | byte copy | frozen pre-assembly scheme |
| `magneto_optical_assembly_20261030/validation.py` | `analysis/magneto_optical_assembly_20261030/validation.py` | `4df60897e59fe5c9…` | one line: imports fixtures.magneto_speed_20261030.validation instead of analysis.magneto_speed_20261030.validation | loader and comparison helpers |

Magneto tests using these: `tests/test_magneto_fast_solver.py`, `tests/test_magneto_optical_assembly.py`,
`tests/test_magneto_reference_isolation.py`. Import them as `fixtures.<name>`: pytest puts `tests/` on
`sys.path` for the test modules in that folder.

## AutoOD 0.2.2 spectra (OD-fit port, M0)

⟦AI⟧ `autood_baseline_0_2_2/spectra.npz` freezes AutoOD output for the D20 port
(`GABES-archive:docs/ui_redesign/od_sas_experimental_csv_port.md`). It is generated, not copied:
`python -m gabes_lab.tools.autood_baseline_fixture` runs the AutoOD source at tag
`baseline-0.2.2-src` (commit `1bd66154c36a…` in the sibling `AutoOD` repository) on its pinned
GABES snapshot `8846193ffcef…`, with Numba disabled as in the shipped executable. Theory adapter
fingerprint `7063e3471c71…`. SHA-256 of the committed file `25393b1006c3e712…`; a rerun gives
equal arrays but different zip bytes, so replace the hash in `tests/test_od_model.py` only on purpose.

| Case | Settings | Probe powers |
|---|---|---|
| `natural_d2_25c_75mm` | natural Rb, D2, 25 °C, 75 mm, 2 mm 1/e² diameter | 0, 100 µW |
| `rb87_d1_90c_12p5mm` | ⁸⁵Rb 0 %, D1, 90 °C, 12.5 mm, 2 mm | 0, 100 µW |
| `rb85_d2_90c_12p5mm` | ⁸⁵Rb 100 %, D2, 90 °C, 12.5 mm, 2 mm | 0, 1 mW |

Arrays per case: `scan_rad_s` (from the ⁸⁵Rb centroid), and per power `transmission`,
`optical_depth`, `od0`. A JSON `metadata` string lists settings, model IDs and the transit rate.
Used by `tests/test_od_model.py`; the finite-power spectra serve the later rate-model parity step.

## FWM generalization gate L (G0)

⟦AI⟧ `fwm_gate_l/*.json` is the gate-L manifest of node G0 of the FWM generalization DAG
(`docs/fwm_generalization/G0_freeze.md`). It is generated, not copied: first at main `b39aefe`,
rewritten at G1 on tree `214431c` (e7439db + the Steck 2.3.4 line data; G0_freeze.md §1.1):
`python -m gabes_lab.tools.fwm_gate_l --write tests/fixtures/fwm_gate_l --environment-from DIR`,
where DIR is a `--full` freeze of the same cases with `GABES_DISABLE_NUMBA=1` (or `--marks-from`
the previous manifest, which copies those marks). `--write` also reruns every case six times on
inputs moved by a few ulps and records the roundoff-dominated elements (NOISE_RULE) and the
relative errors and ratios over a denominator at roundoff (CONDITIONING_RULE). It stores per
leaf the kind, dtype, shape and SHA-256 (arrays), the exact `float.hex` value (scalars), a short hash
per strict string, integer, boolean and None leaf (STRING_RULE) and one digest over display text;
no raw arrays. Used by `tests/test_fwm_generalization_gate_l.py`. Rewriting it is a recapture and
needs a recorded user decision. Schema `gabes.fwm_gate_l/2` (2026-12-22 revision) keeps every array
and scalar entry of schema 1 unchanged and adds the strict map, the noise entries and the rules
(conditioning rule and the 1e-9 floor bound added in a second revision, same numbers; the null
and noise-floor rules added after the Windows run at G1, G0_freeze.md §2.6).
The `schema/psr` and `default/psr` cases were rewritten on Windows on 2027-01-01 for the exact PSR
ellipticity tangent (user decision, checklist `rejected-sharing-adoption-20270101`); no other case changed.

| File | Cases | Leaves | SHA-256 |
|---|---|---|---|
| `fwm_gate_l/legacy_1119.json` | 8 | 2562 | `af071c813811c845…` |
| `fwm_gate_l/scheme_defaults.json` | 6 | 12786 | `f7165899479b583a…` |
| `fwm_gate_l/zeeman24.json` | 2 | 1591 | `5b8356a72623f108…` |
| `fwm_gate_l/gain_calibrations.json` | 10 | 8468 | `1b835cfccec3fe47…` |
| `fwm_gate_l/presets_units.json` | 13 | 7884 | `275f6109faba90c6…` |
| `fwm_gate_l/preset_runs.json` | 9 | 13496 | `906f5e3526646e0d…` |
| `fwm_gate_l/rejection_states.json` | 1 | 1024 | `4d690c30c071170a…` |

## SABES etalon chain (ET03)

⟦AI⟧ `sabes_etalon_chain/chain.json` holds the etalon transmissions, carrier ratio, seed purity and
seed power of the default SABES source chain on public main `77d06ba`, at the default and three
detuned settings, as exact floats. It is generated, not copied:
`python -m tests.fixtures.sabes_etalon_chain.capture`. Rewrite it only for a value change that the
user decided (node ET11 of `docs/sabes_etalon/dag.json`).

## SABES EOM lines (EO02)

⟦AI⟧ `sabes_eom_lines/lines.json` holds the modulation index, highest order, line fractions and output
powers of the SABES phase modulator on public main `b71c562`, at the default drive and at indices near
0.5, 1.841 and 7.1, as exact floats. The last column of powers has light off the modulator axis. It is
generated, not copied: `python -m tests.fixtures.sabes_eom_lines.capture`. Rewrite it only for a value
change that the user decided (node EO10 of `docs/sabes_eom/dag.json`).

## SABES amplifier output (TA02)

⟦AI⟧ `sabes_ta_output/output.json` holds the output of the SABES tapered amplifier on public main
`5da9e6d` at four currents and four input powers, one current below threshold and one input without
light, as exact floats. The last column of powers has an input beam turned by 30° from the gain axis.
It is generated, not copied: `python -m tests.fixtures.sabes_ta_output.capture`. Rewrite it only for a
value change that the user decided (node TA10 of `docs/sabes_ta/dag.json`).

## SABES beam values before the beam module (RT02)

⟦AI⟧ `sabes_beam_snapshot/main_0bb69be.json` holds, for the default settings and two other telescopes,
the ray hits on the physical table, q at ten planes of both arms (fixed display and live propagation),
the nominal modes behind the cell on both layouts and the parameters that the bridge derives. It is
generated on public main `0bb69be`, not copied: `PYTHONPATH=. python tests/test_sabes_beam_snapshot.py
--write`. Rewrite it only for a value change that the user decided (switches RT12 to RT14 of
`docs/sabes_beam/dag.json`).

⟦AI⟧ `fwm_local_response/sim_113_knots.json` is the atomic table of `gabes/fwm_local_response.py` at the
default settings of the seeded FWM scheme: pump susceptibility and the 2x2 drift at 113 pump intensities,
twice the knots of the program. Generated, not copied: `atom_table(context_from_params(defaults),
defaults["tpd"], finest=113)`, `level(113)`, `as_dict()`, 13 digits. A test solves five knots again. If the
atomic model changes, the key changes, that test fails and the table is made again.

## SABES detector values before the detector module (BD02)

⟦AI⟧ `sabes_bpd_snapshot/main_54b2d1b.json` holds, at the default and at two other operating points, what
every caller of the detector returned on public main `54b2d1b`: readout, power for a clearance, bench
reference, analyser trace, bridge budget and the FWM product readouts, as exact floats. It is generated
there, not copied: `PYTHONPATH=. python tests/test_sabes_bpd_snapshot.py --write`. Rewrite it only for a
value change that the user decided (switch BD10 of `docs/sabes_bpd/dag.json`).
