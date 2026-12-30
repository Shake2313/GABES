---
name: gabes-consolidation
description: Merge duplicated physics or numerics in THIS GABES repository into one shared gabes/ module, or choose between duplicated values, conventions or measures. Use it when two schemes or modules implement the same physics, when a scheme carries a local copy of a shared helper, when moving code into a shared module, or before any refactor that must keep results unchanged (통합, 중복 제거, 공유 모듈로 이동, 비트 동일 리팩터). Not for new physics features.
---

# GABES consolidation

The user policy (AGENTS.md → Unified engine): one implementation of each piece
of physics or numerics, in a shared `gabes/` module that schemes call. A
scheme-local copy of shared physics is a defect to consolidate.

## ⟦AI⟧ Shared modules to look in first

Atomic data (`species`, `angular`); level structures and dissipators
(`species.level_structure`, `core.dissipator`, `AtomModel.with_reset`);
steady-state and Floquet solves (`core`); beam power to intensity, field and Rabi
frequency (`beam`); cell temperatures, cold-spot density and axial Beer–Lambert
propagation (`vapor_cell`); velocity averages (`doppler`, `affine_doppler`,
`pole_doppler`); physical observables (`observables`); interpolated widths
(`lineshape.level_crossing`); derived tables (`report`); photodetection and shot
noise (`detection`, with `constants.PLANCK`); etalon fields, widths, tuning and
cascades (`etalon`); modulator lines and RF drive (`electro_optic`); decibels and dBm
(`decibel`); covariance of weighted fits (`fit_covariance`); Jones vectors and plate
matrices (`jones`); ray matrices, Gaussian q and wavefront curvature
(`beam_transport`); CSV text decoding and duplicate merging (`_csv_numeric`);
read-only float arrays (`_arrays`).

If a scheme needs a variant, give the shared code an explicit parameter instead
of copying it.

## ⟦AI⟧ Procedure: two separate steps

1. **Refactor, keeping results.**
   - Snapshot every caller's raw outputs and displayed readouts before and
     after (`gabes_lab.blocks.snapshot`). Recurse into extra views; cover the
     defaults and both ends of every recompute slider.
   - The refactor lands when the outputs are bit-identical. User decision
     2026-11-04: it may also land when every caller differs by at most 1e-12
     relative and every displayed readout is identical. Record the difference
     in the commit message and in `docs/checklist.json`.
2. **Change values, in a later commit.** Choosing between duplicated values,
   conventions or measures changes results.
   - It needs a user decision recorded in `docs/checklist.json`.
   - It lands in its own commit.
   - It recaptures the affected baselines, for example
     `tests/baseline_focused.npz` with `tests/capture_baseline.py`, in the
     same commit. The agent hooks ask the user before that capture runs and
     block direct edits to the baseline files.

## ⟦AI⟧ Rules

- When copies disagree, do not pick a winner silently. Pin each caller's
  current value, record the split and its size, and ask the user.
- Sealed records stay intact. Do not edit sealed scripts, receipts or the byte
  copies in `tests/fixtures/` to route them through shared code. New scripts
  use the shared code from the start.
- Consolidate a file that another session is editing only after that work lands.
- A new scheme uses the shared modules from the start. It matches the gold
  references: FWM squeezing for physics realism, OD/SAS for cross-scheme
  uniformity (naming, units, structure).
- Validation scope follows the `gabes-validation` skill. A shared-engine
  refactor is a broad change: run the full suite once at the end, and tell the
  archive to bump its engine pin if Grand Challenge code uses the module.
