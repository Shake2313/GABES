# Spatial FWM: effects already sized

For AI agents and developers who plan a calculation with the spatial backend
(`gabes/fwm_spatial_*`). The user asked for this record on 2026-12-26, so that
an effect already shown to be small is not analysed twice. Each entry holds
only for the conditions given with it. Outside them, size the effect again.

Points: **P** is OPD −1.04858 GHz, f_EOM 3051.7 MHz, 89 °C, 0.45°, 1 W, waists
950 and 300 µm, 12 mm cell. **Sim** is OPD +0.9 GHz, f_EOM 3027.7 MHz, 0.32°,
600 mW, waists 530 and 330 µm, 12.5 mm cell, 104 °C unless stated. OPD is the
pump detuning from ⁸⁵Rb F=2→F′=3, and f_EOM is pump minus probe. Pairs are
probe / conjugate output per probe input. All gains have the status
`REFINEMENT_REQUIRED` or lower, so read them as comparisons.

## ⟦AI⟧ Shown to be small

| Effect | Size found | Conditions | Method |
|---|---|---|---|
| Entry state of the atoms, on the gain at P | Probe gain 0.98 to 1.32 from all F=2 to all F=3. Peak at +48 to +54 MHz from ν_HF | P. Not small at Sim, where the gain is 11.6 thermal and 34.2 all F=3 | Plane-wave model; at P two spatial runs agree within 0.07 in probe gain |
| Hyperfine survival at the glass, 0 to 50 % per hit | Mean F=3 fraction in the probe core 0.583 to 0.623 (P), 0.583 to 0.607 (Sim) | Bare inner glass, no buffer gas, inner radius 5.5 to 35 mm | Glass-to-glass balance and an independent Monte Carlo |
| Zeeman imbalance of entering atoms | Uneven by 2 % (Sim) and 14 to 17 % (P) after one crossing, then reduced by glass and by the 20 % share of window atoms | Same cells | Same; effect on gain argued, not computed |
| Spin exchange between glass hits | At most 0.004 in the F=3 fraction | Survival 50 % or less | Damping term in the same balance |
| Elastic collisions, on the entry state | Below 0.01 in the F=3 fraction | Survival 50 % or less, assumed 3×10⁻¹⁴ cm² | Monte Carlo |
| Trapped fluorescence outside the pump, on the entry state | +0.004 (P), +0.001 (Sim) in the F=3 fraction | Same cells | Photon Monte Carlo |
| Pump wing beyond 2.85 mm, on the entry state | Below 10⁻⁷ | Ideal Gaussian. A 1 % halo within 3 mm gives 0.002 to 0.007 | Same |
| Slab count, at P | Probe ln G moves by 0.02 from 8 to 16 slabs (`slab_mean`), below 0.001 with `slab_linear` and `polar_pump` | Same chords, F=3 entry | Spatial, reduced ensemble |
| Walk-off, diffraction and slabs, as the cause of the low gain at P | A plane wave with the same atoms gives 1.16 to 1.32 against 1.19 to 1.39 | P only | Plane-wave model against spatial runs |
| Crossing angle, on the peak position at P | Peak stays near f_EOM 3100 MHz from 0.45° to 0.32°, while the gain there grows from 3.7 to 15.3 | F=3 entry, 8 slabs, other inputs unchanged | Spatial |
| D2 line and counter-rotating terms | Two-photon shift of order 10⁻⁵ MHz | P, 1 W | Independent review, second order |
| Recoil and deflection of the atoms | About 0.03 MHz in detuning, 0.002 m/s in transverse speed | P, typical velocities | Independent review, estimate |
| Decay paths through the two excited levels kept coherent | Probe gain 1.120 to 1.157 at P, 0.754 to 0.775 at the 91 °C, 0.50°, f_EOM 3009.7 MHz point | Uniform pump, reset model | Independent review, computed |
| Constants, dipole signs, Rabi frequency, detuning signs, Doppler terms and phase mismatch | No error found. Uniform-pump response equal to 2×10⁻¹³ with matched constants | P, that second point and OPD +0.9 GHz | Independent review with its own 24-level model |

## ⟦AI⟧ Not small

| Effect | Size found | Conditions |
|---|---|---|
| Pump intensity | At 40 % power the probe gain at P is 2.95 instead of 1.34, and 5.8 at f_EOM 3060 MHz | F=3 entry, 8 slabs |
| Temperature | With 40 % power, +4 °C takes 2.95 to 7.7 at P | F=3 entry, 8 slabs |
| Slab count at high gain | `slab_mean` changes the gain by a factor above 3 from 8 to 16 slabs. Use `slab_linear` with `polar_pump` | High density, thermal entry, gain near 10 |
| Few axial velocity nodes at negative OPD | Gauss–Hermite rules of 9 to 25 nodes give 1.55 to 1.60 instead of 1.31 | Plane-wave model at P |
| Six-mode pump map | Focusing that the pixel map does not show | See the checklist item `fwm-spatial-zeeman24-transport` |

## ⟦AI⟧ Being sized

**Finite seed at negative OPD.** The gain solve is linear in the seed. At P,
atoms near −559 m/s along the beam are resonant with the probe. They are 0.2 %
of the gas and give 0.19 of the 0.26 probe loss exponent. An 8 µW seed lowers
their share to 0.045 in a local calculation with a uniform pump and no
conjugate. If the loss fell by that much along the whole cell, the gain would
grow by about 1.16 at P and 1.35 at the 3009.7 MHz point. At OPD +0.9 GHz and
f_EOM 3051.7 MHz the factor is 1.001. A whole-cell run with a finite seed has
not been done.

Trapped light inside the pump, and a stray magnetic field of about
the size of the Earth's field, for a cell without a magnetic shield. An effect counts as small at a point if ln G
moves by at most 0.1 at the operating point and at the gain peak, and the peak
moves by at most 3 MHz. This rule was fixed before the calculation.

## ⟦AI⟧ Adding an entry

Give the size, the point, the inputs that were held fixed, the method and what
was not covered. Move an entry instead of deleting it when a later result
changes it. Keep unpublished laboratory data out of this file.
