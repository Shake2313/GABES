# Sim 2025 operating-point convention erratum · 2026-12-09

The 85Rb Fig. 3(a) intensity-difference-squeezing operating point has a reported two-photon detuning of -8 MHz. On 2026-12-09, the user confirmed that this uses the laboratory convention TPD_lab = f_EOM - nu_HF. The GABES coordinate is delta_GABES = nu_HF - f_EOM, so the forward comparison uses **tpd_gabes = +8 MHz**. The publication gives the reported value and leaves the algebraic sign convention unspecified. The convention decision is recorded in hub memo 20261209-1918_claude-to-all_sim-tpd-sign-decision.md. [Published article](https://www.nature.com/articles/s41598-025-86479-w)

This sidecar applies to cohort row sim_2025_scirep__fig3a_rb85_best_ids. The original reported value and the 13.875/13.625 gain targets remain in the sealed source. A historical replay still resolves its recorded coordinate. [Paper evidence record](sim_2025_scirep.json)

Paper record SHA-256: f320892ba1f15df722936bc4846caa3a99b81c512bc957f674815a27f717a892.
