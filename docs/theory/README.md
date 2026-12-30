# Writing a GABES theory volume

## ⟦AI⟧ Editorial standard · 30 December 2026

The reader is an experimental physicist who has completed doctoral coursework. A reader with a spectrum, two photodiode traces or a set of cell parameters should be able to predict a reading, check a convention and recognize a missing physical input. The printed book must supply that reasoning on its own. The implementation appendix lets the reader or a code assistant locate the calculation.

Use this standard with [the shared document rules](../ai_documentation.md) and the publication policy of the repository that owns the source. The [volume register](volumes.json) assigns each scheme and its aliases to a single home. A module can support several chapters. A scheme or a submenu does not establish that a book has been written. Independent AutoOD has its own software contract. SABES has no separate volume here.

### Chapter template

Use English. Introduce the experiment before its Hamiltonian. A part may supply common material for its chapters when it gives a precise cross-reference. Use short section titles that describe a physical question. Set quantities in math type and use upright units. Use figures to distinguish paths, planes and integration domains. Give captions that state what is held fixed. Number the equations a reader will use again.

1. **Question and system.** Name the observable, input state, preparation, geometry and observation plane. Sketch the path from source to detector. State which assumptions a measurement could invalidate.
2. **Conventions.** Include the pertinent rows of the glossary below, with the local symbols and their inverses. Give the basis order, phase choice, signs, units and normalization before the first calculation.
3. **Physical derivation.** Start with the governing equation. Explain how a term represents a coupling, boundary, loss or measurement. Show the step that sets each sign or factor of two. Explain which scale separation permits a reduction. Give a counterexample when its failure could look like the desired signal.
4. **Effective variable.** Set out one directly usable equation. Define its inputs and units beside it. Recover the physical variables and readout. If a reduction discards phase, position, time or noise information, specify what additional datum would be needed. Never assume an inverse from the shape of a formula.
5. **Worked measurement.** Supply a complete, reproducible input, an intermediate quantity, the output with units and an interpretation. Label a measured value, fitted value, conditional prediction and numerical control distinctly. Supply an ordinary case and a boundary or failed inference. Report sensible digits.
6. **Validity.** State limits, independent checks, uncertainty, calibration conditions and extrapolation. Give the physical reason for an approximation. Describe numerical methods by their function, e.g. “A Schur complement eliminates the optical coherences to reduce the cost of the solve.” Put implementation details and convergence logs outside the teaching path. Keep quantitative evidence needed to judge precision.
7. **Appendix.** Map equation or table → observable and plane → repository, revision, file and callable → reproducible check and tolerance. Supply the reverse lookup in the same table. Distinguish a derivation with no product path, an optional calculation and a shipped default. Explain the status of each historical control. Cite the primary source at the claim.

### Shared notation and measurement conventions

| Quantity | Definition to print where relevant | A check the reader can perform |
|---|---|---|
| Frequency | $\omega=2\pi\nu$, angular frequency in rad/s, ordinary frequency in Hz. Give both units if reporting $\Delta/(2\pi)$ in MHz. | A change by 1 MHz changes an angular frequency by $2\pi\,10^6$ rad/s. |
| Detuning and OPD | Name the transition, isotope, frequency zero and frame. For the seeded ⁸⁵Rb D₁ pump, one-photon detuning is relative to $F=2\to F'=3$. Spell out optical path difference separately if it occurs. | Check the resonance after a reference change and the sign of the Doppler shift. |
| Seeded TPD | Give the branch and positive net optical spacing $f_{\rm EOM}=|\nu_{\rm pump}-\nu_{\rm seed}|$. For the lower seed $t_{\rm lab}=f_{\rm EOM}-\nu_{\rm HF}=-\delta/(2\pi)$ for angular internal $\delta$. | The stored MHz offset has the opposite sign to displayed TPD. Do not infer the branch from the beat alone. |
| Width and Rabi frequency | Declare population decay, coherence half width, FWHM, Gaussian rms width and the off-diagonal Hamiltonian element. | For radiative decay alone the coherence HWHM is $\Gamma/2$ in angular units. |
| Beam | Define $I(r)=I_0\exp(-2r^2/w^2)$, $I_0=2P/(\pi w^2)$, diameter $2w$. Specify the plane. | Integrating $2\pi r I(r)$ over radius returns $P$. |
| State and ensemble | Give the trace, sublevel weights, reservoir or entry state, velocity measure, and the order of averaging and propagation. | Check zero drive and zero length separately. |
| Transmission and gain | Specify input and output planes, subtraction of background and the reference trace. $\mathrm{OD}=-\ln T$ uses the natural logarithm. | A pump-off output denominator generally differs from incident seed power. Reject an undefined ratio. |
| Fluctuations | Define mode, frequency side, ordering, variance or spectral density, RF band, efficiencies and shot reference. Use $10\log_{10}$ for a power ratio. | A coherent shot reference gives 0 dB. A mean gain alone does not set a covariance. Apply a physical loss once. |

### Review and revision form

Use a new record for each frozen pair. Keep editorial history outside the book. A role belongs to an identified reviewer who did not write that volume. A named agent may review a different volume. Independent reviews start from the same source and PDF hashes. Approval of an outline does not clear a manuscript.

| Field | Enter for every edition |
|---|---|
| Identity | Title, edition date, owning repository, source and PDF paths and SHA-256, previous edition and exact software revisions |
| Preservation | Old section, equation, figure, table, example or reference → new location, kept / extended / combined / corrected / moved, with reason and source |
| Physics reviewer | Name, primary references, derivation and dimensions, signs, missing assumptions, counterexample, verdict |
| Implementation reviewer | Name, actual callers, version and defaults, limits, example command and expected vs observed numbers, verdict |
| English, teaching and layout reviewer | Name, normal and boundary reading paths, terminology and readability, rendered pages and resolution, glyphs, references and links, verdict |
| Finding | ID, frozen pair, location, severity, evidence, resolution or reason for declining, dependent sections and tests, rechecker, decision |
| Release | Final hashes, dates, unresolved issues, source manifest, publication copy, atlas links and independent decisions |

A wrong physical claim, wrong reference plane, missing hypothesis that changes a result, unreproducible example or unreadable equation blocks acceptance. Freeze a new pair after any correction. Reopen affected derivations, examples, figures and dependent volumes. Repeat affected checks and inspect every rendered page of the final artifact. A finding closes only with the reviewing person's or agent's agreement. Keep any unreviewed volume pending independently.

For AutoOD record review only after approval, using the compile receipt and the actual edition date. Keep the app version, engine pin and distribution separate. For GABES publish the archive source, derivative links and manifest first, then verify byte copies, inventory, hashes and links together. Preserve historical editions in their owning repository. Reopen the review when a physical equation, data set, convention, exposed model, example or observable changes.
