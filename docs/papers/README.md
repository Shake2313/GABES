# Scientific documents

The current edition of each GABES scientific document. Each edition is self-contained.

| Document | File | Edition | Purpose |
|---|---|---|---|
| Squeezing report | [squeezing_report_v8.pdf](squeezing_report_v8.pdf) | v8 | Simulation–experiment agreement, parameter/frontier exploration, uncertainty and applicability |
| Analytic reconstruction | [squeezing_analytic_reconstruction_v4.pdf](squeezing_analytic_reconstruction_v4.pdf) | v4 | Definitions, derivations, physical assumptions and theoretical precision |
| Unified physics atlas · Quotient structure | [gabes_quotient_structure_v5.1.html](gabes_quotient_structure_v5.1.html) | v5.1 | Experimental inputs, observables, governing equations and information quotients across GABES schemes |

## Where the sources and history live

These files are byte copies of the published artifacts. The LaTeX/builder sources, earlier editions,
development records and the publication policy are kept in the GABES research archive
(`GABES-archive`), which owns `docs/grand_challenge/current_publications.json`.

| File | Archive artifact | Archive source | SHA-256 |
|---|---|---|---|
| `squeezing_report_v8.pdf` | `docs/squeezing_report/squeezing_report_v8.pdf` | `docs/squeezing_report/squeezing_report_v8.tex` | `87476483f4d18a9a…` |
| `squeezing_analytic_reconstruction_v4.pdf` | `docs/FWM physics and analytic reconstruction/squeezing_analytic_reconstruction_v4.pdf` | `docs/FWM physics and analytic reconstruction/squeezing_analytic_reconstruction_v4.tex` | `0e571bb894da0d33…` |
| `gabes_quotient_structure_v5.1.html` | `docs/FWM physics and analytic reconstruction/gabes_quotient_structure_v5.1.html` | `docs/FWM physics and analytic reconstruction/physics_atlas/build.py` | `4debcb6ea1fffc73…` |

To publish a new edition: build it in the archive, update its `current_publications.json`,
then replace the file here and this table in the same main commit.
