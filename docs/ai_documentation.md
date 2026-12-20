# Writing GABES documents as an AI agent

The user requested one common convention for future writing and a shared
physics map on 2026-12-19. The following editorial procedure implements that
request. Apply it to new and revised guides, articles, reports, checklists,
technical notes, diagrams, prompts and generated text in both repositories.
Use the reader's language and retain the established language of each document.

## ⟦AI⟧ Before writing

1. Identify the reader, question and intended conclusion. Read the owning
   source and affected callers. For scientific editions use the archive's
   `docs/grand_challenge/current_publications.json` and `publication_policy.md`
   in that directory. Edit the authoring source and regenerate derived copies.
   A stale screenshot, old test or previous AI summary cannot establish current behavior.
2. Separate user direction, registered criteria, observations and AI inferences.
   Preserve the source, date, assumptions and adoption status of internal claims.
   Mark internal interpretations with ⟦AI⟧. Keep editorial metadata, instructions
   to agents and revision histories out of reader-facing science and guides.
3. Preserve the meaningful definitions, limits, counterexamples and evidence
   when restructuring. Correct false claims. Record the mapping or reason for
   removal in the owning record. Leave sealed history intact.

## ⟦AI⟧ While writing

- Lead with the physical question or task. State the outcome, applicable
  conditions, inputs and limits together. Define notation at first use. Keep
  units, sign, reference plane, bandwidth, species, mode, noise convention and
  normalization wherever they affect the conclusion. Label calculated,
  measured, calibrated, extrapolated, assumed and independently tested results.
  Present a limiting case as a branch. Keep unsupported predictions explicit.
- Explain shared concepts once and use consistent names. Keep each current
  scientific edition independently understandable. Guides explain operation,
  theory owns derivations and precision, the report owns experimental
  comparisons, the atlas owns physical dependencies, and engineering notes
  own implementation and numerical recipes. Keep the physics overview free of UI,
  code paths, solver mechanics and algebra. Mention numerical solution where
  useful. In the atlas details, retain the equations and connect each item
  to a lab question, an observable and any relevant control keys or source
  files. Distinguish an illustrative law from a solver and a prediction.
- Use one name for each concept throughout a document, including its figures,
  tables and search index. For Korean GABES text use 디튜닝, 투 포톤 디튜닝,
  사이드밴드, 양자 도약, 회전 좌표계, 켤레광, 광학장, 소신호, 저장고, 속도군,
  판독 and light shift. Keep weak probe conditions distinct from small-signal
  response and atomic populations distinct from mode occupation numbers.
  Explain unfamiliar math in plain language with the English term. Preserve
  symbols, sign conventions, source titles and literal program identifiers.
- Use the same dependency records for overview, detail and reverse traversal.
  Include every supported observable and each distinct assumption set. A
  common framework may yield different models. Never infer noise from gain
  alone or turn a comparison into a prerequisite. Distinguish joint inputs
  from alternatives. An unresolved physical input stays visible at its branch.
- In the atlas, link a claim only to what it needs. Collapse a genuine
  recurrent physical subsystem into one exterior node. Inside it show the
  named states, directed transfers, return condition and limit that breaks
  the cycle. A propagation step with a new position, a numerical iteration,
  a search link or a reciprocal citation creates no physical return path.
  Group coupled equations by their inputs and outputs when solved together.

- For a quotient graph fix the domain, measurement plane, admissible
  conversions and observable. Merge representations only when exact recovery
  works in both directions over that domain. Keep a witness for each retained
  arrow and a counterexample or boundary for information that is lost.
  Distinguish information recovery from a physical dependency, internal
  feedback and visual grouping. Recheck compatibility before composing
  equivalence classes. Equal numbers at one point or approximate agreement
  do not suffice.

## ⟦AI⟧ Interactive physics atlas

User decision, 2026-12-21 KST. Keep the graph-first structure of Quotient
structure v5.2 as physics is added. Use the following procedure whenever a
document or implementation adds, changes or retires a scheme, observable,
physical assumption, approximation or calibration.

1. Check the atlas inventory against the affected physics. Edit the canonical
   records in the archive's `physics_atlas` directory. Give each physical node
   a stable ID, direct inputs, conditions, scope, lab interpretation and
   evidence. Update the applicable laws, counterexamples and source links.
   Record the reason in publication coverage if correcting or retiring a path.
2. Keep the initial screen on the whole map. The top bar must reach the
   overview, shared physics and each scheme directly. A scheme opens folded.
   Selecting a bundle zooms to its members alone, with outside inputs collapsed
   and reachable. Keep sibling switching, breadcrumbs, collapse, keyboard
   return and a link from each node to its full input trace and evidence.
   Keep reading material below the map, accessible by stable anchors, search,
   print and a standalone offline fallback.
3. In `zoom.json` assign each scheme to one family and each node to one
   bundle in its own group. Derive labels, totals and edges from the same
   records as the index and reverse paths. Cross-scheme inputs must survive
   folding. Retain each direct edge behind its summary arrow. Split a bundle
   if folding invents a cycle. A navigation bundle confers no equivalence.
   Draw information quotients from exact covers and local returns from directed
   transfers in their separate views.
4. Regenerate with `physics_atlas/build.py` and run `--check`. Run the archive
   atlas tests, the publication's browser check and main's paper tests.
   Compare rendered IDs and directed edges with the source in both directions.
   Exercise every tab and bundle, an inter-scheme edge, a reference round trip,
   light and dark themes, narrow and wide layouts and reduced motion. Check
   old anchors and formula sources against the coverage record. Adjust the
   layout or checks when the topology changes. Do not freeze inventory counts
   or keep a superseded model solely to satisfy a historical test.

## ⟦AI⟧ Before handing off

- Trace an ordinary case and a boundary or counterexample back to primary
  evidence. Check labels, signs and conditions across every affected document.
  Update the coverage inventory when adding a scheme, observable or calibration.
  Verify coverage in both directions, including what a reader sees first.
  Existence of a valid path for each drawn arrow alone is insufficient.
- Inspect the actual output. Check file and anchor links, narrow screens,
  keyboard access, offline scope and print or PDF layout as applicable.
  Verify generated bytes, indexes, manifest and hashes for publications.
  Report what was checked and what remains unverified. A publication or
  a passing regression test alone grants no new experimental validation.
- Apply checks proportionally. An editorial change requires no unrelated
  physics campaign. Continue unaffected work when one claim lacks evidence.

## Maintaining the common rule

`GABES/docs/ai_documentation.md` is the source. Keep the archive's
`docs/ai_documentation.md` byte-identical so each checkout works alone.
Both root agent guides point here. The archive's cross-repository publication
test compares the two when the public checkout is available.
