# Backlog

Open work for LegalRAG Explore, so nothing agreed or deferred gets lost. Newest decisions
first within each section. When an item is done, delete it here and log it in
`CODING_SESSION.md`. Design details live in the linked docs, not here.

Sections:
1. **Ready:** decided, can be built now.
2. **Needs design or a decision** before building.
3. **Data quality:** fixes to extracted metadata.
4. **Experiments and evaluation.**
5. **Ops.**
6. **Ideas, not yet discussed.**
7. **Out of scope.**

Started 2026-12-21.

---

## 1. Ready

### Chart proposals (approved 2026-12-21)
Review page: https://claude.ai/artifact/SEXNLLiY4azZbeCjmytQpv. Source:
`docs/proposals/metadata_charts.src.html`; fields: `docs/case_metadata.md`.
- [ ] **P0 Outcome colours.** Replace the live palette, which fails the colour-blind
  check (partly vs unclear ΔE 3.2):
  - brought `#008C84`, answered `#C27A1A`, partly `#6B4FA0`;
  - neutral grey only for unclear and unknown.

  Touches `web/src/theme.css` (`--won-*`) and `lib/cases.js` (`SUCCEEDED`,
  `OUTCOME_SEGMENTS`).
- [ ] **P1 Length.** Dot strip of `word_count`, log scale, one dot per case, coloured by
  "Colour by"; also a mini bar in the Sources table.
- [ ] **P2 Where the matches are.** Passage-position strip per case (ticks shaded by
  band), as a narrow column in the Sources table.
- [ ] **P3 Court level ladder.** Unit chart, one square per case, rows in hierarchy order.
- [ ] **P4 Statutes in common.** Ranked bars of statutes named in ≥2 of the question's
  cases, with click-to-filter (a new `statute` filter).
  - Needs the full statute list in the compact card: `cases.CARD_FIELDS` sends only the
    top 5.
  - Use the v3 statute `label` / `key` (see the data quality section).
- [ ] **P5 Citations: A + B.**
  - A: "Most cited by these results", a ranked list with expandable rows.
  - B: a "Cites" / "Cited by" panel in the case reader.
  - Needs `cited_in_corpus`, limited to the question's cases, sent per question
    (compute server-side in `cases.py`, not the whole card list).
- [ ] **P6 Who against whom.** 4 × 4 party-type grid with counts. Label it as
  first-named and second-named party, not plaintiff and defendant.
- [ ] **P7 Relevance over time.** Year × relevance scatter with band lines, as the
  Timeline tab's main view.
- [ ] **Non-chart items from the same review:**
  - a "self-represented party" filter;
  - an evidence-mentions column in the Sources table.

### Case views plan, remaining steps (`docs/case_views_implementation.md` §8)
- [ ] **Step 6, Overview redesign:** `CasesAtAGlance`, `TopCases`, `KeepExploring`
  cards for Sources and Outcomes.
- [ ] **Step 7:** Timeline follows the shared filters (`run.filter`, `caseColor`).
- [ ] **Step 8:**
  - demos rebuilt with the current pipeline;
  - smoke test extended to Sources and Outcomes, with a "no dot dividers" check;
  - docs.

## 2. Needs design or a decision

- [ ] **Placement of P1, P3, P4, P5 and P6.** A new "Case profile" tab (proposed), or
  inside Sources and Overview. Decide before building them.
- [ ] **P5 C: lines of authority** (deferred 2026-12-21; the team likes the idea, but it
  needs careful design). One directed timeline per group of cases that cite each other.
  Open problems:
  - dense groups (one example question has a 14-case group): cap, collapse, or "show
    all";
  - label layout when several cases share a year;
  - where it lives (Case profile or Timeline);
  - how it links to A and B.

  First draft on the review page (§P5 C).
- [ ] **Case Map tab and per-case labelling** (on hold since 2026-12-07). How each case
  relates to the question:
  - issue nodes from the query rewrite;
  - issue → case edges scored by the cross-encoder (measured to beat the 4B LLM);
  - one-line reasons from the case judge;
  - reuse the Compare view from the `visualization` branch.

  Design notes: `docs/case_views_implementation.md` §4.
- [ ] **Band floor and low-confidence handling** (on hold since 2026-12-07). Bands use the
  mean and std of each question's scores only. Before adding a floor, decide what a low
  score means: corpus gap, a bad rewrite, a vague question, or a narrow province filter.
  Then run an offline confidence study and decide on an auto-retry versus a note. Notes:
  plan §2a.
- [ ] **Views passage budget.** Currently 10–20 cases kept and 20 passages for the views
  ("okay for now", may change). 30 passages overflowed the Arbutus 4B's 16k context, and
  even at 20 the comparison and concept-map answers reach about 2.3k of their 2.5k-token
  cap. Revisit with a larger model or after trimming the prompts.
- [ ] **Keep the LLM case judge on the 4B?** It's lenient: it rated most cases on point,
  and in one test *Wiebe Door* (the leading case) came 11th. Decide after the judge
  evaluation (section 4).

## 3. Data quality

- [ ] **Statute extraction v3** (done in another session on 2026-12-21, not yet
  committed). Fixes:
  - "An Act" long titles;
  - "the Act" credited as `references`;
  - same name, different law (`jurisdiction`, `label`, `key`);
  - noise.

  Follow-ups:
  - commit;
  - rebuild the demos so they carry v3 cards;
  - send the full statute list for P4.
- [ ] **Outcome `succeeded` when the government brings the case** (*Canada (AG) v. X*,
  *Minister v. X*): a government win is sometimes filed as `answered`. Hand-check
  accuracy is 71–86% on `succeeded`.
- [ ] **A person hand-checks the outcomes.** The 82–89% (group) and 71–86% (succeeded)
  figures were scored by Claude, not yet by a person.
- [ ] **Court level unknown for 90 cases, jurisdiction unknown for 73 documents.** Map
  them manually or infer from the text (`canlegal_courts.yaml`).

## 4. Experiments and evaluation

- [ ] **Lab Part B: embedding experiment** (`docs/lab_experiment_2026-12.md`).
  - Build `canlegal-qwen3-8192` and `canlegal-nemotron-8192` next to the current index;
    run the 6 evaluations; fill in the results table.
  - Arbutus keeps Qwen3-0.6B for now: its 12 GB GPU can't hold an 8B embedder.
- [ ] **Case judge evaluation** (`scripts/eval_case_judge.py`, planned in step 8, not
  written). Ground-truth cases in the judge's kept set versus the cross-encoder's top
  cases, on the 4B and the lab model. Benchmark labels stay offline.
- [ ] **Retrieval confidence study** (goes with the band floor). Does a low top score
  predict a miss, and which retry recovers it (raw question, no province filter, hybrid)?

## 5. Ops

- [ ] **Rebuild the demos** on the lab (`python scripts/build_demos.py --force`). The 22
  demos predate the 10–20 case rule and the v3 statute cards.
- [ ] **Real-browser check of the new UI.** Arbutus has no Chrome, so `npm run smoke`
  runs from the laptop. Sources, Outcomes and the dot-divider check haven't been clicked
  through in a browser.
- [ ] **Push from the laptop.** Arbutus has no GitHub credentials (`git pull
  ubuntu@<arbutus>:LegalRAG main && git push origin main`).

## 6. Ideas, not yet discussed

- [ ] **Case similarity map** from per-case mean embeddings (computed offline; 1,117 ×
  1,024): "cases about similar things sit together".
- [ ] **Content edges in a relation map:** "these two cases discuss similar material",
  beside citation links.
- [ ] **Holding** (one sentence per case) from an LLM pass with a verified quote. The
  reader shows the outcome quote for now.
- [ ] **Pin to compare** cases, and **drag the relevance cutoff** on the strip (canvas
  ideas left out of the first build).
- [ ] **Show the judge's one-line reason** per case. It's in the trace only, and goes
  with the Case Map decision.

## 7. Out of scope

- **Circumstance × case matrix** and the "N of 4 of your facts" counts (dropped
  2026-12-07).
