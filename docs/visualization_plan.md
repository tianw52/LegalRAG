# Visualization components: implementation plan

**Goal.** Make the retrieved *cases* visible and explorable in the context of a query. The
interface should not reduce them to one answer. Following the professor's framing, we
build a **library of small, data-grounded views** that share one selection, so that
clicking a bar filters the other views and opens the case behind it. The plan does not
centre the project on one or two views.

**Constraint.** A query returns at most **50–100 cases** (default 50). That rules out the
scaling machinery (Mosaic, server-side aggregation). Every view can draw every case as its
own mark, and hand-written React + SVG is enough.

Ranking criterion: **how much a view helps a user see which cases exist for their question,
how they differ and how they were decided.**

---

## 1. What we have today

| Piece | Where | Data it uses | Notes |
|---|---|---|---|
| Sources (filters · document list · reader) | `web/src/tabs/SourcesTab.jsx` | `case_landscape` view (built-in) | Jurisdiction-group filter, case/statute toggle, full-text reader with passage highlights and a minimap (`HighlightedText.jsx`) |
| Timeline | `web/src/tabs/TimelineTab.jsx` | `case_timeline` view (built-in) | One lane per jurisdiction group, dot per document, click → passages. Not linked to other tabs |
| Fact Breakdown + What-if Table | `tabs/WhatIfTab.jsx`, `tabs/WhatIfTableTab.jsx` | `fact_toggle` (LLM) | 4–8 facts with stated/assumed/unknown; flips shared via `run.answers` |
| Relations | `tabs/RelationsTab.jsx` + `vendor/viz-renderers.js` | planner → 0–3 ad-hoc LLM views | Concept map, comparison, legal test, rule hierarchy, process flow, scenario timeline. **Known bugs (to fix, §5 rank 9).** In the 22 demos the planner chose `legal_test` 18× and `concept_map` 0× |
| Overview | `tabs/OverviewTab.jsx` | all of the above | Preview cards per tab |

Facts about the data that shape the plan (measured 2026-11-23 on `canlegal-qwen3`):

- **Runs show only 5–15 documents today.** `evidence_k: 20` passages are kept after
  reranking, then grouped by document. The 50–100-case target needs a retrieval change first (F1).
- **Corpus: 1,117 documents** (58,491 case chunks, 4,451 statute chunks; ~56 chunks/doc).
  50–100 cases is 5–10% of the corpus, so the tail of a 100-case set will be weakly related.
  The relevance ranking must therefore stay visible.
- **Metadata is thin:** `citation, case_name, court, court_abbrev, jurisdiction, year,
  doc_type, url`. There is **no outcome, judge, party type or court level**. Dates are year
  only (`decision_date` = Jan 1 of the year).
- **Citations are cheap to extract:** 922 of 1,117 documents contain neutral citations
  (`2019 SCC 65`), found by regex. Only **652 links** connect two corpus documents (360 citing
  docs), so a citation graph *inside* a 50-case set is sparse. Shared **outside**
  authorities are common: the top cited are 2002 SCC 33 (39 corpus docs), 2015 SCC 64 (32)
  and 2012 SCC 13 (26). "Which authorities do these cases rely on" will carry more signal
  than "which of these cases cite each other".
- Jurisdiction colour tokens already exist (`--local`, `--federal`, `--other`, `--unknown`) and
  are used in every tab.

---

## 2. Architecture: one case table, one shared filter, many views

```
backend                                               frontend
───────                                               ────────
F1 case-level retrieval ──▶ case_set view ──┐
F2 case cards (precomputed, per doc) ───────┼──▶ run.cases[doc_id]  ──▶ lib/cases.js
F3 factor tags (per query, per case) ───────┘                          filterCases(run, run.filter)
                                                                         │
                                         run.filter (shared, on the run) │
                                         { years, groups, courts, outcomes,
                                           factors, cites, pinned, focusDoc }
                                                                         ▼
                 Cases table · Matrix · Outcome bars · Time histogram · Authorities · …
                 each view: reads filtered cases, writes a filter clause on click/brush
```

- **One row per case** (`run.cases`). Every view derives from it. No view gets its own copy.
- **Filter state lives on the run** (`run.filter`, changed through `updateRun`), following the
  existing convention for `run.answers`. It survives tab switches and feeds the Ask panel's
  "Looking at" context ("12 cases · SKCA · 2015–2020 · dismissed").
- **A filter-chip bar** sits under the tab header on every case view. It shows the active
  clauses and lets the user clear each one.
- **Colour.** Jurisdiction group stays the default colour everywhere. Outcome views need
  their own palette, so add a global **"Colour by: Jurisdiction | Outcome"** switch rather
  than giving the same colour two meanings in different tabs.
- **No chart library at first.** At ≤100 marks, plain SVG in React matches the current
  look (`theme.css`) and code style. Vega-Lite only becomes worth adding for the on-demand
  charts (§6 phase 3).

---

## 3. Foundations (prerequisites, not views)

### F1. Case-level retrieval (≤100 cases)
`legalrag/explore/engine.py`, `explore_policy.yaml → retrieval`

- Retrieve more chunks (`top_k` ~300–400). Group by `doc_id`. Rank documents by best
  chunk score (dense score; reranker on the best 1–2 chunks per doc when on GPU). Keep
  `max_cases` (new setting, default 50, cap 100) plus statutes separately.
- **Keep the LLM evidence unchanged:** the top 20 passages are still `e1..e20`, and LLM
  views still see `llm_evidence_k` 15. Extra matched passages per case get ids too
  (`e21…`), so that `SourceLinks` and the reader highlight them. They are not sent to the
  LLM.
- New built-in view **`case_set`**: per case `relevance`, `rank`, `matched_passages` (ids +
  offsets + scores), plus the current metadata. `case_landscape` and `case_timeline` read
  from it (or are replaced by it), so the Sources and Timeline tabs keep working.
- **Latency:** the reranker is already ~75% of a run on the M2 (45 s per 60 pairs). Rerank
  only the best chunk(s) per doc, and only on the lab or Arbutus GPU. On the laptop, rank
  documents by dense score.

### F2. Case cards: query-independent, precomputed for all 1,117 docs

**Deterministic part: done (2026-11-30).** `legalrag/ingestion/case_cards.py` +
`scripts/build_case_cards.py` → `data/app/case_cards.jsonl` and the `canlegal-cases` index
(snapshot `canlegal-cases-v1`; restore: `docs/lab_ingestion.md` Step 5). Coverage on the
1,065 cases:

| Field | Coverage | Note |
|---|---|---|
| `court_level` | 975/1,065 known (90 unknown) | `court_levels` + `court_level_rules` in `canlegal_courts.yaml` |
| `word_count`, `numbered_paragraphs` | 100% | median 5,336 words, p90 14,499, max 78,506 |
| `parties` (A v. B, coarse type) | 95% | individual / government / organization / anonymized; the count is almost always 2 |
| `decision_date` · `registry` · `before` (judge line) | 49% · 16% · 33% | labelled header lines only; the `annotator` source has its headers stripped. A date is kept only if its year equals the citation year |
| `cited_cases`, `cited_in_corpus`, `cited_by` | 78% cite a case; 652 in-corpus links | neutral-citation regex |
| `statutes` (name, jurisdiction, mentions + references) | 91% | regex + corpus lexicon (card v3); 954 laws by `key`, 270 named in ≥2 cases. Chart only laws in ≥2 cases, grouped by `key` (the one-offs hold most of the noise) |
| `evidence_mentions` | 72% mention any | testimony / witness / cross-examination / affidavit counts |
| `self_represented` | 12% | with quote + offset |
| `disposition_hint` | 37% | regex on the last 4k chars ("the appeal is dismissed"); a hint for the LLM pass, **not an outcome** |

**LLM part: still to do** — once offline on the lab 4090 (~1,065 calls, roughly
15–20 min), not per query:

| Field | How | Grounding |
|---|---|---|
| `outcome` | LLM, small fixed vocabulary (decide in §7), read from the first ~3k and last ~3k chars, where parties and the disposition sit; `disposition_hint` as a prefill | quote + offsets |
| `procedural_posture` | LLM: appeal / judicial review / trial / application / motion — needed to read the outcome | quote |
| `who_prevailed` | LLM: applicant / respondent / mixed / n.a. | quote + offsets |
| `party_roles` | LLM: roles beyond the name (landlord, tenant, employer, …) | quote |
| `holding` | LLM, one sentence | quote + offsets |

The quote and offsets let the reader highlight the sentence that justifies each field.
Add a check like `ground()` that the quoted text is actually in the document.

### F3. Factor tags: query-dependent, per case
New LLM step after `fact_toggle`, in parallel with the planner.

- **Rows = the facts from the Fact Breakdown** (`f1..fN`), so the existing what-if facts
  become the circumstances we look for in each case.
- For each case: for each fact, `present | absent | not discussed`, plus how it mattered
  (`decisive | considered | mentioned`) and a supporting passage id.
- Batch 5 cases per call (10–20 calls for 50–100 cases). Stream results as new
  **`case_tags`** events so the matrix fills in progressively. Add a new progress stage
  "Reading cases".

### F4. Frontend plumbing
- `lib/exploration.js`: reducer cases for `case_set`, `case_cards`, `case_tags`; `run.filter`.
- New `lib/cases.js`: `runCases(run)`, `filterCases(cases, filter, except?)`. The
  `except` argument lets a view show its own dimension unfiltered and the rest filtered,
  crossfilter-style. Also `outcomeColor`.
- `components/FilterBar.jsx`, and `components/charts/` for the shared SVG pieces (axis, bar,
  brush, legend).
- `lib/tabs.js`: new tabs. `lib/progress.js`: new stages.

---

## 4. Ranked components

Effort: **S** ≈ ≤1 day, **M** ≈ 2–4 days, **L** ≈ 1 week+ (one person, after foundations).

| # | Component | Why it ranks here | Needs | Lives in | Effort |
|---|---|---|---|---|---|
| 1 | **Case table** (hub) | The destination of every drill-down; shows *all* cases at once | F1, F2 | Sources tab → renamed **Cases** | M |
| 2 | **Circumstance × case matrix** (Termite-style) | Directly answers "which cases match my circumstances, and how did those go" | F3 | new **Matrix** tab; links to Fact Breakdown | L |
| 3 | **Outcome breakdown** | "How did courts decide?" at a glance. Already on our own open list (`docs/explore_app.md` item 4) | F2 | new **Outcomes** tab + Overview mini-bar | S |
| 4 | **Relevance reader** upgrades | Shows *why* each case was retrieved; the end of every chain | F1 (F2 optional) | Cases tab reader | S–M |
| 5 | **Cases-over-time histogram** with brush | The professor's example; time filter for every view | F1 | Timeline tab (add above the lanes) | S |
| 6 | **Pinned case comparison** (2–4 cases) | Side-by-side facts, outcome and holding for close reading | F2, F3 | **Compare** drawer/tab | M |
| 7 | **Shared authorities** | Which precedents and statutes the set relies on; filter by "cases citing X" | F2 (regex part) | Outcomes or Relations tab | S |
| 8 | **Court hierarchy** (binding vs persuasive) | Canadian-specific: which cases bind in the user's province | F2 `court_level` | Cases tab side panel | S–M |
| 9 | **Authority network** (arc diagram) + fix Relations bugs | Relationships between cases, but sparse inside a 50-case set | 7 | Relations tab | M |
| 10 | Province tile map | Low: the profile filter makes most runs "province + federal" (2 tiles). Useful only for "all of Canada" | F1 | Cases tab, when scope = all | S (reuse `ProvinceTiles.jsx`) |
| 11 | Distinctive keyphrases (won vs lost) | Interesting but noisy at n ≤ 100 | F2 | Outcomes tab | M |
| 12 | Case landscape scatter (embeddings) | Hard to interpret; adds little that rows 1–2 don't | F1 | — | M |

### Component notes

**1. Case table (the hub).** Upgrade the existing three-column Sources tab in place
(filters | list | reader). Changes:
- The list becomes a sortable table with these columns: relevance (bar), case,
  court · level, year, jurisdiction dot, outcome chip, factor pips (from F3), passages.
- The left filters become **facet bars**: jurisdiction group (exists), court level, court,
  outcome, document type. Each bar shows live counts and is clickable. These are the
  crossfilter controls.
- A **relevance strip** above the table, one tick per case with a draggable cutoff,
  answers "how many cases actually match?". It's the honest answer to the weak tail of a
  100-case set.
- Row click opens the reader (exists). A pin icon adds the case to Compare (#6).

**2. Circumstance × case matrix.** The direct Termite adaptation.
- Layout: rows = cases (scrollable to 100), columns = facts f1..fN (4–8) + an outcome
  column. Transposed from Termite because there are many cases and few facts.
- Cells: filled = present, hollow = absent, blank = not discussed. Darker fill = decisive.
- **Seriation:** sort rows by fact-pattern similarity to the user's answers in
  `run.answers` (closest cases first). Alternatively group by outcome. Column order follows
  the Fact Breakdown.
- **Integration with What-if:** flipping a fact off in Fact Breakdown highlights the cases
  where that fact is *absent*, with their outcomes. This turns "If not → …" (LLM prose) into
  "3 cases without notice: 2 dismissed, 1 allowed", backed by real cases.
- Click a cell → reader at the supporting passage. Click a column header → filter to
  "fact present".

**3. Outcome breakdown.**
- Horizontal stacked bars of outcome, split by court level or jurisdiction group (a toggle).
  Use bars, not a donut: comparing lengths is more accurate than comparing angles.
- Always show *n*, because small groups are common.
- Click a segment → filter.
- Add a one-line mini version to the Overview ("Of 50 cases: 21 allowed · 24 dismissed · 5 mixed").

**4. Relevance reader.** Mostly in `HighlightedText.jsx` and `SourcesTab.jsx`:
- Shade every matched passage by score, not just mark it.
- Colour the minimap marks by score.
- Add a "Jump to disposition" link (F2 quote).
- When a matrix fact is selected, highlight that fact's supporting passage in a second colour.
- Show the case card (outcome, holding, parties, cited authorities) in the reader header.

**5. Time histogram.**
- A bar per year (or per 5 years when the span is over 30), stacked by the current
  colour-by, placed above the existing Timeline lanes.
- Brushing sets `filter.years` for every view. The lanes keep working as the per-case view.

**6. Compare.**
- Pin 2–4 cases from any view.
- Columns = cases. Rows = court, year, outcome, holding, then each fact (from F3), then
  cited authorities, with differences highlighted.
- Reuses the What-if Table's `.wt-*` badge styles.

**7. Shared authorities.**
- Sorted bars of the most-cited cases and statutes across the filtered set. Label with the
  case name when the authority is in the corpus, otherwise the citation.
- Click → `filter.cites`. This is regex-only, so it can ship before the LLM case cards.

**8. Court hierarchy.**
- An icicle chart: SCC → courts of appeal → superior → provincial → tribunals. Width =
  number of cases.
- Mark which courts bind the user's province.
- Click → filter.

**9. Authority network + Relations fixes.**
- An arc diagram: cases on a year axis, arcs to the shared authorities from #7 and to each
  other. Less clutter than force-directed layouts at this size.
- Fix the current Relations renderer bugs in the same pass. Note that `vendor/` is a copy
  of `Demo/js/viz-renderers.js` (`docs/explore_app.md` item 16), so fixes go to the Demo
  source first, or the two get merged.

---

## 5. Integration with existing code

| Existing | Change |
|---|---|
| `engine.py` | F1 grouping and `max_cases`. Stream `case_set`, then the `case_cards` lookup, then `case_tags` batches after `fact_toggle` |
| `views.py` / `schemas.py` | `case_set()` built-in; `CaseTagsOutput` schema + prompt; `ground()` reused for tag passages |
| `explore_views.yaml` | `case_tags` prompt; later, data-view entries in `catalog:` (§6 phase 3) |
| `explore_policy.yaml` | `retrieval.max_cases`, `retrieval.chunks_per_doc`, `case_tags.batch_size` |
| `canlegal_courts.yaml` | add `level` per court (no re-ingest needed if read at query time) |
| `SourcesTab.jsx` | becomes the Cases tab (#1, #4, #8); the `group` filter moves to `run.filter` |
| `TimelineTab.jsx` | histogram + brush (#5); reads `filterCases` |
| `WhatIfTab.jsx` / `WhatIfTableTab.jsx` | "cases without this fact" count + link to the Matrix (#2) |
| `OverviewTab.jsx` | "Based on N cases" counts cases, not passages; outcome mini-bar; new Keep-exploring cards |
| `RelationsTab.jsx` | keep LLM maps; add the authority network (#9) |
| `Exploration.jsx` | new tabs, FilterBar, colour-by switch; `context` includes the filter |
| `ChatPanel` / `chat.py` | send the filtered case list as context, so "summarise these 12 cases" works |
| `scripts/build_demos.py` | rebuild all 22 demos after F1–F3 (`--force`) |
| `web/scripts/smoke.mjs` | screenshots of the new tabs; one cross-filter interaction |

---

## 6. Phases

**Phase 0: foundations** (F1, F2 deterministic part, F4). No new visuals, but the existing
tabs show 50 cases instead of ~10. Fix the Relations bugs here if they block demos.

**Phase 1: core visibility** (ranks 1–4). Run F2's LLM part on the lab, add F3, then build
the Cases table, Matrix, Outcome bars and reader upgrades. This is the demo-able milestone:
query → see all cases → filter by circumstance and outcome → read the passage.

**Phase 2: linking and comparison** (ranks 5–7). Time brush, Compare, Shared authorities.

**Phase 3: structure + on-demand** (ranks 8–9), plus **planner-chosen data views**. Today the
planner picks only LLM-built diagrams. Add catalog entries with `builder: data` that need no
LLM call, only parameters: `outcome_by {court_level|jurisdiction|year}`, `matrix {facts}`,
`authorities {kind}`, `time {bin}`. The planner then *instantiates predefined charts for the
query*, which is what the professor asked for. Vega-Lite (`vega-lite@5`) is worth adding
here if we want the planner to emit specs directly over the case table.

**Phase 4 (optional):** ranks 10–12.

---

## 7. Open decisions

1. **Outcome vocabulary.** Proposed: `allowed | dismissed | allowed in part | remanded |
   other`. Decide whether to also record `who_prevailed` relative to the user's side (e.g.
   tenant), which is more useful but needs the user's role from the facts.
2. **Default `max_cases`:** 50, with a "show up to 100" control?
3. **Relevance cutoff:** show all N with a fade below a threshold, or hide below it by default?
4. **Colour by:** confirm the global Jurisdiction | Outcome switch. The outcome palette
   needs checking against the jurisdiction palette, since the accent red is "your province".
5. **Case-card storage:** a JSONL file loaded by the API, or fields added to the index
   (needs a re-ingest or an update-by-query).
6. **Vendor renderers:** fix in `Demo/` or merge into `web/` (existing item 16).

## 8. Verification

- **Extraction accuracy before UI:** hand-label outcome + 3 facts for ~30 cases across 5
  demo queries, and report agreement for F2 and F3. A wrong outcome shown as a coloured bar
  misleads more than a wrong sentence does.
- `pytest`: case grouping (F1), citation regex, grounding of card quotes, filter logic
  (`lib/cases.js`, via a small node test or moved to Python fixtures).
- `npm run smoke`: every new tab renders on a demo. Brushing years on the Timeline changes
  the counts in the Cases table and the Outcome bars.
- Latency budget on lab vLLM: the full run stays ≤ ~2 min at 50 cases (log per-step times
  from the trace).
