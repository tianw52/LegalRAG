# Case views: implementation plan

Revised 2026-12-07 after team feedback: the retrieval pipeline from the team diagram,
the Sources tab keeps its name, per-question relevance bands, and two-level outcome
groups. The Case Map and per-case labelling are **on hold** (§4).

Brings the "LegalRAG Case Views" canvas into the app: the **Overview redesign**, the
**Sources tab upgrade** (the canvas's "Cases hub") and the **Outcome breakdown**. The
circumstance × case matrix is out of scope. Background: `docs/visualization_plan.md`. Data available per
case: `docs/lab_ingestion.md` Step 5 (case cards).

Principles:
- **Small modules with one job each, documented at the top of the file.**
- **No new framework or chart library.** Plain React + SVG/CSS as today. The only new
  dev tool is Node's built-in test runner.
- **Nothing on screen is invented.** Every number comes from retrieval scores, case
  cards or LLM fields tied to a checked passage or quote. Missing data shows as
  "Unknown", never as a guess.
- **Online LLM calls are budgeted** (§3): short, parallel, with a fallback.
- **No "·" dividers anywhere in the UI** (§7).

---

## 1. Retrieval pipeline

The pipeline follows the team diagram. The models can differ per stage because of the GPU:
on Arbutus, vLLM (Qwen3-4B-AWQ), the embedder and the reranker share one 12 GB H100 slice.

| Stage | Today | New | Config (`explore_policy.yaml`) |
|---|---|---|---|
| Dense search + province filter | 60 chunks | 60 chunks (no change) | `retrieval.top_k: 60` |
| Cross-encoder rerank (Qwen3-Reranker-0.6B here, 4B in the lab) | scores 60, keeps 20 | scores 60, keeps 40 | `retrieval.rerank_keep: 40` |
| Dedup | none | keeps the best 3 chunks per case | `cases.passages_per_case: 3` |
| LLM rerank ("case judge") | none | judges every case on its ≤3 chunks; keeps 10–20 (drops `not_relevant`, cap 20, top up to 10) | `case_judge.candidates: 40`, `keep_min: 10`, `keep_max: 20` |
| Generator (Fact Breakdown, planner, extra views) | top 15 passages | the 10 kept cases' passages, ≤20 in total | `generator.max_passages: 20` |

**Measured** on the 13 traces on the server (60 reranked chunks each):
- the top 40 chunks come from **10–29 cases**;
- after dedup, 20–40 passages remain;
- so the judge (up to 40 candidates) sees every case of a question.

**What users see:**
- **Sources** lists every case left after dedup (10–29, statutes included). The 10–20
  the judge kept are listed first; the others are tagged "Not in views".
- **Evidence ids:** `e1..eN` number the deduped passages in cross-encoder order, so `e1`
  is still the best chunk. The ids don't depend on the LLM, so if the judge fails nothing
  else moves.

**Decision (team, 2026-12-07; may change later):** the views use 10–20 cases. The judge
drops `not_relevant` cases, caps the rest at 20 and tops up to 10 in judge order. The
views get 20 passages round-robin: 1 each with 20 cases, 2 each with 10. In a live test,
30 passages made the 4B's long views overflow its 16k context on retry; 20 passages gave
about 4.7k input tokens per view and no failures. The comparison and concept-map answers
reached about 2.3k of their 2.5k output tokens.

**Generator passages:** `generator_passages(cases, limit)` takes the best passage of each
kept case (in judge order), then each case's second passage, and so on up to `limit`.
Every kept case is represented, and the prompt grows only from 15 to 20 passages
(about 3.4k to 4.5k tokens).

## 2. Case relevance and bands

**A case's score is its best passage's cross-encoder score ("MaxP"). Passage scores are
not summed**, for three reasons:
- **Length:** cases run from about 1,400 to 78,000 words, so a long case has more
  passages that partly match.
- **Overlap:** neighbouring chunks overlap, so one paragraph can be counted twice.
- **No scale:** a sum of probabilities has no fixed scale, so a cutoff would mean
  nothing.

Example, demo 684: Connor Homes has passages at 0.92, 0.92 and 0.56, and Nightingale has
one at 0.91. Summed they score 2.40 against 0.91; by best passage, 0.92 against 0.91.
Dedup never changes the score, because the best passage is always kept. The number of
matched passages is shown as its own column.

**Bands come from each question's own scores** (team decision). At query time, μ is the
mean and σ the standard deviation of all 60 rerank scores:

| Band | Rule | UI |
|---|---|---|
| Strong | best ≥ μ + σ | normal row |
| Related | μ ≤ best < μ + σ | normal row, lighter bar |
| Weak | best < μ | row faded, still listed and clickable |

The mean splits cases into above and below average; adding σ gives the third band
without a fixed number.

When most of the 60 scores are close to 1, μ + σ can be higher than the best score, so no
case could be strong (demos 315 and 705: 1.06 and 1.03). "Strong" then starts halfway
between μ and the best score.

**Measured on the 13 traces:** μ ranges 0.05–0.53. Per question there are 3–10 strong
cases, 2–8 related and 2–21 weak.

**Caveat:** relative bands always produce some strong cases, even for a question nothing
answers well. In the weakest trace (μ 0.05, σ 0.11), "strong" starts at 0.16. **A floor
is on hold (team, 2026-12-07): ship μ and σ as above.** §2a holds the notes for that
later decision.

### 2a. On hold: what a low score means (notes for the later floor decision)

The rerank score measures how well a passage matches **the rewritten query**, not whether
retrieval served the user. The 13 server traces show four different situations that a
score threshold can't tell apart:

| Situation | Example from the traces | Top score | Does re-retrieval help? |
|---|---|---|---|
| **The corpus has nothing on point** | "car accident, missed an exam" (asked 3 times) | 0.55–0.89 | no; say so honestly |
| **The rewrite went wrong** | "mkhljk." was rewritten as a question about "2010 BCCA 220", the example citation in `formulator.yaml` and `schemas.py` | **0.93** | yes, but the fix belongs in the rewrite |
| **The question is too vague** | "i got into a car accident", "hello. i had accident" | 0.91–0.97 | no; ask the user to say more |
| **The province filter is too narrow** | none in the traces yet; the code only relaxes on hit *count* (< 8), not on score | n/a | yes: search all of Canada |

So:
- **Low scores aren't the main failure.** The worst run in the table (gibberish) scored
  high, and the lowest scores (0.55) were real coverage gaps.
- **The dense similarity is no signal:** its top value sits between 0.77 and 0.85 for
  every run, good or bad.
- **A floor would mislabel these runs.** It would call the gap questions "no strong
  match", which is right. It would still call the gibberish and vague runs "strong", which
  is wrong.

**Recommendation, when this resumes: measure first, then decide; no automatic
re-retrieval yet.** Item 1 isn't on hold, because it's a bug.
1. **Fix the rewrite leak now (small, in step 2):** remove the concrete citation from the
   `citation_filter` description and the prompt. The engine already ignores
   `citation_filter`, but the example leaks into `reformulated_query`. Also check that the
   rewrite doesn't add citations or names absent from the question.
2. **Offline study (`scripts/eval_retrieval_confidence.py`, S):**
   - For each benchmark question, record the top score and μ, and whether a ground-truth
     case is among the top 10 cases.
   - Then re-run three cheap variants: the raw question instead of the rewrite, no
     province filter, and hybrid BM25.
   - This answers two questions: does a low top score predict a miss, and which variant
     recovers misses?
   - Benchmark questions all have an answer in the corpus, so add about 20 known
     out-of-corpus questions (such as the exam one) to see what "nothing on point" looks
     like.
   - Benchmark labels stay inside this script.
3. **Then build only what the study supports:**
   - an automatic retry with the variant that recovers misses, if one does;
   - otherwise a "low confidence" note with the user's actions: "Search all of Canada"
     (exists) and "Add details".

   A floor (`min_strong`) is just the display side of the same threshold.

Code: `relevance_bands(scores) -> {"strong": x, "related": y}` in `cases.py`. It's sent in
the `case_landscape` spec, and the frontend applies it.

## 3. Online LLM calls and the GPU budget

Per question on Arbutus (Qwen3-4B-AWQ). Today's numbers come from the server traces; the
case-judge numbers come from a probe on demos 684 and 1302.

| Call | Count | Input tokens each | Output tokens each | Runs |
|---|---|---|---|---|
| Formulate | 1 | ~300 | ~60 | before retrieval |
| **Case judge (new)** | ≤20, in parallel | 350–900 | 35–60 | after rerank; the views wait for it |
| Fact Breakdown | 1 | ~3.4k, then ~4.5k | 900–1,300 | with the planner |
| Planner | 1 | ~3.7k | 300–480 | with Fact Breakdown |
| Extra views | 0–3 | ~3.4k | 430–1,950 | after the planner |

- **Probe:** 11 cases judged in parallel took 2.4 s wall clock.
- **Cost:** generated tokens are what costs GPU time. The 20 judge calls together output
  about 1,000 tokens, roughly one Fact Breakdown call.
- **Added latency:** about 3–5 s on top of today's 50–60 s per question.
- **Non-LLM GPU work:** the cross-encoder scores 60 pairs (1–4 s, as today).

**Rules for every online LLM call, now and later:**
1. **Pointwise and parallel, not one listwise prompt.** A prompt listing 20 cases would be
   ~13k tokens (the limit is 16k). It would generate ~1k output tokens one after another
   and is prone to position bias. vLLM batches parallel calls.
2. **Small fixed outputs:** a JSON schema with the reason field first (the model writes a
   reason before choosing a label) and `max_tokens: 120`. The probe's first schema, with
   nested evidence lists, hit its 200-token cap on most calls; the compact one used
   34–60 tokens.
3. **Shared prompt prefix:** system prompt and question first, the case's passages
   last, so vLLM's prefix cache reuses the shared part across the 20 calls.
4. **Generate only what can't be scored.** Yes/no judgements such as "does this passage
   address issue X" go to the cross-encoder, not the LLM (measured, §4).
5. **Timeout and fallback for every online step.** `case_judge.timeout_s: 30`; on failure
   the order falls back to cross-encoder order without reasons, and the UI says "Reason
   unavailable".
6. **Model per stage:** `case_judge.model` is optional and defaults to the main LLM. The
   lab can run a larger model for the judge; Arbutus uses the 4B throughout.

**4B quality** (probe, demo 684):
- The reasons were mostly accurate, but the judge was lenient: it rated 7 of 11 cases
  "on point".
- One reason was invented. It described *Law Society of Saskatchewan v. Abrametz* as
  about CRA reclassification, but its passage is a list of cited cases.

So:
- **the judge's reason is not shown in the UI** while per-case labelling is on hold (§4).
  The model still writes it first, because that helps the label, and it's kept in the
  trace for checking. Showing it later needs passage ids checked as in `ground()`;
- ties in the judge's order are broken by the cross-encoder score, so a lenient judge
  falls back to today's order;
- the stage stays only if the step-8 evaluation shows it helps (open decision 3).

## 4. On hold: Case Map and per-case labelling

Paused by the team on 2026-12-07. Nothing in steps 0–10 depends on it. Findings to
resume from:
- **The `visualization` branch** (commit ea7d5b3, `web/src/lib/caseRelevance.js`) links a
  case to a phrase only when the phrase is in a hard-coded list of 19 legal terms (or is a
  multi-word query keyword) and appears word for word in both the question and a passage.
  Most questions get no category or one. Its side-by-side "Compare" view is worth reusing.
- **Proposed design:**
  - the query-rewrite call also returns 2–4 "issues" in the question, as the nodes;
  - the cross-encoder scores "does this passage address issue X" to draw issue → case
    edges (drawn at ≥ 0.5);
  - the judge's one-line reason (§3) explains each case.
- **Probe on demo 684.** The cross-encoder separated issues cleanly; the 4B LLM, given
  the same task, tagged either no issue or the first three for every case.

  | Case | Contractor test | CPP/EI reassessment | Penalties | Appeal |
  |---|---|---|---|---|
  | Two Wolves | 0.95 | 0.99 | 0.01 | 0.99 |
  | Nightingale | 0.85 | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 |
  | Sussex Group | 0.00 | 0.48 | 0.26 | 0.91 |
- **Estimated cost:** ≤4 issues × ≤40 passages on the cross-encoder, 3–10 s, run in
  parallel with the views.
- **The same data would give Sources an "Addresses 3 of 4 issues" column**, a measurable
  version of the canvas's "4 of 4 of your facts".

## 5. Outcome vocabulary

**What "outcome vocabulary" meant:** step 1's LLM has to choose `result` from a fixed list
(allowed, allowed in part, dismissed, remitted, other). The open questions were whether
"remitted" covers "new trial ordered" and where costs-only orders go. The bigger problem
is the one you raised: that list fits appeals and applications but not trials ("guilty",
"judgment for the plaintiff").

**Proposal:** two levels, as you suggested, plus a field that keeps the direction.

| Field | Values | Used in |
|---|---|---|
| `group` | the high-level group (table below) | Outcomes chart, facets, chips |
| `succeeded` | the side that brought the case, the side that answered it, partly both, unclear | colour within each group |
| `ruling` | the court's result in a few words: "Appeal dismissed", "Guilty of impaired driving", "Judgment for the plaintiff, $45,000" | reader, tooltips |
| `quote` | the verbatim sentence, checked against the text | reader, "Jump to the decision" |

| Group | Covers |
|---|---|
| **Responsibility decided** | criminal verdicts (guilty, not guilty); civil liability (judgment for the plaintiff or defendant, claim allowed or dismissed at trial); tribunal findings (complaint upheld or dismissed) |
| **Earlier decision reviewed** | appeal allowed or dismissed; judicial review granted or dismissed; leave granted or refused |
| **Sent back** | new trial; matter remitted to the tribunal or the Minister |
| **Penalty or remedy set** | sentencing; damages assessment; support amounts; costs-only orders |
| **Procedural ruling** | motions: strike, stay, adjournment, jurisdiction, disclosure, extension of time |
| **Unknown** | a case whose outcome we tried and failed to extract (below) |

**What "Unknown" means, and what it doesn't.** It covers only cases where step 1 ran and
didn't produce a checked outcome. The card records why, in `unknown_reason`:
- `no_disposition`: the model found no result in the excerpt, for example a document that
  stops before the order, or one that gives reasons only;
- `quote_not_verified`: the model gave a result, but its quote isn't in the text, so the
  result is discarded rather than trusted;
- `error`: the call failed or timed out (re-running the script retries these).

Three other situations are kept apart from it:
- **Statutes** have no outcome. They're left out of outcome charts, with a note
  ("3 statutes not counted"), not put under Unknown.
- **No outcome data at all** (the v2 cards aren't restored, or an old demo): the outcome
  facet, chips and bars are hidden. They don't fill one big Unknown bar.
- **`succeeded: unclear`**: the group is known but not who won, for example a mixed
  costs order. It stays in its group with the grey "Unclear" colour.

The step 1 hand check reports how many cases end up Unknown, and for which reason.

**Why `succeeded` is needed:** "Responsibility decided" says the court decided, not for
whom. Direction is recorded relative to the side that brought the case (plaintiff, Crown,
appellant, applicant, complainant), which makes it comparable across case types:
- "guilty" means the Crown succeeded;
- "appeal dismissed" means the respondent succeeded;
- "judgment for the defendant" means the answering side succeeded.

A bar can then say "the side that brought the case succeeded in 7 of 12". A partial
result such as "appeal allowed in part, sentence reduced" is group "Earlier decision
reviewed" with `succeeded` "partly".

**Colour encodes `succeeded` only.** Groups are told apart by position and label, so the
palette stays at four colours (§7).

## 6. What each design element needs

Status: ✅ available today, 🔧 built in this plan, ⏸ on hold (§4), ❌ dropped or out of scope.

| Element (canvas) | Data | Status |
|---|---|---|
| Case list, court, year, jurisdiction, passages | chunk metadata | ✅ |
| Relevance bar, band, relevance strip | best passage score, per-question bands (§2) | 🔧 step 2 |
| More cases per question (10–29) | rerank keep 40 + dedup (§1) | 🔧 step 2 |
| "Used in the views" marker, judge order | case judge (§3) | 🔧 step 2 |
| Court level, parties, length, statutes, cited cases, decision date, registry | case cards | ✅ cards, 🔧 joined in step 2 |
| Case reason, issue pips, "Addresses N of M issues", Case Map | issues + cross-encoder edges (§4) | ⏸ on hold |
| Outcome chip, outcome bars, Outcomes tab | `group`, `succeeded`, `ruling`, `quote` (§5) | 🔧 step 1 |
| "Jump to the decision" | outcome quote offset | 🔧 steps 1–2 |
| Passages shaded by score, score-coloured minimap | passage scores | 🔧 step 4 |
| Shared filters, filter chips, colour by | `run.filter`, `run.colorBy` | 🔧 step 3 |
| Holding (one sentence) | none | ❌ the outcome quote is shown instead |
| Pin to compare, drag the relevance cutoff | none | ❌ later |
| Fact pips, fact × outcome chart, circumstance × case matrix | per-case fact labelling | ❌ out of scope |

## 7. Design rules for all new and touched UI

- **No dot dividers.**
  - Metadata such as court, year and citation renders as separate elements spaced by CSS
    `gap`, through one component (`components/Meta.jsx`), never `.join(" · ")`.
  - The 39 existing uses in 10 files go in step 3: OverviewTab 9, TracePanel 6,
    SourcesTab 5, Exploration.jsx 4, TimelineTab 4, ProgressPanel 3, ChatPanel 2, Home 2,
    Login 1, WhatIfTab 1.
  - The `visualization` branch adds two more (ComparativeEvidenceView,
    RelevanceStatistics); remove them if that code is brought over.
  - Backend prompt text (`format_evidence`) isn't UI and stays as it is.
- **One colour meaning per view.** Jurisdiction colours stay the default. Outcome colours
  apply only in outcome views, or when the user picks "Colour by: Outcome".
- **Outcome palette:** four theme tokens, one per `succeeded` value. Colours that must be
  told apart also differ in lightness.

  | `succeeded` | Legend text | Token | Colour |
  |---|---|---|---|
  | brought | "Side that brought the case" | `--won-brought` | `#0F6E6E` |
  | answered | "Side that answered it" | `--won-answered` | `#C27A1A` |
  | partly | "Partly both" | `--won-partly` | `#79B8B1` |
  | unclear / unknown | "Unclear" | `--won-unclear` | `#BDBCB5` |
- **Chips show the `ruling` text** ("Appeal dismissed"), never a bare "Dismissed".
- **Show n wherever there's a count or a share.** Bar lengths are case counts, not
  percentages.
- **Missing data** (for example, the cards index wasn't restored) leaves that facet,
  chip or bar out. It isn't counted as "Unknown" (§5). Tabs never break.

---

## 8. Steps

Each step lists its files, what goes in them, and how to tell it's done. Sizes: S ≤ 1 day,
M = 2–3 days.

### Step 0: Shared LLM helper (S, half a day)

**Status (2026-12-07): done.**

- **`legalrag/utils/llm_agent.py`** (new, about 50 lines): move `_OUTPUT_MODES`,
  `_THINKING_OFF` and `_agent()` out of `explore/views.py` as `build_agent(output_type,
  system_prompt, model=None)` and `THINKING_OFF`. `views.py` and `chat.py` import them
  from here.
  - The `model` argument serves rule 6 in §3.
  - It's a move, not a behaviour change. Steps 1 and 2 both use it.

### Step 1: Outcome extraction, offline, once (M)

**Status (2026-12-07):** the code is written and tested; 8 cases have been tried on the
Arbutus 4B. The full run and hand check are on the lab: `docs/lab_experiment_2026-12.md`
Part A. Small differences from the description below:
- the LLM schema's "no result" value is `none_found`, stored as group `unknown` with
  `unknown_reason: no_disposition`;
- quotes shorter than 12 characters aren't accepted as verified;
- statutes get no `outcome` field.

- **`legalrag/ingestion/case_outcomes.py`** (new):
  - `CaseOutcome` (pydantic), as in §5: `ruling` and `quote` first, then `group` and
    `succeeded`.
  - `outcome_excerpt(text)`: the first 1,500 characters (parties, the proceeding) plus the
    last 4,000 (the disposition).
  - `verify_quote(quote, text) -> int | None`: the quote's offset after normalising
    whitespace, or None. A failed extraction is stored as group `unknown` with its
    `unknown_reason` (§5).
  - `async extract_outcome(agent, card, text) -> dict`
- **`legalrag/prompts/case_outcomes.yaml`** (new):
  - the group table from §5 with examples;
  - the rule for `succeeded`;
  - the user template: the excerpt, the two party names from the card, and the regex
    `disposition_hint`.
- **`scripts/build_case_outcomes.py`** (new):
  - reads the 1,065 cases from `documents.json` and `case_cards.jsonl`;
  - appends to `data/app/case_outcomes.jsonl` and skips cases already done (`--force` to
    redo);
  - flags: `--concurrency 8`, `--limit N`, and `--review N` (prints N random results with
    their quotes for hand-checking).
- **`scripts/build_case_cards.py`:** merges `outcome` into each card and adds the
  `outcome.*` keyword fields. `CARD_VERSION` goes to 2, then rebuild and snapshot
  `canlegal-cases-v2`.
- **Run on the lab vLLM**, roughly 15–20 minutes. This is offline, so the Arbutus GPU
  budget doesn't apply.
- **Tests:** `tests/ingestion/test_case_outcomes.py` covers the excerpt bounds,
  `verify_quote` and the schema; no LLM needed.
- **Done when:**
  - every case has an outcome or an `unknown_reason`;
  - a hand check of 30 (`--review 30`) is about 90% or better on `group` and `succeeded`,
    and the Unknown count per reason is recorded in CODING_SESSION.md;
  - `canlegal-cases-v2` restores.

### Step 2: Pipeline and cases per question (M)

**Status (2026-12-07): done; not yet deployed** (the API restart is pending). A live
run, with the embedder and reranker on CPU:
- 31 passages from 17 cases, 17 of 17 cards found;
- the judge made 17 calls in 2.0 s (30–47 output tokens each) and kept 10;
- the rewrite of "mkhljk." now stays "mkhljk".

Differences from the description below:
- the judge's `evidence` field was dropped (reasons aren't shown, §4);
- the views may cite only the passages they were given, plus `q`.

- **`legalrag/explore/cases.py`** (new, pure functions; the docstring states the MaxP and
  band rules):
  - `dedup_cases(ranked, per_case) -> list[dict]`: groups the kept chunks by `doc_id` and
    keeps ≤ `per_case` per case. Each case gets `relevance` (best score), `passages` (ids,
    offsets, scores) and `best_rank`.
  - `relevance_bands(scores) -> {"strong", "related"}`: μ + σ and μ (§2).
  - `generator_passages(cases, limit)`: the round-robin choice from §1.
  - `load_cards(os_client, index, doc_ids)`: one `mget` returning `CARD_FIELDS` only; `{}`
    plus one warning if the index is missing.
- **`legalrag/explore/judge.py`** (new):
  - `CaseJudgement`: `why` (≤25 words; written first, kept in the trace only) and
    `relevance` (on_point | related | background | not_relevant).
  - `async judge_cases(question, cases, cfg, trace) -> list[dict]`:
    - one call per case, all in parallel;
    - the prompt follows §3;
    - the order is judge label, then cross-encoder score;
    - on timeout it returns cross-encoder order.
  - Prompt: `legalrag/prompts/case_judge.yaml`.
- **Rewrite leak fix (§2a):** remove the "2010 BCCA 220" example from
  `prompts/formulator.yaml` and the `citation_filter` description in `schemas.py`.
- **`legalrag/explore/engine.py`:**
  - `_rerank` keeps `rerank_keep` (40) and records all 60 scores for the bands.
  - Evidence comes from `dedup_cases`.
  - The judge runs before the views. The views' context is built from
    `generator_passages(...)`, replacing `llm_evidence_k`.
- **`legalrag/explore/views.py`:**
  - `case_landscape(evidence, cases, cards, bands)` keeps its view id and its `documents`
    list, so existing tabs keep working.
  - Each document gains `relevance`, `band`, `passages`, `card` and `used_in_views`.
- **`legalrag/opensearch/client.py`:**
  - add a public `mget(index, ids, includes)`;
  - exclude `embedding` from the `_source` of `knn_search`, `bm25_search` and
    `hybrid_search`. The app never reads it, and excluding it closes the 2026-11-23
    failure mode.
- **`legalrag/explore/chat.py`:**
  - send the model at most `chat.max_passages` (20): the passages of the case being viewed
    first, then by rank;
  - the `ChatRequest.evidence` limit of 60 stays: a run now has at most 40 passages plus
    the question.
- **`legalrag/prompts/explore_policy.yaml`:**
  ```yaml
  retrieval:   {top_k: 60, rerank_keep: 40}          # replaces evidence_k / llm_evidence_k
  cases:       {passages_per_case: 3, cards_index: canlegal-cases}
  case_judge:  {candidates: 40, keep_min: 10, keep_max: 20, timeout_s: 30, max_tokens: 120, model: null}
  generator:   {max_passages: 20}
  chat:        {max_passages: 20}
  ```
- **Tests:** `tests/explore/test_cases.py` and `test_judge.py` cover:
  - best score wins rather than the sum;
  - the dedup cap;
  - band maths;
  - round-robin passages;
  - judge fallback on timeout (with a fake agent).
- **Done when:**
  - a live run streams `case_landscape` with 10+ cases, each with relevance, band and
    card;
  - with the judge's timeout set to 0, the run still completes in cross-encoder order;
  - "mkhljk." no longer turns into a question about 2010 BCCA 220.

### Step 3: Frontend foundation (S)

**Status (2026-12-07): done and deployed.**
- `npm test` passes (5 tests).
- No dot glyph is left in `web/src`.
- Every tab and new component renders without errors for all 22 rebuilt demos
  (server-side render check; this server has no Chrome for `npm run smoke`).
- Selections passed to `onLook` are now `{item, detail}`.

- **`web/src/lib/cases.js`** (new, pure functions, no React):
  - `runCases(run)`: documents with safe defaults for missing cards.
  - `OUTCOME_GROUPS`, `SUCCEEDED`, `COURT_LEVELS`, `BANDS`: keys, labels, colour tokens
    and display order.
  - `filterCases(cases, filter, skip?)`: `skip` leaves one facet out, so a facet's own
    counts stay visible while it's selected.
  - `facetCounts(cases, key, filter)`, `groupBy(cases, key)`
  - `caseColor(c, colorBy, province)`
- **`web/src/lib/cases.test.js`** using `node:test`, plus a `"test"` script in
  `package.json`. No new dependency.
- **`web/src/lib/exploration.js`:** `EMPTY_RUN` gains `filter: {}` and
  `colorBy: "jurisdiction"`.
- **New components**, each a single file with a header comment:
  - `Meta.jsx`
  - `OutcomeChip.jsx`
  - `FilterBar.jsx`
  - `FacetList.jsx`
  - `charts/StackedBar.jsx`
  - `charts/RelevanceStrip.jsx`
- **`web/src/theme.css`:** outcome tokens (§7), band shades and styles for the new
  components.
- **Remove every "·" divider** (§7). In `pages/Exploration.jsx`, selections become
  objects (`{item, detail}`) instead of "a · b" strings that the suggestions split again.
- **Done when:**
  - `npm test` passes;
  - no "·" is left in `web/src` outside `vendor/`;
  - the app looks unchanged apart from the dividers.

### Step 4: Sources tab upgrade (M)

**Status (2026-12-07): done and deployed (frontend only).**
- The case list is a table as on the canvas: one header row (Relevance, Case, Court and
  level, Year, Outcome, Passages) and every row on the same columns. Click Relevance or
  Year in the header to sort; relevance first by default. The centre column was widened.
- No views tag (team decision): whether a case fed the views isn't shown in the list.
- Passages are shaded by their own score's band.
- "Jump to the decision" uses the verified outcome quote, else the regex hint (offsets
  checked against the reader text: 12 of 12).
- Checked by a server-side render of all 22 demos with three filter combinations: rows,
  strip ticks and filter chips match `filterCases`. Not yet clicked through in a real
  browser.

`tabs/SourcesTab.jsx` keeps its name, id (`sources`) and label. It's rebuilt with the
canvas layout:
- **Title band:** topic, "Shown x of N", strong matches, passages.
- **`FilterBar`.**
- **Left:** `FacetList` × 4 (jurisdiction, court level, outcome group, document type).
- **Centre:** `RelevanceStrip`, then the case table:
  - columns: relevance bar, case (name plus citation), court and level, year, outcome
    chip, passages;
  - "Used in the views" marker;
  - sortable by pipeline order, relevance or year;
  - weak cases faded.
- **Right:** `components/CaseReader.jsx`, moved out of SourcesTab:
  - outcome chip and `ruling`;
  - a case card box: parties, length, top statutes, number of cited cases, decision date,
    registry;
  - "Jump to the decision";
  - the full text through `HighlightedText`, with passages shaded by band.

**Done when:** a facet click changes the table, the strip and the counts; the chips clear
it; and `openEvidence` from other tabs still lands on the passage.

### Step 5: Outcomes tab (S)

**Status (2026-12-07): done and deployed (frontend only).**
- The layout follows the "Outcome breakdown" canvas:
  - header "How the courts decided" / OUTCOMES, with totals per segment colour;
  - a boxed "Outcome by" toggle;
  - rows of label | 32 px bar with counts in the segments | n=, then the note and legend;
  - a side panel with "Selected", the case list, "Filter all views to these N →" and an
    "Ask about them" box. The largest segment is preselected.
- "Outcome by" also offers **Outcome group** (the default), so the five groups are bars
  of their own; court level, jurisdiction and decade as planned.
- Segments are who succeeded plus a light "Outcome unknown" segment; hovering it gives
  the count per reason. The `succeeded` filter facet uses the same five values, so
  "Unclear" and "Outcome unknown" never overlap.
- A new `decade` facet lets "Show these in Sources" carry a decade split.
- "Ask about them" puts the selection and its cases' first evidence ids into the Ask
  context, so the chat reads those cases first. The context is capped at the API's 300
  characters.
- Checked on all 22 demos: totals equal the Sources outcome facet, and every segment's
  filter selects exactly its counted cases, under all four splits.

- **`tabs/OutcomesTab.jsx`**, tab id `outcomes`:
  - totals per group in the title band;
  - "Outcome by": court level, jurisdiction or decade;
  - one `StackedBar` per group, segmented by `succeeded`, with n shown.
- **Clicking a segment** lists those cases, with two actions:
  - **"Show these in Sources"**: sets `run.filter` and switches tab;
  - **"Ask about these cases"**: `onLook`, then opens the Ask panel.
- **Unknown handling (§5):**
  - Unknown is its own bar, and hovering it gives the count per `unknown_reason`;
  - statutes aren't counted, and a note says how many were left out.
- **Done when:** the totals equal the Sources outcome facet, and a segment click shows
  exactly those cases.

### Step 6: Overview redesign (S)

**`tabs/OverviewTab.jsx`**, split into small section components in the same file.
`AskedBand`, `DoneLine`, `NarrowDown` and the follow-ups stay; their dividers go.

- **`CasesAtAGlance`:**
  - four numbers: cases, strong matches, year span, federal courts;
  - the outcome `StackedBar`, linking to Outcomes;
  - the `RelevanceStrip`, linking to Sources.
- **`TopCases`**, replacing `TopSources`: the first 3 cases in pipeline order, each with
  its outcome chip, court and year.
- **`KeepExploring` cards:** Sources, Outcomes, Fact Breakdown, Timeline, Relations.

**Done when:** a fresh run and a replayed demo both render. An old demo without cards
hides the outcome parts, without errors.

### Step 7: Timeline follows the filters (S)

**`tabs/TimelineTab.jsx`:** lists `filterCases(...)`, colours dots with `caseColor` and
gets `FilterBar`. Nothing else changes.

### Step 8: Evaluation, demos, smoke test, docs (S–M)

- **`scripts/eval_case_judge.py`** (offline):
  - on the benchmark questions, compares how many ground-truth cases are in the
    cross-encoder's top 10 cases versus the judge's 10;
  - runs once with the Arbutus 4B and once with the lab model;
  - the result decides whether the judge stage stays on (open decision 3).
- **Benchmark labels** are read only by this script, never by anything the UI reads.
  (The confidence study in §2a waits until the band floor resumes.)
- **Demos:** `python scripts/build_demos.py --force` on a machine with the LLM and the
  `canlegal-cases` index, so all 22 demos carry the new fields.
- **`web/scripts/smoke.mjs`:**
  - screenshots of Sources and Outcomes;
  - one facet click, checking that the table count and the Outcomes totals change;
  - a check that no "·" appears in the rendered text.
- **Docs:**
  - `web/README.md`
  - `legalrag/README.md` (pipeline, `cases.py`, `judge.py`)
  - `docs/explore_app.md` (events, policy keys)
  - `CLAUDE.md`
  - `CODING_SESSION.md`

### Order and dependencies

```
Step 0 ─┬─▶ Step 1 (outcomes, offline) ──────────────┐
        └─▶ Step 2 (pipeline) ─┐                     │
Step 3 (frontend base) ────────┴─▶ 4 Sources ─▶ 5 Outcomes ─▶ 6 Overview ─▶ 7 Timeline ─▶ 8
```

Steps 1, 2 and 3 can run in parallel after step 0. Steps 4–7 work before step 1 finishes:
the outcome parts stay hidden until the v2 cards are restored.

## 9. Open decisions

1. **Band floor and low-confidence handling: on hold** (§2a). The plan uses μ and σ only.
2. **Weak cases shown faded by default?** Proposed yes.
3. **Keep the LLM judge on Arbutus?** The 4B is lenient: it rated 7 of 11 cases "on
   point". Step 8 measures whether its top 10 beats the cross-encoder's. If it doesn't,
   run it on the lab model or turn it off.
4. **Keep "Colour by: Outcome"?** It's cheap, through `caseColor`.
5. **Which LLM runs step 1:** the lab model (proposed) or the Arbutus 4B.

The outcome groups are accepted for now (2026-12-07). The Case Map is on hold (§4).
