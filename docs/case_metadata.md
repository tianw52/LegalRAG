# Case metadata: where every field comes from

How each piece of information the app shows about a case is produced. There are four
sources:

| Source | When | Cost | Code |
|---|---|---|---|
| **A. The dataset** | ingestion | none | `legalrag/ingestion/canlegal_loader.py` + `canlegal_courts.yaml` |
| **B. Rules over the text** (no LLM) | ingestion, once | ~10 s for the corpus | `legalrag/ingestion/case_cards.py`, `scripts/build_case_cards.py` |
| **C. One LLM call per case** | ingestion, once (lab GPU) | ~3 min for 1,065 cases | `legalrag/ingestion/case_outcomes.py`, `scripts/build_case_outcomes.py` |
| **D. Per question** | every exploration | rerank 1–4 s, judge ~2 s (Arbutus) | `legalrag/explore/cases.py`, `judge.py`, `engine.py` |

A, B and C are stored per document in the **case cards index** `canlegal-cases` (1,117
cards: 1,065 cases and 52 statutes; snapshot `canlegal-cases-v3`). D is computed for each
question and sent in the `case_landscape` view. The frontend reads all of it through
`web/src/lib/cases.js`.

Rules that apply to every field:
- **Nothing is guessed.** A field that isn't found is empty (`null`, `[]`), and the UI
  shows nothing or "Unknown".
- **Text-derived fields keep their evidence:** the matched quote and its character
  offset, so the UI can link to it.
- **The dataset's benchmark labels** (`is_ground_truth`, `ground_truth_query_ids`) are
  never copied into anything the UI reads. Only `scripts/eval_retrieval.py` reads them,
  offline.

Coverage figures are over the 1,065 cases (statutes excluded) unless stated.

---

## A. From the dataset (CanLegalRAGBench `documents.json`)

| Field | How | Coverage, notes |
|---|---|---|
| `citation` | dataset `citation` | all documents |
| `case_name` | dataset `name` | all documents |
| `doc_type` | `case`, or `statute` for rows whose court code is `STATUTE` | 1,065 cases, 52 statutes |
| `year` | dataset `year` | all documents |
| `url` | dataset `url` (CanLII link) | most documents |
| `court`, `court_abbrev` | the dataset court code (`original_source`) is looked up in `canlegal_courts.yaml`; `UNKNOWN` codes fall back to regex rules on the citation and name | 104 documents have code `UNKNOWN` |
| `jurisdiction` | the same YAML: a province code, `federal` or `unknown` | 73 documents are `unknown` |
| `doc_id` | MD5 of the citation, the same id as the chunk index | stable across re-ingests |

The frontend turns `jurisdiction` into a group relative to the user's province:
*your province*, *federal*, *other provinces* or *unknown*
(`web/src/lib/jurisdiction.js`).

## B. Extracted by rules (`case_cards.py`, no LLM)

Every rule is a regex or a lookup and runs on the full text, except where a part of the
text is named. `HEADER` means the first 3,000 characters and `TAIL` the last 4,000.

| Field | How | Coverage | Caveats |
|---|---|---|---|
| `court_level` | court code to level via `court_levels` in `canlegal_courts.yaml`: apex (SCC), appeal, superior, provincial, tribunal, other. Codes not in the table fall back to `court_level_rules` (regex on citation and name) | superior 489, appeal 155, tribunal 138, apex 109, provincial 83, other 1, **unknown 90** | statutes get `n/a` |
| `word_count`, `char_count` | whitespace token count; characters | 100% | median 5,336 words; p10 1,375; p90 14,499; max 78,506 |
| `numbered_paragraphs` | lines starting `[12]` or `12.` | 93% have any | |
| `language` | stop-word counts in the first 5,000 characters, French vs English | all `en` | |
| `parties` | split the case name on ` v. ` / ` v ` / ` vs `. Each side gets a `name` and a `type`: **government** (Canada, a province, Attorney General, Minister, M.N.R., R/Regina/the Queen/King, …), **organization** (Inc., Ltd., Corp., union locals, boards, …), **anonymized** (initials, "Droit de la famille", Doe), otherwise **individual**; `several` = "et al", "and others", multiple names | 95% have both sides | type is a heuristic on the name only |
| `decision_date` | date patterns in HEADER (`2021-05-04`, `May 4, 2021`, `4 May 2021`, `20210504`); kept **only if its year equals the document's year**, so a lower court's date isn't taken | 49% (annotator source 106/572: its headers were stripped) | quote and offset kept |
| `docket` | `Docket:`, `Court File No.`, `File No.`, `N°` in HEADER; must contain a digit | 45% | |
| `registry` | `Registry:`, `Judicial Centre`, `Judicial District` in HEADER | 16% | mostly BC and SK |
| `origin` | federal cases only: `{provinces, basis, quote}`. Supreme Court (`appeal`): the "on appeal from the …" line, else the judgment's own heading for the court below. Other federal courts and tribunals (`hearing`): `Place of hearing`, "Heard at …" or "… was heard at …". Cases that say it only in prose are listed in `reviewed_origins` (`canlegal_courts.yaml`), with no quote | 222 of 425 federal cases (121 of 141 Supreme Court) | `null` when not stated, for appeals through the Federal Courts and for hearings by video. Two provinces when two are named. A hearing place is not always where the dispute arose |
| `before` | `Before:` / `Coram:` / `Presiding:` / `Member:` line in HEADER, cut at the next label | 33% | the judge or member line as written |
| `counsel_listed` | `Counsel:` / `Appearances:` in HEADER | 23% | |
| `self_represented` | "self-represented", "on his/her/their own behalf", "unrepresented" anywhere | 12% | quote and offset kept; a mention, not proof |
| `evidence_mentions` | counts of testimony/testify, witness, cross-examination, affidavit | 72% mention any | a count of words, not of witnesses |
| `cited_cases` | neutral citations in the text (`2015 ONSC 7241` pattern), normalised, own citation removed | 78% cite at least one | misses old reporter-only citations |
| `cited_in_corpus`, `cited_by` | `cited_cases` matched against the corpus's own citations: links between documents in the corpus | 652 links; 167 documents cited by another | |
| `statutes` | capitalised names ending in Act / Code / Charter / Regulations / Rules / Rules of Court, plus whole long titles ("An Act to amend …"), cleaned of headings, sentence words and case names, and tidied against the corpus (`StatuteLexicon`: variants, province prefixes, "EI Act"). One entry per law, `{name, jurisdiction, label, key, mentions, references, first_at}`, at most 15. `jurisdiction` from the citation after the name (R.S.O. → ON), a province prefix, the same name cited elsewhere in the case, a federal-only name, else the case's own province; `label` adds a province ("Human Rights Code (ON)"); `key` = `name\|jurisdiction` groups across cases. `references` = "the Act" / "the Code" / acronyms credited where the text defines them ("(the “Act”)", YCJA) or one statute has ≥2/3 of its kind's mentions | 91% name one; 954 laws (784 names), 270 in ≥2 cases; 92% of entries placed; 13,029 mentions + 7,241 references | top: Criminal Code 300, Charter 202, EI Act 91, ITA 84. An undefined "the Act" with several candidates is left uncredited; a federal court's uncited provincial name stays unplaced |
| `header_found` | any of the labelled header fields found | 60% | |
| `disposition_hint` | the **last** match of "appeal/application/action/claim … allowed/dismissed/set aside/remitted" in TAIL: `{proceeding, verb, group, quote, at}` | 37% | a hint for the LLM and the fallback for "Jump to the decision", **not** an outcome |

Rebuild: `python scripts/build_case_cards.py --index --snapshot canlegal-cases-vN`. Tests
are in `tests/ingestion/test_case_cards.py`.

## C. Extracted by an LLM, once per case (`case_outcomes.py`)

One structured call per case (Qwen3-30B-A3B on the lab vLLM, temperature 0, thinking off,
JSON schema enforced by the server). It reads the **first 1,500 and last 4,000
characters** of the decision. Prompt: `legalrag/prompts/case_outcomes.yaml`. The card's
party names and `disposition_hint` are given as hints.

| Field | Values | How it's kept honest |
|---|---|---|
| `quote` | the sentence stating the result, copied exactly | **checked against the full text** (`verify_quote`: ignores case, quote style and whitespace). If it isn't found, the outcome becomes `unknown` |
| `ruling` | the result in the court's words, ≤15 words ("Appeal dismissed with costs") | shown as the chip text; kept but not trusted when the quote fails |
| `group` | responsibility decided, earlier decision reviewed, sent back, penalty or remedy set, procedural ruling, or `unknown` | the prompt decides in a fixed order: sent back, then motion, then appeal or judicial review, then remedy only, then responsibility decided |
| `succeeded` | `brought` (the side that started the proceeding), `answered`, `partly`, `unclear` | always relative to who brought this proceeding, so it compares across case types |
| `quote_at`, `verified` | character offset of the quote; whether it was checked | `quote_at` drives "Jump to the decision" |
| `unknown_reason` | `no_disposition` (no result in the excerpt), `quote_not_verified`, `error` | shown when hovering "Outcome unknown" |

**Result:**
- group: earlier decision reviewed 468, procedural ruling 171, responsibility decided
  154, penalty or remedy set 142, sent back 64, unknown 66 (no disposition 36, quote not
  verified 30);
- succeeded: answered 588, brought 350, unclear 94, partly 33.

**Accuracy** (hand check of 2 × 30 random cases, scored by Claude against the prompt's
rules, not yet by a person):
- `group` 82–89%;
- `succeeded` 71–86%;
- known weak spot: when the government brings the case (*Canada (AG) v. X*), a win for
  the government is sometimes filed as `answered`.

The team accepted it as is (2026-12-06).

Run: `python scripts/build_case_outcomes.py` (resumable), then rebuild the cards.
Runbook: `docs/lab_experiment_2026-12.md` Part A.

## D. Computed for each question (`explore/cases.py`, `judge.py`)

| Field | How | Shown as |
|---|---|---|
| passage `rerank_score` | Qwen3-Reranker-0.6B scores each of the 60 retrieved chunks: P("yes") that the passage helps answer the (rewritten) question, under the instruction in `explore_policy.yaml → reranker` | passage shading in the reader |
| case `relevance` | the **best** passage score of the case (MaxP), never a sum (sums reward long cases and count overlapping chunks twice) | the number and bar in Sources, the relevance strip |
| `band` | from all 60 scores of the question: strong ≥ mean + std, related ≥ mean, else weak. Thresholds differ per question | bar shade, weak rows faded, dashed lines on the strip |
| `evidence_ids` / passages | chunks kept after rerank (40), at most 3 per case (dedup) | "Passages" column, reader highlights |
| judge `relevance` label | one LLM call per case on its ≤3 passages: on point, related, background, not relevant; the reason is written first and kept only in the trace | not shown |
| `used_in_views` | the 10–20 cases the judge kept (not-relevant ones dropped, capped at 20, topped up to 10); their passages, round-robin up to 20, are what the summary, Fact Breakdown and maps were written from | not shown (team decision) |

## What the UI receives

`case_landscape.spec.documents[]` holds the dataset fields (A), the per-question fields (D)
and a **compact card** (`cases.CARD_FIELDS`):
- `court_level`, `outcome`, `parties`, `word_count`, `decision_date`, `registry`;
- `statutes` (top 5 labels by mentions + references) and `cited_count`;
- `self_represented`, `disposition_hint`.

The other card fields (docket, judge line, evidence mentions, numbered paragraphs, citation
links) stay in the index. Showing one means adding it to `CARD_FIELDS`.

## Not extracted

- **Holding** (one-sentence rule of the case) and **procedural posture beyond `group`**:
  would need another LLM pass with verification. The reader shows the outcome quote
  instead.
- **Per-case fact labels** ("4 of 4 of your facts") and the **Case Map**: on hold
  (`docs/case_views_implementation.md` §4).
- **Judges as people, counsel names, damages amounts:** not extracted. The `before` line
  is kept as text only.
