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

### Left over from the chart review (2026-12-21)
P0 to P7 are built (2026-12-21, see `CODING_SESSION.md`). Review page:
https://claude.ai/artifact/SEXNLLiY4azZbeCjmytQpv.
- [ ] **Non-chart items:**
  - an evidence-mentions column in the Sources table (the card has `evidence_mentions`;
    `compact_card` doesn't send it yet).

### Case views plan, remaining steps (`docs/case_views_implementation.md` §8)
- [ ] **Step 6, Overview redesign:** `CasesAtAGlance`, `TopCases`, `KeepExploring`
  cards for Sources and Outcomes.
- [ ] **Step 8** (the demos were rebuilt with the current pipeline in `ebab023`):
  - smoke test extended to Sources, Case profile and Outcomes, with a "no dot dividers"
    check;
  - docs.

## 2. Needs design or a decision

- [ ] **P5 C: lines of authority** (deferred 2026-12-21; the team likes the idea, but it
  needs careful design). One directed timeline per group of cases that cite each other.
  Open problems:
  - dense groups (one example question has a 14-case group): cap, collapse, or "show
    all";
  - label layout when several cases share a year;
  - where it lives (Case profile tab or Timeline);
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

- [ ] **Bring the indexes up to date** (requested 2026-12-24). The code tags every document and gives
  federal cases an `origin` (card version 4); the laptop index and the live site still have the old tags
  (116 of 1,117 documents differ on the laptop, 73 of them `unknown`).
  - Laptop first: `python scripts/update_courts.py --apply`, then `python scripts/build_case_cards.py --index`
    (it has no `canlegal-cases` index yet).
  - Then the live site, with `data/app/case_outcomes.jsonl` present, or the rebuilt cards lose their
    outcomes. New snapshot `canlegal-cases-v4`.
  - Send `origin` through `/api/corpus_map` when the map home page is built.
- [ ] **Wrong or empty case names** in the dataset: 1995 CanLII 150 (R. v. Bernshaw) is "Supreme Court of Canada",
  1993 CanLII 41 is empty.
- [ ] **Statute `kind` on the card** (requested 2026-12-21). Today Acts, Codes, Charters,
  Rules and Regulations all sit in `statutes` with nothing to tell them apart. Corpus
  counts by name ending: Act 1,834, Code 492, Rules 276, Charter 221, Regulation(s) 115;
  90 cases name a regulation.
  - Add `kind` (act / code / charter / rules / regulation) in
    `case_cards.statutes_cited`, from the name's ending (`_KIND` already finds it).
  - Send it in `compact_card`, then let "Statutes in common" split or label them
    (for example "Acts and Codes" vs "Regulations and Rules").
  - Rebuild the cards (CARD_VERSION 5), then run `scripts/refresh_demo_cards.py`.
- [ ] **Regulations cited only by number are missed** (requested 2026-12-21). The statute
  pattern needs a name ending in "Regulation(s)", so "O. Reg. 194/90", "SOR/2002-227",
  "Alta Reg 123/2004", "B.C. Reg. …" and "C.R.C., c. …" are never caught. Not yet
  measured.
  - First count how many cases cite regulations this way.
  - Then add a numbered-regulation pass that keys them by citation (e.g.
    `O. Reg. 194/90|ON`), with the jurisdiction from the prefix.
  - Also drop the noise entry "Alberta Regulation (AB)" (2 cases): it comes from the
    citation form "Alberta Regulation 123/2004", not from a name.

- [ ] **Outcome `succeeded` when the government brings the case** (*Canada (AG) v. X*,
  *Minister v. X*): a government win is sometimes filed as `answered`. Hand-check
  accuracy is 71–86% on `succeeded`.
- [ ] **A person hand-checks the outcomes.** The 82–89% (group) and 71–86% (succeeded)
  figures were scored by Claude, not yet by a person.
- [ ] **A person with legal training checks the courts read from the text** (`reviewed_courts` in
  `canlegal_courts.yaml`, 59 decisions). One decision, 1981 CARSWELLNS 291, still has no court: its
  text does not say. An index built before 2026-12-23 needs `scripts/update_courts.py --apply` and
  `scripts/build_case_cards.py --index`.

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

- [ ] **Real-browser check of the new UI.** Arbutus has no Chrome, so `npm run smoke`
  runs from the laptop. Sources, Case profile, Outcomes, the Timeline scatter (drag to
  filter) and the dot-divider check haven't been clicked through in a browser.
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
