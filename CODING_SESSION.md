# Coding Session Log

## 2026-10-12 — Exploration UI (CanLegalRAGBench) + local dev environment

**Goal:** an exploration-first legal chatbot. Ingest corpus → user asks → retrieve →
generate interactive views (pre-defined + agent-chosen), personalised by a user profile.
There is no plain-text answer step. Full guide and open decisions: `docs/explore_app.md`.

### Environment
- **Laptop setup mirrors the lab.** OpenSearch 3.4.0 runs through `docker compose up -d opensearch`, and the `legalrag` conda env is used throughout.
- **New `app` extra in `pyproject.toml`:** `fastapi<0.130`, `uvicorn`. FastAPI 0.130+ requires `opentelemetry-api>=1.44`, which conflicts with logfire's pin.
- **Ollama + `qwen3:8b`** installed locally as the LLM fallback. `scripts/serve_qwen3_vllm.sh` serves Qwen3 on the lab 4090 through vLLM.

### Data / ingestion
- **New `legalrag/ingestion/canlegal_loader.py` + `canlegal_courts.yaml`.** Court and jurisdiction mapping for the dataset's court codes, plus citation/name regex rules for UNKNOWN and STATUTE rows. Unmatched rows get `"unknown"`. YAML jurisdiction codes must be quoted, because bare `ON` parses as `true`.
- **New `scripts/ingest_canlegal.py`.** Qwen3-Embedding-0.6B with flat RCTS 1024/128, matching UBC's reference config (NLP-UBC/CanLegalRAGBench `configs/base.yaml`). Index name: `canlegal-qwen3`.
- **Index mapping gains** `court_abbrev`, `jurisdiction`, `doc_type`, `year`, `case_name`, `url`. The indexer and retriever populate them.

### Shared-code fixes (these affect LegalBench-RAG experiments; re-ingest to pick them up)
- **`HierarchicalChunker`: parent IDs are now `stable_id(doc_id, "parent", s, e)`.** Before, a parent no longer than one child got the child's ID and was overwritten on upsert. That hit 27% of documents at parent 4096.
- **`RecursiveCharacterTextSplitter` overlap now follows LangChain's `_merge_splits`.** It carries over whole trailing pieces ≤ `chunk_overlap`. Before, overlap was character-based: 61% of chunks started mid-word and windows could exceed `chunk_size` (up to 1152 at 1024). On the corpus: 0% mid-word starts, max 1024, median overlap 3, 41% of pairs with no overlap (same as LangChain/UBC). `test_recursive_overlap_creates_shared_context` was updated to the new contract, and regression tests were added.
- **`OpenSearchClient`:** list filters become `terms` queries (`_filter_clauses`); added `index_exists()` and `get_chunks_by_doc_id()`.
- **`StructuredQuery.jurisdiction_filter`**, set from the profile (not the LLM).
- **Pre-existing failure, unchanged:** `test_metadata_propagated` builds `HierarchicalChunker()` without `parent_size`.

### Exploration engine + API
- **`legalrag/explore/`** (engine, views, schemas, profile).
- **`legalrag/api/app.py`:** FastAPI with an NDJSON streaming `/api/explore`.
- **Templates:** `legalrag/prompts/explore_policy.yaml` and `explore_views.yaml`.
- **Views:**
  - case landscape and case timeline (from metadata, no LLM);
  - fact toggles (LLM);
  - a planner agent that picks 1–2 ad-hoc views (concept map, comparison, legal test, rule hierarchy, process flow, scenario timeline), rendered with Reyhaneh's Demo renderers.
- **Grounding:** every item cites `e1..eN` or `q` (the question). Invalid IDs are stripped and uncited items hidden.
- **`ExploreSettings` no longer sets `populate_by_name`.** It made pydantic-settings match `.env`'s `EMBEDDING_MODEL` / `LLM_MODEL` by field name, so the API loaded legal-bert against the 1024-dim Qwen index.

### Frontend (`web/`, React 18 + Vite 5, JavaScript)
- **Flow:** login (dev-only, name), then onboarding (province, familiarity, goal, interests), then the workspace.
- **Workspace:** exploration trail, question box with benchmark examples, streamed views, evidence panel with cross-highlighting, document reader with passage highlights, follow-up chips, and a scope toggle (province vs all of Canada).

### Known issues
- The HF router key has no credits (402). The LLM must come from lab vLLM or local Ollama.
- The full ingest on the M2 is slow (hours); the lab 4090 is much faster.

### Lab ingestion workflow
- **Ingestion moves to the lab 4090; the index reaches the laptop via an OpenSearch filesystem snapshot.** Step-by-step guide for humans and Claude on either machine: `docs/lab_ingestion.md`.
- **Laptop `docker-compose.yml`** now sets `path.repo=/usr/share/opensearch/snapshots` and bind-mounts `./opensearch-snapshots` (gitignored).
- **`CLAUDE.md`** has a short "Exploration App" section pointing to these docs.

## 2026-10-12 (cont.) — LLM views verified, reusable structure

- **Index built on the lab, restored on the laptop:** 62,942 chunks, an exact match.
- **End-to-end exploration verified with local Ollama `qwen3:8b`** (`scripts/explore_cli.py --query-id 792`):
  - fact toggles: 7 facts, all backed;
  - the planner chose `legal_test` and `scenario_timeline`;
  - every view item cites retrieved evidence;
  - ~15 min end to end on the M2, against a ~minute expected on the lab vLLM.
- **Bugs fixed:**
  - **Orphaned LLM calls.** View tasks kept running after the client disconnected, saturating Ollama. They're now cancelled in `ExplorationEngine.explore()`'s `finally`.
  - **LLM client and timeouts.** The client now comes from the shared `get_async_client().with_options(timeout, max_retries)` factory. `llm.timeout: 600` and `llm.http_retries: 1` live in `explore_policy.yaml`.
- **Prompt fixes:**
  - follow-ups are phrased as questions the user would ask, with no inline citations;
  - every decision-tree edge must be labelled, and sibling labels must differ.
- **Reusable structure:**
  - `OpenSearchClient.from_settings(embedding_dim, index_name=…)` replaces the copy-pasted per-index settings blocks (engine, ingest script).
  - `scripts/check_chunking.py`: chunker invariant and quality audit.
  - `scripts/explore_cli.py`: terminal exploration runner.
  - Frontend shared code: `web/src/lib/` (exploration reducer, selection model, jurisdiction helpers, storage) and `web/src/components/ViewHead.jsx` / `Placeholder.jsx`.
  - `web/scripts/smoke.mjs` (`npm run smoke`): headless-Chrome end-to-end test.
  - `web/README.md` documents the structure and conventions.

## 2026-10-12 (cont.) — Qwen3 reranker, tracing, optional extra views, READMEs

- **Reranker.**
  - `legalrag/query/reranker.py` gains `Qwen3Reranker`, which implements the official Qwen3-Reranker scoring (P("yes") with an instruction), and a `build_reranker(name)` factory.
  - The explore app uses `EXPLORE_RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B`, with its instruction in `explore_policy.yaml → reranker`.
  - On 8 benchmark queries it kept 28 of 35 retrievable ground-truth documents in the top 20 (ms-marco: 25).
  - It's slower on the M2: ~28 s against ~1 s per 60 candidates.
  - The CanLII pipeline keeps ms-marco via `RERANKER_MODEL`.
- **Tracing.** `legalrag/explore/trace.py` adds `Trace` and `TraceStore`.
  - **The engine records:** step timings, the rewrite, all retrieval candidates with hybrid and rerank scores, and every LLM call. `views._run` captures, via pydantic-ai `capture_run_messages`, the prompts, raw responses, thinking, usage, validation retries and errors.
  - **Endpoints:** `GET /api/traces`, `GET /api/traces/{id}` (live while running).
  - **Files:** `logs/explore_traces/`.
  - **UI:** "Under the hood" drawer (`TracePanel.jsx`).
  - **CLI:** `explore_cli.py` prints a trace summary.
- **Server log.** The API now writes `logs/explore_api.log`. Previously `configure_logging(log_file=None)` silently fell back to `logs/queries.log`; the `None` semantics in `utils/logging.py` don't match its docstring.
- **Extra views are optional.** The planner judges usefulness and chooses 0–3 (`planner.max_extra_views`), with `why_useful` per view and `extra_views_reason`, shown in the UI.
- **Docs.** Root `README.md` rewritten for the current system; new `legalrag/README.md` (backend); `.env.example` gains the `EXPLORE_*` settings.
- **Memory.** Running Ollama 8B, the API (embedder + reranker), Docker and a reranker benchmark at once pushed the 24 GB M2 to ~40 GB of swap. Unload Ollama (`ollama stop qwen3:8b`) when it isn't needed.

## 2026-10-12 (cont.) — dense retrieval default, view timeout, UI redesign

- **Retrieval.** Dense kNN is now the default (`explore_policy.yaml → retrieval.mode: semantic`; `hybrid` and `lexical` are still available). Trace fields were renamed `retrieval_rank` / `retrieval_score`, and the `query` event carries a `retrieved` count.
- **Extra views time out.** Each extra view is limited to `planner.extra_view_timeout_s: 180`, using `asyncio.wait_for`, which also cancels the LLM request. The UI shows "timed out" in the Maps tab, and cancelled LLM calls are still recorded in the trace.
- **UI redesign** following the "LegalRAG Explorer Redesign" canvas:
  - **Look:** paper/ink/accent, Archivo condensed caps, IBM Plex Mono labels, IBM Plex Serif reader.
  - **Pages:** Login, a one-step-at-a-time Onboarding with a province tile map, and Home (ask, benchmark questions, explorations).
  - **Exploration tabs:** Overview / What-if / Cases / Timeline / Maps / Sources (with an in-place reader).
  - **New reusable modules:** `lib/useExplorations.js`, `lib/stats.js`, `components/{AppHeader,ProvinceTiles,primitives,HighlightedText,DemoViz}.jsx`.
  - **Removed:** the old Workspace, EvidencePanel and DocumentReader components, the old views, and `styles.css`.
  - **Run state:** `viewErrors` holds per-view failures.
- **Smoke test.** `web/scripts/smoke.mjs` was rewritten for the new UI. It runs a quick mode by default (no LLM wait); `FULL=1` waits for the LLM views. Text waits are case-insensitive because headings are uppercased by CSS. The quick run passes.
- **Ops note.** An `ollama stop` can leave the runner stuck in "Stopping…", so that requests hang. Restart `ollama serve` if `ollama ps` shows that state.

## 2026-10-12 (cont.) — location options, INFO logging, thinking actually off

- **Ontario bug.** Unquoted `ON` in `explore_policy.yaml` parsed as boolean `true`, so the UI showed "All of Canada" and the profile couldn't be saved. All codes are now quoted, and `tests/explore/test_profile.py` guards against this.
- **Location choices.** "Explore all of Canada", "Outside Canada" and "Prefer not to say" are separate options (`all`, `outside`, `undisclosed`; marked `all_of_canada: true`). All three apply no filter. `profile.filter_province()` is the single place that decides; the UI shows "All of Canada" for them.
- **Under-the-hood logging at INFO** (stdout + `logs/explore_api.log`, prefixed `[trace_id]`), via `Trace`:
  - run start (scope and profile);
  - each step with duration and key fields;
  - the top-10 retrieval candidates and the kept passages after reranking (scores and ranks);
  - each LLM call (model, time, tokens, retries, errors, thinking);
  - timeouts and errors as WARNING.

  Full prompts and raw responses are logged at DEBUG.
- **Thinking is actually off now.** `/no_think` was being ignored by Ollama, so Qwen3 kept thinking. The new setting `llm.thinking_off` is either `ollama` (sends `reasoning_effort: "none"`) or `vllm` (sends `enable_thinking: false`); the `/no_think` suffix was removed. Query rewrite went from 32 s to 6.4 s.
- **Local LLM limits.** On local Ollama 8B the parallel view calls queue, so 3-minute extra-view timeouts fire. That's expected locally; use the lab vLLM for full runs.
- **Structured output is now `native`** (`llm.output_mode`). With thinking off, `prompted` mode made `qwen3:8b` echo the JSON-schema wrapper (`{"properties": …, "title": …}`), and since temperature is 0 every retry was identical, so the fact toggles failed. With `native` (server-side `response_format` JSON schema) it succeeded first try: 7/7 facts backed, 0 retries.

### .env.example: Ollama as the default LLM (2026-10-12)
- LLM section now defaults to local Ollama (`qwen3:8b`), with lab vLLM and the paid HF router as
  commented alternatives, each noting the matching `explore_policy.yaml → llm.thinking_off` value.
  Prompted by a 402 "no remaining credits" from the HF router when `.env` still pointed there.

### Cleanup, archive, reproducible env, docs (2026-10-12)
- **Archived the original CanLII answer pipeline** (unused by both the exploration app and the
  LegalBench-RAG evaluation) to `archive/canlii_pipeline/`, keeping original relative paths:
  `query/{pipeline,router,generator,formulator}.py`, `ingestion/{pipeline,loader,metadata_extractor}.py`,
  `prompts/generator.yaml`, `scripts/{query,ingest}.py`, their tests, `docs/pipeline_breakdown.md`,
  `assets/vector_rag_architecture.png`. Archive README lists what's needed to restore.
- Removed helpers only the archived code used: `BaseQueryFormulator`/`BaseRouter`/`BaseGenerator`,
  `RAGResponse`, `get_sync_client`, `OpenSearchClient.get_parent/get_by_chunk_id/delete_index`,
  `RetrievalSettings.rerank_top_k` (`RERANK_TOP_K`).
- The query-rewrite schema moved from `query/formulator.py` to `explore/schemas.py` as
  `QueryRewriteOutput` (same fields; prompt still `prompts/formulator.yaml`).
- LLM defaults in `core/config.py` now match `.env.example` (local Ollama, `qwen3:8b`).
- **Reproducible env:** `requirements.txt` (pinned direct deps from the working env + `-e .`),
  `environment.yml` (conda, Python 3.11). `pyproject.toml`: dropped unused `tiktoken`/`rich`,
  added directly-imported `transformers`/`torch`/`huggingface_hub`; `eval` extra now
  `google-genai` (what evaluation actually imports; `pytrec_eval`/`datasets` were unused);
  ruff excludes `archive/`. `web/package.json` gets `engines.node >=18`; `package-lock.json`
  re-synced (`npm ci` failed before: missing `@types/node`).
- **Docs:** root README rewritten with step-by-step localhost setup on Ollama (prereqs, snapshot
  restore or ingest, checks, troubleshooting); `legalrag/README.md` has Mermaid architecture +
  sequence diagrams and a step-by-step walk-through of a real run (trace `5ce32f64fd43`);
  CLAUDE.md, docs/explore_app.md, docs/evaluation.md, web/README.md, opensearch/use_guide.md
  updated for the removed pipeline.
- Known: `notebooks/inspect_chunk_spans.ipynb` imports the archived `ingestion/loader.py`;
  `tests/ingestion/test_chunker.py::test_metadata_propagated` still fails (pre-existing).

### Fix: fact toggles flipped together (2026-10-12)
- Toggling one fact flipped every fact with the same status. Since `output_mode: native`,
  qwen3:8b filled `Fact.id` with the status (`stated`, `unknown`, …), and the What-if tab keys
  toggles by id. `Fact` no longer has an LLM-filled `id`; `views.fact_toggle` assigns `f1..fN`.
  Regression test: `tests/explore/test_views.py`.

### Minimal .env (2026-10-12)
- `.env` and `.env.example` now hold only the LLM server choice (`LLM_*`, Ollama active; lab
  vLLM and HF router commented with their `thinking_off` value). Everything else uses the
  defaults in `core/config.py`, which already match the running system: the exploration app
  takes its index/models from `EXPLORE_*` defaults, sizes from `explore_policy.yaml`, and
  embedding dims from the embedder. Dropped `EMBEDDING_*`, `OPENSEARCH_*`, `RERANKER_MODEL`,
  `RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `CHUNK_*`. Verified: settings resolve and OpenSearch pings.

## 2026-10-18 — Demo examples, progress + Ask panel, Overview redesign, vLLM default

### 1. Onboarding familiarity bars
- Selecting a level painted all three bars accent (`.opt.on .level i { … !important }`), so the
  levels became indistinguishable. Bars now use classes: empty = grey, filled = ink, filled +
  selected = accent (`theme.css`, `Onboarding.jsx`).

### 2. Deterministic benchmark questions, precomputed as demos
- **Selection** (`legalrag/prompts/explore_examples.yaml`): 2 local + 2 federal per province;
  all of Canada / outside / prefer not to say → 1 ON + 1 BC + 2 federal. Chosen by screening
  all 532 queries with the app's own retrieval (kNN, profile filter, top 20): province +
  federal + statutes mixed, one per topic batch, short and readable. Federal: 684 (CRA
  contractor vs employee), 56 (COVID advance repayment).
- **Gaps:** MB, QC, NU have **no** benchmark questions → default set. PE has almost no PE
  documents in the corpus (its questions retrieve federal sources). Statutes are rare in
  retrieval overall (most top-20s have 0–2).
- `legalrag/explore/demos.py`: example lists, demo profile/scope, bundle loading, demo traces.
  `scripts/build_demos.py` runs the real engine per question → `data/demos/<id>.json`
  (events + metadata + trace without raw messages; ~150 KB). Runs with a failed view are not
  saved unless `--keep-partial`.
- API: `GET /api/examples` (deterministic, `demo` flag), `GET /api/demos/{id}`,
  `/api/traces/{id}` falls back to demo traces. UI replays a bundle instantly (`demoRun()`);
  the Overview says it's a prepared example and offers "Run it live for my profile".
- Built locally with Ollama so far (slow, lower quality): rebuild on vLLM with
  `python scripts/build_demos.py --force`.

### 3. Layout per the "LegalRAG Explorer Redesign" canvas (chosen: Progress A, Chat A)
- **Tabs:** Overview · What-if · Sources (Cases merged in: jurisdiction groups + type filter ·
  documents · reader) · Timeline · Relations (was Maps). Each non-Overview tab has a title
  band (topic + tab figures). Tabs stay locked until their stage is ready.
- **Progress** (`lib/progress.js`, `components/ProgressPanel.jsx`): % + one bar per stage
  (understand, find sources, What-if, summary, relations; estimated fill while running,
  completes on the real event), "Ready now" links, and a thin bar under the header on every tab.
  Events are stamped with arrival time in the reducer (`run.marks`).
- **Ask panel** (`components/ChatPanel.jsx`, `legalrag/explore/chat.py`, `POST /api/chat`):
  side panel beside every tab (header "Ask" + an Overview button), threads per exploration,
  "Looking at" context that follows the tab/selection (pin to keep it), per-tab suggestions,
  streamed answers grounded only in the run's passages; `[eN]` citations are validated
  server-side and open the passage. Stateless: the client sends the evidence, so demos work.
- **Overview redesign** (`tabs/OverviewTab.jsx`): you asked (full question, scope, under the
  hood) → progress / done line → brief: topic, what the sources say, the 3 most relevant
  sources with snippets | "Help narrow it down" (answer the unstated facts; answers are
  shared with the What-if toggles via `run.answers`) → "Keep exploring" preview cards → follow-ups.
  The planner's internal `extra_views_reason` is no longer shown on the Overview (Relations only).
- Colours are relative to the province the run focused on (a demo's own province).
- Removed: `CasesTab.jsx`, `MapsTab.jsx` (→ `RelationsTab.jsx`), `EXTRA_TILES`,
  `provinceCode`, `yearHistogram`, `GROUP_SHORT`, tile counts in `ProvinceTiles`.
- `web/scripts/smoke.mjs` updated (new tabs, progress, demo + Ask panel; `ASK=0`).

### 4. vLLM as the default LLM
- `.env` / `.env.example` default to the lab vLLM (tunnel on :8001). `LLM_THINKING_OFF` moved
  from `explore_policy.yaml → llm.thinking_off` into `LLMSettings` (`.env`), so each server
  block carries its own value and switching servers is one edit.
- Not verified against vLLM this session: the lab (secb1010-d11) wasn't reachable from the
  laptop (needs SFU network/VPN). Everything was tested with Ollama via env overrides.

### Tests
- `tests/explore/test_demos.py`: example lists per location, quoted YAML keys (caught `ON:`
  → `true`), citation cleanup. Full suite: 33 pass; `test_metadata_propagated` still fails (pre-existing).

### vLLM on the Mac (vllm-metal), same day
- The lab was unreachable, so the vLLM default now also works locally: `brew install
  vllm-project/vllm-metal/vllm-metal` (v0.31.0) + `scripts/serve_qwen3_vllm_metal.sh`
  (`mlx-community/Qwen3-8B-4bit`, port 8001, served name `qwen3`, `--gpu-memory-utilization 0.6`;
  0.45 left a 2.2 GB KV pool, too small for one 16k request). The `.env` vLLM block is unchanged.
- Verified: `response_format` JSON schema + `chat_template_kwargs.enable_thinking: false` work.
- Demo 705 built in 386 s (fact toggles 293 s ‖ planner 158 s, then legal test 195 s) against
  640 s for a comparable run (684) on Ollama. The machine swaps heavily with everything
  running (22 GB swap used).

### Lab vLLM (4090) set up and all 22 demos built on it, same day
- **Lab install** (VPN + `ssh-copy-id` for key login): vLLM 0.32.0 in a venv on the lab's
  local NVMe, not the NFS home: `/local-scratch/twa174/vllm-env`, model cache
  `HF_HOME=/local-scratch/twa174/hf`, launcher `/local-scratch/twa174/serve.sh` (same args as
  `scripts/serve_qwen3_vllm.sh`), log `/local-scratch/twa174/vllm.log`.
  Qwen3-30B-A3B-GPTQ-Int4: 15.7 GB weights, KV cache 46k tokens (~9 concurrent view calls).
  First load ~8 min (download); restarts ~1.5 min. `/local-scratch` may be wiped by IT.
- **Gotchas hit:** (1) without activating the venv, warm-up fails with `No such file or
  directory: 'ninja'` — the venv's `bin` must be on `PATH`; (2) `pkill -f "vllm serve"` inside
  an `ssh '…vllm serve…'` command kills its own shell, so the relaunch silently never ran;
  (3) the tunnel dropped once mid-build (VPN) → use `-o ServerAliveInterval=15`.
- **Runtime per exploration** (22 demos, lab vLLM via tunnel, embedder + reranker on the M2):

  | step | median | min–max |
  |---|---|---|
  | whole run | 58 s | 36–109 s |
  | rerank (Qwen3-Reranker-0.6B, M2) | 45 s | 23–90 s |
  | fact toggles (LLM) | 8 s | 6–10 s |
  | planner / summary (LLM) | 3 s | 2–5 s |
  | each relation map (LLM) | 8 s | 0–11 s |

  Same pipeline on the M2: Ollama qwen3:8b ~640 s, vllm-metal Qwen3-8B ~386 s.
  **The reranker on the laptop is now ~75% of a run** — next speed-up is running it on the
  lab GPU or lowering `retrieval.top_k` (60 candidates). Maps per demo: 0×5, 1×15, 2×1, 3×1.
  Demos total 3.3 MB in `data/demos/`.
- **Bug fixed: runaway generations.** On demos 323 and 928 the model looped at temperature 0
  (repeated JSON / whitespace, 30–55k chars) until the 16k context filled; the validation
  retry then overflowed it (HTTP 400). New `llm.max_output_tokens: 2500` in
  `explore_policy.yaml` caps every view call and chat answer (real outputs ~1k tokens).

## 2026-10-19 — Record which model really ran

- Lab and laptop vLLM both serve the name `qwen3`, so traces and demos only said "qwen3".
  `utils/llm_client.served_model()` asks the server (`/v1/models`: vLLM's `root`, else the id,
  3 s timeout, falls back to the configured name) once per exploration. Stored as
  `trace.llm_model`, sent in the `trace` event, saved as a demo's `model`, and shown in the UI
  ("built in 58 s with Qwen3-30B-A3B-GPTQ-Int4"; "Under the hood" header).
- The 22 demo bundles were backfilled to `Qwen/Qwen3-30B-A3B-GPTQ-Int4` (all built on the lab
  2026-10-19 00:34–01:14 UTC). Test: `tests/explore/test_served_model.py`.

## 2026-11-16 — Fact Breakdown rename + What-if Table tab (format A/B)

- **"What-if" tab renamed to "Fact Breakdown"** (label only; tab id stays `whatif`). Overview link, preview card and progress stage label updated to match.
- **New "What-if Table" tab** (`web/src/tabs/WhatIfTableTab.jsx`, id `whatiftable`). It ports the Demo's comparison scorecard (`Demo/js/viz-renderers.js` `ComparisonRenderer`): facts in rows, then a "In your question" badge (✓ You said / ~ We assumed / ? Not mentioned), a clickable "Holds?" badge (✓ True / ✗ What if not) and an Effect column (`if_changed` when flipped, otherwise `why_it_matters`). Styles are `.wt-*` in `theme.css`; it stacks into cards under 720px.
- Both tabs read `fact_toggle` and write `run.answers`, so flips stay in sync between the two formats for a side-by-side comparison. Both unlock when the facts stage settles (`progress.js`, `ProgressPanel.jsx`). `scripts/smoke.mjs` now takes screenshots of both tabs.
- **New `docs/Arbutus.md`:** documents the Arbutus VM deployment (Caddy → `/srv/legalrag-web` + uvicorn; vLLM Qwen3-4B-AWQ; OpenSearch; systemd units, paths, ports), how to start and check the services, and how to push each kind of change.

## 2026-11-23 — Visualization components plan (no code changes)

- **New `docs/visualization_plan.md`:** ranked plan for case-visibility views (case table hub,
  circumstance × case matrix, outcome bars, relevance reader, time brush, compare, shared
  authorities, court hierarchy, authority network, …) built on one shared case table and
  `run.filter`. Foundations: case-level retrieval to ≤100 cases (`max_cases`), precomputed
  per-document case cards (outcome, court level, cited cases), per-query factor tags from the
  Fact Breakdown facts.
- **Measured on `canlegal-qwen3`:** 1,117 documents; demo runs show 5–15 documents (20 passages);
  922 docs contain neutral citations but only 652 citation links connect two corpus documents,
  so "shared authorities" beats an internal citation graph.

## 2026-11-30 — Deterministic case cards + `canlegal-cases-v1` snapshot

- **New `legalrag/ingestion/case_cards.py` + `scripts/build_case_cards.py`** (F2 of
  `docs/visualization_plan.md`, deterministic part). One card per document, keyed by the chunk
  index's `doc_id` (built through `CanLegalRAGBenchLoader._to_document`, so ids/courts match):
  court level, word count, numbered paragraphs, parties from "A v. B" with a coarse type,
  labelled header fields (decision date, docket, registry, judge line, counsel), self-represented
  flag, evidence-term counts, cited cases (+ `cited_in_corpus` / `cited_by`), named statutes
  with mention counts, regex `disposition_hint`. Text-derived fields carry quote + char offset.
  The dataset's benchmark labels (`is_ground_truth`, `ground_truth_query_ids`) are not copied.
- **`canlegal_courts.yaml`** gains `court_levels` (code → apex / appeal / superior / provincial /
  tribunal / other) and `court_level_rules` for UNKNOWN-code rows. The loader ignores both.
- **Outputs:** `data/app/case_cards.jsonl` (1.7 MB, gitignored), index `canlegal-cases`
  (1,117 docs), snapshot `canlegal/canlegal-cases-v1` (restore tested under a temporary name).
  Restore / rebuild: `docs/lab_ingestion.md` Step 5. Runtime ~10 s. The API does not read it yet.
- **Coverage (1,065 cases):** court level 90% · parties 95% · header found 61% (decision date
  49%, registry 16%, judge line 33%; the `annotator` source has headers stripped) · statutes 90%
  (976 distinct names, 271 in ≥2 cases; chart only those) · cited cases 78% · disposition hint
  37% (a hint for the LLM outcome pass, not an outcome).
- **Tests:** `tests/ingestion/test_case_cards.py` (13, from real BCSC / SKKB / QCCS headers).
- **OpenSearch incident on the Arbutus VM, 2026-11-23 19:15 → 2026-11-30 (fixed by
  `sudo systemctl restart opensearch`).** Every `canlegal-qwen3` search that returned the
  `embedding` field failed with 503: `already_closed_exception` on
  `_n_Lucene99HnswVectorsFormat_0.vec`. The index uses `knn.derived_source`, so returning
  `embedding` re-reads that file. `OpenSearchClient.knn_search` / `bm25_search` /
  `hybrid_search` don't exclude `embedding`, so every exploration would have failed. **No
  users were affected:** the Caddy log shows no `/api/explore` requests between
  2026-11-16 and the fix. Likely trigger: a full-index scroll (all 62,942 chunks, never
  cleared) run from a Claude session just before the first failure; suspected OpenSearch 3.4
  bug with derived source + scroll, not confirmed. Don't run full-index scans on the VM; read
  `documents.json` instead. Verified after the restart: health green, counts 62,942 / 1,117,
  `_source` + kNN searches OK, a live `/api/explore` ran through retrieval and rerank.
  Follow-up: exclude `embedding` in those three queries (the app never reads it; ~1 MB less
  per search, and immune to this failure).

## 2026-12-07 — Case views plan (design only, no code changes)

Plan: `docs/case_views_implementation.md`. It brings the canvas into the app: the
Overview redesign, a Sources tab upgrade (the tab keeps its name), an Outcomes tab and a
new Case Map tab. The circumstance × case matrix is out of scope.

- **Pipeline, following the team diagram:**
  - retrieve 60 chunks;
  - the cross-encoder keeps 40;
  - dedup keeps ≤3 chunks per case;
  - the LLM "case judge" takes the top 20 cases on their chunks and keeps 10;
  - the generator gets ≤20 passages from those 10 cases.

  Measured on 13 server traces: the top 40 chunks span 10–29 cases.
- **Relevance:** a case's score is its best passage's rerank score (MaxP), not the sum.
  Bands are per question: strong ≥ mean + std of the 60 scores, related ≥ mean.
  Measured: 3–10 strong cases per question.
- **GPU probes (Arbutus 4B):**
  - The judge, one call per case in parallel with a compact JSON schema, took 2.4 s for
    11 cases at 34–60 output tokens each.
  - It was lenient (7 of 11 "on point") and invented one reason, so reasons must cite a
    checked passage.
  - Asked to tag issues, the 4B tagged all-or-nothing. The cross-encoder scoring "passage
    addresses issue X" separated them well (demo 684, run on CPU), so the Case Map's
    issue→case edges use the reranker.
  - Probe scripts are in the session scratchpad, not the repo.
- **Outcomes:** a two-level scheme, with groups (responsibility decided, earlier decision
  reviewed, sent back, penalty or remedy set, procedural ruling) plus `succeeded` relative
  to the side that brought the case, the court's `ruling` text and a verified quote.
- Reviewed Ali's `visualization` branch (ea7d5b3, phrase-matched categories). Its Compare
  view is reused; the hard-coded phrase list is replaced.
- **Update (same day):**
  - The Case Map and per-case labelling are on hold; the findings are kept in §4 of the
    plan.
  - Bands: a floor waits on an offline study of what low scores mean (§2a). The server
    traces show the gibberish question "mkhljk." scoring 0.93, because the rewrite leaked
    the prompt's example citation "2010 BCCA 220". Real coverage gaps (car accident,
    missed exam) scored 0.55–0.89. The fix for the leak is in step 2.
  - "Unknown" outcome is defined as "extraction tried and failed", with an
    `unknown_reason`.

## 2026-12-07 — Plan steps 0–1 (case outcomes) + lab runbook

- **Step 0:** `legalrag/utils/llm_agent.py` (`build_agent`, `THINKING_OFF`, moved out of
  `explore/views.py`; it gains `model=` and `max_tokens=` overrides). `views.py` and
  `chat.py` import from it. No behaviour change: the explore tests pass.
- **Step 1, code only.** The full run is on the lab.
  - `legalrag/ingestion/case_outcomes.py`:
    - the `CaseOutcome` schema (quote, ruling, group, succeeded);
    - an excerpt of the first 1,500 and last 4,000 characters;
    - `verify_quote`, which ignores case, quote style and whitespace and maps back to the
      source offset;
    - an unchecked or missing result becomes group `unknown` with `unknown_reason`.
  - Prompt: `legalrag/prompts/case_outcomes.yaml`.
  - `scripts/build_case_outcomes.py` is resumable: it appends results, skips finished
    cases, retries errors, and has `--review N`.
  - `build_case_cards.py` merges `outcome` into the cards (`CARD_VERSION` 2, new
    `outcome.*` mapping). Statutes and cases not run get no `outcome` field.
  - Tests: `tests/ingestion/test_case_outcomes.py`, 8 tests.
- **Arbutus 4B trial on 8 Federal Court cases** (scratchpad output; `data/app/` is
  untouched): 6 s, all 8 quotes verified. On the first prompt only 2 of 8 groups were
  right: judicial reviews were filed as `responsibility_decided`, and "referred back"
  wasn't `sent_back`. Explicit ordered rules in the prompt raised it to 5 of 8. The lab
  30B must pass the 30-case hand check.
- **Experiment tooling:**
  - `scripts/eval_retrieval.py`: raw question, kNN top 60, optional app reranker, MaxP
    document ranking; reports recall@5/10/20, hit@10, MRR and the document count. Smoke
    test: 3 questions in 7 s on CPU.
  - `ingest_canlegal.py` gains `--batch-size` and `--doc-prefix`, and `embedder.py`
    gains `PrefixedEmbedder` and a `batch_size` argument on `build_embedder`. Defaults
    are unchanged.
- **Runbook:** `docs/lab_experiment_2026-12.md`.
  - Part A: outcomes with the 30B, hand check, snapshot `canlegal-cases-v2`, outcomes
    file to Arbutus.
  - Part B: new indexes `canlegal-qwen3-8192` and `canlegal-nemotron-8192` next to
    `canlegal-qwen3`, six evaluation runs, results table. Arbutus keeps its current
    embedder.
- **Known lint warning, untouched:** `embedder.py` `CachedEmbedder` `zip()` without
  `strict=` (ruff B905).

## 2026-12-06 — Lab run, Part A (case outcomes): A1–A4 done, stopped before A5

Runbook: `docs/lab_experiment_2026-12.md`. Lab machine, vLLM Qwen/Qwen3-30B-A3B-GPTQ-Int4
(served as `qwen3`), concurrency 8, about 170 s per full run of 1,065 cases (6.3 cases/s).

- **Setup:** `.env` gained the vLLM block (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_THINKING_OFF=vllm`,
  `EXPLORE_LLM_MODEL=qwen3`). `LLM_MODEL` stays `gemini-3-flash-preview` for `query_rewrite.py`.
- **A1:** 1,117 cards (1,065 cases, 52 statutes), CARD_VERSION 2.
- **First full run (original prompt):** 1 `error`, which failed on every retry. 2015 ONSC 1984
  *Yonathan v Matrook*: the model quoted the whole numbered order, overran
  `MAX_OUTPUT_TOKENS = 400`, and the JSON was cut off.
- **Hand check, original prompt (30 cases, `--review 30 --seed 1`):** about 10–16/28 `group`
  correct. 172 rulings saying "appeal allowed/dismissed" were filed as
  `responsibility_decided`. Motions (strike, amend, abuse of process) were filed as
  `responsibility_decided`. Mixed verdicts were not `partly`.
- **Prompt changes (`legalrag/prompts/case_outcomes.yaml`, field names and values unchanged):**
  - the quote must be under 60 words; for a long numbered order, copy only the first result
    item;
  - the quote is never a judge's name, signature line, heading or statement of law;
  - group decision order is now: sent back → motion inside a proceeding (`procedural_ruling`)
    → appeal or judicial review (any court, including SCC, Tax Court, superior court on
    appeal) → remedy only → otherwise `responsibility_decided`;
  - `partly` covers mixed criminal verdicts; sent back because the applicant won is `brought`.
- **Final run (this prompt):** 1,065 cases; group {earlier_decision_reviewed 468,
  procedural_ruling 171, responsibility_decided 154, penalty_or_remedy_set 142, unknown 66,
  sent_back 64}; succeeded {answered 588, brought 350, unclear 94, partly 33};
  unknown_reason {None 999, no_disposition 36, quote_not_verified 30, error 0}.
- **Hand check, final prompt (scored by Claude against the prompt's rules, not yet by a person):**
  - same 30 cases: `group` 21–23/27, `succeeded` about 20/27;
  - a fresh 30 cases: `group` 23–25/28 (82–89%), `succeeded` 20–24/28 (71–86%).
- **Remaining mistakes:**
  - `succeeded` when the government brought the case (*Canada (AG) v. X*,
    *Minister v. X*): a win for the AG or Minister is filed as `answered`;
  - mixed results ("allowed in part", guilty on some counts) still mostly not `partly`;
  - tax-court insurability appeals and some first-instance tribunal decisions are misgrouped.
- **Tried and reverted:** a fourth prompt aimed at `succeeded` (identify the government
  applicant; "in part" means `partly`). `partly` collapsed from 33 to 2 and it added new
  errors.
- **Decision:** outcomes accepted as they are (team call, 2026-12-06), despite `succeeded`
  being below the runbook's ~85–90% target.
- **A5 done:** 1,065 outcomes merged, `canlegal-cases` count 1117, snapshot
  `canlegal-cases-v2` SUCCESS (1 shard, 0 failed).
- **A6 pending:** the lab can't push to Arbutus (its host key isn't in the lab's
  known_hosts), so `data/app/case_outcomes.jsonl` (≈0.5 MB) goes through the laptop. Then on
  Arbutus: `python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2`.
- **Not done:** Part B.

## 2026-12-07 — Arbutus: case cards v2 with the lab outcomes

- `data/app/case_outcomes.jsonl` arrived from the lab (1,065 cases, model `qwen3` on the
  lab vLLM). Ran `python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2`.
- **Results:**
  - 1,065 of 1,065 cases have an outcome;
  - groups: earlier decision reviewed 468, procedural ruling 171, responsibility decided
    154, penalty or remedy set 142, sent back 64, unknown 66 (no disposition 36, quote not
    verified 30);
  - succeeded: answered 588, brought 350, unclear 94, partly 33.
- **Index and snapshot:** `canlegal-cases` has 1,117 cards, and `outcome.group` can be
  aggregated. The snapshot `canlegal/canlegal-cases-v2` reports SUCCESS; v1 is kept.
- A6 is now done. The hand-check scores and the team's acceptance are in the lab entry
  above. Known weak spot: `succeeded` when the government brings the case.

## 2026-12-07 — Plan step 2: pipeline, case judge, cards per question

Plan: `docs/case_views_implementation.md` step 2. The code is written and tested, but not
deployed: `legalrag-api` still runs the old code until it's restarted.

- **Pipeline:**
  - retrieve 60 chunks;
  - the cross-encoder keeps 40 (`retrieval.rerank_keep`);
  - dedup keeps ≤3 per case (`cases.passages_per_case`), giving evidence `e1..eN` in
    rerank order;
  - the case judge takes the top 20 cases and keeps 10;
  - the views get ≤20 passages, round-robin over the kept cases
    (`generator.max_passages`).

  `evidence_k` and `llm_evidence_k` are gone. The views may cite only the passages they
  saw, plus `q`.
- **New `legalrag/explore/cases.py`** (pure functions except `load_cards`):
  - `dedup_chunks`;
  - `group_cases`, where relevance is the best passage score (MaxP, never the sum);
  - `relevance_bands`, where strong is ≥ μ+σ and related ≥ μ of all 60 scores;
  - `generator_passages`;
  - `load_cards`, one mget to `canlegal-cases` returning compact cards; `{}` plus one
    warning if the index is missing.
- **New `legalrag/explore/judge.py` + `prompts/case_judge.yaml`:**
  - one `CaseJudgement` call per case (`why` first, then `relevance`), all in parallel;
  - order is the label, then the rerank position;
  - a failed call counts as `related`; `not_relevant` is never kept unless every case got
    it;
  - if the step times out (30 s) or every call fails, the order falls back to the rerank
    order and a `view_error` is sent.
  - The reasons go to the trace only.
- **Engine:**
  - `case_landscape` is sent twice: right after retrieval (bands and cards), then after
    the judge (`used_in_views`, `judge_rank`);
  - new `judging` status;
  - trace steps `dedup` and `case_judge`.
- **`views.py`:** `_documents` is replaced by `cases.group_cases`. `_run` is renamed
  `run_agent`, and `test_views` was updated to match.
- **OpenSearch client:** `knn_search`, `bm25_search` and `hybrid_search` now exclude
  `embedding` from `_source` (the 2026-11-23 failure mode). New `mget(index, ids,
  includes)`.
- **Chat:** at most `chat.max_passages` (20) passages, those of the case being viewed
  (any `eN` in the context) first.
- **Rewrite leak fixed:** the example citation is gone from `formulator.yaml` and the
  `citation_filter` description, and a rule says never to add names, citations or facts.
  `formulate("mkhljk.")` now returns "mkhljk".
- **Tests:** `tests/explore/test_cases.py` (8) and `test_judge.py` (5). The suite passes
  except the known `test_metadata_propagated`.
- **Live run** (in-process, embedder and reranker on CPU so the live GPU is untouched;
  demo 684's question):
  - 31 passages from 17 cases, cards found for 17 of 17;
  - bands: strong 0.92, related 0.55;
  - the judge made 17 calls in 2.0 s (30–47 output tokens each) and kept 10;
  - Fact Breakdown and the comparison view built fine.
  - The judge is lenient: most cases were labelled `on_point`, and *Wiebe Door* (the
    leading test case) came 11th, so it wasn't kept.
- **Watch:** the concept map failed on all three attempts by hitting the 2,500-token
  output cap (cut-off JSON). That's a known failure, but with 20 passages instead of 15
  it may happen more often. The step 8 demo rebuild will show the failure rate; if it
  rises, set `generator.max_passages: 15`.

## 2026-12-07 — Plan step 3 (frontend foundation) + deploy of steps 2–3

- **Demos:** all 22 were rebuilt on the lab with the step 2 pipeline (no failed views) and
  copied here. Each has 8–27 cases, cards and the judge's choice.
- **`web/src/lib/cases.js`** (pure functions):
  - `runCases`, with defaults for old demos and missing cards;
  - `OUTCOME_GROUPS`, `SUCCEEDED`, `COURT_LEVELS`, `BANDS`, `DOC_TYPES`;
  - `facetValue`, `facetLabel`, `filterCases` (with `skip`), `facetCounts`, `groupBy`,
    `hasOutcomes`, `caseColor`, `outcomeLabel`.
  - Tests: `src/lib/cases.test.js` (5) via `npm test` (`node --test src/lib/*.test.js`).
- **New components:** `Meta`, `OutcomeChip`, `FilterBar`, `FacetList`,
  `charts/StackedBar`, `charts/RelevanceStrip`. Outcome colour tokens `--won-*` and their
  styles are in `theme.css`. `EMPTY_RUN` gains `filter: {}` and `colorBy`.
- **No dot dividers:** all 38 uses are replaced by `Meta`, words or commas, and no dot
  glyph is left in `web/src`.
  - `onLook(item, detail?)` stores `{item, detail}`; suggestions no longer split strings.
  - The chat context reads "Sources: R v Smith (e2)", and the backend still finds the
    evidence id in it.
- **Check:** this server has no Chrome, so `npm run smoke` can't run. Instead, an esbuild
  + `react-dom/server` script (scratchpad) rendered every tab, the chat and progress
  panels, and the new components for all 22 demos. No errors, and no dot glyphs in the
  rendered text.
- **Deployed** (no traffic in the previous 30 min):
  - `sudo systemctl restart legalrag-api` (step 2 code and new demos);
  - `npm run build` and `rsync` to `/srv/legalrag-web/`;
  - the public site serves the new bundle.
- **Live check through the API** ("Can my landlord evict me for complaining about
  repairs?", all of Canada):
  - first case list at 9.9 s (12 cases, all with cards);
  - judge result at 12.1 s (6 kept);
  - all views done at 58.9 s, with no errors.
- **Not pushed:** this server has no GitHub login; push from the laptop.

## 2026-12-07 — Plan step 4: Sources tab upgrade (frontend, deployed)

- **`tabs/SourcesTab.jsx`** rebuilt on the "Cases hub" canvas; the tab keeps its name.
  - Left: `FacetList` for jurisdiction, court level, outcome and type, with counts under
    the other filters.
  - Centre: `RelevanceStrip` (band lines, weak cases faded), an order switch ("Most
    useful" = pipeline order, relevance, newest), and two-line case rows: relevance bar
    shaded by band, citation, court, level, year, passage count, `OutcomeChip`, and an
    "In views" tag for cases the judge kept.
  - Filters are shared via `run.filter` and `run.colorBy` (`setFilter` and `setColorBy` in
    `Exploration.jsx`); `FilterBar` above.
- **New `components/CaseReader.jsx`:**
  - outcome chip and group, and "Jump to the decision" (verified outcome quote, else the
    regex hint);
  - a case card box with only the known facts (parties with type, length, decision date,
    registry, top statutes, cited cases, self-represented);
  - the full text with passages and minimap shaded by the band of each passage's own
    score.
- **`HighlightedText`:** `band` per passage and an optional `decision` range.
- **`lib/cases.js`:** `bandOf` and `runBands` (+1 test, 6 in total). The dead
  `.group-*` CSS is removed.
- **Checks:**
  - outcome quote offsets line up with `/api/document` text (12 of 12 sampled);
  - server-side render of all 22 demos, including Sources with three filter
    combinations: list rows, strip ticks and chips equal `filterCases()`, and no dot
    glyphs.
  - No real-browser check: downloading a headless Chrome on the VM was not permitted.
- **Deployed:** frontend only (`npm run build` + `rsync` to `/srv/legalrag-web/`); the
  site serves `index-C7Lq2vtp.js`.
- **Follow-up (same day):**
  - `RelevanceStrip` gains a 0 / 0.5 / 1.0 score axis on the left, faint grid lines,
    height 96 px, and the selected case's score shown above its bar.
  - Each case row shows its relevance score (e.g. "0.92") next to the bar.
  - The strip header names the actual thresholds ("strong from 0.63, related from
    0.30").
  - Deployed (frontend only).

## 2026-12-07 — Views use 10–20 cases after the judge

- **Team decision** (may change later), clarifying the diagram's "20 to 10": after the
  LLM rerank, the views use 10–20 cases.
  - `judge.select_kept()`: drop `not_relevant`, cap at `keep_max: 20`, top up to
    `keep_min: 10` in judge order.
  - `case_judge.candidates: 40`, so every case is judged (questions have 10–29).
  - Fallback keeps the first `keep_max` in rerank order.
- **Generator:** `max_passages: 20`, round-robin over the kept cases (1 each with 20 cases,
  2 each with 10). Tried 30 first, on a live run:
  - the plan's input was 6.9k tokens;
  - Fact Breakdown and comparison looped to the 2.5k output cap, and their retries pushed
    the concept map past the 16,384-token context (HTTP 400).
  - Back to 20: same question, 13 of 14 cases kept, each view's input about 4.7k tokens,
    no errors, done in 121 s (embedder and reranker on CPU). The comparison and concept
    map still reached about 2.3k output tokens, close to the cap.
- **Counts per step:**
  - retrieve 60 chunks;
  - rerank keeps 40;
  - dedup keeps ≤3 per case, giving 20–40 passages from 10–29 cases;
  - the judge keeps 10–20 cases;
  - the views get 20 passages;
  - chat gets 20 passages.
- **Sources tab:** the tag now marks the exceptions, "Not in views" (judged not
  relevant), instead of "In views" on almost every row.
- **Tests:** `test_judge.py` covers `select_kept` (drop, cap, top-up) and the fallback.

## 2026-12-07 — Sources: canvas-style case table, views tag removed

- **The case list is now a table** like the canvas.
  - Header row: Relevance, Case, Court and level, Year, Outcome, Passages (no dot
    divider in "Court and level"). Every row uses the same CSS grid columns.
  - Relevance cell: score number above a band-shaded bar.
  - Case: dot, bold name (ellipsis) and citation.
  - Court abbreviation over level; year; compact outcome chip (one line, full text on
    hover); passage count.
  - Sort by clicking Relevance (default, high to low) or Year in the header; the order
    switch is gone.
  - The centre column is wider (`flex: 3 1 560px`). Below 720 px the header hides and
    rows stack.
- **The "Not in views" / "In views" tag is removed** (team decision).
- **Checks:** server-side render of all 22 demos; demo 684 has 6 header cells and 6 cells
  per row, rows sorted 1.00 to 0.06, no views tag, no dot glyphs. Deployed (frontend
  only).

## 2026-12-07 — Plan step 5: Outcomes tab (frontend, deployed)

- **New `tabs/OutcomesTab.jsx`**, tab `outcomes` after Sources (`lib/tabs.js`; ready
  with Sources in `lib/progress.js`).
  - Title band: cases per outcome group.
  - "Outcome by": outcome group (default), court level, jurisdiction or decade.
  - One `StackedBar` per row: length is the case count, segments are who succeeded plus
    "Outcome unknown" (hover shows the reasons).
  - Side panel: the clicked segment's cases (open in Sources), "Show these in Sources"
    (merges the segment's filter into `run.filter` and switches tab) and "Ask about
    them" (`onLook` with the cases' first evidence ids, then opens the Ask panel).
  - Notes that statutes aren't counted. A run without outcome data says so.
- **`lib/cases.js`:**
  - `OUTCOME_SEGMENTS`, `outcomeSegment`, `segmentFilter`, `outcomeRows`;
  - a new `decade` facet;
  - the `succeeded` facet now returns `unknown` for unextracted outcomes.
- **Bug caught by the check and fixed:** the first `segmentFilter` let "Unclear" match
  unknown outcomes and overwrote the outcome filter for "Outcome unknown". There's a
  regression test; `npm test` passes 8 of 8.
- **Exploration:** Ask suggestions for Outcomes. The chat context is sliced to 300
  characters (the `ChatRequest.context` limit).
- **Checks:** server-side render of all 22 demos, plus Outcomes with a filter. Group
  totals equal the Sources outcome facet, and every segment's filter count equals its
  bar value under all four splits. Deployed (frontend only).
- **Follow-up: Outcomes rebuilt to the canvas; bar overlap fixed.**
  - The bar segments used the class `seg`, which collides with `Segmented`'s `.seg`
    (`min-height: 40px`), so the bars stretched and overlapped. They're now
    `stack-seg`, with no other rule on them.
  - The layout now follows the "Outcome breakdown" canvas:
    - header label "How the courts decided", H1 "Outcomes", totals per segment colour;
    - a boxed mono "Outcome by" toggle;
    - rows of 170 px label | 32 px bar with segment counts | n=, hairline rules under a
      black top rule;
    - a mono note and a colour legend;
    - the side panel: "Selected" with a coloured dot and big title, the case list
      (name, citation, court, year, ruling), "Filter all views to these N →", and an
      "Ask about them" box. The largest segment is preselected.
  - `StackedBar` now takes `scale` and draws segment widths as a share of the largest
    row, with counts inside.
  - Checked: render of all 22 demos. In demo 684 the row widths are proportional (11
    cases = 100%) and the totals and selection are correct. Deployed (frontend only).

## 2026-12-11 to 2026-12-15 — Chat panel with actions and an answer check

- **What:** the Ask panel is a chat that can act before answering. Actions
  (`legalrag/explore/chat_tools.py`): `search_more` (new passages get the next ids e21, e22 …),
  `ask_fact` (one short question with answer buttons), `make_graph` (one of the 6 fixed graph kinds,
  grounded like the planner's views; ids `chat_N`, source `chat`), `case_stats` (counts distinct cases
  by a field, optionally split by a second field), `open_case` (reads more of a case around a passage).
- **Two modes** (`explore_policy.yaml` → `chat.mode`): `tools` uses pydantic-ai tool calling (vLLM needs
  `--enable-auto-tool-choice --tool-call-parser …`); `router` makes one structured call that picks one
  action, then a second call writes the answer (any server).
- **Streaming** (`/api/chat`, NDJSON): `tool_status`, `evidence_added`, `fact_question`, `view_added`,
  `summary`, `delta`, `delta_reset`, `done` (answer, cited ids, removed sentences, actions, trace_id).
  Each message is traced. Older turns are folded into a summary; each history turn is cut to 8000 chars.
- **Numbers come from code** (`explore/stats.py`). Court level, outcome group and who the result
  favours come from the case cards (`canlegal-cases` index via `cases.load_cards`); the chart note
  says so when a chart uses them (`from_cards`).
- **Answer check** (`chat.verify`): after the answer, one LLM call (prompt `chat_verify`) returns the
  sentences their cited passages do not support, including uncited sentences that state law
  (`chat.verify_uncited_words`). They are removed and listed under "Removed N statements". The text
  is kept if the check fails or flags every cited sentence; a short note is added if too little remains.
- **Limits:** chat answers have their own token limit (`chat.max_output_tokens`) and are cut at a
  paragraph break past `chat.max_answer_chars`; one fact question per message, at most 30 words;
  chat LLM timeout `chat.llm_timeout_s`. Errors reach the user as plain messages
  (`legalrag/api/errors.py`) with a "Try again" button.
- **UI:** `ChatPanel.jsx` (streaming, fact card, removed list, phone layout), `StatsChart.jsx` (bar and
  split bar), the "From chat" tab (`ChatViewsTab.jsx`), and facts from the chat in the What-if tab.
- **Shared code:** `utils/llm_agent.py` gains `make_model()` and `structured()` (used by
  `build_agent` and the chat agent); `views.run_agent` passes extra arguments to `agent.run`. Graph
  kinds, stats fields and the citation pattern are defined once. The old single-call `chat` prompt
  was removed.
- **Merged with main (case views):** the prompt gets at most `chat.max_passages` passages, the viewed
  case's first (`chat.chat_passages`); graphs use those, counts use all of the run's passages.
- **Tests:** `tests/explore/test_chat_agent.py`, `tests/explore/test_user_error.py` (explore tests
  pass). `tests/ingestion/test_chunker.py::test_metadata_propagated` fails independently of this work
  (`parent_size=None` in `chunker.py:77`).
- **Known issue:** the answer streams before the check runs, so a removed sentence can show briefly.


## 2026-12-21 — Metadata documentation and chart proposals (no app changes)

- **New `docs/case_metadata.md`:** where every case field comes from.
  - A: the dataset and `canlegal_courts.yaml`.
  - B: rules in `case_cards.py`, with each field's rule, coverage and caveats.
  - C: the LLM outcome pass, with verification, results and hand-check accuracy.
  - D: per question (MaxP relevance, bands, dedup, judge, `used_in_views`).
  - Plus what the UI receives (`CARD_FIELDS`) and what isn't extracted.
- **Chart proposals for review:** `docs/proposals/metadata_charts.html`, built from
  `metadata_charts.src.html` with demo 300's data inlined, and also an artifact page.
  - P0: outcome colours. The live palette fails the dataviz validator: partly vs unclear
    ΔE 3.2 protan and 8.6 normal; teal chroma 0.08. Proposed: brought #008C84,
    answered #C27A1A, partly #6B4FA0, greys only for unclear and unknown. It passes:
    worst ΔE 12.5 protan, 21.5 normal, all ≥3:1.
  - P1 length dot strip (log scale), P2 passage position strips, P3 court-level unit
    ladder, P4 shared statutes ranked bars, P5 citation arc diagram on years, P6 party
    type grid, P7 year × relevance scatter.
  - Not recommended: jurisdiction pie or map (a local search shows only your province,
    federal and unknown), histograms (n = 8–27), self-represented and evidence charts,
    decision date, registry and judge, word clouds.
- **Measured on the 22 demos** to ground the proposals:
  - citation links within a question: 0 in 6 questions, median 3.5, max 26;
  - statutes shared by ≥2 cases: median about 6;
  - self-represented cases: 0–6;
  - decision dates known: ≤9 per question;
  - longest/shortest case within a question: typically about 13×, up to 77×.
- **Found while doing this:** the statute extractor lets the generic "An Act" through
  (3 cases in demo 300); fix it before building P4.
- **Follow-up (P5 redesign):** the arc diagram was too messy. Citation links in a question
  are sparse: 2–9 linked cases, 1–3 groups, max cited-by 7, and 6 questions with none.
  The review page now shows three options with demo 300's data:
  - A, ranked "most cited by these results" with expandable rows;
  - B, a "Cites" / "Cited by" panel for the open case, clickable to walk the chain;
  - C, "lines of authority": one directed mini timeline per connected group (lanes to
    avoid label overlap, arrows from citing to cited, hover lights a case's arrows).


## 2026-12-21 — Statute extraction: four weak spots fixed (case cards v3)

Fixes the weak spots found while documenting the metadata (`docs/case_metadata.md`),
ahead of P4 (shared statutes). No LLM; `CARD_VERSION` 3. Extraction is now two passes:
`StatuteLexicon.build()` over the whole corpus, then `statutes_cited(text, lexicon,
case_jurisdiction)` per document. Each entry is one law:
`{name, jurisdiction, label, key, mentions, references, first_at}`.

- **"An Act" long titles.** A separate regex takes "An Act to amend the Criminal Code",
  "An Act respecting citizenship", "Act to Amend …" whole (67 in the corpus) and blanks
  them before the main regex, so neither "An Act" nor the inner "Criminal Code" is counted.
  "An Act" alone: 27 cases before, 0 after.
- **"the Act" is now credited, as `references`** (kept apart from `mentions`):
  - explicit definitions after a name: "(the “Act”)", "(“YCJA”)"; the alias must be a
    kind word or the name's own initials, so "(SCC)" or "(“ASD”)" no longer count;
  - acronyms of names in the document (YCJA, CDSA, IRPA, ITA), not inside neutral
    citations ("2019 FCA 123") and never a court code;
  - an undefined "the Act" / "the Code" only when one statute has ≥2/3 of the named
    mentions of that kind; otherwise uncredited.
  - Result: 7,241 references on top of 13,029 mentions (3,635 acronym, 1,643 defined,
    2,147 dominant at the last audit). Hand-checked samples of 30 + ~25 were right apart
    from "(IT)" in a Tax Court file number (fixed: acronyms need ≥3 capitals).
- **Same name, different law.** `jurisdiction` comes from, in order: the statute citation
  right after the name (R.S.O./S.O. → ON, R.S.C./S.C. → federal, C.C.S.M. → MB, …), a
  province prefix or possessive ("Alberta’s"), the same name cited elsewhere in the case
  (nearest earlier citation), a name that is federal by itself (Canada/Canadian/Federal,
  the Charter, Constitution Acts, regulations of a federal-only Act) or cited only
  federally in the corpus, the Civil Code (QC), else the case's own province when the
  name is never cited federally. Constitution Act keeps its year (1982: 29 cases, 1867: 22).
  92% of entries placed; a federal court's uncited "Family Law Act" stays unplaced.
  `label` shows a province ("Human Rights Code (ON)"); `key` = `name|jurisdiction`.
- **Noise.** Sentence words as leading noise ("Although the …", "Our Charter"), roman
  numerals, "X Act and Y Act" split into two, "Tribunal’s Rules"-style possessives dropped,
  case names dropped ("Re B.C. Motor Vehicle Act, 1985 CanLII …"), "Charter of Rights and
  Freedoms" → the Canadian Charter, names may end in "Rules of Court" / "Rules of Civil
  Procedure" / "Code of Civil Procedure" ("Alberta Rules" and "Brunswick Rules" were cut
  short). Corpus pass merges a rare form into a common one: plural/apostrophe variants,
  "Effect of the Land Titles Act", "Alberta Interpretation Act" → Interpretation Act (AB),
  "X’s Family Law Act", "EI Act" / "CPP Regulations" → full names.
  - Distinct names 976 → 784; single-case names 705 → 545. By law (`key`, split by
    jurisdiction): 954, 270 in ≥2 cases, 684 in one.
- **Cases naming a statute** 963 → 967 (2 lost, both only "Tribunal’s Rules").
  Cases with more than 5 entries 144 → 120; the cap of 15 cuts 8 cases, 55 entries.
- **App:** `compact_card` ranks by mentions + references and sends `label`. The cards
  index mapping gains `jurisdiction`, `label`, `key`, `references`.
- **Index rebuilt:** `canlegal-cases` (1,117 cards, version 3) and snapshot
  `canlegal-cases-v3` in repository `canlegal`
  (`python scripts/build_case_cards.py --index --snapshot canlegal-cases-v3`).
- **Demos rebuilt** on the lab machine (`python scripts/build_demos.py --force`, vLLM
  Qwen/Qwen3-30B-A3B-GPTQ-Int4): all 22 built 18:36–18:55 UTC, median 52.9 s per run
  (44–60 s), committed as `ebab023` "Rebuild demos with case cards v3". Checked on Arbutus:
  every demo holds card_version 3, and all 327 demo cards equal
  `compact_card()` of the matching card in `data/app/case_cards.jsonl`.
- **Deployed:** Arbutus pulled `ebab023` at 19:09 UTC; `legalrag-api` restarted at 19:13
  (`/api/health` ok, 62,942 chunks).
- **Not done:** P4 still needs the full statute list in the compact card (only the top 5
  is sent).
- Tests: 4 new in `tests/ingestion/test_case_cards.py`, 1 in `tests/explore/test_cases.py`.
  `test_metadata_propagated` still fails as before (unrelated).

## 2026-12-21 — Metadata charts P0 to P7: Case profile tab, Timeline scatter, Sources columns

Charts approved on the review page (`docs/proposals/metadata_charts.src.html`). Placement
decided by the team: P1 to P6 in a new **Case profile** tab, P7 inside the Timeline tab.

### Server: compact card
- **`cases.compact_card(source, question_ids)`** now sends:
  - every statute the card keeps (≤15), as `{key, label}`, ranked by mentions +
    references (was the top 5 labels);
  - `char_count`, for the passage positions;
  - `cites`: the card's `cited_in_corpus` limited to this question's doc_ids.
    `load_cards` passes the ids, so no whole-corpus citation list reaches the UI.
- **New `scripts/refresh_demo_cards.py`.** Rewrites the cards inside `data/demos/*.json`
  from `canlegal-cases`, with no LLM: one mget of about 20 ids per demo. All 22 demos
  refreshed. Citation links within a question: 0 in 6 demos, max 26 (demo 377).

### Web
- **P0 outcome colours.**
  - brought `#008C84`, answered `#C27A1A`, partly `#6B4FA0`; unclear neutral `#9C9B94`.
  - The "Outcome unknown" segment keeps the empty tile, plus an outline.
  - Validator: all checks pass (worst pair ΔE 12.5 protan, 21.5 normal, all ≥ 3:1).
  - Count text is ink on teal and amber, white on purple.
- **New Case profile tab** (`tabs/ProfileTab.jsx`, `lib/profile.js`). It follows the
  shared filters and "Colour by":
  - **P1:** length dot strip (log scale, median tick).
  - **P3:** court ladder (a square per decision; a level click filters).
  - **P4:** statutes in common (≥ 2 cases, top 8 then "Show all"; a click filters).
  - **P5 A:** most cited by these results (rows open to the citing cases).
  - **P6:** first- v. second-named party grid (a cell click filters).
- **New shared filters** in `lib/cases.js`, shown as chips in every tab:
  - `statute` (a statute key);
  - `parties` ("government|individual");
  - `years` ("1990-2005").
- **P5 B:** "Cites" / "Cited by" among this question's cases in the case reader. A click
  moves along the chain.
- **P2 and the P1 mini bar** in the Sources table. The "Passages" column became "Where it
  matches", with one tick per passage at `char_start / char_count`, shaded by band. A new
  Length column shows "6.8k" and a log-scale bar.
  - Cards without `char_count` (old runs) fall back to the passage count.
- **P7: the Timeline is now a year × relevance scatter.**
  - Band lines; weak cases faded; click a dot to select it.
  - Drag across years to set the `years` filter.
  - It now follows the shared filters and colours (plan step 7). The jurisdiction lanes
    are removed.
- **Checks:**
  - `npm test`: 16 pass, 8 of them new (`cases.test.js`, new `profile.test.js`).
  - `pytest tests/explore`: 78 pass.
  - `npm run build` ok.
  - Server render of every tab for all 22 demos:
    - Case profile marks equal `lib/profile.js` under 5 filters, and Sources rows match
      the same filters;
    - Timeline dots equal the dated filtered cases;
    - the reader's cite lists match;
    - the table has 7 header cells and 7 cells per row;
    - no dot dividers.
- **Deployed** as `ad176dc` at 19:44 UTC: `web/dist` rsynced to `/srv/legalrag-web`, then
  `legalrag-api` restarted (health ok, 62,942 chunks).
  - The public site serves the new bundle, and `/api/demos/377` returns the new cards
    (26 citation links, statute keys, `char_count`).
  - A live run ("dismissal for misconduct without notice", scope all): 10 cases, all with
    the new card fields, 7 citation links, judge kept 10.
  - That run took 159 s: the 4B's concept map failed output validation after 2 retries
    (138 s). This is unrelated to the cards, which LLM views don't see, and is the first
    such failure in about 39 concept-map runs in the log.
- **Not done:**
  - a real-browser check (no Chrome on Arbutus);
  - the non-chart items: self-represented filter, evidence column.

## 2026-12-19 — Chat progress steps with wait estimates, charts from Vega-Lite specs

- **Progress steps:** every chat message is now a list of steps in the panel: reading the sources,
  each action (search, chart, graph, open case), reading the results, writing, checking the answer,
  and summarising older turns. Each step shows its elapsed time and, once there are 3 or more past
  runs of that step on the same model, an estimate ("about 15 s left (usually 15 s–30 s)"). After
  the reply the list folds into "Done in N s · K steps".
  - `legalrag/explore/timing.py`: `StepClock` sends `step_start` (id, kind, message, estimate) and
    `step_end` (id, duration, ok). `StepTimes` keeps the last 50 durations per step kind and model
    and appends them to `logs/chat_step_times.jsonl` (gitignored) so estimates survive a restart.
    Estimate = median; range p10–p90 (a p25–p75 range held for only 45% of steps in the first Vulcan run). Failed steps are not used.
  - `chat_tools._timed` closes each action's step; `chat_agent.stream_handler` times the model's
    own steps from pydantic-ai stream events; `chat.answer` times the answer check and the summary.
    `tool_status` is gone (replaced by `step_start`). `done` gains `total_s`.
  - Each trace keeps `chat_steps` (kind, start, duration, ok, the estimate shown) and `chat_total_s`,
    so reply time can be broken down per step and the estimates checked against real times.
  - UI: `web/src/lib/chatSteps.js` (+ tests), the `Steps` list in `ChatPanel.jsx`. The assistant
    message has `aria-busy` while it runs.
- **Charts (`make_chart`, replaces `case_stats`):** the model picks a chart type (bar, stacked_bar,
  grouped_bar, donut, line, heatmap) or writes the drawing part of a Vega-Lite spec; code counts the
  cases (`stats.py`, unchanged) and adds the data.
  - `legalrag/explore/charts.py`: templates per type, `check_spec` for model specs (only mark,
    encoding, title, layer; only the fields `category`, `group`, `count`; no data, URLs, transforms,
    expressions, params). A rejected spec goes back to the model once with the reason; a second
    rejection in the same message draws the chart type instead. Count axes use whole-number ticks;
    line charts over years fill missing years with 0. If `vl-convert-python` is installed the spec
    is also compiled on the server (optional; the browser compiles it anyway).
  - One chart per message. The prompt allows one unasked chart when the answer is about how the
    cases are spread (courts, years, provinces, outcomes) and there are at least 4 cases; never for a
    rule, definition, deadline, procedure or the user's own facts.
  - The view keeps `renderer: "vega"` and `spec` = the counts (as before) plus `chart` and
    `vega_lite`. `web/src/components/VegaChart.jsx` draws it with vega-embed (loaded on first use, its
    own chunk); a click on a mark opens its passages. Older saved views still use `StatsChart.jsx`.
  - New web dependencies: `vega` 6.4.3, `vega-lite` 6.5.0, `vega-embed` 7.5.0 (pinned).
- **Shared:** `llm_agent.model_name()` (the served model name, used to key step times);
  `stats.field_label()`.
- **Tests:** `tests/explore/test_timing.py`, `tests/explore/test_charts.py`, new chat tests for
  steps, chart types, spec retry and fallback, one chart per message. 113 pass
  (`pytest tests --ignore=tests/ingestion`); `npm test` 12 pass; `vite build` OK.
- **Review fixes (same day):**
  - `check_spec` is stricter. It turns malformed values (a list where a field name belongs,
    a non-object axis, deep nesting) into a `ChartError` instead of a crash.
  - It refuses any key ending in `expr` (`labelExpr`), plus `formatType`, `param`, `bind`,
    `cursor` and `config`. It also refuses strings with `//`, `url(`, `data:`, `javascript:` or `<`.
  - It refuses anything that recomputes or rescales the counts: `aggregate`, `bin`, `timeUnit`,
    `impute`, `datum`, scale domains, `zero`, and stacks other than zero. Fixed text in a text mark
    or a tooltip is also refused.
  - Nested layers are checked too.
  - Parallel calls of the same action now close only their own step (a contextvar in
    `chat_tools._timed`).
  - `VegaChart` finalizes the whole vega-embed result on unmount.
  - 131 tests pass.
- **Who-won counts:** the counts text for "who the result favours" now tells the model that "side
  that brought the case" means whoever started the proceeding (the appellant in an appeal). The model
  must not name the worker, tenant, employer or landlord unless a passage says so. In the first
  Vulcan run the model guessed ("often the landlord", "typically the employer").
- **Fixes from the Vulcan runs (rounds 1 to 3):**
  - Charts:
    - transparent background;
    - no axis title on the category axis, because it collided with long labels;
    - `autosize: fit-x` with `contains: padding`, so long labels are no longer cut at the left;
    - the legend wraps in 3 columns.
  - `VegaChart` uses the page font, so Vega measures legend labels correctly (with `font: inherit`
    the labels overlapped).
  - Estimates always show a p10–p90 range. Short steps read "usually under 3 s"
    (`chatSteps.rangeText`).
  - Prompt:
    - no fact question about something the exploration's question already states;
    - when reporting who won, say "the side that brought the case" or "the side that answered it",
      never a guessed party.
  - Eval scripts (local only):
    - the scenario recount reads the new card format (`outcome.group`);
    - the browser test waits on `aria-busy` and checks chat facts on the Fact Breakdown tab
      (What-if Table is Tian's new tab).
- **Last fixes after round 4:**
  - `chat.clean_citations` removes citations of the chart itself ("[chart]", "[Chart: …]").
  - The counts text says each number counts cases, not passages. The model had counted passage
    ids once.
  - Final state: 133 tests pass (`pytest tests --ignore=tests/ingestion`), `npm test` 13 pass,
    `vite build` OK.
  - Vulcan round 4: scenarios 73/73. Chart decisions: 15/16 asked charts drawn, 0/23 distracting.

## 2026-12-19 (late) — Views from the passage vectors

Tian asked what we could show with the embeddings. The index already stores a 1024-dim vector
for every chunk (62,942 chunks, 1,117 documents), so these use them directly:

- **Case reader relevance strip.** `GET /api/document/{id}?q=…` adds `relevance`: every chunk
  of the case scored against the question, ranked within the case. The reader minimap shades
  the whole text by it (click to jump), and lists up to 3 parts in the closest quarter that no
  source passage covers, outlined in the text (`web/src/lib/relevance.js`).
- **Similar cases.** `GET /api/document/{id}/similar`: the 5 closest documents in the whole
  collection by mean passage vector, each with the closest passage pair as the reason. Shown
  under the reader text.
- **Case map tab.** `GET /api/corpus_map` (all documents, t-SNE layout, court level, outcome,
  province) and `/api/corpus_map/locate?q=` (the question placed by its 8 closest cases).
  The exploration's sources are large and coloured; click one to read it. No axes, and the
  note says only neighbourhoods mean something.
- **Embedding vs reranker** in "Under the hood": cosine of the question with each candidate
  (`POST /api/passage_similarity`) next to the reranker rank, with Spearman agreement and how
  many kept passages the embedding alone would not have kept.
- `scripts/build_case_vectors.py` builds `data/app/case_vectors.npz` (under a minute, no GPU).
  It pages with `search_after`: a scroll over the vectors left OpenSearch 3.4 (k-NN derived
  source) unable to return vectors until the index was closed and reopened.
- **Dropped: theme map per exploration.** Tested offline on the 22 demo explorations first.
  With 20 passages, agglomerative clustering mostly split off one outlier (19 + 1 in 13 of 22),
  silhouette was about 0.2, and k-means groups changed under small data changes (ARI 0.5–0.7).
  The groups would not be real themes, so there is no theme view.
- Chart fixes in the same pass: a line over years with fewer than 5 cases in every year is
  drawn as columns (`charts.fit_type`); a who-won chart title naming a party is replaced by the
  field name.
- Tests: `tests/explore/test_semantic.py` (8), `web/src/lib/relevance.test.js` (4).

## 2026-12-20 — Chart audit and fixes

An audit of the chat charts against common chart rules found the forms did not fit our data:
most chats count 10 to 25 cases, so many charts were columns of 1s, stacks with five colours,
or a donut. Colours were assigned by position, so "Appeal courts" changed colour between charts,
and the look did not match the site.

- **Forms follow the counts** (`charts.fit_type`). Years with fewer than 4 cases each are a
  timeline, one dot per case, with a row per group when split. Two fields with fewer than 20
  cases, or more than 4 groups, are a heatmap with the counts in the cells. Who won is one bar
  cut into parts (`share`; "donut" is accepted and drawn this way). Lines need a year with 5
  cases. With fewer than 3 cases, or all cases sharing one value, no chart is drawn and the
  model gives the counts in words (`charts.too_few`).
- **Counts are printed** on bars, segments and cells; count axes are gone.
- **Fixed colour per value** (`charts.VALUE_COLORS`, `web/src/lib/cases.js` `chart`): court
  levels and outcomes keep their colour in every chart and on the case map; who won uses the
  Outcomes tab colours, federal the site's federal blue. Court levels and who won keep their
  natural order. Checked with the dataviz palette validator; the who-won site colours are
  muted (below its chroma floor) but kept to match the Outcomes tab, with counts printed.
- **Site theme**: Archivo text, mono small-caps titles, hairlines, no domain lines, the page
  colour shows through.
- **Titles come from the fields** ("Cases by outcome, split by court level"), so a title can
  never guess a party. The tool still accepts a `title` argument and ignores it.
- **Removed the model-written spec path** (`check_spec` and its retry). In 24 gallery charts
  and the chart eval the model never used it; the new forms cover what it was for.
- `scripts/chat_charts_eval.py` counts "make_chart called, too few cases, counts in words" as
  answering an asked-for chart.
- Tests: `tests/explore/test_charts.py` rewritten (24), chat agent chart tests updated.
- Checked on Vulcan with the real model (round 5): chart eval asked 15/16, unwanted 0/23,
  unasked useful 9/9, forms bar 9, timeline 6, share 6, heatmap 3; browser check 24/24 (the
  heatmap click needed `force` in the test because the printed count sits on the cell).
- Numbers printed on light fills (light teal, greys, sky, orange) are ink, on dark fills white.
  The share bar's axis ends at the case total, so the bar fills the width.
- The "How to read it" note names the part to click (bar, cell, dot, part, point).

## 2026-12-23 — Graphs, free-form charts, Similar cases, UX fixes

Merged Tian's 11 commits into the working copy first. Then, from the meeting notes and a
walkthrough of the app as a first-time user (Nielsen's heuristics, desktop and phone):

- **Trees and sequences redrawn** (`DemoViz.jsx`). Legal tests, rules, procedures and stories are
  numbered steps with full sentences (`OutlineView.jsx`, `lib/outline.js`). Before, labels were cut
  after three lines, colours were off the site's palette, the legend named colours that were not
  drawn, and the text was unreadable on a phone. Comparisons and concept maps still use the Demo
  renderers in `vendor/`.
- **Yes/No on decision trees.** Models fill `edge_label` in two ways: the answer that leads to a
  node (as the schema says) or the question's own answer, which drew 5 of the 12 demo trees one
  step off. `ownAnswers()` detects the second kind; the prompt and schema now say which one is meant.
- **Charts the model designs** (`explore/chart_design.py`, tool `design_chart`). The model picks
  fields, mark and statistic; code computes every value and applies the site's theme and fixed
  colours. `make_chart` stays for counts. Statutes no longer count as cases in either.
- **Case map → Similar cases.** Whole collection with the sources highlighted, zoomed to the
  sources, or only the sources; filters for relevance, jurisdiction and court level; areas named
  after the statute most documents there name (`semantic.landmarks`); a list of close documents
  that are not among the sources.
- **UX fixes.** "facts changed" said 3 before the user had changed anything, now "switched off";
  the empty From chat tab said "Still building…"; "1 statutes"; Overview links to Case profile,
  Outcomes and Similar cases; source ids are at least 24 px to click; facts are written to "you"
  and conclusions are not listed as facts (prompt); a 360 px gap on Fact Breakdown is gone.
- **`LLM_THINKING_OFF`** also takes a JSON object, for models that switch thinking off another way.
- **Guessed parties in who-won answers** (`explore/who_won.py`). The data says which side brought the
  case, not whether it was the tenant or the employer. Code now cuts the guess the prompt rule let
  through, and replaces wins counted by party with the real counts. On 8,239 saved answers it
  changed 7, all of them guesses.
- **Court and jurisdiction of every document** (`canlegal_courts.yaml`, `canlegal_loader.court_code`).
  73 of the 1,117 documents had jurisdiction "unknown", most of them Supreme Court and Federal Court
  of Appeal decisions cited as "1997 CANLII 342". The court now comes from the decision's CanLII
  address (same court as the dataset's code on all 430 rows that have both) or from a list read from
  the text (`reviewed_courts`); none is unknown any more. Rintoul v. X-Ray (1956) was filed under
  Ontario and is a Supreme Court decision. `scripts/update_courts.py` corrects an existing index, the
  case vectors and the demos without embedding again; the demos here are corrected.
- **Jurisdiction colours and labels.** "Other provinces" was a grey next to the grey of "Unknown"; it
  has its own colour (`--other`), checked colour-blind safe with the other two. Labels say "Your
  province (BC)" and "Court not identified"; tooltips name the court or the province.
- **Case map tab** (new, `CaseMapTab.jsx`, `charts/CanadaMap.jsx`, `lib/places.js`). Map of Canada, with
  boxes for the Supreme Court and the other federal courts. Each place shows how many of the question's
  sources come from there; pointing at one also gives the size of the collection there. A click lists its
  cases beside the map and says what decisions from there mean for the user. The outlines
  (`lib/canadaMap.js`, 16 kB) are made by `web/scripts/canada_map.mjs` from Natural Earth, which is in
  the public domain. The Atlantic provinces are too small to write in, so their labels stand in the sea.
  The switch "Map / Boxes" shows the provinces as equal boxes instead (`charts/ProvinceBoxes.jsx`), in
  the layout of the first Cases tab (`1104b28`). Which of the two to keep is not decided.
- **Filters stay in place.** Relevance, jurisdiction and court level are dropdowns in one row at the top of
  Similar cases, Case map and Outcomes (`FilterBar.jsx`, `FilterPick.jsx`). A dropdown used to disappear
  when the other filters left it fewer than two choices, which moved the ones beside it. Now every choice
  stays, with 0 when no case is left, in the dropdowns and in the lists of the Sources tab. The list
  is drawn by the app, because a browser's own `<select>` list cannot be styled everywhere (some draw it
  rounded, in grey). Keys work as in a normal list (`lib/listKeys.js`).
- **Reload and Back.** Explorations lived only in the memory of the page, so a reload lost the question, the
  answers and the chat, and the browser's Back button left the site. They are now kept in `sessionStorage`
  (`lib/savedRuns.js`): they survive a reload, and closing the tab or logging out removes them. They are not
  saved on the server, because the login is a name without a password and anyone could open them by typing
  that name. The oldest go first when the browser has no room. An exploration or reply that a reload cut off
  says so. Each tab is a step in the browser history (`lib/useNav.js`).
- **Sources reader.** Opening the Sources tab moved the page to the first passage, 2,150 px down on a laptop
  and 5,000 px on a phone, past the filters and the list. Now only the text box moves to the passage. When
  there is room for three columns the reader stays in view beside the list. When it is below the list, picking
  a source goes to its title, with links back to the list and on to the passage.
- **Fact Breakdown and What-if Table:** the text of a switched-off fact is no longer crossed out. Facts
  the user never mentioned start switched off, and the line made them look wrong. The pink row, the
  switch and "If not" still show the state. The number at the top says why facts are off ("4 of 6 facts you
  did not mention") instead of "switched off".
- **Skip at sign-up** ended in "Unknown province code". No choice now counts as "Prefer not to say".
- **Small:** "Choose one" at sign-up is grey until something is chosen; the home page says "Try an example
  question"; "If not" and the marks in the What-if Table have more contrast (4.5:1 or better); chart dots can
  be hit in 24 px.
- **Chat panel.** Found in a check on laptop and phone sizes with replayed replies:
  - The ask box was below the screen when a page opened, because the panel was a full screen high and started
    under the header. The panel now fills what is left (`lib/useFitBelow.js`).
  - Every piece of a reply scrolled the whole page to the top. Now only the message list scrolls, to the last
    question, so a long answer is read from its start. It stops once the reader scrolls (`lib/chatScroll.js`).
  - On screens up to 960 px the panel covers the page, so a citation or "Open graph" seemed to do nothing. The
    panel now closes when one is opened, and comes back at the same place.
  - The ask box grows with the question (Shift+Enter for a new line, 2,000 characters at most, the server's
    limit). Text that was not sent is kept when the panel closes, and a suggestion no longer deletes it.
  - Stop ends a reply, and the server cancels its work. The part already written stays, with a note that it was
    not checked against the sources, and it is not sent to the model as history.
  - A citation shows the case name on hover or focus. Copy gives the answer with a list of its sources.
  - A dot on Ask says a reply arrived while the panel was closed. Esc or a click outside closes the thread list.
  - "Ask a question about these sources" puts the cursor in the box; with the panel open it did nothing visible.
- **Map clicks answer where you click.** In Similar cases the details of a dot opened below the map, off the
  screen on a small laptop; they are now a card beside the dot, above or below it, where the screen has room
  (`NearbyMap.jsx`). In Case map, when the list is below the map, a picked place shows a button at the bottom
  of the screen that goes to its sources, and the list links back to the map. With the chat open on a laptop
  the map stayed fixed over that list; it now does so only when the two are side by side.
- **Similar cases map, pointing and names.** Pointing at a dot used the browser's own tooltip, which is slow, dark
  and different in each browser. A small box in the site's style now appears at once, with the name, the court
  and year, and whether it is one of the sources. The pointer picks the closest dot (`pickDot`), so the 6 px grey
  dots are easier to hit. Every source gets a name if one fits, now also above or below its dot (before, only the
  10 most relevant, left or right). "Only your sources" was the same zoom without the grey dots, so it became a
  tick box, "Show other documents". Law names read "Area: Criminal Code", and the legend shows samples of the
  small and faded dots in place of a long sentence. The legend moved from below the map, in 12 px type, to above
  it, and keeps its size when a filter or the tick box changes, so the map stays where it is.
- **Similar, but not in your sources.** The list under the Similar cases map did not say why a close document was
  not a source, so it looked like a miss. Most come from another province, which the search leaves out on purpose.
  Each row now gives the reason, an intro says what the search covered, documents the search could have found come
  first, and the list stops at 3.
- **Sources filters.** A chosen filter turned light grey with white text while the pointer was on it. With one or two
  results, the bars of the relevance strip no longer stretch across the chart.
- **The same box on Timeline, Case profile and Sources.** Their dots and bars still used the browser's own tooltip. They
  now show the map's box (`ChartTip`, `ChartDot`, `useDots`). Pointing and clicking take the nearest dot, so two
  dots close together no longer swap. In the relevance strip the space above a short bar counts as the bar.
- **Open case left out by a filter.** The reader keeps the case, and now says "Not in the filtered list" with a "Clear
  filters" button. The line has its own space, so the text below it does not move.
- **"Strong match" out of reach.** Strong starts at the mean plus one standard deviation of the question's scores. When
  most scores are near 1 that is above 1 (1.06 for demo 315, 1.03 for demo 705), so a case with relevance 1.00
  was only "related" and the page said "0 strong matches". When no score reaches the line, strong now starts halfway
  between the mean and the best score (`cases.relevance_bands`). The two demo files are corrected (0.86 and
  0.83); the other 20 keep their lines. Explorations already saved in a browser tab are corrected when the page
  loads (`withReachableStrong`).
- **Relations: sources stand beside the step.** A click on a step showed its sources in the right column, at the top of
  the page: out of view for 35 of 60 steps on a laptop and 50 of 60 on a phone. Each step now has its sources on its
  right, always visible, by case name and citation in place of "e12"; on a phone they follow the step. A question and
  its results share one list, because 108 of 131 results use only passages of their question. A source that one
  answer alone uses says so ("only for "If no""). A name opens the document at the first passage the step uses.
  Counts of passages are not shown. "Why this map" is above the list. The From chat tab works the same way.
  The concept map and the comparison keep the Demo drawing; their right panel now follows the scroll and names the
  sources.
  - Step numbers no longer start again in each branch. A branch says "If no to step 1: [question]" and can be folded.
  - "With no: ..." was part of the question's text. It now stands at the step that answer leads to (`splitDetail`).
    "Then go to the question: ..." is a link to that step.
  - With the chat open, a click on a step tells the chat which step is meant; the step turns white with a dark border.
    With the chat closed, steps are plain text.
  - Folded branches, the chosen step and the chosen map are kept when the user opens a source and comes back (`useKept`).
- **Document links** say which site they open (`lib/links.js`). All said "CanLII", but 222 of the 1,081 links go
  to other sites (courts, a few paid ones) and 3 are not web addresses, so they are no longer shown as links.
- **No white boxes** behind the Similar cases map and the numbered steps.
- **Live progress while a graph is built.** The step shows the parts the model has finished
  ("4 parts so far: Who controls how the work is done?"), read from its output as it is written
  (`views.part_reader`, event `step_progress`).
- Tests: `test_chart_design.py`, `test_llm_agent.py`, `test_who_won.py`, `design_chart`, progress and
  landmarks tests, `outline.test.js`, `nearby.test.js`, `tests/ingestion/test_courts.py`.

## 2026-12-23 (later): weight in court, help for lay readers, a better answer check

From the interview notes and a second walkthrough as a lay user.

**For the reader**

- **Weight in court.** Every source says what it is worth in the user's province: "Written law", "Must be
  followed", "Must be followed in federal cases" (Federal Court of Appeal), "Usually followed", "Can help",
  "Law of another province". The rules are in `web/src/lib/authority.js` and `legalrag/explore/authority.py`
  (the chat reads the label in front of each passage) and are tested on one table,
  `tests/fixtures/authority_cases.json`. Sources has a filter for it.
- **Thin coverage.** Onboarding and Overview say when the collection has few documents from the user's
  province (`lib/coverage.js`).
- **Questions for a lawyer** on Overview: the open facts plus 3 or 4 questions the planner writes
  (`lawyer_questions`), with a button that copies the list (`lib/lawyer.js`).
- **Legal words explained.** Dotted words show a plain meaning on hover, tap or focus (`lib/glossary.js`,
  `components/Terms.jsx`). Rules keep a word from being explained where it means something else.
- **Older law.** A decision that relies on an Act since replaced says so and names the new Act
  (`lib/oldLaws.js`, a short reviewed list). A2AJ cannot do this for all laws: it has the text of 6,171
  English statutes and matches 435 of the 1,111 statutes our cases cite, but it has no amendment history
  and its dates are not amendment dates.
- **Filter "Someone had no lawyer"** in Sources; shorter rows on phones.
- A tab that crashes shows a message in its place, not a blank page (`components/TabBoundary.jsx`).
- Chat answers show tables and headings, and numbered steps keep their numbers across blank lines
  (`lib/chatText.js`). A reply that breaks off says so; before, the chat stayed busy.

**The answer check** (`chat_agent.verify`, `explore/answer_text.py`)

- One call per cited sentence, all at once, and the model corrects a sentence that says more than its
  source; before, one call read the whole answer and flagged sentences were deleted.
- Tested on 350 sentences of saved answers, read by a second model (Muse-Glimmer-30B). Share of the
  sentences the user would read that the source does not support, with Qwen3.5-27B: 43% without a check, 20%
  with the old one, 7% now. The old check left 170 of the 350 sentences, the new one 318. With Qwen3-4B
  the new check hardly helps (34%).
- Shorter forms of the check are faster (1.9 s and 1.5 s for a whole answer, 3.3 s as it is), but leave more
  unsupported sentences: 12% with a 12-word quote and a 10-word gap, 16% without the quote. Kept the long form.
- One line under the answer says how many sentences were reworded or removed; opening it shows the first
  versions. With Qwen3.5-27B 56 of 66 answers have at least one reworded sentence.
- The code that cuts an answer into sentences was rewritten: "Mr. Smith" was split, a citation after the
  full stop went to the next sentence, and removing one sentence of a bullet also removed its condition
  ("If you are a union member:"). One citation at the end of a paragraph now covers the sentences before it.
- An answer without any citation is checked too.
- The check reads what the user said (question, facts, latest messages). Without it, "Graham matters most for
  your situation" was removed, because no source knows the user.
- A sentence that relied on a citation that was removed gets that citation itself.

**Other fixes**

- **Sources thrown away.** Models write a source id as "[e1]" or "e1, e4" as well as "e1". Only "e1" counted, so
  a map with bracketed ids lost every source and the page showed nothing (6 of 22 legal tests in one run; 19
  of 139 facts lost theirs). `schemas.plain_ids` reads all three forms, for the maps, the facts and the
  chat's tools.
- **Legal tests.** The model used to write the tree as a flat list of nodes with a parent and an answer, and
  sometimes put a result under the opposite answer. It now writes each question with its yes and its no beside
  it (`LegalQuestion`), and `legal_test.tree_items` makes the tree. For the 22 demo questions a second model
  found 9-13% of the answers misplaced, against 22% before. When courts weigh factors, each answer says what it
  points to and the page says "Either way, go on".
  A last step looks for results under the opposite answer (`turn_reversed`): the model sees a question and its
  two results without knowing which is yes, twice, in both orders, and only two agreeing replies swap them. On
  287 questions it named 2, both wrong ("Could the other driver have avoided it?" with yes led to "you are
  liable"). It adds one or two seconds.
- **Sentences cut in the middle.** When the model writes a double quote inside a JSON text, the text ends
  there ("only if you were under a"). The prompts ask for single quotes, and a cut text is asked for again
  (`llm_agent.is_cut`).
- **Charts the model designs.** A median per case, or per statute with a colour, ended in an error when there
  were more than 12 values. Every combination of fields and marks (60,480) was tried on made-up tables: no
  error is left. A chart that counts each case once is refused with a hint.
- **Tools.** A tool call written as text, a tool's name, or a chart that was never made no longer reaches
  the user. Tools are taken away after the last allowed action: Nemotron 3.5 kept calling them until the
  request ended in an error.
- **Years.** The dataset says 2012 for the 15 documents whose citation names no year (14 of them wrong).
  A 1987 decision stood in 2012 on the timeline. The loader now takes the year from the CanLII address or from
  `reviewed_years` in `canlegal_courts.yaml`; two Quebec regulations have none.
- **Courts** of 25 more decisions read from their texts; one stays unknown.
  `scripts/update_courts.py --apply` corrects courts and years in an existing index.
- **Found by a review of these changes, each fixed with a test:**
  - Legal test on the page: a question without a source was left out and its result moved up a step, where it read
    as the answer to the question before. The question now stays, marked "No source found for this step".
  - Answer check: a corrected sentence lost its "not" when it began like its label ("If you are not in a union:"
    under "If you are in a union"); a condition stayed after everything under it was removed; "ask for a lawyer and
    police must stop all questioning" passed as advice and was not checked.
  - Legal test: "No-fault benefits" lost its "No"; factors that share the next question lost their results.
  - Charts: two decisions with one name were added up in one bar; a list cut at 20 cases did not say so; two
    provinces could share a colour in one chart.
- **Found by opening every demo on every tab:**
  - Fact texts and comparison cells showed raw ids such as "[e8]". They are removed on the page (`cleanDetail`,
    `cleanSpec`); the sources are the buttons beside the text.
  - The texts above and beside a map spoke about "the user". The planner prompt now says who reads them.
  - A question for a lawyer with a blank ("such as [insert reason]") is dropped (`schemas.without_blanks`).
  - Comparison columns were topics, so a cell could say "Service method used: Yes". Columns are now yes/no questions.
    The drawing itself is unchanged.
  - A legal test no longer shows results that only say "Proceed to the next step", and folds away a question whose
    yes and no lead to the same thing.
  - Whether a view says "you" or "the person" is decided in code from the question (`views.reader_rule`): someone who
    asks about "a person who enters my home" is not that person.
  - All 22 demos are rebuilt with this code (Qwen3.5-27B): 143 facts, none without a source (19 before). A second
    model agreed with 90% of the 202 answers in the legal tests, called 6% reversed and 4% wrong (78%, 11% and 12%
    in the old format). Six of the tests were then written again after a prompt fix; for demos 1257 and 44 the
    best of three was picked by hand. No lawyer has read them.
- **Chat:** asked "which source matters most for me?", the chat sometimes asked a question back and stopped (2 of 7
  runs of the `recall` scenario). Questions about the sources are now always answered (`ChatDeps.about_sources`).
- Facts are full true-or-false statements, never "Whether ..."; the questions for a lawyer use only facts the
  user gave.
- Sources the chat adds carry their court level, so their weight label is right.
- `HierarchicalChunker` uses the parent size its docstring promises (1,500), which fixes
  `test_metadata_propagated`.

## 2026-10-18 — UI visual redesign (design only, no `web/` code yet)

**Goal:** make the exploration UI visualization-first and less text-heavy, with content split across tabs.
Design canvas (private): https://claude.ai/artifact/2ciUR2xmaDebNNfm9fqN2L. All case names and counts there are illustrative.

### Decisions
- **Look:** light editorial. Off-white `#F2F1ED`, ink `#111`, one vermilion accent `#E5482A` (text `#C43A1E`); Archivo (condensed for display), IBM Plex Mono for labels.
  Hairline rules instead of cards. Jurisdiction colours: your province vermilion, federal `#2F4FD8`, other provinces `#9C9B94`, unknown `#CFCEC7`.
- **Information architecture:**
  - Home (ask, benchmark examples, past explorations), then onboarding as a 4-step wizard (province tile map), then one exploration with tabs.
  - Tabs: **Overview · What-if · Sources · Timeline · Relations** (Maps renamed to Relations). The Cases and Sources tabs were merged into Sources (filters → documents with their passages → reader).
- **Overview is user-centric:** "You asked" bar, "What the sources say" + one CTA, "Help narrow it down" (answer unknown facts / confirm assumptions), and a view list phrased as user questions. No big topic title.
- **Source grouping replaces the map:** your province / federal ("applies across Canada") / other provinces ("not binding — for comparison") / unknown. The wording needs legal review.
- **Progress, option A:** an inline panel on Overview while building. The 100% is split as understand 10, find sources 25, sources & timeline 15, what-if 20, relations 20, summary 10. Tabs unlock as their stage finishes; the panel collapses to "All views ready" when done. Weights should be tuned on real timings, and progress should be driven by the NDJSON events.
- **Chat, option A:** one thread per exploration in a right-side panel that persists across tabs.
  - A "Looking at" line follows the current tab/selection (it can be pinned); each question is stamped with where it was asked.
  - Multiple threads are available through a dropdown.
  - Answers must be grounded in the exploration's evidence with `eN` citations. This is a new free-text step, contrary to the "no answer generation" principle in `docs/explore_app.md`, and it needs a chat endpoint + grounding check.

### Next
- Rebuild `web/` to match: router + one component per tab, a shared `AskPanel`, and progress driven by stream events.

## 2026-12-21 — v2 redesign after reviewing the live app (design only)

Reviewed the live deployment (https://206-12-101-59.sslip.io, test profile "design-review",
benchmark Q1 "repeated entry into a home"). Measured words on screen per tab: Overview 790,
Fact Breakdown 413, What-if Table 461, Sources 6,527 (full decision rendered under the table),
Case profile 294, Outcomes 167, Timeline 58, Relations 49 (empty state).

Main problems: 9 tabs (wraps to 3 lines at 1024 px; Relations empty, "From chat" disabled);
Fact Breakdown and What-if Table duplicate the same 8 facts with 3 different controls;
Sources / Case profile / Outcomes / Timeline are 4 views of the same 15 docs with separate
filters; e1…e27 evidence chips; how-to-read captions under every chart; model name and score
thresholds on the main path; chat panel open by default (40% width); ~300 px blank band under
the title on Fact Breakdown / What-if (CSS bug: `section.band` label column height).

v2 proposals added to the design canvas (row "v2 — less text, details on demand"):
- `V2Audit` — measurements, nav before/after (9 → 4 tabs), 10 findings with HCI principle + fix.
- `V2Overview` — one-line gist (+More), 15-bar source strip with a peek card, one narrowing
  question at a time, 3 follow-up chips (+2 more), system info behind an ⓘ "Under the hood".
- `V2Facts` — Fact Breakdown + What-if merged: one True / Not true / Unsure control per fact,
  consequence shown only when changed, sources + if-true/if-not on row expand.
- `V2Sources` — one tab with lenses (List / Timeline / Outcomes / Profile), shared filter chips,
  4-column table, peek drawer beside the row; full decision only on "Read the decision";
  chart captions moved into ⓘ popovers.
Not yet implemented in `web/`.

### 2026-12-21 (cont.) — AI-native directions (design only)

Added a canvas row "AI-native directions" with three alternatives to the tab layout:
- `AINotebook` — chat-first notebook: each answer carries inline numbered citations (click → quote)
  and an AI-chosen view card with "Why this view?" and Pin; pinned cards collect on a board that
  exports as a brief. Needs: per-turn view generation + citation spans from the backend.
- `AIAgent` — agent workspace: editable "working from" chips (scope, statutes, assumptions) with a
  pending-changes bar (Apply / Undo → re-run), a step log of what the agent did (understood →
  searched → checked facts → chose views, incl. views it skipped and why), views dimmed while
  rebuilding. Maps directly onto the NDJSON stream events (status/query/evidence/view/plan/done).
- `AIClaims` — answer as atomic claims, each with a support meter (statute/appeal vs trial court vs
  AI-inferred), quotes on expand, disagreement shown side by side, "Does this match?" feedback,
  and "What would change this" counterfactuals linked to Facts. Needs a claim-extraction +
  grounding check step (flag claims with no supporting passage).

## 2026-12-24: Direction B chosen and built out (design only)

User picked B (agent workspace). Canvas row "B built out: the full flow" has one working prototype
(`Workspace`) plus the same file opened at six other moments: Ask, Running, Fact, Source, Change, Error.

- Left rail: the assistant's five steps, each with its own action (Edit / Change / View / Review / Check),
  progress out of 100%, one question at a time, and the follow-up box. Replaces the separate chips bar and log.
- Main: short answer with numbered sources, then Map / List / Results / Facts. The Map merges
  Timeline and Case profile (rows = court by weight, x = year, dot size = match, colour = jurisdiction).
- Source panel opens beside the view. Every change shows a notice with Undo. A failed search keeps old results.
- Colour rule: vermilion = BC only; black = actions and selection.
- User style rules: concise wording; 16px body text, reasonable titles; no repeated separators
  (dots, pipes); no large empty areas.
- Backend needed: answer text with passage ids, re-run with changed scope, facts → answer update.

### 2026-12-24 (later): Row C, B made visual (design only)

User liked the visuals of neverjustabuilding.org (not its dark scheme) and thelawgpt.com's home page.
Canvas row "C: the same flow, made visual with one set of dots" (`VisualAsk`, `VisualRunning`,
`Visual`, `VisualMatch`, `VisualResult`). Row B is unchanged for comparison.

- One idea: a dot is a document. The ask page draws a courthouse and mountains with exactly 1,117 dots
  (the CanLegalRAGBench corpus size, `docs/lab_ingestion.md`). On search they move into a grid and matches
  light up; the 15 matches then move into charts and rearrange per view.
- Views: By court, By match, By result (dot bars), List, Facts. Each chart opens with one number and a sentence.
- Serif titles (Newsreader), Archivo body at 16px, highlighted phrase in quotes, "Strongest source" card.
  That card replaces the "What your facts add" box; fact effects remain in the Facts tab.
- Build notes: the 15 dots are buttons moved with CSS transitions; the 1,117 are one canvas;
  both respect reduced motion. The corpus count must come from the backend, not be hard-coded.

## 2026-12-24 (evening): Row D, explorable Similar cases map (design only)

Boards D1 to D3 on the same canvas (`Explore`, `ExploreCase`, `ExploreFlat`). No `web/` code yet.

- **Why:** the live app gained Outcomes, Case map, Similar cases and From chat (11 tabs). Similar cases is a main component, and the user asked for runout.ooo-style interaction.
- **Interaction:** all 1,117 documents on a globe or flat map, drawn on one canvas. Drag, scroll to zoom, arrow keys, Reset. Selecting a dot opens a lens with its 5 most similar documents; selecting one of those moves on, with a path and Back. Find a case; list of similar cases outside the search; Add to sources with Undo (new, not in the live app).
- **Lens layout is not map position.** Similar documents overlap at true scale, so the lens spreads them evenly, closest at upper right then clockwise.
- **Data is a real snapshot** of example 273: `/api/corpus_map` positions, `/api/corpus_map/locate`, `/api/document/{id}/similar`, and the 14 sources with checked quotes. Similar links are embedded for 200 documents near the question; others show a placeholder.
- **Tabs proposed:** Similar cases, By court, By match, By result, List, Facts. Relations, Case map and From chat still need a place.
- **Correction:** the "grave offence" passage shown for Houle is Houle quoting R. v. Meigs, 2007 BCCA 394. Row D says so; rows B and C do not.
- **For `web/`:** `NearbyMap.jsx` is the component to replace; the endpoints already exist. This branch is behind `origin/main`, where that file lives.

## 2026-12-24 (night): Row E, v2 with the new tabs and a map of Canada (design only)

Boards E1 to E9 on the same canvas (`Atlas*`). No `web/` code yet. Desktop size only (checked at 1440×920).

- **Why:** the user asked for v2 as the base, with the new tabs, and a home page map of Canada filled with documents, ready for more statutes and cases.
- **Home map:** one dot per document inside its province. Circles are cases, squares are laws. Drag, scroll to zoom, click a province. Place shows jurisdiction, not town. Within a province, similar documents sit together.
- **Federal has its own area** (398 of 1,117), because it applies across Canada. "Place not known" has one too (72). Feeney (1997 CanLII 342) is listed as unknown in the live corpus map but federal in the run, so it is counted as federal.
- **Search uses the same dots:** documents drop out until the 14 sources remain, then those dots become the ranked bars on Overview. The drop-out order and pace are illustrative; the real search does not work through documents this way.
- **11 live tabs become 5:** Overview, Similar cases (Globe, Flat, Canada), Sources (List, Match, Results, Courts over time), Facts, Relations. Case map → Canada; Outcomes, Timeline and Case profile → Sources; What-if and Fact Breakdown → Facts; From chat → Ask side panel.
- **E9 uses invented counts** (46,000 documents, one dot is 20) to test a larger collection.
- **For `web/`:** the outline comes from `web/src/lib/canadaMap.js` on `origin/main`. Dot positions inside provinces were computed offline, so ingestion would need a step that does this.

### Row E update: map only, federal cases by origin
- **Globe and Flat removed.** They placed dots by topic similarity, not location. Similar cases now uses the Canada map only, with lines to the most similar cases and a ranked list.
- **Federal documents show where the case came from.** 205 of 441 sit in a province, in blue: for the Supreme Court, the province appealed from; for federal courts and tribunals, the place of hearing. Blue means it applies across Canada.
- **The other 236** (17 laws, 27 Supreme Court, 102 federal courts, 90 tribunals) name no province. They sit in a labelled strip that stays put while the map moves.
- **"Place not known" removed.** All 73 documents tagged `unknown` could be placed: 44 federal, 29 provincial. Many are Supreme Court cases with CanLII citations (Ewanchuk, Baker, Feeney). Five also had a wrong or empty case name.
- **Not in the pipeline yet.** The origins came from text rules on the indexed passages, spot-checked only; the 73 fixes are a hand-made list. For `web/`, `canlegal_courts.yaml` needs the jurisdiction fixes and the case cards need an origin field.
- Counts in this update replace the 398 federal and 72 unknown above.

## 2026-12-24 (late): `origin` on the case cards (code, not yet indexed)

The map home page needs a province for federal cases. Corrects two notes in Row E above.

- **Jurisdictions were already fixed in the code.** `reviewed_courts` and the CanLII address lookup leave no document
  `unknown` (federal 442, ON 198, BC 191, AB 116, SK 39, NL 37, NS 25, QC 19, NB 19, YT 12, NT 11, PE 6, MB 2).
  The live site and the laptop index still carry the old tags. The hand-made list of 73 agrees with the code.
- **New card field `origin`** (`case_cards.origin`, card version 4): `{provinces, basis, quote}`. 222 of 425 federal cases
  have one, 23 of them from the new `reviewed_origins` list in `canlegal_courts.yaml`. The other 203 do not say, or came through the Federal Courts.
- **Stricter than the Row E prototype.** That one also guessed from the first provincial court named, which put Morelli
  (2010 SCC 8) in Alberta instead of Saskatchewan. Only stated wording counts now. Every match was read against its quote.
- **A list of provinces,** because 2006 SCC 27, 2012 SCC 13 and 2025 FC 1370 have two.
- **Left alone:** 1994 CanLII 97 (Godin) does not say where it came from. Some case names in the dataset are wrong or
  empty ("Supreme Court of Canada" for 1995 CanLII 150).
- **To take effect:** `update_courts.py --apply`, then `build_case_cards.py --index`, on each machine (with `case_outcomes.jsonl` present, or the rebuilt cards lose their outcomes). `origin` is not in
  `CARD_FIELDS` or `/api/corpus_map` yet; that belongs with the map in `web/`.
- The Row E canvas still shows the prototype's placement and counts (205).

### 2026-12-24 (cont.) — Similar cases tab back to the live layout (design only)

The map of Canada is gone from Similar cases; the tab uses the live by-topic scatter
(`web/src/components/charts/NearbyMap.jsx`) with these HCI changes (boards E4, E10, E11):
- Controls in one row, filters behind one button, the reading note behind "How to read this":
  the whole chart is visible without scrolling at 1440×920.
- Free drag and zoom (mouse, buttons, keyboard) beside "Near your sources" / "Whole collection".
- Every source is named; crowded dots get a thin line to their name. Area labels lose "Area:" and
  give their count on hover.
- A click fills the side panel, not a card over the chart: match in words, quote, and the five most
  similar cases, linked on the chart. Data: `/api/document/{id}/similar`.
- "Similar, not in your sources" moves from below the chart to the top of the side panel, with
  "Add to sources" + Undo and a note that other provinces' cases are not binding.
- Squares for laws, circles for cases; colour by place or by who succeeded.

The map moved to Sources as a fifth view (board E12); Overview's "Open map" goes there. The home map
now uses the `origin` field of card version 4. Not implemented in `web/`.

### 2026-12-24 (cont.) — Options for the hub, the home map and chat charts (design only)

Sources keeps the live design (E6 and E12 are superseded). Nine interactive boards on the canvas, waiting for a choice:
- **F, "Patterns" hub** for Case profile, Case map and Timeline, plus Outcomes: F1 one view at a time; F2 all charts on
  one page, a click on any bar, place or decade filters the rest; F3 one set of dots rearranged by court, year, result, length or place.
- **G, home map:** G1 tidy flat dots, no library; G2 beads on a raised map; G3 stacks, one disc per document.
  G2 and G3 use three.js (595 KB, about 152 KB gzipped), so load it only on Home, with a fallback when WebGL is missing.
- **H, chat charts:** H1 chart in the reply, with "Add to Patterns"; H2 chart goes straight onto the page, with Remove;
  H3 "My board" tab for charts, quotes and cases. All three remove the "From chat" tab.

Not implemented in `web/`. The build (login, onboarding, home, exploration) starts once the options are chosen.

### 2026-12-24 (cont.) — Row I, the chosen design (design only)

Chosen: G2 home map, F2 Patterns hub, H3 My board, live Sources. Boards I1 to I6 on the canvas:
- **I1 Home:** the federal box is flat, fixed under the map, and does not move with zoom or drag. A click leaves federal out.
- **I2 Overview:** scrolls. "What could change this" lists the 8 facts beside a small legal test; both open I3.
- **I3 Facts and legal test:** one page, opened from Overview, no tab. A fact and its step in the legal test (or
  sentencing) share one answer, so changing either updates both. The links between facts and steps are written by hand
  in the prototype (`SEE` map); the app needs the planner to return a fact id on each graph node.
- Tabs are now Overview, Similar cases, Sources, Patterns, My board.

Not implemented in `web/`.

### 2026-12-24 (cont.) — Row I legends and wording (design only)

One set of rules for every mark, labelled on each screen that uses it:
- **Colour = jurisdiction:** orange BC (or the chosen province), blue federal, purple other province, grey not searched or
  not in your sources. **Shape:** circle = case, square = law. Black ring = selected.
- Fact dots no longer reuse those colours: black = you said, grey = assumed, hollow = not sure.
- Legal test: rounded = question, square = conclusion, yellow = where your answers lead, grey = not reached.
- Wording: "place" is now "jurisdiction", "result" is now "outcome".
- Patterns and My board count by jurisdiction (11 BC, 3 federal), as Overview does. Federal cases still sit in the
  province where they began.
- The Patterns tab is now **Case Hub** (the canvas file is still `FinalPatterns.dc.html`). Hovering over or focusing a tab shows one
  sentence on what it does.

Not implemented in `web/`.

## 2026-12-24 (cont.): Row I built in `web/`

The chosen design now runs from login to My board. Structure and conventions: `web/README.md`.

**Backend, small additions**
- `POST /api/explore` and `/api/chat` take `where` (jurisdiction, federal, cases, laws), so one question can search
  something other than the profile's province.
- Legal test questions carry `fact_id` and `fact_answer`, so a fact and its question share one answer.
  **Saved demos lack them** until `python scripts/build_demos.py --force` runs with the LLM; until then their facts
  and legal test are answered separately.

**Web**
- **Home:** what to search on the left, the collection as beads on a raised map of Canada on the right (three.js,
  146 KB gzipped, loaded on demand; a flat map without WebGL). The same map shows the search progress, out of 100%.
- **Tabs:** Overview, Similar cases, Sources, Case Hub, My board. The facts and the legal test are one page, opened from the Overview.
- **Case Hub** replaces Case profile, Case map, Timeline and Outcomes; My board replaces "From chat".
- **Dropped:** the "Most cited" and "Who against whom" charts, and the What-if table.
- **Ask panel** is closed at first; a bar at the right edge opens it. Charts are drawn in the reply, with Keep and Enlarge.
- Styles: 288 unused rules removed; body text 16px, nothing under 14px.
- Fixed on the way: Sources could open just before its case list arrived and say "No case matches".

**Checked** against a stand-in API that replays the saved demos: 122 web tests, 381 Python tests, the production build,
`npm run smoke` with `FULL=1`, and the pages at 375, 768, 1024 and 1440 px wide.
**Not checked:** a run with the real search and LLM. The bead map places federal cases by `origin`, which the laptop
and live indexes do not have yet (see "`origin` on the case cards" above).

## 2026-12-24 (cont.): Year steps, movable Similar cases map, simpler Sources, HCI review

- **Case Hub, Year:** columns are 1, 2, 5, 10, 20 or 50 years wide, the finest that fits the sources and the card
  (`lib/hub.js` `yearColumns`). The filter is now a span (`years: "2000|2004"`) instead of `decade`.
- **Similar cases:** drag, wheel or pinch, buttons and keyboard move the map (`lib/useMapView.js`, `zoomView`/`panView` in
  `lib/nearby.js`). Zoomed in, the other documents get names too. "Near your sources" and "Whole collection" go back.
- **Home:** legend at the top right. A repeated search is listed once.
- **Sources:** a short list and the reader. The table, relevance strip and facet column are gone; less common filters sit
  behind "More filters". The reader shows one part at a time: Text, About this case, Related cases.

**Review against the GeeksforGeeks and LogRocket HCI pages. Fixed:**
- Undo after Remove on My board and after Reset of the facts.
- Loading errors say what to do and offer "Try again"; no developer wording.
- "Show in the text" did nothing when the outcome sentence was inside a matching passage.
- Documents outside your sources look the same on Overview and Similar cases (grey, square for a law).
- One name for the facts page's link and heading; similar cases already in your sources open in the reader.
- Measured on every tab: text contrast at least 4.5:1, no control without a name, nothing under 14px.

**Checked** against the stand-in API, as above. **Not checked:** the real search and LLM, and pinch on a real touch screen.

## 2026-12-24 (cont.): Sources tab back to its earlier design, with the new filters

By choice, Sources has its heading, relevance strip, case table and full reader again, as in `65a6ded`, instead of the
short list and split reader. The dropdown filters and "More filters" stay and replace the old filter column.
Also kept: "Jump to the decision" works when the outcome sentence is inside a matching passage, and "Try again" when a
text cannot be loaded. The other tabs are unchanged.

## 2026-12-25: The legal test as a real tree, clearer sections, 16px text

- **Legal test:** drawn top down as in the chosen design (I2, I3): a question centred above its answers, yes and no side by
  side. The old layout pushed every conclusion to the right and ran off the page. The small version on the Overview uses the same layout.
- **Rules:** a diagram instead of nested text; click a part to read it. Both use `TreeDiagram.jsx` and `lib/tree.js`.
- **Sections:** a thick ink rule starts each section, cards have a 2px edge, and there is more space between them (`--rule`, `--edge`).
- **Text:** nothing under 16px. Sources keeps its components and layout; only its text size and page lines follow.
- **Open:** in the saved demos no question of a legal test names its fact (`fact_id`), so answering a fact does not move the
  test there. It needs `python scripts/build_demos.py --force` with the LLM.

## 2026-12-26: Draggable borders between the major panes

- **`PaneDivider.jsx`** goes between two panes of a flex row: Home and the search progress (one shared width), Overview,
  Facts and legal test, Similar cases, Sources, and the Ask panel. Widths are clamped so both panes stay usable (`lib/panes.js`).
- Until the user drags, `theme.css` decides the widths as before. Dragged widths are kept in localStorage (`legalrag.pane.*`).
- Arrow keys move a focused divider; double click or Enter resets it. No divider at 960 px or less, or where panes stack.
- **Checked** in headless Chrome with a saved demo and a stubbed profile: drag, limits, reset, reload, Ask open and closed, 800 px.
  **Not checked:** touch screens, Safari, Firefox.

## 2026-12-26 (cont.): More space on Sources

- Heading, filters, chart, table rows, case card, text, citations and similar cases have roughly twice the space. The shared
  heading and filter bar change only under `.sources-tab`.
- Outcomes take up to two lines in the table. A table narrower than 680 px drops the Length column (it is in the case card).
- **Checked** in headless Chrome with a saved demo at 375, 1100 and 1440 px: nothing overflows.

## 2026-12-26 (cont.): Case Hub, Jurisdiction can be resized and moved

- **Size:** a border between Year and Jurisdiction (`PaneDivider`) and one under them for the height (`HeightDivider`), both remembered.
- **Map:** `JurisdictionMap.jsx` wraps `PlaceMap` with drag, zoom (buttons, pinch, Ctrl + wheel; a plain wheel only when enlarged),
  keyboard and hover details. Provinces filter as well as bubbles: a province picks its largest jurisdiction. Geometry: `lib/mapBox.js`.
- Overview and My board keep the still map.
- **Checked** in headless Chrome with a saved demo at 1440 and 375 px. **Not checked:** pinch on a real touch screen.

## 2026-12-26 (cont.): The Jurisdiction map opens into years and single sources

- Zooming in, a jurisdiction's bubble becomes one row for each period (from 1.45x), then one dot for each source, oldest first
  (from 2.2x); `lib/placeDots.js`. A place opens only as far as its neighbours leave room (`fitLevels`).
- A period bubble filters to that jurisdiction and those years; a dot selects its source. "+" zooms toward the province with the most sources.
- **Checked** in headless Chrome with two saved demos (2 and 6 places).

## 2026-12-28: Home page split top and bottom

- **Top:** the map over the full width, with the title and "Where to search" (jurisdiction, Federal, Cases, Laws, count) on
  its left, because those choices decide which beads are lit.
- **Bottom:** the question box with examples or own searches beside it.
- **Movable line** between the two (`SplitLine.jsx`): drag it or use the arrow keys, double click to reset. Its handle shows on hover. The map keeps
  at least 250px; when it is low, the federal box and then the legend make way.
- **Question box:** grows with the text, and its top right corner can be dragged (bottom right in one column). The page itself no longer scrolls.
- **1200px and narrower:** one column with the question first; below the map it would be far down the page.
- Province names on the map are 16px (they are drawn on a canvas and were missed by the earlier 16px change).

## 2026-12-28: Plan for adding the English Acts (no code yet)

- **Decided:** add the English Acts from `a2aj/canadian-laws` to the search index, keeping Qwen3-Embedding-0.6B for
  documents and questions. Nemotron is set aside: the live GPU can't hold it, and questions need the same model as the
  documents. The A2AJ case law from 1985 on is phase 2.
- **New `docs/lab_phase1_acts.md`:** runbook for the lab machine, with metadata fields, a tested section finder and
  packer, and the counts to check against (6,117 Acts, 412,054 chunks, without Quebec).
- `backlog.md`: phase 1, phase 2 and Nemotron added, the embedding comparison removed.

## 2026-12-28 (cont.): Phase 1 on the lab: `legal-qwen3-v1` built (cases + English Acts)

Runbook `docs/lab_phase1_acts.md`, Parts 0 to 5. The live site and `canlegal-qwen3` (62,942 chunks) are unchanged.

- **Code:** `a2aj_laws_loader.py`, `act_chunker.py`, `canlegal_law_aliases.yaml`, `scripts/build_chunks.py`, `scripts/load_chunks.py`;
  `eval_retrieval.py` gains `--aliases`, `--doc-types` and chunk counts by type; `build_case_vectors.py` gains `--dataset`.
  New index fields are written only when they have a value. 398 tests pass (17 new).
- **Data:** a2aj/canadian-laws commit `9110c155`, 6,171 Acts, 54 stubs skipped, 462 of 274,576 sections not found (0.17%).
  6,117 Acts (412,054 chunks) + 1,082 CanLegal documents (58,760) = **470,814 chunks**; every row matches the runbook.
- **Embedding:** 20 of 20 chunks match the live index (cosine 0.9997 or higher). Batch size 32, sorted by tokens:
  25.6 min with the index writes, 306 chunks/s on average. Sorting by characters pads badly (229/s at 32, 182/s at 64).
- **Size:** index 2.4 GB, after the merge and a flush (it showed 4.3 to 5.5 GB before). Snapshot `legal-qwen3-v1-s1`: SUCCESS,
  0 failed shards; the snapshot folder is now 2.8 GB.
- **4.1 Known answers:** 4 of 5 in the top 10 (EI s 7: rank 1; Employment Standards Part XV: 1; Family Law Act Part 5: 1; Divorce Act
  s 8: 10). Miss: Limitations Act, 2002, s 4 or 5 is at rank 18; s 14 and s 6 are at 2 and 7, and s 102 of the Environmental
  Bill of Rights is first.
- **4.2 Cases only, top 40:** recall@10 0.4079 on `canlegal-qwen3`, 0.4094 here (difference 0.0015, limit 0.01).
- **4.3 Everything, top 60, no reranking:**

  | | recall@5 | recall@10 | recall@20 | hit@10 | MRR | statute chunks of 60 |
  |---|---|---|---|---|---|---|
  | `canlegal-qwen3` | 0.285 | 0.434 | 0.564 | 0.818 | 0.501 | 2.3 |
  | `legal-qwen3-v1` with aliases | 0.256 | 0.401 | 0.529 | 0.799 | 0.485 | 10.9 |

  Acts take 18% of the places on average (median 4 of 60), but more than half of them in 73 of the 532 questions. Recall@10 is
  worse for 77 questions and better for 28. So the two separate searches are still needed before the switch.
- **Case vectors:** `data/app/case_vectors_v1.npz`, the 1,082 CanLegal documents only.

Different from the runbook:
- `RLRQ c B-1, r 5` is tagged `en`: only its title is French, the text is English.
- Groups like "142 to 571 [Amendments]" are one line of text for many sections; only the last label of a group is kept (4,714 labels).
- New Brunswick writes Parts as `## 6 GENERAL`; `part_heading` keeps that text as it is.

Open:
- [ ] **Saskatchewan's licence is for non-commercial purposes** (503 Acts). A person must clear it before the switch, as for Quebec.
- [ ] **Links not checked:** the federal and Yukon sites refuse automated requests (403), Alberta answered 503, and Saskatchewan's
  certificate could not be verified. Open some in a browser. 15 chunks from ON, BC, MB, NB, NS, NL and PE matched the official pages.
- [ ] Northwest Territories PDF links redirect to the Act's page on gnwt.ca, not to the PDF.

## 2026-12-28: Walkthrough for new users

- **What it does:** one section is lit, the rest is under a dark shade, and a small card explains the section. The lit section keeps
  working; clicks on the shade do nothing. Escape or Skip closes the current part. Design: https://claude.ai/artifact/P2toRA81VKnZDxW3Hmy9uF
- **Home (3 steps):** question box, where to search, examples. The last step opens an example, because it shows a finished result without a wait.
- **First finished result (5 steps):** short answer, sources, quick questions, tabs, Ask. Never during a search or after a failed one.
- **When:** each part starts once per user and browser (localStorage `legalrag.walkthrough.<user>.<part>`), so people who already have a
  profile see it once too. "Show me around" in the account menu starts it again.
- **Code:** `Walkthrough.jsx`; steps, texts and card placement in `lib/walkthrough.js`; sections are marked with `data-guide="<id>"`.
  A step whose section is not on the page is left out. On narrow screens the card goes above or below the section and the page scrolls to it.
- **Changed from the design:** step 2 no longer says "click the map" (the map is shaded then) and follows profiles without a province.
- **Checked** in headless Chrome with a saved demo at 1440, 1280, 900, 390 and 360 px: every step, Tab, Escape, replay, a failed search.
  **Not checked:** the start after a real live search, Safari, Firefox, a real phone. `smoke.mjs` skips the walkthrough now, but was not run (needs the API).

## 2026-12-28 (cont.): The walkthrough always uses an example

- **Why:** on a live search the result part opened about 36 s after the short answer, while people were already reading.
- **Flow now:** Home (3 steps), then a prepared example's result (5 steps), then back to Home. Skip or Escape on Home goes straight
  to the example; Skip or Done there goes back to Home. It never opens on the user's own search.
- **One start per user and browser** (`legalrag.walkthrough.<user>`). "Show me around" starts it from Home, from any page.
- The example it opens does not stay among "Your searches", and a question already typed on Home is kept.
- Using the lit section to go elsewhere (Search, a tab, Ask) ends the walkthrough there. Without a prepared example, Skip just closes it.
- State is in `App.jsx` (`guide`); the canvas still shows the earlier flow for Skip and Done.
