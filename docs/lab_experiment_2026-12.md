# Lab run, December 2026: case outcomes, then an embedding experiment

A runbook for a Claude Code session (or a person) on the lab machine. It has two parts,
run in this order because both need the lab's single GPU:

- **Part A, case outcomes** (plan step 1, `docs/case_views_implementation.md`): one LLM
  call per case with the lab vLLM. The output goes to Arbutus so the case-views work can
  start. It doesn't depend on the embedder or the chunk index.
- **Part B, embedding experiment:** build two new chunk indexes **next to** the current
  one and compare all three on the benchmark questions. Nothing on Arbutus changes in
  this part; Arbutus keeps `canlegal-qwen3` and Qwen3-Embedding-0.6B (team decision,
  2026-12-07).

General guide for this machine (OpenSearch, snapshots, paths): `docs/lab_ingestion.md`.
Machine: `secb1010-d11.csil.sfu.ca` (SSH port 24, user `twa174`, VPN needed), RTX 4090
24 GB.

## Rules for this run

- **Never delete or overwrite `canlegal-qwen3`.** Ignore the "delete the old index" line
  in `docs/lab_ingestion.md` Step 2; every new index gets a new name.
- **Never copy the new chunk indexes to Arbutus.** Only the small outcomes file goes
  there (A6).
- **Benchmark labels** (`ground_truth_query_ids`, `is_ground_truth`) are read only by
  `scripts/eval_retrieval.py`. Don't put them into cards, indexes or anything the app
  reads.
- **Commit or push only if asked.**
- Check each **Verify** line before moving on. If one fails, stop and report rather than
  working around it.

## Time

| Part | Machine time | Notes |
|---|---|---|
| 0. Setup | ~10 min | |
| A. Outcomes, 1,065 cases | ~15–30 min, plus ~20 min hand check | needs the vLLM server |
| B1. Qwen3-0.6B at 8,192-character chunks | ~5–15 min | vLLM must be stopped |
| B2. Nemotron at 8,192-character chunks | **~1–3 h (estimate)** | measured on 20 documents first (B2.3) |
| B3. Evaluation, 6 runs | ~30–90 min | reranking long chunks is the slow part |
| B4. Snapshots, restart vLLM | ~10 min | |

---

## Part 0: Setup

```bash
cd ~/LegalRAG
git fetch origin
git checkout main
git pull
source .venv/bin/activate
pip install -e ".[dev]"

curl -s localhost:9200/_cluster/health || (~/opensearch-3.4.0/bin/opensearch > ~/opensearch.log 2>&1 &)
```

The `.env` needs the lab vLLM block (`scripts/serve_qwen3_vllm.sh` has the full notes):
```
LLM_BASE_URL=http://localhost:8001/v1
LLM_API_KEY=EMPTY
LLM_MODEL=qwen3
LLM_THINKING_OFF=vllm
```

Start vLLM if it isn't running (in its own terminal or tmux):
```bash
source /local-scratch/$USER/vllm-env/bin/activate
export HF_HOME=/local-scratch/$USER/hf
bash scripts/serve_qwen3_vllm.sh            # Qwen3-30B-A3B GPTQ-Int4; restarts take ~1.5 min
```

**Verify:**
- `ls scripts/build_case_outcomes.py scripts/eval_retrieval.py` shows both files.
- `curl -s localhost:9200/canlegal-qwen3/_count` shows `"count":62942`.
- `curl -s localhost:8001/v1/models` lists `qwen3`.

---

## Part A: Case outcomes (plan step 1)

**A1. Build the case cards** (deterministic, about 10 s; downloads `documents.json` if
missing):
```bash
python scripts/build_case_cards.py
```
**Verify:** it prints `cards: 1117 (1065 cases, 52 statutes)` and
`no outcomes merged (data/app/case_outcomes.jsonl not found)`.

**A2. Try 20 cases:**
```bash
python scripts/build_case_outcomes.py --limit 20
python scripts/build_case_outcomes.py --review 20
```
**Verify:**
- 20 result lines;
- most have `verified=True`;
- the `unknown_reason` counts are mostly `None`;
- no `error` reasons. If there are errors, check that vLLM is up and the `.env` points
  at it.

**A3. Run all cases** (resumable; re-running skips finished cases and retries errors):
```bash
python scripts/build_case_outcomes.py --concurrency 8
```
For reference, the Arbutus 4B model ran 8 cases in 6 s at concurrency 4.

**Verify:**
- the final summary covers 1,065 cases;
- `error` is 0, or re-run the command until it is.

**A4. Hand check 30 random cases** (target: about 90% correct on both `group` and
`succeeded`):
```bash
python scripts/build_case_outcomes.py --review 30 --seed 1
```
For each case, read the quote and the ruling, and decide whether `group` and `succeeded`
are right. The rules are in `legalrag/prompts/case_outcomes.yaml`; the design is in
`docs/case_views_implementation.md` §5. Record:
- the number correct out of 30 for `group` and for `succeeded`;
- the count of each `unknown_reason`;
- any pattern in the mistakes.

A known weakness, seen with the 4B model on 8 Federal Court cases: judicial reviews were
filed as `responsibility_decided`, and judicial reviews that "refer the matter back" were
not filed as `sent_back`. The prompt now states both rules explicitly; check whether the
30B gets them right.

**If below about 85%:**
1. Tighten the prompt in `case_outcomes.yaml`.
2. Run `python scripts/build_case_outcomes.py --force --limit 40`, then review again.
3. When it's good, run in full with `--force`.

Don't change the field names or values: the cards and the UI depend on them.

**A5. Merge into the cards and snapshot** (`CARD_VERSION` is 2 in this branch):
```bash
python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2
```
**Verify:**
- it prints `outcomes merged from data/app/case_outcomes.jsonl: 1065`, then the outcome
  counts;
- `curl -s localhost:9200/canlegal-cases/_count` shows `"count":1117`;
- the snapshot state is `SUCCESS`.

**A6. Send the outcomes to Arbutus.** The file is about 1 MB. Arbutus rebuilds its own
cards from it in 10 s, so no snapshot needs to move. From the lab, if its SSH key is
authorised on Arbutus (otherwise copy it through the laptop):
```bash
rsync -av data/app/case_outcomes.jsonl ubuntu@206.12.101.59:LegalRAG/data/app/
```
On Arbutus, which the Arbutus Claude session can do:
`python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2`.

**A7. Log it** in `CODING_SESSION.md`:
- the model;
- the run time;
- the group, succeeded and unknown_reason counts;
- the hand-check score and the mistake patterns;
- any prompt changes.

---

## Part B: Embedding experiment

> **Don't run this part.** On 2026-12-28 the team decided to stay on Qwen3-Embedding-0.6B. Follow
> `docs/lab_phase1_acts.md` instead.

**Question:** do 8,192-character chunks and/or Nemotron embeddings find the benchmark's
ground-truth cases better than today's setup? Three indexes separate the chunk-size
effect from the model effect:

| Index | Embedder | Chunks | Status |
|---|---|---|---|
| `canlegal-qwen3` | Qwen/Qwen3-Embedding-0.6B (1024-dim) | 1,024 chars, 128 overlap | exists; don't touch |
| `canlegal-qwen3-8192` | Qwen/Qwen3-Embedding-0.6B | 8,192 chars, 1,024 overlap | B1 |
| `canlegal-nemotron-8192` | NVIDIA Nemotron-3.5-Embed-8B (4096-dim) | 8,192 chars, 1,024 overlap | B2 |

The overlap of 1,024 is an assumption: the team diagram gives only the 8,192 size, and
this keeps today's 1:8 ratio. The corpus is 51.7M characters, which gives an estimated
~7,600 chunks at this size (today: 62,942).

**B0. Free the GPU.** vLLM takes 90% of it.
```bash
pkill -f "vllm serve"                   # run this in its own shell, not inside an ssh '…vllm serve…' command
nvidia-smi                              # memory used should be near 0
```

**B1. Qwen3-0.6B at 8,192 characters:**
```bash
python scripts/ingest_canlegal.py --index-name canlegal-qwen3-8192 \
    --embedding-provider sentence_transformers --embedding-model Qwen/Qwen3-Embedding-0.6B \
    --chunk-size 8192 --chunk-overlap 1024 --batch-size 16
```
**Verify:**
- it ends with `Done: 1117 documents, N chunks`, with N around 7,600;
- `curl -s localhost:9200/canlegal-qwen3-8192/_count` matches N.

**B2. Nemotron at 8,192 characters.**

B2.1. **Read the model card first**:
<https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16> (if that page doesn't exist,
search Hugging Face for NVIDIA's Nemotron 3.5 embed 8B). Note down:
- the exact model id;
- whether it loads with sentence-transformers;
- whether it needs `trust_remote_code`;
- the query and passage prefixes or instructions it expects;
- the embedding dimension (expected 4096);
- its licence (NVIDIA lists OpenMDW-1.1).

Don't use `nvidia/llama-embed-nemotron-8b`: it's licensed for non-commercial use only.

B2.2. **Adapt minimally** if needed:
- **Prefixes:** use `--doc-prefix` here and `--query-prefix` in B3.
- **`trust_remote_code`:** add it to `SentenceTransformerEmbedder` behind a parameter that
  is off by default.
- **Not usable through sentence-transformers:** stop and report. Don't write a new
  provider without asking.

B2.3. **Measure speed on 20 documents**, then delete that test index:
```bash
time python scripts/ingest_canlegal.py --index-name canlegal-nemotron-test --limit 20 \
    --embedding-provider sentence_transformers --embedding-model <MODEL_ID> \
    --chunk-size 8192 --chunk-overlap 1024 --batch-size 8 [--doc-prefix "<PREFIX>"]
curl -X DELETE localhost:9200/canlegal-nemotron-test
```
- Estimate the full run as the time × 1,117 / 20. The first 20 documents are not
  average, so treat it as rough.
- If it runs out of GPU memory, use `--batch-size 4`, then 2.

B2.4. **Full run** (1–3 h expected; use tmux):
```bash
python scripts/ingest_canlegal.py --index-name canlegal-nemotron-8192 \
    --embedding-provider sentence_transformers --embedding-model <MODEL_ID> \
    --chunk-size 8192 --chunk-overlap 1024 --batch-size 8 [--doc-prefix "<PREFIX>"]
```
**Verify:**
- the chunk count equals B1's: same chunker, so it must be identical;
- the mapping's `embedding.dimension` is 4096 (command in `docs/lab_ingestion.md`
  Step 2).

**B3. Evaluate.** Six runs: each index, with and without the app's reranker. The
reranker is `Qwen/Qwen3-Reranker-0.6B`, as on Arbutus; check `EXPLORE_RERANKER_MODEL`
isn't set to something else in `.env`.

```bash
mkdir -p logs/eval
python scripts/eval_retrieval.py --index-name canlegal-qwen3 \
    --embedding-model Qwen/Qwen3-Embedding-0.6B --out logs/eval/qwen3-1024.json
python scripts/eval_retrieval.py --index-name canlegal-qwen3 \
    --embedding-model Qwen/Qwen3-Embedding-0.6B --rerank --out logs/eval/qwen3-1024-rr.json
python scripts/eval_retrieval.py --index-name canlegal-qwen3-8192 \
    --embedding-model Qwen/Qwen3-Embedding-0.6B --out logs/eval/qwen3-8192.json
python scripts/eval_retrieval.py --index-name canlegal-qwen3-8192 \
    --embedding-model Qwen/Qwen3-Embedding-0.6B --rerank --out logs/eval/qwen3-8192-rr.json
python scripts/eval_retrieval.py --index-name canlegal-nemotron-8192 \
    --embedding-model <MODEL_ID> [--query-prefix "<PREFIX>"] --out logs/eval/nemotron-8192.json
python scripts/eval_retrieval.py --index-name canlegal-nemotron-8192 \
    --embedding-model <MODEL_ID> [--query-prefix "<PREFIX>"] --rerank --out logs/eval/nemotron-8192-rr.json
```
- Each run uses the raw benchmark question (no LLM rewrite) and no province filter.
- The metrics are documented at the top of `scripts/eval_retrieval.py`. Recall@10 after
  reranking is the closest to what the app shows.
- Record each run's `seconds`. Reranking 60 chunks of 8,192 characters costs about 8×
  today's tokens, and that time matters on Arbutus.

**Verify:** each run reports the same `questions` count.

**B4. Snapshot the new indexes and restart vLLM:**
```bash
for idx in canlegal-qwen3-8192 canlegal-nemotron-8192; do
  curl -X PUT "localhost:9200/_snapshot/canlegal/${idx}-v1?wait_for_completion=true" \
       -H 'Content-Type: application/json' -d "{\"indices\":\"${idx}\",\"include_global_state\":false}"
done
bash scripts/serve_qwen3_vllm.sh        # in its own terminal, with the venv active (Part 0)
```
**Verify:** both snapshots report `"state":"SUCCESS"`.

**B5. Report** in `CODING_SESSION.md`, with this table filled in, plus the Nemotron model
id, prefixes, batch size and full ingest time:

| Setup | recall@5 | recall@10 | recall@20 | hit@10 | mrr | docs | seconds |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, 1,024 | | | | | | | |
| Qwen3-0.6B, 1,024, reranked | | | | | | | |
| Qwen3-0.6B, 8,192 | | | | | | | |
| Qwen3-0.6B, 8,192, reranked | | | | | | | |
| Nemotron, 8,192 | | | | | | | |
| Nemotron, 8,192, reranked | | | | | | | |

Don't make the switch decision in this session. The team decides, weighing these results
against the costs in the plan: Arbutus's 12 GB GPU can't hold an 8B embedder, rerank
time grows, the views get fewer passages, and the reader's highlighting gets coarser.
