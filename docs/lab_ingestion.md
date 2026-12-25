# CanLegalRAGBench ingestion on the lab machine → laptop

How to build the exploration app's OpenSearch index (`canlegal-qwen3`) on the lab GPU
and copy it to the laptop. Written so a Claude Code session on either machine can follow
it step by step. Run the steps in order, and check each **Verify** line before moving on.

> **December 2026 run** (case outcomes + Nemotron / 8,192-character chunk experiment):
> follow `docs/lab_experiment_2026-12.md`. It builds new indexes next to `canlegal-qwen3`
> and never deletes it.

## Why the lab

Embedding ~63K chunks with Qwen3-Embedding-0.6B takes **5–9 hours on the laptop's M2**
and **minutes on the lab RTX 4090**. So we build the index on the lab machine, then move
it to the laptop with an OpenSearch snapshot. A snapshot copies vectors and HNSW graphs
exactly, so nothing is re-embedded.

## Machines

| | Lab (`secb1010-d11.csil.sfu.ca`, SSH port 24, user `twa174`) | Laptop (macOS, M2) |
|---|---|---|
| Repo | `~/LegalRAG` | `~/sfu/nlp/LegalRAG` |
| Python | `source ~/LegalRAG/.venv/bin/activate` | `conda activate legalrag` |
| OpenSearch | Installed app at `~/opensearch-3.4.0` (no Docker) | Docker: `docker compose up -d opensearch` |
| Version | 3.4.0 | 3.4.0 (image `opensearchproject/opensearch:3.4.0`) |
| Snapshot dir | `/home/twa174/opensearch-snapshots` | `./opensearch-snapshots` (repo root; mounted into the container at `/usr/share/opensearch/snapshots`) |

## Fixed ingestion settings (do not change without re-deciding)

These were decided on 2026-10-12. They must match the API's `EXPLORE_*` settings in
`legalrag/core/config.py`:

| Setting | Value | Why |
|---|---|---|
| Index name | `canlegal-qwen3` | Default `EXPLORE_INDEX_NAME` |
| Embedder | `sentence_transformers` / `Qwen/Qwen3-Embedding-0.6B` (1024-dim) | Default `EXPLORE_EMBEDDING_MODEL`; queries are embedded the same way (no instruction prompt), as in UBC's code |
| Chunker | Flat `RecursiveCharacterTextSplitter`, 1024 chars, 128 overlap | Same as UBC's reference config (NLP-UBC/CanLegalRAGBench `configs/base.yaml`); LangChain-style whole-piece overlap |
| Corpus | All 1,117 documents of `UBC-VL/CanLegalRAGBench` `documents.json` | The script downloads it to `data/CanLegalRAGBench/` (gitignored) |

Court names and jurisdictions come from `legalrag/ingestion/canlegal_courts.yaml`.
**Jurisdiction codes in that file must stay quoted:** YAML reads a bare `ON` as `true`.
Editing that file means re-ingesting.

## Step 1 — Lab: update code and start OpenSearch

```bash
cd ~/LegalRAG
git pull origin main
source .venv/bin/activate
pip install -e ".[dev]"            # picks up any new deps; the API's [app] extra is not needed for ingestion

curl -s localhost:9200/_cluster/health || (~/opensearch-3.4.0/bin/opensearch > ~/opensearch.log 2>&1 &)
```
**Verify:** `curl -s localhost:9200 | grep '"number"'` shows `3.4.0`, and the cluster health
is `green` or `yellow`.

## Step 2 — Lab: ingest

```bash
# Only if re-ingesting: delete the old index first
curl -X DELETE localhost:9200/canlegal-qwen3

python scripts/ingest_canlegal.py --index-name canlegal-qwen3 \
    --embedding-provider sentence_transformers \
    --embedding-model Qwen/Qwen3-Embedding-0.6B \
    --chunk-size 1024 --chunk-overlap 128
```
**Verify:**
- The script ends with `Done: 1117 documents, ~62,900 chunks → index 'canlegal-qwen3'`.
- `curl localhost:9200/canlegal-qwen3/_count` reports the same chunk count.
- The embedding dimension is 1024:
  ```bash
  curl -s localhost:9200/canlegal-qwen3/_mapping | python3 -c "import json,sys; m=json.load(sys.stdin); print(list(m.values())[0]['mappings']['properties']['embedding']['dimension'])"
  ```

Expected chunk count: the laptop measured **62,942** chunks for this exact config. A
noticeably different number means the code or flags differ from the laptop's.

## Step 3 — Lab: snapshot the index

One-time setup: allow OpenSearch to write snapshots to `~/opensearch-snapshots`, then
restart it.
```bash
mkdir -p ~/opensearch-snapshots
grep -q '^path.repo' ~/opensearch-3.4.0/config/opensearch.yml || \
  echo 'path.repo: ["/home/twa174/opensearch-snapshots"]' >> ~/opensearch-3.4.0/config/opensearch.yml
kill $(pgrep -f opensearch); sleep 5
~/opensearch-3.4.0/bin/opensearch > ~/opensearch.log 2>&1 &
until curl -s localhost:9200 >/dev/null; do sleep 2; done

curl -X PUT localhost:9200/_snapshot/canlegal -H 'Content-Type: application/json' \
     -d '{"type":"fs","settings":{"location":"/home/twa174/opensearch-snapshots"}}'
```
Each time you snapshot (bump the suffix, e.g. `-v2`, for later re-ingests):
```bash
curl -X PUT "localhost:9200/_snapshot/canlegal/canlegal-qwen3-v1?wait_for_completion=true" \
     -H 'Content-Type: application/json' \
     -d '{"indices":"canlegal-qwen3","include_global_state":false}'
```
**Verify:** the response has `"state":"SUCCESS"` and `"failed":0`. Also
`curl localhost:9200/_snapshot/canlegal/_all` lists the snapshot.

## Step 4 — Laptop: copy and restore

The laptop's `docker-compose.yml` already sets `path.repo` and mounts `./opensearch-snapshots`.
```bash
cd ~/sfu/nlp/LegalRAG
docker compose up -d opensearch
rsync -avz secb1010-d11.csil.sfu.ca:opensearch-snapshots/ ./opensearch-snapshots/   # ~/.ssh/config supplies port 24 + user

curl -X PUT localhost:9200/_snapshot/canlegal -H 'Content-Type: application/json' \
     -d '{"type":"fs","settings":{"location":"/usr/share/opensearch/snapshots"}}'
curl -X DELETE localhost:9200/canlegal-qwen3          # restore fails if the index exists
curl -X POST "localhost:9200/_snapshot/canlegal/canlegal-qwen3-v1/_restore?wait_for_completion=true" \
     -H 'Content-Type: application/json' -d '{"indices":"canlegal-qwen3"}'
```
**Verify:** `curl localhost:9200/canlegal-qwen3/_count` matches the lab count. Then start
the API (`uvicorn legalrag.api.app:app --port 8000`); `curl localhost:8000/api/health`
should report the same number of chunks.

The hybrid search pipeline (`legalrag_hybrid_pipeline`) is cluster state, not part of the
snapshot. The API recreates it on startup.

## Step 5 — Case cards (`canlegal-cases`)

Deterministic per-document facts for the case views: court level, word count, parties,
labelled header fields, the province a federal case came from, cited cases and statutes,
evidence-term counts, a disposition hint.
There is no LLM and no embedding; it takes about 10 s on any machine
(`legalrag/ingestion/case_cards.py`, `scripts/build_case_cards.py`). It lives in its own small
index, so restoring it never touches `canlegal-qwen3`.

**Restore** the snapshot (the repository folder already holds it next to `canlegal-qwen3-v1`;
the Arbutus VM has the current copy: `rsync -avz ubuntu@206.12.101.59:opensearch-snapshots/ ./opensearch-snapshots/`):
```bash
curl -X DELETE localhost:9200/canlegal-cases            # only if an older copy exists
curl -X POST "localhost:9200/_snapshot/canlegal/canlegal-cases-v3/_restore?wait_for_completion=true" \
     -H 'Content-Type: application/json' -d '{"indices":"canlegal-cases","include_global_state":false}'
```
**Verify:** `curl localhost:9200/canlegal-cases/_count` reports `"count":1117`.

`canlegal-cases-v3` predates `origin` (card version 4): rebuild to get it.

**Or rebuild** it (downloads `documents.json` into `data/CanLegalRAGBench/` if missing):
```bash
python scripts/build_case_cards.py                       # data/app/case_cards.jsonl only
python scripts/build_case_cards.py --index               # + the canlegal-cases index
python scripts/build_case_cards.py --index --snapshot canlegal-cases-v4   # + a new snapshot (next free suffix)
```
Bump the snapshot suffix when the extraction changes (`CARD_VERSION` in `case_cards.py`).

## Correcting courts, jurisdictions and years

After a change in `legalrag/ingestion/canlegal_courts.yaml`, an existing index can be corrected
without embedding again:
```bash
python scripts/update_courts.py            # shows what would change
python scripts/update_courts.py --apply    # index and data/app/case_vectors.npz
python scripts/build_case_cards.py --index # the cards hold the court and the date too
```
Restart the API afterwards. Take a new snapshot if other machines restore from it.

## Case vectors ("Cases that discuss similar things", Similar cases)

One vector per document (the mean of its passage vectors) plus a 2D t-SNE layout, for the case
reader's "Cases that discuss similar things" and the Similar cases tab
(`legalrag/explore/semantic.py`). It reads the vectors already stored in `canlegal-qwen3`, so it
needs that index but no GPU; it takes under a minute.
```bash
python scripts/build_case_vectors.py     # → data/app/case_vectors.npz (about 2 MB)
```
Rebuild it after re-ingesting or changing the embedding model. Without the file the app still
runs; those two features say they are unavailable. The reader's relevance strip needs no file.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `[canlegal] location [...] doesn't match any of the locations specified by path.repo` | `path.repo` is missing or OpenSearch wasn't restarted after adding it (lab), or the container wasn't recreated after editing `docker-compose.yml` (laptop: `docker compose up -d opensearch`). |
| `Query vector has invalid dimension: 768. Dimension should be: 1024` at query time | The API embedder doesn't match the index. Check `EXPLORE_EMBEDDING_MODEL`. Never set `populate_by_name` on `ExploreSettings`: it makes `.env`'s `EMBEDDING_MODEL` leak in. |
| Restore error: `index with same name already exists` | `curl -X DELETE localhost:9200/canlegal-qwen3` first, or restore with `"rename_pattern"`/`"rename_replacement"`. |
| `AccessDeniedException` writing snapshots (lab) | `~/opensearch-snapshots` must be writable by the user running OpenSearch (`twa174`). |
| Searches that return vectors fail with `already_closed_exception` after reading many vectors | Seen on OpenSearch 3.4 with the k-NN derived source after a scroll over the vectors. `curl -XPOST localhost:9200/canlegal-qwen3/_close` then `_open` fixes it; `build_case_vectors.py` pages with `search_after` and does not trigger it. |
| Ingest is slow on the lab | Check the GPU is used: `python -c "import torch; print(torch.cuda.is_available())"`, and look at `nvidia-smi` during the run. |
