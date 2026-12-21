# LegalRAG on Arbutus Cloud

Where each part of the exploration app runs on the Arbutus VM, how to start it, and how
to push changes to it. Checked against the VM on 2026-11-16.

**Public URL:** https://206-12-101-59.sslip.io

sslip.io turns the hostname into the VM's IP. That gives the site a Let's Encrypt
certificate without a domain name. When there is a real domain, replace the address in
the Caddyfile.

---

## The VM

| | |
|---|---|
| Host name | `legalrag-server` |
| Public IP | `206.12.101.59` |
| OS | Ubuntu 24.04.5 LTS |
| CPU / RAM / disk | 3 vCPU · 34 GB · 145 GB (`/dev/vda1`) |
| GPU | NVIDIA H100L vGPU, MIG slice `1g.12gb` (12 GB) |
| Open ports | 22 (SSH), 80 and 443 (Caddy). Everything else listens on `127.0.0.1` only. |

`ufw` is inactive. Inbound traffic is filtered by the Arbutus security group (OpenStack
dashboard → Network → Security Groups). Keep only 22, 80 and 443 open there.

---

## What runs where

```
browser ──HTTPS──▶ Caddy :443 (public)
                     ├─ /api/traces*  → 404 (logged runs contain users' questions)
                     ├─ /api/*        → uvicorn 127.0.0.1:8000  (legalrag-api.service)
                     │                    ├─ OpenSearch 127.0.0.1:9200  (opensearch.service)
                     │                    ├─ vLLM 127.0.0.1:8001        (vllm.service)
                     │                    └─ Qwen3 embedder + reranker, loaded inside uvicorn (GPU)
                     └─ everything else → static files in /srv/legalrag-web  (built React app)
```

| Part | systemd unit | Listens on | Runs from | Config |
|---|---|---|---|---|
| Web server, HTTPS | `caddy` (user `caddy`) | `*:80`, `*:443` | `/usr/bin/caddy` | `/etc/caddy/Caddyfile` |
| Front end (static) | served by Caddy | — | `/srv/legalrag-web/` (a copy of `web/dist/`) | `web/vite.config.js` |
| API | `legalrag-api` | `127.0.0.1:8000` | `~/LegalRAG/.venv/bin/uvicorn legalrag.api.app:app --workers 1` | `~/LegalRAG/.env` + `legalrag/core/config.py` |
| LLM | `vllm` | `127.0.0.1:8001` | `~/vllm-env/bin/vllm serve Qwen/Qwen3-4B-AWQ`, served as `qwen3` | flags in the unit file |
| Search index | `opensearch` | `127.0.0.1:9200` | `~/opensearch-3.4.0/bin/opensearch` | `~/opensearch-3.4.0/config/opensearch.yml`, heap 8 GB in `config/jvm.options.d/` |

All four units are enabled, so they start on boot. `legalrag-api` waits for `opensearch`
and `vllm` (`After=` / `Wants=`).

### Files on the VM

| Path | What it is |
|---|---|
| `~/LegalRAG/` | Git checkout of `github.com/tianw52/LegalRAG`, branch `main` |
| `~/LegalRAG/.venv/` | API Python env (Python 3.11) |
| `~/LegalRAG/.env` | LLM settings: `LLM_BASE_URL=http://localhost:8001/v1`, `LLM_MODEL=qwen3`, `LLM_THINKING_OFF=vllm`. Everything else uses the defaults in `config.py`. |
| `~/LegalRAG/data/demos/` | 22 precomputed Home page examples |
| `~/LegalRAG/logs/` | `explore_api.log`, `explore_traces/` (one JSON per run), `queries.log` |
| `/srv/legalrag-web/` | The live front end. Caddy serves this folder, not `web/dist`. |
| `~/vllm-env/` | vLLM Python env (Python 3.12), separate from the API's |
| `~/hf-cache/` | Hugging Face models (`HF_HOME`): Qwen3-4B-AWQ, Qwen3-8B-AWQ, Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B |
| `~/opensearch-3.4.0/` | OpenSearch install. The index data is in `data/`. |
| `~/opensearch-snapshots/` | Snapshot repository `canlegal`: `canlegal-qwen3-v1` (chunks) and `canlegal-cases-v1`, `-v2`, `-v3` (case cards; v3 = card version 3, 2026-12-21, current) |
| `/var/log/caddy/legalrag-access.log` | HTTP access log |

### The search index

`canlegal-qwen3`: 62,942 chunks, about 307 MB. It is built with Qwen3-Embedding-0.6B and
RCTS chunks of 1024 characters with 128 overlap. It was built on the lab machine and
restored here from snapshot `canlegal-qwen3-v1`. Do not re-ingest on the VM: 3 CPUs and a
12 GB GPU slice make that slow.

`canlegal-cases`: 1,117 case cards (one per document, no vectors), built here with
`scripts/build_case_cards.py --index --snapshot canlegal-cases-v1` (about 10 s; restore and
rebuild steps: `docs/lab_ingestion.md`, Step 5). The API does not read it yet.

---

## Start, stop, check

```bash
# Status of everything
systemctl status caddy legalrag-api vllm opensearch --no-pager

# Start / restart / stop one part
sudo systemctl restart legalrag-api        # or caddy | vllm | opensearch
sudo systemctl stop legalrag-api

# After a VM reboot: nothing to do, all four units are enabled.
# Start from scratch, in order:
sudo systemctl start opensearch vllm      # vLLM can take a few minutes to load
sudo systemctl start legalrag-api caddy

# Health checks (on the VM)
curl -s localhost:9200/_cluster/health                     # "status":"green"
curl -s localhost:9200/canlegal-qwen3/_count               # "count":62942
curl -s localhost:8001/v1/models                           # id "qwen3", root Qwen/Qwen3-4B-AWQ
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/docs   # 200
curl -s -o /dev/null -w "%{http_code}\n" https://206-12-101-59.sslip.io   # 200

# Logs
journalctl -u legalrag-api -f              # or -u vllm / -u opensearch / -u caddy
tail -f ~/LegalRAG/logs/explore_api.log
curl -s localhost:8000/api/traces          # logged runs; only readable on the VM
```

---

## Push changes to the VM

Always commit and push from your own machine first. Then SSH in and pull:

```bash
cd ~/LegalRAG
git status -sb            # must be clean; if not, look before you pull
git pull
```

What else to do depends on what changed:

| What changed | Then run |
|---|---|
| Front end (`web/`) | `cd ~/LegalRAG/web && npm ci && npm run build && rsync -a --delete dist/ /srv/legalrag-web/` |
| Python (`legalrag/`), prompts (`legalrag/prompts/*.yaml`), `.env` | `sudo systemctl restart legalrag-api` |
| Python dependencies (`requirements.txt`) | `~/LegalRAG/.venv/bin/pip install -r requirements.txt`, then restart `legalrag-api` |
| Card fields the UI reads (`legalrag/explore/cases.py` `compact_card`) | `python scripts/refresh_demo_cards.py` (rewrites the cards inside `data/demos/` from `canlegal-cases`; no LLM, one small mget per demo), then `sudo systemctl restart legalrag-api` |
| Demo bundles (`data/demos/`) or `explore_examples.yaml` | `sudo systemctl restart legalrag-api` (the example list and the demo trace index are cached in memory). Build the demos on the lab with `python scripts/build_demos.py --force`, commit, then pull. |
| `Caddyfile` | `sudo caddy validate --config /etc/caddy/Caddyfile && sudo systemctl reload caddy` |
| vLLM model or flags | Edit `/etc/systemd/system/vllm.service`, then `sudo systemctl daemon-reload && sudo systemctl restart vllm legalrag-api` |

Notes:

- **Caddy serves `/srv/legalrag-web`, not `web/dist`.** A build alone changes nothing on
  the site; the `rsync` publishes it. You don't need to restart Caddy afterwards. Just
  hard-refresh the browser.
- **The front end only (most UI changes)** comes down to:
  ```bash
  cd ~/LegalRAG && git pull && cd web && npm ci && npm run build && rsync -a --delete dist/ /srv/legalrag-web/
  ```
- **Restarting `legalrag-api` takes the site offline briefly** while it reloads the
  embedder and reranker (`TimeoutStartSec=300`). In-flight explorations are lost.

### Try a change before publishing it

`npm run dev` on the VM starts Vite on `127.0.0.1:5173`, which forwards `/api` to the
running API. It is not public. To open it from your laptop:

```bash
ssh -N -L 5173:127.0.0.1:5173 ubuntu@206.12.101.59     # then open http://localhost:5173
```

The dev server stops when its terminal closes. Publish with the `rsync` step above.

### Update the search index

Rebuild it on the lab (see `docs/lab_ingestion.md`), take a snapshot there, copy the
snapshot folder into `~/opensearch-snapshots/` on the VM, then:

```bash
curl -X POST "localhost:9200/_snapshot/canlegal/<snapshot>/_restore" \
     -H 'Content-Type: application/json' -d '{"indices":"canlegal-qwen3"}'
```

The index must not already exist when you restore. Delete or rename the old one first, or
restore under a new name with `rename_pattern`/`rename_replacement` and point
`EXPLORE_INDEX_NAME` in `.env` at it.

---

## Things to know

- **The VM uses a smaller LLM than the lab.** The VM serves Qwen3-4B-AWQ. The demo bundles
  were built on the lab with Qwen3-30B-A3B-GPTQ-Int4. Live answers and demo answers can
  differ in quality. Qwen3-8B-AWQ is also in `~/hf-cache` if you want to try it within the
  12 GB slice; vLLM is capped at `--gpu-memory-utilization 0.55` because the embedder and
  reranker share the GPU.
- **OpenSearch has security disabled.** That is only safe because it listens on
  `127.0.0.1`. Never change `network.host` without enabling security.
- **Logged runs are private.** Caddy returns 404 for `/api/traces` from outside. Read them
  on the VM with `curl localhost:8000/api/traces`.
- **Logins are dev-only.** Name-only login and JSON-file profiles are not real
  authentication (see `docs/explore_app.md`, open decision 13).
