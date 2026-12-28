# Phase 1: add the English Acts to the search index

A runbook for a Claude Code session (or a person) on the lab machine. It builds one new
search index that adds Canadian statutes to the current cases. Written 2026-12-28; figures
marked "measured" come from the real files on that date.

**Goal:** a new index, `legal-qwen3-v1`, holding
- the CanLegalRAGBench cases, chunked and embedded exactly as today, and
- the English Acts from [a2aj/canadian-laws](https://huggingface.co/datasets/a2aj/canadian-laws).

It uses the live site's embedder, `Qwen/Qwen3-Embedding-0.6B`. Questions and documents must be
embedded by the same model, so the site can search this index without a new model or GPU.

**Not in this phase:** Nemotron, regulations, Quebec Acts, and the large A2AJ case-law dataset
(all in `backlog.md`, section 2).

Machine: `secb1010-d11.csil.sfu.ca` (SSH port 24, user `twa174`, VPN), RTX 4090 24 GB.
OpenSearch and snapshot basics: `docs/lab_ingestion.md`.

## Decisions already made

| Topic | Decision |
|---|---|
| Embedder | Qwen3-Embedding-0.6B for documents and questions, 1,024 dimensions, no query or passage prompts. As today. |
| Chunks | Up to 1,024 characters. Cases: today's splitter, 128 overlap. Acts: whole sections packed together (Part 1.2). |
| Statutes | English **Acts** only (`LEGISLATION-*`), from every jurisdiction in the dataset except Quebec. |
| Quebec | Left out. Its licence is CC BY-NC-ND (non-commercial, no derivatives); a person must clear it first. |
| CanLegal's own laws | Of its 52, 35 are Acts that A2AJ also has: use A2AJ's copy and drop CanLegal's. Keep the other 17 (regulations, court rules, the Constitution Act and similar). List in Appendix B. |

## Rules

- **Never delete or overwrite `canlegal-qwen3` or `canlegal-cases`.** The live site uses copies of them.
- **This run doesn't touch the live server (Arbutus).** Switching the site is a separate step with its own
  approval ("Switching the live site", below).
- **Leave the defaults** in `legalrag/core/config.py` and `explore_policy.yaml` as they are, so the site
  behaves the same after its next `git pull`.
- **Benchmark labels** (`ground_truth_query_ids`, `is_ground_truth`) are read only by `scripts/eval_retrieval.py`.
  Never put them in the index or in anything the app reads.
- **Nothing is guessed.** A field that can't be read from the source is empty.
- **Commit or push only if asked.**
- Check every **Verify** line. If one fails, stop and report it.

## Overview

| Part | What | Needs the GPU |
|---|---|---|
| 0 | Setup | no |
| 1 | Write the code and its tests | no |
| 2 | Build all chunks and check the metadata | no |
| 3 | Embed and load the index | yes, stop vLLM first |
| 4 | Check the search results | yes |
| 5 | Snapshot and report | no |

Part 3 is the long one: about 471,000 chunks, 7.5 times the current index. Expect one to a few
hours; 3.2 measures it.

---

## Part 0: Setup

The existing environment is enough. It only needs a parquet reader.
```bash
cd ~/LegalRAG && git fetch origin && git checkout main && git pull
source .venv/bin/activate
pip install -e ".[dev]" pyarrow
curl -s localhost:9200/_cluster/health || (~/opensearch-3.4.0/bin/opensearch > ~/opensearch.log 2>&1 &)
df -h ~          # want ~15 GB free
```

Download the Acts, without Quebec:
```bash
hf download a2aj/canadian-laws --repo-type dataset --include "LEGISLATION-*/train.parquet" \
    --exclude "LEGISLATION-QC/*" --local-dir data/a2aj-laws
```
Add `pyarrow` to `pyproject.toml`, and `data/a2aj-laws/` and `data/ingest/` to `.gitignore`.

**Verify:**
- 12 parquet files, 6,171 rows in total. The dataset is updated over time. If the count
  differs, note the dataset's commit hash, and expect the counts in Part 2 to move a little.
- `python -m pytest -q tests` passes (381 tests on 2026-12-28).
- `curl -s localhost:9200/canlegal-qwen3/_count` shows 62942.

---

## Part 1: Code to write

### 1.1 Loader: `legalrag/ingestion/a2aj_laws_loader.py`

`A2AJLawsLoader(BaseLoader)`: one `RawDocument` per Act, `text = unofficial_text_en`,
unchanged, so character offsets stay exact.

**Fields per Act.** Add the new ones to `LegalDocumentMetadata`, the mapping in
`legalrag/opensearch/client.py` and the indexer in `legalrag/ingestion/indexer.py`.

| Index field | New? | From | Notes |
|---|---|---|---|
| `doc_id` | | `stable_id("a2aj-law", dataset, citation, name)` | Not the citation alone: three federal Acts share `RSC 1985, c 41 (4th Supp)`. |
| `doc_type` | | `"statute"` | The app already uses this value. |
| `citation` | | `citation_en` | e.g. `SC 1996, c 23` |
| `alt_citation` | yes | `citation2_en` | Federal only, e.g. `A-0.6`. |
| `case_name` | | `name_en` | The app shows this field as the title. |
| `jurisdiction` | | dataset code | `LEGISLATION-FED` → `federal`, otherwise the last two letters (`ON`, `BC`, …). |
| `court`, `court_abbrev` | | empty | |
| `year` | | the year in the citation | Empty for Manitoba (`CCSM c A1.5` has none). Don't use the document date. |
| `decision_date` | | empty | An Act has no decision date. |
| `document_date` | yes | `document_date_en` | Its meaning differs by source (assent, consolidation…). Store it; never show it as "last amended" or "current to". |
| `text_as_of` | yes | `scraped_timestamp_en` | The date to show users. |
| `status` | yes | the sections | `no_live_sections` when every section is a placeholder (`PLACEHOLDER` in Appendix A), else empty. Never store "in force": the data can't tell us. |
| `url` | | `source_url_en`, made readable | See below. |
| `source_url` | yes | `source_url_en` | As given. |
| `license` | yes | `upstream_license` | Empty for all 572 BC Acts: store `King's Printer Licence – British Columbia` and its link. |
| `dataset` | yes | `"a2aj-laws"` or `"canlegal"` | Set it on the CanLegal documents too. |
| `language` | yes | `"en"` | One kept CanLegal regulation is French (`RLRQ c B-1, r 5`): `"fr"`. |

**Readable links.** Three sources give machine formats:

| Source | Given | Store in `url` | Checked |
|---|---|---|---|
| Federal | `…/eng/XML/A-0.6.xml` | `https://laws-lois.justice.gc.ca/eng/acts/A-0.6/` | **No**, the site refused an automated request. Open five in a browser. |
| Ontario | `…/api/v2/legislation/en/doc-search/statute/00a03` | `https://www.ontario.ca/laws/statute/00a03` | Yes |
| BC | `…/statreg/96001_01/xml` | the same without `/xml` | Yes |
| Others | HTML or PDF | unchanged | |

**Skip the stubs:** Acts where every section is a placeholder *and* the text is under
1,000 characters (measured: 54, e.g. "[Not included.]"). Log each one.

### 1.2 Chunker for Acts: `legalrag/ingestion/act_chunker.py`

Use the tested code in **Appendix A**. What it does:
1. Finds where each section in `unofficial_sections_en` starts in the full text. It
   matches the section number *and* the words after it, because the number alone also
   matches lists and tables.
2. Starts each section at the headings directly above it.
3. Packs whole consecutive sections into chunks of up to 1,024 characters, and splits
   only a section that is longer than that.

Every chunk is an exact slice of the text, and together they cover all of it. The
reader needs that: it rebuilds the document from the chunk offsets.

**Extra fields per chunk** (all new):

| Field | Type | Content |
|---|---|---|
| `section_labels` | keyword list | Sections in the chunk, e.g. `["7", "7.1", "8"]` |
| `sections` | object, `enabled: false` | `[{label, heading, start, end}]`, offsets into the full text, so an answer can cite "s. 7.1" and link to it |
| `part_heading` | keyword | The nearest Part or Division heading above, if any |
| `section_part` | keyword | `"2/5"` when one long section is split, else empty |

Headings are only in the full text, not in the sections JSON. Their format differs by
source: federal uses `**Definitions**` under `## Interpretation`; most provinces use
`### Definitions`; Parts are usually `## PART I`.

**Text to embed.** The slice alone doesn't say which Act it is from. Embed a header
line plus the slice, but store only the slice in `text`:
```
Employment Insurance Act (SC 1996, c 23), federal, sections 7 to 9
```
Cases are embedded without a header, as today.

### 1.3 Scripts

No embedder changes are needed: use the existing `sentence_transformers` provider. Split the work
in two, so the chunks can be checked before any GPU time is spent:

1. `scripts/build_chunks.py` writes `data/ingest/chunks.jsonl`: each chunk, its metadata and the text to
   embed. CanLegal documents go through the existing loader and `RecursiveCharacterTextSplitter`
   (1,024 / 128), so they keep their current `doc_id`s and `chunk_id`s, and the case cards still match.
2. `scripts/load_chunks.py --index-name …` embeds the chunks in batches and writes them to the index.
   On restart it skips chunks that are already there. Batch across documents and sort by length; embedding
   one document at a time, as `ingest_canlegal.py` does, is slow for many short Acts.

`build_chunks.py` also writes `data/ingest/law_aliases.json`: the `doc_id` of each of the 35 dropped
CanLegal laws → the `doc_id` of the Act that replaces it. **All 52 laws are benchmark answers**, so
without this the evaluation counts them as missed.

Add two options to `scripts/eval_retrieval.py`: `--aliases FILE`, which reads that file, and
`--doc-types case|statute`, which filters the search.

### 1.4 Tests

- Loader: one Act per URL style, an Act with no year in its citation, the three Acts that
  share a citation, and a BC licence.
- Chunker: offsets cover the whole text; no chunk is over 1,024; a split section; a
  placeholder section; an Act with no sections.

---

## Part 2: Build the chunks

```bash
python scripts/build_chunks.py
```

**Verify the counts** (measured with Appendix A):

| | Acts kept | Chunks |
|---|---|---|
| FED | 938 | 79,967 |
| ON | 841 | 54,369 |
| BC | 566 | 48,998 |
| SK | 503 | 36,453 |
| AB | 442 | 33,449 |
| MB | 517 | 32,835 |
| NB | 422 | 26,631 |
| NS | 627 | 26,386 |
| NL | 402 | 23,576 |
| PE | 341 | 17,784 |
| NT | 239 | 16,412 |
| YT | 279 | 15,194 |
| **Acts** | **6,117** | **412,054** |
| CanLegal cases and the 17 kept laws | 1,082 | 58,760 |
| **Total** | **7,199** | **470,814** |

**Verify the metadata.** Have the script print these, and stop on any failure:
- every chunk has `doc_id`, `citation`, `case_name`, `jurisdiction`, `doc_type`, `dataset`, `language` and `url`,
  apart from gaps CanLegal already has (list them);
- every Act also has `text_as_of`, `source_url` and `license`;
- `doc_id`s are unique per document and `chunk_id`s are unique;
- under 0.5% of non-placeholder sections aren't found (measured: 0.17%);
- `text == full_text[char_start:char_end]` for every chunk.

**Then read 15 random Act chunks yourself**, from at least 6 jurisdictions, next to the
official page: right Act, right section numbers, right headings, link opens.

---

## Part 3: Embed and load

**3.1 Free the GPU, then check the setup.**
```bash
pkill -f "vllm serve"        # in its own shell
nvidia-smi                   # memory used near 0
```
Embed 20 random CanLegal chunks and compare them with their vectors in `canlegal-qwen3`.

**Verify:** cosine above 0.999 for all 20. If not, the model, prompts or normalisation differ from
the live site's, and its questions wouldn't match this index. Stop there.

**3.2 Measure speed** on 2,000 random chunks, starting at batch size 64. Report the estimate for the full run.
If it's over 12 h, ask before going on.

**3.3 Full run,** in tmux:
```bash
python scripts/load_chunks.py --index-name legal-qwen3-v1 2>&1 | tee logs/load_phase1.log
```
Embed the CanLegal chunks again; don't copy them with `_reindex`. It scrolls over the vectors, which
breaks the index on OpenSearch 3.4 (`docs/lab_ingestion.md`, troubleshooting).

**Verify:**
- `curl -s localhost:9200/legal-qwen3-v1/_count` equals the total in Part 2;
- `embedding.dimension` is 1024, and the index is roughly 2.3 GB (`_cat/indices`);
- counts by `jurisdiction` and `doc_type` match Part 2;
- `canlegal-qwen3` still has 62,942 chunks.

---

## Part 4: Check the search results

**4.1 Known answers.** Search with `doc_type = statute` and the given jurisdiction. Is the right
section in the top 10 chunks?

| Question | Jurisdiction | Expect |
|---|---|---|
| How many hours do I need to work to qualify for EI benefits? | federal | Employment Insurance Act, s 7 |
| What are the grounds for divorce in Canada? | federal | Divorce Act, s 8 |
| Can my employer fire me without notice? | ON | Employment Standards Act, 2000, Part XV |
| How is family property divided after separation? | BC | Family Law Act, Part 5 |
| What is the time limit to sue someone? | ON | Limitations Act, 2002, s 4 or 5 |

A miss isn't automatically a failure: note what came up instead.

**4.2 Cases must not get worse.** Run the benchmark with cases only on both indexes:
```bash
for idx in canlegal-qwen3 legal-qwen3-v1; do
  python scripts/eval_retrieval.py --index-name $idx --embedding-model Qwen/Qwen3-Embedding-0.6B \
      --doc-types case --top-k 40 --out logs/eval/${idx}-cases.json
done
```
**Verify:** recall@10 differs by less than 0.01. The case chunks are identical, so only the approximate
search can cause a difference.

**4.3 Balance.** Run it once more on `legal-qwen3-v1`, without `--doc-types` and with
`--aliases data/ingest/law_aliases.json`. Also count statute and case chunks in the top 60. Acts are 87% of this index, so expect
them to crowd out cases. That is why the app needs two searches before the switch; record the numbers.

---

## Part 5: Snapshot and report

```bash
curl -X PUT "localhost:9200/_snapshot/canlegal/legal-qwen3-v1-s1?wait_for_completion=true" \
     -H 'Content-Type: application/json' \
     -d '{"indices":"legal-qwen3-v1","include_global_state":false}'
du -sh ~/opensearch-snapshots
```
**Verify:** `"state":"SUCCESS"` with 0 failed shards.

Build the case vectors for "similar cases" from `dataset = canlegal` only, so 6,117 Acts
don't fill the map. This needs a filter in `scripts/build_case_vectors.py`. **Write to a new file**
(`data/app/case_vectors_v1.npz`); the current one belongs to the old index.

Restart vLLM (`docs/lab_experiment_2026-12.md`, Part 0).

**Report** in `CODING_SESSION.md`:
- dataset commit, final counts, stubs skipped, sections not found;
- embedding speed, total time, batch size;
- index and snapshot size;
- results of 4.1, 4.2 and 4.3;
- anything that differed from this document.

---

## Switching the live site to `legal-qwen3-v1`

**Not part of the lab run; needs its own approval.** No new hardware and no new model: the live server
already runs this embedder. Disk (97 GB free) and memory (about 18 GB available) are enough for 2.3 GB more.

**App changes first**, tested on the lab or the laptop against the new index:
- [ ] **Two searches, required.** Cases and statutes separately, then rerank together, so Acts can't crowd out cases.
      Start with 40 + 20, which keeps reranking at 60 chunks as today. If the user filters by type, run one search.
- [ ] **Long Acts in the reader, required.** The Income Tax Act is 7.3M characters and 8,721 chunks, close to
      the 10,000 the reader can load. Load the sections around the match, not the whole text.
- [ ] **"Text as of" date and licence, required.** BC wants its own statement shown, word for word:
      https://www.bclaws.gov.bc.ca/standards/Licence.html
- [ ] **`document_fields` stops at 5,000 documents;** there will be 7,199.
- [ ] **Section references** ("s. 7.1") in passage headers, the reader and citations.

**Then switch:**
- [ ] Copy the snapshot from the lab to the laptop, then to Arbutus, and restore it next to `canlegal-qwen3`.
- [ ] Copy the new case vectors over (`semantic.case_vectors` in `explore_policy.yaml` names the file), set `EXPLORE_INDEX_NAME=legal-qwen3-v1`, and restart the API.
- [ ] Rebuild the demos: 13 of the 22 cite a CanLegal law that this index replaces with A2AJ's copy.
- [ ] Try real questions, and check the response time against today's.
- [ ] Keep `canlegal-qwen3`. Going back means restoring the setting, the old case vectors and the old demos.

---

## Appendix A: Section finder and packer (tested)

Run on all 6,171 Acts on 2026-12-28: gives the counts in Part 2, covers the full
text of every Act, and never exceeds 1,024 characters.

```python
import re
from collections import defaultdict

PLACEHOLDER = re.compile(
    r"^\W*(blank|not in force|repealed|dispensed|spent|amendment|not included|omitted|revoked|amends)\b", re.I)
MARKER = re.compile(
    r"(?m)^[>\s]*(?:#+\s*)?\**((?:\d|[A-Z]{1,3}[\d.\-])[\w.\-]*?)\**\.?\**(?=[\s(\[*]|$)")
HEADING = re.compile(r"^\s*$|^#{1,6} |^\*\*[^*]+\*\*$|^\*[^*]+\*$")


def is_placeholder(body: str) -> bool:
    return not body.strip() or bool(PLACEHOLDER.match(body.strip()))


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-zà-ÿ]", "", s.lower())


def locate(text: str, sections: dict[str, str]) -> tuple[list[tuple[str, int]], list[str]]:
    """([(label, offset)], [labels not found]). Placeholders are skipped; their text stays in a neighbour's chunk."""
    marks = defaultdict(list)
    for m in MARKER.finditer(text):
        marks[m.group(1).rstrip(".")].append((m.start(), m.end()))
    pos, found, missing = 0, [], []
    for label, body in sections.items():
        body = str(body).strip()
        if is_placeholder(body):
            continue
        want = _norm(body[:120])[:25]
        hits = [a for a, b in marks.get(label, []) if _norm(text[b:b + 200]).startswith(want)]
        if not hits:                                   # Preamble, Schedule: search for the words
            i = text.find(body[:30], pos)
            i = i if i >= 0 else text.find(body[:30])
            if i >= 0:
                hits = [text.rfind("\n", 0, i) + 1]
        if not hits and len(marks.get(label, [])) == 1:  # the number appears exactly once
            hits = [a for a, _ in marks[label] if a >= pos]
        if not hits:
            missing.append(label)
            continue
        p = next((h for h in hits if h >= pos), hits[0])
        found.append((label, p))
        pos = max(pos, p)
    return found, missing


def _with_headings(text: str, p: int, floor: int) -> int:
    """Move *p* up over the headings directly above it (never over the title)."""
    while p > floor:
        a = max(text.rfind("\n", floor, max(floor, p - 1)) + 1, floor)
        line = text[a:p]
        if a >= p or not HEADING.match(line.rstrip("\n")) or line.startswith("# "):
            break
        p = a
    return p


def _split_long(text: str, a: int, b: int, size: int, overlap: int) -> list[tuple[int, int]]:
    out = []
    while b - a > size:
        w = text[a:a + size]
        cut = max(w.rfind("\n\n"), w.rfind("\n"))
        if cut < size // 2:
            cut = max(w.rfind(". ") + 1, w.rfind(" "))
        if cut < size // 2:
            cut = size
        out.append((a, a + cut))
        n = text.find("\n", max(a + 1, a + cut - overlap), a + cut)
        a = n + 1 if a < n + 1 < a + cut else a + cut
    return out + [(a, b)]


def pack(text: str, found: list[tuple[str, int]], size: int = 1024, overlap: int = 128) -> list[tuple[int, int, list[str]]]:
    """[(start, end, labels)] covering all of *text*, each at most *size* characters."""
    starts, floor = [], 0
    for label, p in sorted(found, key=lambda x: x[1]):
        starts.append((_with_headings(text, p, floor), label))
        floor = p + 1
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, None))                    # title and enacting words
    ends = [a for a, _ in starts[1:]] + [len(text)]
    chunks, cur = [], None
    for (a, label), b in zip(starts, ends, strict=True):
        if b <= a:
            continue
        labels = [label] if label else []
        if b - a > size:
            if cur:
                chunks.append(cur)
                cur = None
            chunks += [(x, y, labels) for x, y in _split_long(text, a, b, size, overlap)]
        elif cur and b - cur[0] <= size:
            cur = (cur[0], b, cur[2] + labels)
        else:
            if cur:
                chunks.append(cur)
            cur = (a, b, labels)
    return chunks + ([cur] if cur else [])
```

## Appendix B: CanLegal's 52 laws

**Dropped, replaced by the A2AJ Act (35).** Match on these citations; several rows map to the same Act.

| CanLegal citation | A2AJ citation | Act |
|---|---|---|
| Employment Insurance Act, SC 1996, c 23 | SC 1996, c 23 | Employment Insurance Act |
| SO 2000, c 41 | SO 2000, c 41 | Employment Standards Act, 2000 |
| Access to Information Act, SA 2024, c A-1.4 | SA 2024, c A-1.4 | Access to Information Act |
| Personal Information Protection Act, SA 2003, c P-6.5 | SA 2003, c P-6.5 | Personal Information Protection Act |
| RSY 2002, c 77 | RSY 2002, c 77 | Estate Administration Act |
| RSY 2002, c 52 | RSY 2002, c 52 | Defamation Act |
| RSY 2002, c 116 | RSY 2002, c 116 | Human Rights Act |
| SC 1994, c 34 | SC 1994, c 34 | Yukon First Nations Land Claims Settlement Act |
| SY 2013, c 16 | SY 2013, c 16 | Health Information Privacy and Management Act |
| RSY 2002, c 83 | RSY 2002, c 83 | Family Property and Support Act |
| Divorce Act, RSC 1985, c 3 (2nd Supp), s 17 | RSC 1985, c 3 (2nd Supp) | Divorce Act |
| HUMAN RIGHTS CODE, RSBC 1996, c 210, s 27.1 | RSBC 1996, c 210 | Human Rights Code |
| Alberta Human Rights Act, RSA 2000, c A-25.5, s 28 | RSA 2000, c A-25.5 | Alberta Human Rights Act |
| Immigration and Refugee Protection Act, SC 2001, c 27, s 162 | SC 2001, c 27 | Immigration and Refugee Protection Act |
| SNL 1995, c L-16.1 | SNL 1995, c L-16.1 | LIMITATIONS ACT |
| RSNL 1990, c H-3 | RSNL 1990, c H-3 | HIGHWAY TRAFFIC ACT |
| Interpretation Act, RSC 1985, c I-21, <https://canliica/t/56fd8> retrieved on 2026-04-03 | RSC 1985, c I-21 | Interpretation Act |
| Income Tax Act, RSC 1985, c 1 (5th Supp), <https://canliica/t/56nw5> retrieved on 2026-04-05 | RSC 1985, c 1 (5th Supp) | Income Tax Act |
| SO 2002, c 30, Sch A | SO 2002, c 30, Sched A | Consumer Protection Act, 2002 |
| Criminal Code, RSC 1985, c C-46 | RSC 1985, c C-46 | Criminal Code |
| Trespass Act, RSBC 1996, c 462 | RSBC 2018, c 3 | Trespass Act |
| Family Law Act, SBC 2011, c 25 | SBC 2011, c 25 | Family Law Act |
| Controlled Drugs and Substances Act, SC 1996, c 19 | SC 1996, c 19 | Controlled Drugs and Substances Act |
| Family Law Act, RSO 1990, c F.3 | RSO 1990, c F3 | Family Law Act |
| RSA 2000, c P-37 | RSA 2000, c P-37 | Public Health Act |
| RSA 2000, c S-1 | RSA 2000, c S-1 | Safety Codes Act |
| SC 1996, c 23 | SC 1996, c 23 | Employment Insurance Act |
| SBC 2004, c 45 | SBC 2004, c 45 | Administrative Tribunals Act |
| RSC 1985, c 1 (5th Supp) | RSC 1985, c 1 (5th Supp) | Income Tax Act |
| RSC, 1985, c C-8 | RSC 1985, c C-8 | Canada Pension Plan |
| RSA 2000, c A-25.5 | RSA 2000, c A-25.5 | Alberta Human Rights Act |
| RSO 1990, c H.19 | RSO 1990, c H19 | Human Rights Code |
| SC 2020, c 5, s 8 | SC 2020, c 5, s 8 | Canada Emergency Response Benefit Act |
| RSA 2000, c A-30 | RSA 2000, c A-30 | Alberta Personal Income Tax Act |
| Income Tax Act, RSC 1985, c 1 (5th Supp) | RSC 1985, c 1 (5th Supp) | Income Tax Act |

Two pairs differ in citation and were matched by name: the BC Trespass Act (A2AJ has the 2018 revision) and
the Consumer Protection Act, 2002 (`Sch A` / `Sched A`).

**Kept (17):**

| Jurisdiction | Citation | Name |
|---|---|---|
| federal | SOR/2022-256 | Social Security Tribunal Rules of Procedure |
| AB | ALTAREG/191 | Occupational Health and Safety Code |
| YT | RSY 1986, c 166 | Yukon Survival of Actions Act |
| YT | YOIC/1988 | Human Rights Regulations |
| BC | BCREG/168 | Supreme Court Civil Rules |
| NL | NLR/57 | Fault Determination Regulations |
| NL | 1986, SNL 1986, c 42, Sch D, Rule 7 | Rules of the Supreme Court |
| QC | CQLR c B-1, r 3.1 | Code of Professional Conduct of Lawyers |
| QC | RLRQ c B-1, r 5 | Règlement sur la comptabilité et les normes d'exercice professionnel des avocats |
| federal | SOR/90-688a | Rule 53 of the Tax Court of Canada Rules (General Procedure) |
| unknown | OREG/114 | Family Law Rules |
| unknown | The Constitution Act, 1982, Schedule B to the Canada Act 1982 (UK) | The Constitution Act, 1982 |
| AB | ALTAREG/198 | Recreation Area Regulation |
| AB | ALTAREG/32 | Fire Code Regulation |
| unknown | RRO 1990, Reg 194 | Rules of Civil Procedure |
| federal | SI/2021-19 | Canada Emergency Response Benefit and Employment Insurance Emergency Response Benefit Remission Order |
| unknown | The King's Bench Rules, Sask Gaz December 27, 2013, 2684 | The King's Bench Rules |
