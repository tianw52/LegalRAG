#!/usr/bin/env python3
"""Build every chunk of the cases + statutes index, and check them, before any GPU time is spent.

    python scripts/build_chunks.py            # then scripts/load_chunks.py

* CanLegalRAGBench: same loader and splitter as ``ingest_canlegal.py`` (1,024 / 128), so ``doc_id``
  and ``chunk_id`` stay the same and the case cards still match.  35 of its laws are left out,
  replaced by the A2AJ copy (``legalrag/ingestion/canlegal_law_aliases.yaml``).
* a2aj/canadian-laws: the English Acts, cut at their sections (``ActChunker``).

Writes to ``--out-dir``:

* ``chunks.jsonl``: one ``{"embed_text": ..., "chunk": {...}}`` per line;
* ``law_aliases.json``: ``{doc_id of a dropped CanLegal law: doc_id of the Act that replaces it}``.

Exits with an error if a check fails.  Runbook: docs/lab_phase1_acts.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from legalrag.core.models import Chunk, RawDocument
from legalrag.ingestion import canlegal_loader
from legalrag.ingestion.a2aj_laws_loader import A2AJLawsLoader
from legalrag.ingestion.act_chunker import ActChunker, embedding_text, is_placeholder
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader, download_dataset
from legalrag.ingestion.chunker import RecursiveCharacterTextSplitter

ALIASES_YAML = Path(canlegal_loader.__file__).with_name("canlegal_law_aliases.yaml")
CHUNK_SIZE, CHUNK_OVERLAP = 1024, 128
MAX_MISSING_SHARE = 0.005
REQUIRED = ("doc_id", "citation", "case_name", "jurisdiction", "doc_type", "dataset", "language", "url")
REQUIRED_ACT = ("text_as_of", "source_url", "license")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canlegal-dir", default="data/CanLegalRAGBench")
    p.add_argument("--laws-dir", default="data/a2aj-laws")
    p.add_argument("--out-dir", default="data/ingest")
    p.add_argument("--workers", type=int, default=12)
    return p.parse_args(argv)


def law_aliases(canlegal: list[RawDocument], acts: list[RawDocument], table: dict[str, list[str]]) -> dict[str, str]:
    """{dropped CanLegal doc_id: Act doc_id}; every row of *table* must match one document on each side."""
    by_citation = {d.metadata.citation: d.metadata.doc_id for d in canlegal if d.metadata.doc_type == "statute"}
    by_act: dict[tuple, list[str]] = {}
    for d in acts:
        by_act.setdefault((d.metadata.citation, d.metadata.case_name), []).append(d.metadata.doc_id)
    out = {}
    for citation, (act_citation, act_name) in table.items():
        targets = by_act.get((act_citation, act_name), [])
        if citation not in by_citation or len(targets) != 1:
            raise SystemExit(f"Alias {citation!r} -> {act_citation!r} {act_name!r}: "
                             f"CanLegal law found: {citation in by_citation}, matching Acts: {len(targets)}")
        out[by_citation[citation]] = targets[0]
    return out


def chunk_document(doc: RawDocument) -> tuple[list[str], dict]:
    """(output lines, facts for the checks)."""
    is_act = doc.metadata.dataset == "a2aj-laws"
    missing: list[str] = []
    live = 0
    if is_act:
        chunks, missing = ActChunker(CHUNK_SIZE, CHUNK_OVERLAP).chunk_with_missing(doc)
        live = sum(not is_placeholder(str(b)) for b in doc.metadata.extra["sections"].values())
    else:
        chunks = RecursiveCharacterTextSplitter(CHUNK_SIZE, CHUNK_OVERLAP).chunk(doc)
    lines = [json.dumps({"embed_text": embedding_text(c) if is_act else c.text, "chunk": _dump(c)}, ensure_ascii=False)
             for c in chunks]
    covered = 0
    for c in chunks:
        if c.char_start > covered:
            break
        covered = max(covered, c.char_end)
    return lines, {
        "chunk_ids": [c.chunk_id for c in chunks],
        "live": live, "missing": len(missing),
        "exact": all(c.text == doc.text[c.char_start:c.char_end] for c in chunks),
        "covered": covered == len(doc.text),
        "too_long": sum(len(c.text) > CHUNK_SIZE for c in chunks),
    }


def _dump(chunk: Chunk) -> dict:
    return chunk.model_dump(mode="json", exclude_none=True, exclude={"embedding": True, "metadata": {"extra"}})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    canlegal = CanLegalRAGBenchLoader().load(str(download_dataset(args.canlegal_dir)))
    loader = A2AJLawsLoader()
    acts = loader.load(args.laws_dir)
    aliases = law_aliases(canlegal, acts, yaml.safe_load(ALIASES_YAML.read_text(encoding="utf-8")))
    (out_dir / "law_aliases.json").write_text(json.dumps(aliases, indent=1), encoding="utf-8")
    kept = [d for d in canlegal if d.metadata.doc_id not in aliases]
    docs = kept + acts

    print(f"Stubs skipped: {len(loader.skipped)}")
    for d in loader.skipped:
        print(f"  {d.metadata.jurisdiction:8} {d.metadata.citation}  {d.metadata.case_name}")
    print(f"CanLegal laws replaced by an A2AJ Act: {len(aliases)}; kept: {sum(d.metadata.doc_type == 'statute' for d in kept)}")

    n_docs: Counter = Counter()
    n_chunks: Counter = Counter()
    ids: set[str] = set()
    n_ids = live = missing = 0
    failures: list[str] = []
    tmp = out_dir / "chunks.jsonl.tmp"
    with ProcessPoolExecutor(args.workers) as pool, tmp.open("w", encoding="utf-8") as fh:
        for doc, (lines, facts) in zip(docs, pool.map(chunk_document, docs, chunksize=8), strict=True):
            m = doc.metadata
            group = m.jurisdiction if m.dataset == "a2aj-laws" else f"canlegal {m.doc_type}"
            n_docs[group] += 1
            n_chunks[group] += len(lines)
            ids.update(facts["chunk_ids"])
            n_ids += len(facts["chunk_ids"])
            live += facts["live"]
            missing += facts["missing"]
            for check, bad in (("a chunk is not a slice of its text", not facts["exact"]),
                               ("the chunks leave a gap", not facts["covered"]),
                               ("a chunk is too long", facts["too_long"] > 0), ("no chunks", not lines)):
                if bad:
                    failures.append(f"{m.citation} {m.case_name}: {check}")
            for line in lines:
                fh.write(line + "\n")
    tmp.replace(out_dir / "chunks.jsonl")

    print(f"\n{'':18}{'documents':>10}{'chunks':>10}")
    for group in sorted(n_docs, key=lambda g: (g.startswith("canlegal"), -n_chunks[g])):
        print(f"{group:18}{n_docs[group]:>10,}{n_chunks[group]:>10,}")
    n_acts = sum(n for g, n in n_chunks.items() if not g.startswith("canlegal"))
    print(f"{'Acts':18}{len(acts):>10,}{n_acts:>10,}")
    print(f"{'Total':18}{len(docs):>10,}{sum(n_chunks.values()):>10,}")

    gaps: dict[str, list[str]] = {}
    for d in docs:
        is_act = d.metadata.dataset == "a2aj-laws"
        for f in REQUIRED + (REQUIRED_ACT if is_act else ()):
            if not getattr(d.metadata, f):
                if is_act:
                    failures.append(f"Act without {f}: {d.metadata.citation} {d.metadata.case_name}")
                else:
                    gaps.setdefault(f, []).append(d.metadata.citation or d.metadata.doc_id)
    for f, citations in gaps.items():
        print(f"CanLegal documents without {f} ({len(citations)}): {', '.join(citations[:12])}{' …' if len(citations) > 12 else ''}")
    if len({d.metadata.doc_id for d in docs}) != len(docs):
        failures.append("doc_ids are not unique")
    if len(ids) != n_ids:
        failures.append(f"chunk_ids are not unique: {n_ids - len(ids)} repeated")
    share = missing / max(live, 1)
    print(f"Sections not found: {missing:,} of {live:,} ({share:.2%})")
    if share >= MAX_MISSING_SHARE:
        failures.append(f"{share:.2%} of the sections were not found")

    if failures:
        print(f"\nFAILED: {len(failures)} checks")
        for f in failures[:40]:
            print("  " + f)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
