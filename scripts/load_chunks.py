#!/usr/bin/env python3
"""Embed the chunks of ``scripts/build_chunks.py`` and write them to a new index.

    # before the full run (nothing is written)
    python scripts/load_chunks.py --index-name legal-qwen3-v1 --check-against canlegal-qwen3
    python scripts/load_chunks.py --index-name legal-qwen3-v1 --measure 2000
    # the full run; run it again after a stop, it skips the chunks already there
    python scripts/load_chunks.py --index-name legal-qwen3-v1

Batches run across documents, sorted by length in tokens (longest first, so a batch size that
doesn't fit fails at the start).  Characters are a poor guide: a table can have four times the tokens
of prose of the same size, and one such chunk pads its whole batch.  Runbook: docs/lab_phase1_acts.md.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from legalrag.core.models import Chunk
from legalrag.ingestion.embedder import build_embedder
from legalrag.ingestion.indexer import OpenSearchIndexer
from legalrag.opensearch.client import OpenSearchClient

PROTECTED = {"canlegal-qwen3", "canlegal-cases"}   # the live site uses copies of these
WRITE_CHUNKS = 512        # per bulk request, about 10 MB with the vectors
WRITERS = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index-name", required=True)
    p.add_argument("--chunks", default="data/ingest/chunks.jsonl")
    p.add_argument("--embedding-provider", default="sentence_transformers")
    p.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--check-against", metavar="INDEX", default=None,
                   help="Embed 20 random CanLegal chunks, compare them with this index, and stop")
    p.add_argument("--measure", metavar="N", type=int, default=None,
                   help="Embed about N chunks, in blocks spread over the sorted run, print the speed and the estimate, and stop")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.index_name in PROTECTED:
        p.error(f"{args.index_name} must not be written to")
    return args


def read_items(path: str) -> list[tuple[str, str]]:
    """[(chunk_id, the line)]."""
    with Path(path).open(encoding="utf-8") as fh:
        return [(json.loads(line)["chunk"]["chunk_id"], line) for line in fh]


def by_length(items: list[tuple[str, str]], model: str) -> list[tuple[str, str]]:
    """Longest first, in tokens; the same order on every run."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    keyed = []
    for i in range(0, len(items), 10_000):
        part = items[i:i + 10_000]
        ids = tokenizer([json.loads(line)["embed_text"] for _, line in part])["input_ids"]
        keyed += [(-len(t), item) for t, item in zip(ids, part, strict=True)]
    keyed.sort(key=lambda x: (x[0], x[1][0]))
    return [item for _, item in keyed]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def check_against(index: str, items: list, embedder, rng: random.Random) -> int:
    rows = [json.loads(line) for _, line in items if '"dataset": "canlegal"' in line]
    rows = rng.sample(rows, 20)
    stored = OpenSearchClient.from_settings(embedding_dim=embedder.dim, index_name=index).mget_by_chunk_ids(
        [r["chunk"]["chunk_id"] for r in rows])
    vectors = embedder.embed([r["embed_text"] for r in rows])
    low = 0
    for row, vector in zip(rows, vectors, strict=True):
        old = stored.get(row["chunk"]["chunk_id"])
        c = cosine(vector, old["embedding"]) if old and old["text"] == row["chunk"]["text"] else float("nan")
        ok = c > 0.999
        low += not ok
        print(f"  {c:.6f}  {row['chunk']['metadata']['citation'][:50]}{'' if ok else '   <-- not the same'}")
    print(f"{20 - low} of 20 above 0.999" + ("" if low == 0 else ": STOP, this embedder doesn't match the index"))
    return 1 if low else 0


def measure(items: list, embedder, n: int, batch_size: int) -> int:
    import torch

    blocks = max(n // WRITE_CHUNKS, 1)
    # The middle of each of *blocks* equal stretches of the sorted run: the same work, a small part of it
    at = [int((i + 0.5) * len(items) / blocks) for i in range(blocks)]
    texts = [[json.loads(line)["embed_text"] for _, line in items[a:a + WRITE_CHUNKS]] for a in at]
    embedder.embed(texts[0][:batch_size])              # load and warm up
    t = time.perf_counter()
    for block in texts:
        embedder.embed(block)
    seconds, n = time.perf_counter() - t, sum(map(len, texts))
    embedder.embed([json.loads(line)["embed_text"] for _, line in items[:batch_size]])   # the longest batch must fit
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(f"batch {batch_size}: {n / seconds:.0f} chunks/s, peak GPU memory {peak:.1f} GB; "
          f"{len(items):,} chunks: about {len(items) * seconds / n / 60:.0f} min without the index writes", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    items = read_items(args.chunks)
    embedder = build_embedder(args.embedding_model, args.embedding_provider, batch_size=args.batch_size)
    if args.check_against:
        return check_against(args.check_against, items, embedder, rng)
    if args.measure:
        return measure(by_length(items, args.embedding_model), embedder, args.measure, args.batch_size)

    client = OpenSearchClient.from_settings(embedding_dim=embedder.dim, index_name=args.index_name)
    client.ensure_index()
    client.refresh()
    done = set(client.iter_chunk_ids())
    todo = by_length([it for it in items if it[0] not in done], args.embedding_model)
    print(f"{len(items):,} chunks, {len(done):,} already in {args.index_name}, {len(todo):,} to do", flush=True)

    indexer = OpenSearchIndexer(client)
    step = max(WRITE_CHUNKS, args.batch_size)
    t0 = last = time.perf_counter()
    pending: deque[Future] = deque()
    client.set_refresh_interval("-1")
    try:
        with ThreadPoolExecutor(WRITERS) as writers:
            for i in range(0, len(todo), step):
                rows = [json.loads(line) for _, line in todo[i:i + step]]
                chunks = [Chunk.model_validate(r["chunk"]) for r in rows]
                for chunk, vector in zip(chunks, embedder.embed([r["embed_text"] for r in rows]), strict=True):
                    chunk.embedding = vector
                pending.append(writers.submit(indexer.index, chunks))
                while len(pending) > 2 * WRITERS or (pending and pending[0].done()):
                    pending.popleft().result()         # raises if the write failed
                n, now = i + len(rows), time.perf_counter()
                if now - last > 30:
                    last = now
                    rate = n / (now - t0)
                    print(f"  {n:,}/{len(todo):,}  {rate:.0f}/s  about {(len(todo) - n) / rate / 60:.0f} min left", flush=True)
            for f in pending:
                f.result()
    finally:
        client.set_refresh_interval(None)
        client.refresh()

    # A bulk request reports a rejected chunk only in the log, so compare what is there
    found = set(client.iter_chunk_ids())
    wanted = {it[0] for it in items}
    minutes = (time.perf_counter() - t0) / 60
    print(f"Done in {minutes:.1f} min: {len(found):,} chunks in {args.index_name}, "
          f"{len(wanted - found):,} missing, {len(found - wanted):,} not in the file")
    return 0 if found == wanted else 1


if __name__ == "__main__":
    sys.exit(main())
