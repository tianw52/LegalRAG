"""Extract every case's outcome with the LLM (offline, once) → data/app/case_outcomes.jsonl.

    python scripts/build_case_outcomes.py                    # all cases not done yet
    python scripts/build_case_outcomes.py --limit 20         # try a few first
    python scripts/build_case_outcomes.py --review 30        # print 30 random results to hand-check
    python scripts/build_case_outcomes.py --force            # redo everything

Reads documents.json (case text) and data/app/case_cards.jsonl (party names and
the regex disposition hint; build it first with scripts/build_case_cards.py).
Statutes are skipped.  One JSON line per case: {doc_id, citation, model,
outcome: {...}}; the outcome fields are documented in
legalrag/ingestion/case_outcomes.py.

Resumable: results are appended as they finish, and cases already in the
output file are skipped, except those that ended in ``error``, which are
retried.  The LLM is the one in .env (LLM_BASE_URL / LLM_MODEL), e.g. the lab
vLLM; ``--model`` overrides the served model name.

Afterwards ``python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2``
merges the outcomes into the cards.  Plan: docs/case_views_implementation.md step 1.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import sys
import time
from pathlib import Path

from legalrag.core.config import settings
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader, download_dataset
from legalrag.ingestion.case_outcomes import CaseOutcome, extract_outcome
from legalrag.prompts.loader import load_prompt
from legalrag.utils.llm_agent import build_agent

MAX_OUTPUT_TOKENS = 400  # quote + ruling + two labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/CanLegalRAGBench")
    p.add_argument("--cards", default="data/app/case_cards.jsonl")
    p.add_argument("--out", default="data/app/case_outcomes.jsonl")
    p.add_argument("--concurrency", type=int, default=8, help="Parallel LLM calls")
    p.add_argument("--limit", type=int, default=None, help="Only this many new cases")
    p.add_argument("--force", action="store_true", help="Redo all cases (overwrites --out)")
    p.add_argument("--model", default=None, help="Served model name (default: EXPLORE_LLM_MODEL / LLM_MODEL)")
    p.add_argument("--review", type=int, default=None, metavar="N",
                   help="Print N random results from --out for hand-checking, then exit")
    p.add_argument("--seed", type=int, default=0, help="Random seed for --review")
    return p.parse_args(argv)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_texts(data_dir: Path) -> dict[str, str]:
    """doc_id → full text, with the same doc_ids as the chunk index and the cards."""
    texts = {}
    with (download_dataset(data_dir) / "documents.json").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                doc = CanLegalRAGBenchLoader._to_document(json.loads(line))
                texts[doc.metadata.doc_id] = doc.text
    return texts


def latest(records: list[dict]) -> dict[str, dict]:
    """Last record per doc_id (a retried error is appended after the failed one)."""
    return {r["doc_id"]: r for r in records}


def summarize(records: dict[str, dict]) -> None:
    outs = [r["outcome"] for r in records.values()]
    n = len(outs)
    if not n:
        print("no results yet")
        return
    print(f"cases with a result line: {n}")
    for key in ("group", "succeeded", "unknown_reason"):
        counts = collections.Counter(o.get(key) for o in outs)
        print(f"  {key:<15} {dict(counts.most_common())}")


def review(records: dict[str, dict], n: int, seed: int) -> None:
    rows = list(records.values())
    random.Random(seed).shuffle(rows)
    for i, r in enumerate(rows[:n], start=1):
        o = r["outcome"]
        print(f"\n[{i}] {r['citation']}   {r.get('case_name') or ''}")
        print(f"    group={o['group']}  succeeded={o['succeeded']}  verified={o['verified']}"
              f"  reason={o.get('unknown_reason')}")
        print(f"    ruling: {o.get('ruling')}")
        print(f"    quote:  {o.get('quote')}")
    print("\nScore each line: is `group` right? is `succeeded` right? (target: about 90%)")


async def run(args: argparse.Namespace) -> None:
    cards = [c for c in read_jsonl(Path(args.cards)) if c.get("doc_type") != "statute"]
    if not cards:
        sys.exit(f"no cards in {args.cards}: run scripts/build_case_cards.py first")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.force and out.exists():
        out.unlink()
    done = {d for d, r in latest(read_jsonl(out)).items() if r["outcome"].get("unknown_reason") != "error"}
    todo = [c for c in cards if c["doc_id"] not in done][: args.limit]
    print(f"{len(cards)} cases, {len(done)} already done, {len(todo)} to run "
          f"(LLM {settings.llm.base_url}, concurrency {args.concurrency})")
    if not todo:
        summarize(latest(read_jsonl(out)))
        return

    texts = load_texts(Path(args.data_dir))
    model = args.model or settings.explore.llm_model or settings.llm.model
    agent = build_agent(CaseOutcome, load_prompt("case_outcomes")["system"],
                        model=args.model, max_tokens=MAX_OUTPUT_TOKENS)
    sem = asyncio.Semaphore(args.concurrency)
    t0, finished = time.perf_counter(), 0

    async def one(card: dict, fh) -> None:
        nonlocal finished
        async with sem:
            outcome = await extract_outcome(agent, card, texts[card["doc_id"]])
        fh.write(json.dumps({"doc_id": card["doc_id"], "citation": card["citation"],
                             "case_name": card.get("case_name"), "model": model,
                             "outcome": outcome}, ensure_ascii=False) + "\n")
        fh.flush()
        finished += 1
        if finished % 25 == 0 or finished == len(todo):
            rate = finished / (time.perf_counter() - t0)
            print(f"  {finished}/{len(todo)}  {rate:.2f} cases/s")

    with out.open("a", encoding="utf-8") as fh:
        await asyncio.gather(*(one(c, fh) for c in todo))
    print(f"done in {time.perf_counter() - t0:.0f} s → {out}")
    summarize(latest(read_jsonl(out)))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.review:
        review(latest(read_jsonl(Path(args.out))), args.review, args.seed)
        return
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
