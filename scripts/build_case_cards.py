"""Build case cards: outcome, court level and area of law for every CanLegalRAGBench document.

The chat's stats charts (legalrag/explore/stats.py) can count cases by these fields once
data/case_cards.jsonl exists.  One LLM call per case reads the start and the end of the
reasons (the disposition is usually at the end) and fills a fixed schema with fixed labels,
so the counts stay comparable.  Statutes get no LLM call.

    python scripts/build_case_cards.py --data-dir data/CanLegalRAGBench --out data/case_cards.jsonl
    python scripts/build_case_cards.py ... --limit 20          # quick check
    python scripts/build_case_cards.py ... --check-with gemma --check-url http://127.0.0.1:8002/v1 --check-n 80
        # second model labels a sample; prints agreement per field (written to <out>.check.json)

Needs an OpenAI-compatible server (vLLM); LLM_BASE_URL / LLM_MODEL as for the app.
Re-running skips doc_ids already in the output file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader  # noqa: E402

OUTCOMES = [
    "Succeeded",            # the party who brought the case / appeal / application got what they asked
    "Partly succeeded",
    "Failed",
    "Sent back for a new hearing",
    "Procedural or other",  # costs, adjournment, interim order, sentencing only, no clear winner
]
COURT_LEVELS = [
    "Supreme Court of Canada",
    "Court of appeal",
    "Superior or trial court",
    "Provincial court",
    "Federal Court",
    "Tribunal or board",
]
AREAS = [
    "Employment", "Family", "Criminal", "Immigration", "Housing and tenancy", "Contracts and business",
    "Injury and negligence", "Government and administrative", "Human rights", "Property", "Wills and estates",
    "Tax", "Insurance", "Constitutional", "Other",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": OUTCOMES},
        "outcome_note": {"type": "string", "description": "What was decided, at most 20 words."},
        "court_level": {"type": "string", "enum": COURT_LEVELS},
        "area_of_law": {"type": "string", "enum": AREAS},
    },
    "required": ["outcome", "outcome_note", "court_level", "area_of_law"],
}

SYSTEM = f"""You label Canadian court and tribunal decisions. Read the start and the end of the reasons
and return JSON with these fields:
- outcome: for the party who brought this proceeding (the plaintiff, applicant, appellant, or the
  Crown at trial): {", ".join(OUTCOMES)}. "Procedural or other" when the decision only deals with
  costs, an adjournment, an interim step, or a sentence, or when no side clearly won.
- outcome_note: what was decided, at most 20 words, plain language.
- court_level: {", ".join(COURT_LEVELS)}.
- area_of_law: the main area: {", ".join(AREAS)}.
Use only the text. Return only the JSON object."""


def excerpt(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    return text[:head] + "\n\n[...]\n\n" + text[-tail:]


async def label(client: AsyncOpenAI, model: str, doc, args, sem: asyncio.Semaphore) -> dict:
    m = doc.metadata
    user = (f"Court: {m.court or m.court_abbrev or 'unknown'}\nCitation: {m.citation}\nName: {m.case_name}\n\n"
            + excerpt(doc.text, args.head_chars, args.tail_chars))
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.thinking_off else {}
    last: object = "answer outside the allowed labels"
    async with sem:
        for _ in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model, temperature=0, max_tokens=300,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    response_format={"type": "json_schema", "json_schema": {"name": "case_card", "schema": SCHEMA}},
                    extra_body=extra,
                )
                card = json.loads(resp.choices[0].message.content)
                ok = (card.get("outcome") in OUTCOMES and card.get("court_level") in COURT_LEVELS
                      and card.get("area_of_law") in AREAS)
                if ok:
                    return card
            except Exception as exc:  # noqa: BLE001 — retried, then recorded as unlabeled
                last = exc
        print(f"  failed {m.citation}: {last}", file=sys.stderr)
        return {}


def statute_card() -> dict:
    return {"outcome": "Not a decision", "outcome_note": "Statute or regulation", "court_level": "Statute", "area_of_law": None}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/CanLegalRAGBench")
    ap.add_argument("--out", default="data/case_cards.jsonl")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8001/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen"))
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--head-chars", type=int, default=4000)
    ap.add_argument("--tail-chars", type=int, default=6000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thinking-off", action=argparse.BooleanOptionalAction, default=True,
                    help="turn Qwen3 thinking off (vLLM); --no-thinking-off for other servers")
    ap.add_argument("--check-with", help="served name of a second model to label a sample")
    ap.add_argument("--check-url", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--check-n", type=int, default=80)
    args = ap.parse_args()

    docs = CanLegalRAGBenchLoader().load(args.data_dir)
    if args.limit:
        docs = docs[: args.limit]
    out = Path(args.out)
    done: dict[str, dict] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                done[c["doc_id"]] = c

    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get("LLM_API_KEY", "EMPTY"), timeout=180)
    sem = asyncio.Semaphore(args.concurrency)
    todo = [d for d in docs if d.metadata.doc_id not in done]
    print(f"{len(docs)} documents, {len(done)} already labeled, {len(todo)} to label")

    async def one(doc):
        m = doc.metadata
        card = statute_card() if m.doc_type == "statute" else await label(client, args.model, doc, args, sem)
        if not card:
            return None
        return {"doc_id": m.doc_id, "citation": m.citation, **card}

    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("a", encoding="utf-8") as fh:
        for fut in asyncio.as_completed([one(d) for d in todo]):
            card = await fut
            if card:
                fh.write(json.dumps(card, ensure_ascii=False) + "\n")
                fh.flush()
                done[card["doc_id"]] = card
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}")
    labeled = [c for c in done.values() if c.get("outcome")]
    print(f"cards: {len(done)} ({len(labeled)} decisions labeled)")
    for f in ("outcome", "court_level", "area_of_law"):
        counts: dict[str, int] = {}
        for c in labeled:
            counts[c[f]] = counts.get(c[f], 0) + 1
        print(f"  {f}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))

    if args.check_with:
        await check(args, docs, done, sem)


async def check(args, docs, cards: dict[str, dict], sem) -> None:
    """A second model labels a random sample; agreement per field shows how much to trust the cards."""
    client = AsyncOpenAI(base_url=args.check_url, api_key="EMPTY", timeout=180)
    by_id = {d.metadata.doc_id: d for d in docs if d.metadata.doc_type != "statute"}
    ids = [i for i in by_id if cards.get(i, {}).get("outcome")]
    random.Random(0).shuffle(ids)
    ids = ids[: args.check_n]
    other = await asyncio.gather(*(label(client, args.check_with, by_id[i], args, sem) for i in ids))
    rows, agree = [], {"outcome": 0, "court_level": 0, "area_of_law": 0}
    for i, o in zip(ids, other):
        if not o:
            continue
        row = {"doc_id": i, "citation": cards[i]["citation"]}
        for f in agree:
            row[f] = [cards[i][f], o[f]]
            agree[f] += cards[i][f] == o[f]
        rows.append(row)
    n = len(rows)
    summary = {f: round(v / n, 3) if n else None for f, v in agree.items()}
    print(f"agreement with {args.check_with} on {n} cases: {summary}")
    Path(str(args.out) + ".check.json").write_text(
        json.dumps({"n": n, "agreement": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
