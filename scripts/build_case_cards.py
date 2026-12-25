"""Build deterministic case cards (no LLM) for every CanLegalRAGBench document.

    python scripts/build_case_cards.py                        # → data/app/case_cards.jsonl
    python scripts/build_case_cards.py --index                # + OpenSearch index "canlegal-cases"
    python scripts/build_case_cards.py --index --snapshot canlegal-cases-v2

If data/app/case_outcomes.jsonl exists (scripts/build_case_outcomes.py, LLM,
run once), each case card also gets its ``outcome``; cards without one get no
``outcome`` field, so the UI hides outcome parts rather than showing "Unknown".

One card per document, keyed by the chunk index's ``doc_id``: court level,
word count, parties from the case name, labelled header fields (decision date,
docket, registry, judge line; only where the source kept its header), cited
cases (+ links inside the corpus), named statutes, evidence-term counts,
self-represented flag and a regex disposition hint.  Extraction logic:
legalrag/ingestion/case_cards.py.  Plan: docs/visualization_plan.md (F2).

The cards index holds no vectors, so it is small and separate from the chunk
index: restoring it never touches ``canlegal-qwen3``.  The snapshot goes to the
existing filesystem repository ``canlegal`` (see docs/lab_ingestion.md).

The benchmark labels in documents.json (``is_ground_truth``,
``ground_truth_query_ids``) are deliberately NOT copied into the cards.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

from opensearchpy import OpenSearch, RequestsHttpConnection
from opensearchpy.helpers import bulk

from legalrag.core.config import settings
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader, download_dataset
from legalrag.ingestion.case_cards import CARD_VERSION, StatuteLexicon, build_card, link_citations

logger = logging.getLogger("build_case_cards")

# Filterable fields are keywords / numbers; quotes and nested detail are stored, not indexed.
CARDS_MAPPING = {
    "dynamic": False,
    "properties": {
        "doc_id": {"type": "keyword"},
        "card_version": {"type": "integer"},
        "citation": {"type": "keyword"},
        "case_name": {"type": "text", "fields": {"raw": {"type": "keyword", "ignore_above": 512}}},
        "doc_type": {"type": "keyword"},
        "court_code": {"type": "keyword"},
        "court": {"type": "keyword"},
        "court_level": {"type": "keyword"},
        "jurisdiction": {"type": "keyword"},
        "year": {"type": "integer"},
        "url": {"type": "keyword", "index": False},
        "dataset_source": {"type": "keyword"},
        "language": {"type": "keyword"},
        "word_count": {"type": "integer"},
        "char_count": {"type": "integer"},
        "numbered_paragraphs": {"type": "integer"},
        "cited_cases": {"type": "keyword"},
        "cited_in_corpus": {"type": "keyword"},
        "cited_by": {"type": "keyword"},
        "statutes": {"type": "object", "properties": {
            "name": {"type": "keyword"}, "jurisdiction": {"type": "keyword"}, "label": {"type": "keyword"},
            "key": {"type": "keyword"}, "mentions": {"type": "integer"}, "references": {"type": "integer"},
        }},
        "parties": {"type": "object", "properties": {
            "first": {"type": "object", "properties": {"name": {"type": "keyword"}, "type": {"type": "keyword"}}},
            "second": {"type": "object", "properties": {"name": {"type": "keyword"}, "type": {"type": "keyword"}}},
        }},
        "header_found": {"type": "boolean"},
        "decision_date": {"type": "date", "format": "yyyy-MM-dd"},
        "docket": {"type": "keyword"},
        "registry": {"type": "keyword"},
        "origin": {"type": "object", "properties": {"provinces": {"type": "keyword"}, "basis": {"type": "keyword"}}},
        "before": {"type": "keyword"},
        "counsel_listed": {"type": "boolean"},
        "self_represented": {"type": "boolean"},
        "evidence_mentions": {"type": "object", "properties": {"total": {"type": "integer"}}},
        "disposition_hint": {"type": "object", "properties": {"group": {"type": "keyword"}, "proceeding": {"type": "keyword"}}},
        "outcome": {"type": "object", "properties": {
            "group": {"type": "keyword"}, "succeeded": {"type": "keyword"},
            "verified": {"type": "boolean"}, "unknown_reason": {"type": "keyword"},
            "quote_at": {"type": "integer"},
        }},
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/CanLegalRAGBench", help="Holds documents.json (downloaded if missing)")
    p.add_argument("--out", default="data/app/case_cards.jsonl")
    p.add_argument("--outcomes", default="data/app/case_outcomes.jsonl",
                   help="LLM outcomes to merge, if the file exists")
    p.add_argument("--index", action="store_true", help="Also (re)build the OpenSearch cards index")
    p.add_argument("--index-name", default="canlegal-cases")
    p.add_argument("--snapshot", default=None, help="Snapshot the cards index under this name (needs --index)")
    p.add_argument("--repository", default="canlegal", help="Existing snapshot repository")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def build_cards(data_dir: Path) -> list[dict]:
    path = download_dataset(data_dir) / "documents.json"
    docs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            docs.append((row, CanLegalRAGBenchLoader._to_document(row)))  # same doc_id / court / jurisdiction as the chunk index
    lexicon = StatuteLexicon.build(doc.text for _, doc in docs)  # corpus pass: statute names + their jurisdictions
    cards = [build_card(doc, row.get("original_source") or "UNKNOWN", row.get("dataset_source"), lexicon)
             for row, doc in docs]
    link_citations(cards)
    return cards


def merge_outcomes(cards: list[dict], path: Path) -> int:
    """Attach each case's latest outcome record; returns how many cards got one."""
    if not path.exists():
        return 0
    outcomes = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                outcomes[rec["doc_id"]] = rec["outcome"]  # later lines (retries) win
    merged = 0
    for c in cards:
        if c["doc_type"] != "statute" and c["doc_id"] in outcomes:
            c["outcome"] = outcomes[c["doc_id"]]
            merged += 1
    return merged


def summarize(cards: list[dict]) -> None:
    cases = [c for c in cards if c["doc_type"] != "statute"]
    n = len(cases)

    def pct(k: int) -> str:
        return f"{k}/{n} ({100 * k / n:.0f}%)"

    words = sorted(c["word_count"] for c in cases)
    print(f"cards: {len(cards)} ({n} cases, {len(cards) - n} statutes) · version {CARD_VERSION}")
    print(f"court level        {dict(collections.Counter(c['court_level'] for c in cases).most_common())}")
    print(f"word count         median {words[n // 2]:,} · p10 {words[n // 10]:,} · p90 {words[9 * n // 10]:,} · max {words[-1]:,}")
    print(f"parties (A v. B)   {pct(sum(1 for c in cases if c['parties']))}")
    types = collections.Counter(c["parties"][s]["type"] for c in cases if c["parties"] for s in ("first", "second"))
    print(f"  party types      {dict(types.most_common())}")
    print(f"header found       {pct(sum(c['header_found'] for c in cases))}")
    print(f"  decision date    {pct(sum(1 for c in cases if c['decision_date']))}")
    print(f"  registry         {pct(sum(1 for c in cases if c['registry']))}")
    print(f"  judge line       {pct(sum(1 for c in cases if c['before']))}")
    federal = [c for c in cases if c["jurisdiction"] == "federal"]
    came = collections.Counter(p for c in federal if c["origin"] for p in c["origin"]["provinces"])
    print(f"origin (federal)   {sum(1 for c in federal if c['origin'])}/{len(federal)} {dict(came.most_common())}")
    print(f"self-represented   {pct(sum(c['self_represented'] for c in cases))}")
    print(f"evidence terms     {pct(sum(1 for c in cases if c['evidence_mentions']['total']))} mention any")
    print(f"cites a case       {pct(sum(1 for c in cases if c['cited_cases']))} · in-corpus links {sum(len(c['cited_in_corpus']) for c in cards)}")
    print(f"names a statute    {pct(sum(1 for c in cases if c['statutes']))}")
    top = collections.Counter(s["label"] for c in cases for s in c["statutes"]).most_common(8)
    print(f"  top statutes     {top}")
    entries = [s for c in cases for s in c["statutes"]]
    with_j = sum(1 for s in entries if s["jurisdiction"])
    print(f"  with jurisdiction {with_j}/{len(entries)} entries ({100 * with_j / max(1, len(entries)):.0f}%)")
    print(f"  mentions {sum(s['mentions'] for s in entries):,}, references credited {sum(s['references'] for s in entries):,}")
    df = collections.Counter(s["key"] for c in cases for s in c["statutes"])
    print(f"  distinct statutes {len(df)}: in 2+ cases {sum(1 for v in df.values() if v >= 2)}, in one {sum(1 for v in df.values() if v == 1)}")
    hint = collections.Counter(c["disposition_hint"]["group"] for c in cases if c["disposition_hint"])
    print(f"disposition hint   {pct(sum(hint.values()))} {dict(hint.most_common())}")
    print(f"language           {dict(collections.Counter(c['language'] for c in cards))}")
    with_outcome = [c["outcome"] for c in cases if "outcome" in c]
    if with_outcome:
        print(f"outcome (LLM)      {pct(len(with_outcome))}")
        for key in ("group", "succeeded", "unknown_reason"):
            print(f"  {key:<16} {dict(collections.Counter(o.get(key) for o in with_outcome).most_common())}")


def opensearch() -> OpenSearch:
    cfg = settings.opensearch
    return OpenSearch(
        hosts=[{"host": cfg.host, "port": cfg.port}],
        http_auth=(cfg.user, cfg.password),
        use_ssl=cfg.use_ssl,
        verify_certs=False,
        connection_class=RequestsHttpConnection,
        timeout=60,
    )


def index_cards(client: OpenSearch, index: str, cards: list[dict]) -> None:
    if client.indices.exists(index=index):
        client.indices.delete(index=index)
    client.indices.create(index=index, body={
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": CARDS_MAPPING,
    })
    ok, errors = bulk(client, ({"_index": index, "_id": c["doc_id"], "_source": c} for c in cards),
                      raise_on_error=False, refresh="wait_for")
    if errors:
        raise RuntimeError(f"{len(errors)} cards failed to index, first: {errors[0]}")
    count = client.count(index=index)["count"]
    print(f"indexed {ok} cards into '{index}' (count {count})")
    if count != len(cards):
        raise RuntimeError(f"expected {len(cards)} cards in '{index}', found {count}")


def snapshot(client: OpenSearch, repository: str, name: str, index: str) -> None:
    client.snapshot.get_repository(repository=repository)  # fails clearly if the repo is missing
    resp = client.snapshot.create(
        repository=repository, snapshot=name,
        body={"indices": index, "include_global_state": False},
        wait_for_completion=True,
    )
    snap = resp["snapshot"]
    print(f"snapshot {repository}/{name}: {snap['state']} · indices {snap['indices']} · shards {snap['shards']}")
    if snap["state"] != "SUCCESS":
        raise RuntimeError(f"snapshot ended in state {snap['state']}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    if args.snapshot and not args.index:
        sys.exit("--snapshot needs --index (the snapshot is taken from the cards index)")

    cards = build_cards(Path(args.data_dir))
    merged = merge_outcomes(cards, Path(args.outcomes))
    print(f"outcomes merged from {args.outcomes}: {merged}" if merged else f"no outcomes merged ({args.outcomes} not found)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    summarize(cards)

    if args.index:
        client = opensearch()
        index_cards(client, args.index_name, cards)
        if args.snapshot:
            snapshot(client, args.repository, args.snapshot, args.index_name)


if __name__ == "__main__":
    main()
