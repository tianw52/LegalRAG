"""Bring court names, jurisdictions and years up to date without embedding anything again.

Works out the court, its code, the jurisdiction and the year of every document from
legalrag/ingestion/canlegal_courts.yaml, and changes only what differs in:

  - the passage index (OpenSearch), writing the passages of changed documents back with their vectors;
  - data/app/case_vectors.npz (the map and "similar cases");
  - the stored example runs in data/demos (with --demos).

Shows the differences and writes nothing until --apply is given.  Run
scripts/build_case_cards.py --index afterwards: the cards hold the court and the date too.

    python scripts/update_courts.py [--apply] [--demos] [--no-index] [--data-dir data/CanLegalRAGBench]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from legalrag.core.config import settings
from legalrag.explore.semantic import CaseVectors
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader
from legalrag.ingestion.case_cards import court_level
from legalrag.opensearch.client import OpenSearchClient
from legalrag.prompts.loader import load_prompt

FIELDS = ("court", "court_abbrev", "jurisdiction", "year")


def wanted_courts(data_dir: str) -> dict[str, dict[str, Any]]:
    """``{doc_id: {court, court_abbrev, jurisdiction, year, citation, court_level}}`` for the whole dataset."""
    out = {}
    for d in CanLegalRAGBenchLoader().load(data_dir):
        m = d.metadata
        code = m.court_abbrev or ("STATUTE" if m.doc_type == "statute" else "UNKNOWN")
        out[m.doc_id] = {**{f: getattr(m, f) for f in FIELDS}, "citation": m.citation,
                         "court_level": court_level(code, m.citation or "", m.case_name or "")}
    return out


def changed(current: dict[str, dict[str, Any]], wanted: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{doc_id: new values}`` for the documents of *current* that differ from *wanted*."""
    return {i: {f: wanted[i][f] for f in FIELDS} for i, cur in current.items()
            if i in wanted and any(cur.get(f) != wanted[i][f] for f in FIELDS)}


def update_demo(demo: Any, wanted: dict[str, dict[str, Any]]) -> int:
    """Correct a stored run in place (evidence, documents with their cards, search trace); returns the number of changes."""
    by_citation = {w["citation"]: w for w in wanted.values()}
    n = 0
    if isinstance(demo, list):
        return sum(update_demo(x, wanted) for x in demo)
    if not isinstance(demo, dict):
        return 0
    w = wanted.get(demo.get("doc_id")) or (by_citation.get(demo.get("citation")) if "doc_id" not in demo else None)
    if w and "jurisdiction" in demo:
        for f in FIELDS:
            if f in demo and demo[f] != w[f]:
                demo[f], n = w[f], n + 1
        card = demo.get("card")
        if isinstance(card, dict) and "court_level" in card and card["court_level"] != w["court_level"]:
            card["court_level"], n = w["court_level"], n + 1
    return n + sum(update_demo(v, wanted) for v in demo.values() if isinstance(v, (dict, list)))


def show(title: str, current: dict[str, dict[str, Any]], new: dict[str, dict[str, Any]]) -> None:
    moves = Counter((current[i].get("jurisdiction") or "none", v["jurisdiction"]) for i, v in new.items())
    years = sum(current[i].get("year") != v["year"] for i, v in new.items())
    print(f"{title}: {len(new)} of {len(current)} documents change; jurisdiction from, to: "
          + ", ".join(f"{a} {b} ({n})" for (a, b), n in moves.most_common()) + f"; other year: {years}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the changes (default: only show them)")
    ap.add_argument("--demos", action="store_true", help="also correct data/demos")
    ap.add_argument("--no-index", action="store_true", help="leave OpenSearch alone")
    ap.add_argument("--index-name", default=settings.explore.index_name)
    ap.add_argument("--vectors", default=load_prompt("explore_policy")["semantic"]["case_vectors"])
    ap.add_argument("--data-dir", default="data/CanLegalRAGBench")
    a = ap.parse_args()
    wanted = wanted_courts(a.data_dir)

    if not a.no_index:
        client = OpenSearchClient.from_settings(index_name=a.index_name)
        current = client.document_fields(list(FIELDS))
        new = changed(current, wanted)
        show(f"index {a.index_name}", current, new)
        if a.apply:
            n = sum(client.update_document_fields(doc_id, {**values, "decision_date": f"{values['year']}-01-01" if values["year"] else None})
                    for doc_id, values in new.items())
            left = changed(client.document_fields(list(FIELDS)), wanted)
            print(f"  {n} passages updated, {len(left)} documents still differ")
            if left:
                return 1

    cv = CaseVectors.load(a.vectors)
    if cv:
        new = changed(cv.meta, wanted)
        show(a.vectors, cv.meta, new)
        if a.apply and new:
            for doc_id, values in new.items():
                cv.meta[doc_id].update(values)
            cv.save(a.vectors)

    if a.demos:
        for path in sorted(Path("data/demos").glob("*.json")):
            demo = json.loads(path.read_text(encoding="utf-8"))
            n = update_demo(demo, wanted)
            print(f"{path}: {n} values change")
            if a.apply and n:
                path.write_text(json.dumps(demo, ensure_ascii=False), encoding="utf-8", newline="\n")
    if not a.apply:
        print("Nothing written. Add --apply to write.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
