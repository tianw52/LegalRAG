"""Refresh the case cards inside the saved demos (data/demos/*.json), no LLM needed.

A demo stores each case's compact card (legalrag/explore/cases.py compact_card)
inside its case_landscape views.  When the card fields change (new fields, a new
card version), re-read the cards from the cards index and rewrite them in place
instead of rebuilding every demo with the LLM.  Retrieval, judge and views are
left exactly as built.

One small mget per demo (about 20 ids), so it is safe on the production server.
Run from the repo root:

    python scripts/refresh_demo_cards.py            # all demos
    python scripts/refresh_demo_cards.py --dry-run  # report only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legalrag.explore.cases import load_cards  # noqa: E402
from legalrag.explore.demos import DEMO_DIR  # noqa: E402
from legalrag.opensearch.client import OpenSearchClient  # noqa: E402
from legalrag.prompts.loader import load_prompt  # noqa: E402


def landscape_docs(demo: dict) -> list[list[dict]]:
    """The documents list of every case_landscape view in the demo's event stream."""
    return [e["view"]["spec"]["documents"] for e in demo.get("events", [])
            if e.get("event") == "view" and e["view"].get("kind") == "case_landscape"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = ap.parse_args()

    index = load_prompt("explore_policy")["cases"]["cards_index"]
    client = OpenSearchClient.from_settings()
    for path in sorted(DEMO_DIR.glob("*.json")):
        demo = json.loads(path.read_text())
        views = landscape_docs(demo)
        ids = sorted({d["doc_id"] for docs in views for d in docs})
        cards = load_cards(client, index, ids)
        if ids and not cards:
            print(f"{path.name}: cards index '{index}' unavailable, stopping")
            return 1
        for docs in views:
            for d in docs:
                d["card"] = cards.get(d["doc_id"])
        links = sum(len(c["cites"]) for c in cards.values())
        print(f"{path.name}: {len(cards)}/{len(ids)} cards, {links} citation links within the question")
        if not args.dry_run:
            path.write_text(json.dumps(demo, ensure_ascii=False, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
