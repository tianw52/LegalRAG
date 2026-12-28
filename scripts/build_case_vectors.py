"""Build data/app/case_vectors.npz: one vector, one map position and the metadata per document.

Reads every chunk vector of the exploration index (paged with search_after), averages them per document,
and lays the documents out in 2D with t-SNE (cosine, fixed seed).  Used by the case reader's
"similar cases" and the collection map (legalrag/explore/semantic.py).  Run it on the machine
that has the index, after ingestion; it takes about a minute for 63k chunks.

    python scripts/build_case_vectors.py [--index canlegal-qwen3] [--out data/app/case_vectors.npz]

For an index that also holds the A2AJ Acts, ``--dataset canlegal`` keeps the Acts out of the map
(write to a new file: the current one belongs to the old index).
"""

from __future__ import annotations

import argparse
import time

from legalrag.core.config import settings
from legalrag.explore.semantic import META_FIELDS, build_case_vectors
from legalrag.opensearch.client import OpenSearchClient
from legalrag.prompts.loader import load_prompt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=settings.explore.index_name)
    ap.add_argument("--out", default=load_prompt("explore_policy")["semantic"]["case_vectors"])
    ap.add_argument("--dataset", default=None, help="Only documents of this dataset, e.g. canlegal")
    ap.add_argument("--dim", type=int, default=1024)
    a = ap.parse_args()
    client = OpenSearchClient.from_settings(embedding_dim=a.dim, index_name=a.index)
    t = time.time()
    cv = build_case_vectors(client.iter_vectors(list(META_FIELDS), filters={"dataset": a.dataset}))
    cv.save(a.out)
    print(f"{len(cv.doc_ids)} documents -> {a.out} in {time.time() - t:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
