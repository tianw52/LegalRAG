"""Compare retrieval setups (index + embedder, optional reranker) on the benchmark questions.

    python scripts/eval_retrieval.py --index-name canlegal-qwen3 \\
        --embedding-model Qwen/Qwen3-Embedding-0.6B --rerank --out logs/eval/qwen3-1024.json

For each benchmark question that has ground-truth documents, the raw question
(no LLM rewrite, no province filter) is embedded and the top ``--top-k`` chunks
are retrieved; with ``--rerank`` they are reordered by the app's cross-encoder
(``EXPLORE_RERANKER_MODEL``).  Chunks are then grouped by document, each
document ranked by its best chunk (MaxP, as in the app).

Metrics, averaged over questions (documents, not chunks):

* ``recall@5/10/20``: share of a question's ground-truth documents among the
  first 5/10/20 documents;
* ``hit@10``: at least one ground-truth document among the first 10;
* ``mrr``: 1 / rank of the first ground-truth document (0 if none retrieved);
* ``docs``: distinct documents in the retrieved chunks (how many cases a
  question can show);
* ``case_chunks`` / ``statute_chunks``: retrieved chunks of each type.

``--doc-types case`` searches cases only.  ``--aliases FILE`` maps ground-truth
documents that an index replaces by another copy (``data/ingest/law_aliases.json``
from ``scripts/build_chunks.py``: CanLegal's laws → the A2AJ Acts).

The benchmark labels (``ground_truth_query_ids`` in documents.json) are read
here only, for offline evaluation, and never by anything the app shows.
Plan: docs/lab_experiment_2026-12.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from legalrag.core.config import settings
from legalrag.core.models import StructuredQuery
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader, download_dataset
from legalrag.ingestion.embedder import PrefixedEmbedder, build_embedder
from legalrag.opensearch.client import OpenSearchClient
from legalrag.prompts.loader import load_prompt
from legalrag.query.reranker import build_reranker
from legalrag.query.retriever import OpenSearchRetriever

CUTOFFS = (5, 10, 20)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index-name", required=True)
    p.add_argument("--embedding-model", required=True, help="Must be the model the index was built with")
    p.add_argument("--embedding-provider", default="sentence_transformers")
    p.add_argument("--query-prefix", default="", help="Only if the embedding model card asks for one")
    p.add_argument("--top-k", type=int, default=60, help="Chunks retrieved per question (app: 60)")
    p.add_argument("--rerank", action="store_true", help="Rerank with EXPLORE_RERANKER_MODEL, as the app does")
    p.add_argument("--doc-types", nargs="+", choices=["case", "statute"], default=None, help="Search only these types")
    p.add_argument("--aliases", default=None, help="JSON {ground-truth doc_id: doc_id that replaces it in this index}")
    p.add_argument("--data-dir", default="data/CanLegalRAGBench")
    p.add_argument("--limit", type=int, default=None, help="Only the first N questions")
    p.add_argument("--out", default=None, help="Write per-question results + summary as JSON")
    return p.parse_args(argv)


def ground_truth(data_dir: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(query_id → question text, query_id → ground-truth doc_ids)."""
    root = download_dataset(data_dir)
    truth: dict[str, set[str]] = {}
    with (root / "documents.json").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = CanLegalRAGBenchLoader._to_document(row).metadata.doc_id
            for qid in row.get("ground_truth_query_ids") or []:
                truth.setdefault(str(qid), set()).add(doc_id)
    questions = {}
    with (root / "queries.json").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                q = json.loads(line)
                if str(q["query_id"]) in truth:
                    questions[str(q["query_id"])] = q["query_text"]
    return questions, truth


def apply_aliases(truth: dict[str, set[str]], aliases: dict[str, str]) -> dict[str, set[str]]:
    return {qid: {aliases.get(d, d) for d in docs} for qid, docs in truth.items()}


def doc_ranking(chunks) -> list[str]:
    """Distinct doc_ids in order of their best chunk (the list is already sorted best first)."""
    seen: dict[str, None] = {}
    for rc in chunks:
        seen.setdefault(rc.chunk.doc_id, None)
    return list(seen)


def score(ranked_docs: list[str], gold: set[str]) -> dict[str, float]:
    m = {f"recall@{k}": len(gold & set(ranked_docs[:k])) / len(gold) for k in CUTOFFS}
    m["hit@10"] = float(bool(gold & set(ranked_docs[:10])))
    first = next((i for i, d in enumerate(ranked_docs, start=1) if d in gold), None)
    m["mrr"] = 1 / first if first else 0.0
    m["docs"] = float(len(ranked_docs))
    return m


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    questions, truth = ground_truth(Path(args.data_dir))
    if args.aliases:
        truth = apply_aliases(truth, json.loads(Path(args.aliases).read_text(encoding="utf-8")))
    qids = list(questions)[: args.limit]

    embedder = build_embedder(model_name=args.embedding_model, provider=args.embedding_provider)
    if args.query_prefix:
        embedder = PrefixedEmbedder(embedder, args.query_prefix)
    client = OpenSearchClient.from_settings(embedding_dim=embedder.dim, index_name=args.index_name)
    retriever = OpenSearchRetriever(client, embedder, mode="semantic", top_k=args.top_k)
    reranker = None
    if args.rerank:
        rr_cfg = load_prompt("explore_policy")["reranker"]
        reranker = build_reranker(settings.explore.reranker_model, instruction=rr_cfg["instruction"],
                                  batch_size=rr_cfg["batch_size"])

    rows, t0 = [], time.perf_counter()
    for i, qid in enumerate(qids, start=1):
        text = questions[qid]
        chunks = retriever.retrieve(StructuredQuery(raw_query=text, reformulated_query=text,
                                                    doc_type_filter=args.doc_types))
        if reranker:
            chunks = reranker.rerank(text, chunks, top_n=len(chunks))
        types = [rc.chunk.metadata.doc_type for rc in chunks]
        rows.append({"query_id": qid, **score(doc_ranking(chunks), truth[qid]),
                     "case_chunks": types.count("case"), "statute_chunks": types.count("statute")})
        if i % 50 == 0:
            print(f"  {i}/{len(qids)} questions, {time.perf_counter() - t0:.0f} s")

    keys = [k for k in rows[0] if k != "query_id"]
    summary = {k: round(statistics.mean(r[k] for r in rows), 4) for k in keys}
    setup = {"index": args.index_name, "embedding_model": args.embedding_model, "top_k": args.top_k,
             "doc_types": args.doc_types, "aliases": args.aliases,
             "rerank": settings.explore.reranker_model if reranker else None, "questions": len(rows),
             "seconds": round(time.perf_counter() - t0)}
    print(json.dumps({"setup": setup, "summary": summary}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"setup": setup, "summary": summary, "per_question": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
