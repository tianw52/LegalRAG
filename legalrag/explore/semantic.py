"""Views built on the stored passage vectors (no LLM).

* ``chunk_relevance``: how close each part of one case is to the question, for the
  reader's relevance strip.  Scores are ranked within the case, because raw cosine
  values of one model sit in a narrow band and mean little to a reader.
* ``CaseVectors``: one vector per case (mean of its chunk vectors) and a 2D layout of
  the whole collection, built offline by ``scripts/build_case_vectors.py``.  Used for
  "cases like this one" and the collection map.
* ``passage_similarity``: cosine of the question against given passages, for the
  "Under the hood" comparison with the reranker.

Similarity here is closeness of topic and wording, not legal relevance; the UI says so.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

NEAR_PARTS = 3
SIMILAR_CASES = 5
LOCATE_NEIGHBOURS = 8
SNIPPET_CHARS = 280
LANDMARK_RADIUS = 0.06
LANDMARK_MIN_DOCS = 6
LANDMARK_MIN_SHARE = 0.5
LANDMARK_GAP = 0.1
META_FIELDS = ("doc_id", "citation", "case_name", "court", "court_abbrev", "jurisdiction", "year", "doc_type", "url")


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """0 (furthest) … 1 (closest) by rank, ties sharing a rank."""
    if len(scores) < 2:
        return np.ones(len(scores))
    order = scores.argsort().argsort()
    return order / (len(scores) - 1)


def chunk_relevance(chunks: Sequence[dict[str, Any]], query_vec: Sequence[float]) -> list[dict[str, Any]]:
    """Per chunk of one document: ``{start, end, score, level}``, in text order.

    ``score`` is the cosine with the question, ``level`` its rank within the document (0–1).
    """
    chunks = [c for c in chunks if c.get("embedding")]
    if not chunks:
        return []
    X = _unit(np.asarray([c["embedding"] for c in chunks], dtype=np.float32))
    scores = X @ _unit(np.asarray(query_vec, dtype=np.float32))
    levels = _ranks(scores)
    return [{"start": c.get("char_start") or 0, "end": c.get("char_end") or 0,
             "score": round(float(s), 4), "level": round(float(lv), 3)}
            for c, s, lv in zip(chunks, scores, levels)]


def best_pair(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The closest pair of chunks between two documents (why the two cases count as similar)."""
    a = [c for c in a if c.get("embedding")]
    b = [c for c in b if c.get("embedding")]
    if not a or not b:
        return None
    A = _unit(np.asarray([c["embedding"] for c in a], dtype=np.float32))
    B = _unit(np.asarray([c["embedding"] for c in b], dtype=np.float32))
    sim = A @ B.T
    i, j = np.unravel_index(int(sim.argmax()), sim.shape)
    return {"score": round(float(sim[i, j]), 4),
            "this": {"start": a[i].get("char_start"), "text": _snippet(a[i]["text"])},
            "other": {"start": b[j].get("char_start"), "text": _snippet(b[j]["text"])}}


def landmarks(xy: np.ndarray, names: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    """Names for areas of the map: ``{label, x, y, count, of}``, clearest first.

    *names* holds the statutes each document names.  An area gets a statute's name only when most
    of its documents name that statute, so a name says what the area has in common; areas without
    one stay unnamed.
    """
    xy = np.asarray(xy, dtype=np.float32)
    if not len(xy):
        return []
    near = np.linalg.norm(xy[:, None] - xy[None], axis=-1) <= LANDMARK_RADIUS
    size = near.sum(1)
    found = []
    for name in sorted({n for doc in names for n in doc}):
        has = np.asarray([name in doc for doc in names])
        count = (near & has).sum(1)
        ok = has & (count >= LANDMARK_MIN_DOCS) & (count >= LANDMARK_MIN_SHARE * size)
        if ok.any():
            i = int(np.where(ok, count * (count / size), -1).argmax())
            members = near[i] & has
            x, y = xy[members].mean(0)
            found.append({"label": name, "x": round(float(x), 4), "y": round(float(y), 4),
                          "count": int(count[i]), "of": int(size[i])})
    out: list[dict[str, Any]] = []
    for f in sorted(found, key=lambda f: (-f["count"] * f["count"] / f["of"], f["label"])):
        if all((f["x"] - o["x"]) ** 2 + (f["y"] - o["y"]) ** 2 >= LANDMARK_GAP ** 2 for o in out):
            out.append(f)
    return out


def _snippet(text: str) -> str:
    return " ".join((text or "").split())[:SNIPPET_CHARS]


def passage_similarity(query_vec: Sequence[float], vectors: dict[str, Sequence[float]]) -> dict[str, float]:
    """``{chunk_id: cosine with the question}`` for the chunks that have a vector."""
    ids = [k for k, v in vectors.items() if v]
    if not ids:
        return {}
    X = _unit(np.asarray([vectors[k] for k in ids], dtype=np.float32))
    s = X @ _unit(np.asarray(query_vec, dtype=np.float32))
    return {k: round(float(v), 4) for k, v in zip(ids, s)}


class CaseVectors:
    """One unit vector, one map position and the metadata of every document
    (``data/app/case_vectors.npz``)."""

    def __init__(self, doc_ids: Sequence[str], vectors: np.ndarray, xy: np.ndarray,
                 meta: dict[str, dict[str, Any]] | None = None) -> None:
        self.doc_ids = list(doc_ids)
        self.meta = meta or {}
        self.index = {d: i for i, d in enumerate(self.doc_ids)}
        self.vectors = _unit(np.asarray(vectors, dtype=np.float32))
        self.xy = np.asarray(xy, dtype=np.float32)

    @classmethod
    def load(cls, path: str | Path) -> CaseVectors | None:
        path = Path(path)
        if not path.exists():
            return None
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
        return cls([str(d) for d in z["doc_ids"]], z["vectors"], z["xy"], meta)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, doc_ids=np.asarray(self.doc_ids), vectors=self.vectors.astype(np.float16),
                            xy=self.xy, meta_json=np.asarray(json.dumps(self.meta)))

    def similar(self, doc_id: str, k: int = SIMILAR_CASES) -> list[tuple[str, float]]:
        """The *k* closest other documents to *doc_id*, best first; ``[]`` if it is unknown."""
        i = self.index.get(doc_id)
        if i is None:
            return []
        sims = self.vectors @ self.vectors[i]
        sims[i] = -np.inf
        top = np.argsort(-sims)[:k]
        return [(self.doc_ids[j], round(float(sims[j]), 4)) for j in top]

    def locate(self, query_vec: Sequence[float], k: int = LOCATE_NEIGHBOURS) -> dict[str, Any]:
        """Where a question sits on the map: the similarity-weighted mean of its *k* closest cases.

        The layout cannot place new points itself (t-SNE has no transform), so this is an
        approximation; the closest cases are returned too.
        """
        sims = self.vectors @ _unit(np.asarray(query_vec, dtype=np.float32))
        top = np.argsort(-sims)[:k]
        w = np.exp((sims[top] - sims[top].max()) * 20)
        x, y = (self.xy[top] * w[:, None]).sum(0) / w.sum()
        return {"x": round(float(x), 3), "y": round(float(y), 3),
                "nearest": [{"doc_id": self.doc_ids[j], "score": round(float(sims[j]), 4)} for j in top]}


def build_case_vectors(chunks, perplexity: float = 30.0, seed: int = 0) -> CaseVectors:
    """Mean chunk vector per document, then a 2D t-SNE layout (cosine, deterministic seed).

    *chunks* yields one ``_source`` dict (``META_FIELDS`` + ``embedding``) per chunk.
    """
    from sklearn.manifold import TSNE

    sums: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}
    for c in chunks:
        doc_id, v = c["doc_id"], np.asarray(c["embedding"], dtype=np.float32)
        sums[doc_id] = sums[doc_id] + v if doc_id in sums else v.copy()
        meta.setdefault(doc_id, {k: c.get(k) for k in META_FIELDS if k != "doc_id"})
    doc_ids = sorted(sums)
    vectors = _unit(np.stack([sums[d] for d in doc_ids]))
    xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=seed,
              perplexity=min(perplexity, max(2.0, (len(doc_ids) - 1) / 3))).fit_transform(vectors)
    xy = (xy - xy.min(0)) / np.where(np.ptp(xy, 0) == 0, 1, np.ptp(xy, 0))
    return CaseVectors(doc_ids, vectors, xy, meta)
