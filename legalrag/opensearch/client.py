"""OpenSearch client wrapper.

Responsibilities
----------------
- Connection management (with retry)
- Index creation with the correct mapping (kNN vector field + metadata fields)
- Search pipeline creation (normalization processor for hybrid search)
- Bulk upsert
- ANN (approximate nearest-neighbour) vector search via native knn query
- BM25 lexical search via native match query
- Hybrid search via OpenSearch native hybrid query + normalization pipeline (RRF)
- Delete by doc_id
"""

from __future__ import annotations

import logging
from typing import Any

from opensearchpy import OpenSearch, RequestsHttpConnection, helpers
from opensearchpy.exceptions import RequestError
from tenacity import retry, stop_after_attempt, wait_exponential

from legalrag.core.config import OpenSearchSettings, settings

logger = logging.getLogger(__name__)

_HYBRID_PIPELINE_ID = "legalrag_hybrid_pipeline"
# Search responses never carry the vectors: the app doesn't read them, they add ~1 MB per
# search, and returning them (derived source) is what failed in the 2026-11-23 outage.
_NO_VECTORS = {"excludes": ["embedding"]}


class OpenSearchClient:
    """Thin abstraction over the opensearch-py client."""

    def __init__(self, cfg: OpenSearchSettings, embedding_dim: int = 1024) -> None:
        self._cfg = cfg
        self._embedding_dim = embedding_dim
        self.index_name = cfg.index_name
        self._client = self._build_client()

    @classmethod
    def from_settings(
        cls, embedding_dim: int | None = None, index_name: str | None = None
    ) -> OpenSearchClient:
        """Client from ``.env`` connection settings, optionally for another index."""
        dim = embedding_dim or settings.embedding.dim
        cfg = settings.opensearch
        if index_name:
            cfg = cfg.model_copy(update={"index_name": index_name})
        return cls(cfg=cfg, embedding_dim=dim)

    # ── Connection ────────────────────────────────────────────────────────────

    def _build_client(self) -> OpenSearch:
        cfg = self._cfg
        return OpenSearch(
            hosts=[{"host": cfg.host, "port": cfg.port}],
            http_auth=(cfg.user, cfg.password),
            use_ssl=cfg.use_ssl,
            verify_certs=False,
            connection_class=RequestsHttpConnection,
            timeout=30,
            max_retries=3,
            retry_on_timeout=True,
        )

    def ping(self) -> bool:
        return self._client.ping()

    # ── Index management ──────────────────────────────────────────────────────

    def ensure_index(self) -> None:
        """Create the index and search pipeline if they do not exist yet."""
        self._ensure_hybrid_pipeline()
        if self._client.indices.exists(index=self.index_name):
            logger.debug("Index '%s' already exists.", self.index_name)
            return
        mapping = self._build_mapping()
        try:
            self._client.indices.create(index=self.index_name, body=mapping)
            logger.info("Created index '%s'.", self.index_name)
        except RequestError as exc:
            if "resource_already_exists_exception" in str(exc).lower():
                logger.debug("Index '%s' already exists (race condition).", self.index_name)
            else:
                raise

    def _ensure_hybrid_pipeline(self) -> None:
        """Create the hybrid search pipeline if absent.

        Tries pipeline formats in order of preference:
          1. ``score-ranker-processor`` with RRF combination — native RRF, available
             in OpenSearch 2.11+ (renamed from normalization-processor in 3.x).
          2. ``normalization-processor`` with min-max + arithmetic_mean — wider
             compatibility fallback for older OpenSearch 2.x clusters.

        Both approaches combine ANN and BM25 result sets server-side in a single
        request, avoiding the two-request manual RRF used as the final fallback.
        """
        try:
            self._client.transport.perform_request(
                "GET", f"/_search/pipeline/{_HYBRID_PIPELINE_ID}"
            )
            logger.debug("Search pipeline '%s' already exists.", _HYBRID_PIPELINE_ID)
            return
        except Exception:
            pass  # pipeline not found — create it

        # Attempt 1: score-ranker-processor (OpenSearch 2.11+ / 3.x RRF)
        rrf_body = {
            "description": "RRF hybrid pipeline for LegalRAG",
            "phase_results_processors": [
                {
                    "score-ranker-processor": {
                        "combination": {"technique": "rrf"},
                    }
                }
            ],
        }
        try:
            self._client.transport.perform_request(
                "PUT",
                f"/_search/pipeline/{_HYBRID_PIPELINE_ID}",
                body=rrf_body,
            )
            logger.info(
                "Created search pipeline '%s' (score-ranker-processor/RRF).",
                _HYBRID_PIPELINE_ID,
            )
            return
        except Exception as exc:
            logger.debug("score-ranker-processor not available: %s — trying normalization-processor.", exc)

        # Attempt 2: normalization-processor with min-max + arithmetic_mean (OpenSearch 2.x)
        minmax_body = {
            "description": "Hybrid pipeline for LegalRAG (min-max + arithmetic_mean)",
            "phase_results_processors": [
                {
                    "normalization-processor": {
                        "normalization": {"technique": "min_max"},
                        "combination": {"technique": "arithmetic_mean"},
                    }
                }
            ],
        }
        try:
            self._client.transport.perform_request(
                "PUT",
                f"/_search/pipeline/{_HYBRID_PIPELINE_ID}",
                body=minmax_body,
            )
            logger.info(
                "Created search pipeline '%s' (normalization-processor/min-max).",
                _HYBRID_PIPELINE_ID,
            )
        except Exception as exc:
            logger.warning(
                "Could not create search pipeline '%s': %s. "
                "Hybrid search will fall back to manual RRF.",
                _HYBRID_PIPELINE_ID,
                exc,
            )

    def _build_mapping(self) -> dict[str, Any]:
        return {
            "settings": {
                "index": {
                    "knn": True,
                    # ef_search controls recall at query time; 512 is a good balance
                    # for legal text (can be tuned per-query via the knn query params)
                    "knn.algo_param.ef_search": 512,
                },
                "analysis": {
                    "analyzer": {
                        "legal_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "stop"],
                        }
                    }
                },
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "parent_chunk_id": {"type": "keyword"},
                    "is_parent": {"type": "boolean"},
                    "text": {
                        "type": "text",
                        "analyzer": "legal_analyzer",
                    },
                    "char_start": {"type": "integer"},
                    "char_end": {"type": "integer"},
                    # Metadata fields (filterable)
                    "source_path": {"type": "keyword"},
                    "court": {"type": "keyword"},
                    "citation": {"type": "keyword"},
                    "decision_date": {"type": "date", "format": "yyyy-MM-dd"},
                    "court_abbrev": {"type": "keyword"},
                    "jurisdiction": {"type": "keyword"},
                    "doc_type": {"type": "keyword"},
                    "year": {"type": "integer"},
                    "case_name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                    "url": {"type": "keyword", "index": False},
                    "source_url": {"type": "keyword", "index": False},
                    "alt_citation": {"type": "keyword"},
                    "document_date": {"type": "date", "format": "yyyy-MM-dd"},
                    "text_as_of": {"type": "date", "format": "yyyy-MM-dd"},
                    "status": {"type": "keyword"},
                    "license": {"type": "keyword"},
                    "dataset": {"type": "keyword"},
                    "language": {"type": "keyword"},
                    # Statute sections: labels are searchable, the offsets are only stored
                    "section_labels": {"type": "keyword"},
                    "sections": {"type": "object", "enabled": False},
                    "part_heading": {"type": "keyword"},
                    "section_part": {"type": "keyword"},
                    # Dense vector for ANN search
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self._embedding_dim,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                            "parameters": {"ef_construction": 128, "m": 16},
                        },
                    },
                }
            },
        }

    # ── Write operations ──────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def bulk(self, actions: list[dict[str, Any]]) -> None:
        success, errors = helpers.bulk(self._client, actions, raise_on_error=False)
        if errors:
            logger.warning("Bulk index errors (%d): %s", len(errors), errors[:3])
        logger.debug("Bulk indexed %d docs.", success)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
        )

    # ── Read operations ───────────────────────────────────────────────────────

    def knn_search(
        self,
        vector: list[float],
        k: int = 20,
        filters: dict[str, Any] | None = None,
        ef_search: int | None = None,
    ) -> list[dict[str, Any]]:
        """Approximate nearest-neighbour search over child chunks (is_parent=false).

        Uses OpenSearch's native knn query backed by the Lucene HNSW engine.
        ``ef_search`` overrides the index-level default for this request only.
        """
        filter_clauses: list[dict] = [{"term": {"is_parent": False}}, *_filter_clauses(filters)]

        knn_clause: dict[str, Any] = {
            "vector": vector,
            "k": k,
            "filter": {"bool": {"must": filter_clauses}},
        }
        if ef_search is not None:
            knn_clause["method_parameters"] = {"ef": ef_search}

        query: dict[str, Any] = {
            "size": k,
            "query": {"knn": {"embedding": knn_clause}},
            "_source": _NO_VECTORS,
        }
        resp = self._client.search(index=self.index_name, body=query)
        return resp["hits"]["hits"]

    def bm25_search(
        self,
        query_text: str,
        k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """BM25 full-text search over child chunks using OpenSearch's native match query."""
        must: list[dict] = [
            {"match": {"text": {"query": query_text}}},
            {"term": {"is_parent": False}},
        ]
        filter_clauses = _filter_clauses(filters)
        query: dict[str, Any] = {
            "size": k,
            "query": {
                "bool": {
                    "must": must,
                    "filter": filter_clauses,
                }
            },
            "_source": _NO_VECTORS,
        }
        resp = self._client.search(index=self.index_name, body=query)
        return resp["hits"]["hits"]

    def hybrid_search(
        self,
        vector: list[float],
        query_text: str,
        k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid search using OpenSearch's native hybrid query + RRF normalization pipeline.

        Sends a single request with both a knn sub-query and a BM25 match sub-query.
        The ``legalrag_hybrid_pipeline`` search pipeline combines the two ranked lists
        using Reciprocal Rank Fusion before returning results.

        Falls back to manual RRF if the pipeline is unavailable.
        """
        filter_clauses: list[dict] = [{"term": {"is_parent": False}}, *_filter_clauses(filters)]
        bool_filter = {"bool": {"must": filter_clauses}}

        query: dict[str, Any] = {
            "size": k,
            "_source": _NO_VECTORS,
            "query": {
                "hybrid": {
                    "queries": [
                        # Sub-query 1: ANN vector search
                        {
                            "knn": {
                                "embedding": {
                                    "vector": vector,
                                    "k": k,
                                    "filter": bool_filter,
                                }
                            }
                        },
                        # Sub-query 2: BM25 lexical search
                        {
                            "bool": {
                                "must": [{"match": {"text": {"query": query_text}}}],
                                "filter": filter_clauses,
                            }
                        },
                    ]
                }
            },
        }

        try:
            resp = self._client.search(
                index=self.index_name,
                body=query,
                params={"search_pipeline": _HYBRID_PIPELINE_ID},
            )
            return resp["hits"]["hits"]
        except Exception as exc:
            logger.warning(
                "Native hybrid search failed (%s); falling back to manual RRF.", exc
            )
            semantic_hits = self.knn_search(vector, k=k, filters=filters)
            lexical_hits = self.bm25_search(query_text, k=k, filters=filters)
            return _reciprocal_rank_fusion(semantic_hits, lexical_hits, k=k)

    def get_child_chunks_by_citation(self, citation: str) -> list[dict]:
        """Return all child chunks (is_parent=false) for a corpus-relative file path.

        Returns a list of _source dicts (chunk_id, char_start, char_end, text).
        """
        resp = self._client.search(
            index=self.index_name,
            body={
                "query": {
                    "bool": {
                        "must": [
                            {"term": {"citation": citation}},
                            {"term": {"is_parent": False}},
                        ]
                    }
                },
                "_source": ["chunk_id", "char_start", "char_end", "text"],
                "size": 10_000,
            },
        )
        return [h["_source"] for h in resp["hits"]["hits"]]

    def mget_by_chunk_ids(self, chunk_ids: list[str]) -> dict[str, dict]:
        """Fetch multiple chunks by chunk_id in one round trip.

        Returns a dict mapping chunk_id → _source for every id that was found.
        Missing ids are silently omitted.
        """
        if not chunk_ids:
            return {}
        resp = self._client.mget(
            index=self.index_name,
            body={"ids": chunk_ids},
            _source=True,
        )
        return {
            doc["_id"]: doc["_source"]
            for doc in resp["docs"]
            if doc.get("found")
        }

    def mget(self, index: str, ids: list[str], includes: list[str] | None = None) -> dict[str, dict]:
        """Fetch documents by ``_id`` from any *index* in one round trip.

        Returns ``{_id: _source}`` for the ids found (missing ids are omitted);
        ``includes`` limits the returned ``_source`` fields.
        """
        if not ids:
            return {}
        resp = self._client.mget(
            index=index,
            body={"ids": ids},
            _source_includes=includes or True,
        )
        return {doc["_id"]: doc["_source"] for doc in resp["docs"] if doc.get("found")}

    def count_by(self, index: str, field: str) -> dict[str, int]:
        """``{value: documents}`` of a keyword *field* in any *index*."""
        resp = self._client.search(index=index, body={"size": 0, "aggs": {"by": {"terms": {"field": field, "size": 100}}}})
        return {b["key"]: b["doc_count"] for b in resp["aggregations"]["by"]["buckets"]}

    def index_exists(self) -> bool:
        return bool(self._client.indices.exists(index=self.index_name))

    def get_chunks_by_doc_id(self, doc_id: str, *, parents: bool) -> list[dict]:
        """Return all parent (or child) chunk _sources for *doc_id*, ordered by char_start."""
        resp = self._client.search(
            index=self.index_name,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"doc_id": doc_id}},
                            {"term": {"is_parent": parents}},
                        ]
                    }
                },
                "_source": {"excludes": ["embedding"]},
                "sort": [{"char_start": "asc"}],
                "size": 10_000,
            },
        )
        return [h["_source"] for h in resp["hits"]["hits"]]

    def get_chunk_vectors(self, doc_ids: list[str]) -> list[dict]:
        """Child chunks of *doc_ids* with their stored vectors, ordered by document then char_start.

        Each item: doc_id, chunk_id, char_start, char_end, text, embedding.
        """
        if not doc_ids:
            return []
        resp = self._client.search(
            index=self.index_name,
            body={
                "query": {"bool": {"filter": [
                    {"terms": {"doc_id": list(doc_ids)}},
                    {"term": {"is_parent": False}},
                ]}},
                "_source": ["doc_id", "chunk_id", "char_start", "char_end", "text", "embedding"],
                "sort": [{"doc_id": "asc"}, {"char_start": "asc"}],
                "size": 10_000,
            },
        )
        return [h["_source"] for h in resp["hits"]["hits"]]

    def iter_vectors(self, fields: list[str], batch: int = 1000, filters: dict[str, Any] | None = None):
        """Yield the _source (*fields* + embedding) of every child chunk (offline scripts only).

        Pages with ``search_after`` on chunk_id, not a scroll: on OpenSearch 3.4 with the k-NN
        derived source, a scroll that reads vectors left the shard unable to return vectors
        afterwards (``already_closed_exception``) until the index was closed and reopened.
        """
        after = None
        while True:
            query = {"bool": {"filter": [{"term": {"is_parent": False}}, *_filter_clauses(filters)]}}
            body = {"query": query, "_source": [*fields, "embedding"],
                    "size": batch, "sort": [{"chunk_id": "asc"}]}
            if after is not None:
                body["search_after"] = after
            hits = self._client.search(index=self.index_name, body=body)["hits"]["hits"]
            if not hits:
                return
            for h in hits:
                yield h["_source"]
            after = hits[-1]["sort"]

    def iter_chunk_ids(self, batch: int = 10_000):
        """Yield the ``_id`` of every chunk, paged with ``search_after`` (no vectors, no scroll)."""
        body: dict[str, Any] = {"query": {"match_all": {}}, "_source": False, "size": batch, "sort": [{"chunk_id": "asc"}]}
        while hits := self._client.search(index=self.index_name, body=body)["hits"]["hits"]:
            for h in hits:
                yield h["_id"]
            body["search_after"] = hits[-1]["sort"]

    def refresh(self) -> None:
        self._client.indices.refresh(index=self.index_name, request_timeout=600)

    def set_refresh_interval(self, value: str | None) -> None:
        """``"-1"`` turns refreshing off for a bulk load; None restores the default."""
        self._client.indices.put_settings(index=self.index_name, body={"index": {"refresh_interval": value}})

    def document_fields(self, fields: list[str], limit: int = 5000) -> dict[str, dict[str, Any]]:
        """``{doc_id: {field: value}}`` read from one passage of every document."""
        body = {"query": {"match_all": {}}, "collapse": {"field": "doc_id"}, "_source": ["doc_id", *fields], "size": limit}
        hits = self._client.search(index=self.index_name, body=body)["hits"]["hits"]
        return {h["_source"]["doc_id"]: {f: h["_source"].get(f) for f in fields} for h in hits}

    def update_document_fields(self, doc_id: str, values: dict[str, Any], batch: int = 500) -> int:
        """Set metadata *values* on every passage of a document, keeping text and vectors; returns the count.

        Reads the passages page by page and writes them back whole.  Not an update by query: that
        scrolls, which breaks the shard on OpenSearch 3.4 (see :meth:`iter_vectors`).
        """
        body = {"query": {"term": {"doc_id": doc_id}}, "size": batch, "sort": [{"chunk_id": "asc"}]}
        hits: list[dict] = []
        while page := self._client.search(index=self.index_name, body=body)["hits"]["hits"]:
            hits += page
            body["search_after"] = page[-1]["sort"]
        lost = [h["_id"] for h in hits if not h["_source"].get("is_parent") and not h["_source"].get("embedding")]
        if lost:
            raise RuntimeError(f"{doc_id}: {len(lost)} passages came back without a vector; nothing written")
        ok, _ = helpers.bulk(self._client, ({"_index": self.index_name, "_id": h["_id"], "_source": {**h["_source"], **values}}
                                            for h in hits), refresh=True)
        return ok

# ── Helpers ───────────────────────────────────────────────────────────────────


def _filter_clauses(filters: dict[str, Any] | None) -> list[dict]:
    """Exact-match filters: scalar → ``term``, list → ``terms`` (match any)."""
    if not filters:
        return []
    return [
        {"terms" if isinstance(val, list) else "term": {field: val}}
        for field, val in filters.items()
        if val is not None
    ]


# ── Fallback utility ──────────────────────────────────────────────────────────


def _reciprocal_rank_fusion(
    list_a: list[dict], list_b: list[dict], k: int = 60
) -> list[dict]:
    """Manual RRF fallback used only when the native hybrid pipeline is unavailable.

    Each document gets score = Σ 1/(rank + k) across all lists; k=60 is standard.
    """
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for rank, hit in enumerate(list_a, start=1):
        doc_id = hit["_id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k)
        docs[doc_id] = hit

    for rank, hit in enumerate(list_b, start=1):
        doc_id = hit["_id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k)
        docs.setdefault(doc_id, hit)

    sorted_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    merged = []
    for doc_id in sorted_ids[:k]:
        hit = docs[doc_id]
        hit["_rrf_score"] = scores[doc_id]
        merged.append(hit)
    return merged
