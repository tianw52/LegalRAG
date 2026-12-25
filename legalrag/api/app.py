"""FastAPI backend for the exploration UI (web/).

Run (from repo root, OpenSearch up, index ingested):

    conda activate legalrag
    uvicorn legalrag.api.app:app --reload --port 8000

Endpoints
---------
GET  /api/health                  index + doc count
GET  /api/options                 profile onboarding options (explore_policy.yaml)
POST /api/login                   {display_name} → profile (DEV-ONLY: name-only login)
GET  /api/profile/{user_id}
PUT  /api/profile/{user_id}       onboarding answers
GET  /api/examples                benchmark questions for a location (?province=BC; explore_examples.yaml)
GET  /api/demos/{query_id}        precomputed exploration of an example question (scripts/build_demos.py)
POST /api/explore                 NDJSON stream of exploration events (see explore/engine.py)
POST /api/chat                    NDJSON stream: chat-panel actions + answer checked against the exploration's sources
GET  /api/document/{doc_id}       full text + metadata for the document reader
GET  /api/traces                  recent exploration traces (newest first)
GET  /api/traces/{trace_id}       full trace: step timings, retrieval, rerank, LLM calls (live, logs or demos)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from legalrag.api.errors import user_error
from legalrag.core.config import settings
from legalrag.explore import chat, demos
from legalrag.explore.engine import ExplorationEngine
from legalrag.explore.profile import ProfileStore, ProfileUpdate, UserProfile, Where, profile_options
from legalrag.utils.logging import configure_logging

logger = logging.getLogger(__name__)

# Server log (stdout + this file).  Per-exploration detail goes to logs/explore_traces/.
API_LOG = Path("logs/explore_api.log")
_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging(level="INFO", log_file=API_LOG)
    _state["engine"] = ExplorationEngine()
    _state["profiles"] = ProfileStore(settings.explore.profiles_dir)
    yield
    _state.clear()


_NO_BUFFER = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


app = FastAPI(title="LegalRAG Explore API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.explore.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _engine() -> ExplorationEngine:
    return _state["engine"]


def _profiles() -> ProfileStore:
    return _state["profiles"]


class LoginRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


class ExploreRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    user_id: str | None = None
    scope: Literal["profile", "all"] = "profile"
    where: Where | None = None  # chosen on the Home page; replaces scope and the profile's province


def _profile_out(p: UserProfile) -> dict:
    return {**p.model_dump(), "onboarded": p.onboarded}


@app.get("/api/health")
def health() -> dict:
    client = _engine().os_client
    count = client._client.count(index=client.index_name)["count"]
    return {"status": "ok", "index": client.index_name, "chunks": count}


@app.get("/api/options")
def options() -> dict:
    """Onboarding choices, and how many documents the collection has per jurisdiction."""
    return {**profile_options(), "documents": _engine().document_counts()}


@app.post("/api/login")
def login(req: LoginRequest) -> dict:
    try:
        return _profile_out(_profiles().login(req.display_name))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/profile/{user_id}")
def get_profile(user_id: str) -> dict:
    profile = _profiles().get(user_id)
    if profile is None:
        raise HTTPException(404, "profile not found")
    return _profile_out(profile)


@app.put("/api/profile/{user_id}")
def put_profile(user_id: str, update: ProfileUpdate) -> dict:
    try:
        return _profile_out(_profiles().update(user_id, update))
    except KeyError as exc:
        raise HTTPException(404, "profile not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/examples")
def examples(province: str = "") -> list[dict]:
    return demos.examples(province)


@app.get("/api/demos/{query_id}")
def demo(query_id: int) -> dict:
    data = demos.load_demo(query_id)
    if data is None:
        raise HTTPException(404, "no precomputed demo for this question")
    return data


@app.post("/api/explore")
async def explore(req: ExploreRequest) -> StreamingResponse:
    profile = _profiles().get(req.user_id) if req.user_id else None

    async def stream():
        try:
            async for event in _engine().explore(req.question, profile, req.scope, req.where):
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:  # surface failures to the UI instead of a dropped stream
            logger.exception("Exploration failed")
            yield json.dumps(user_error(exc)) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers=_NO_BUFFER)


@app.post("/api/chat")
async def chat_answer(req: chat.ChatRequest) -> StreamingResponse:
    profile = _profiles().get(req.user_id) if req.user_id else None
    if req.where:
        profile = req.where.profile(profile)

    async def stream():
        try:
            async for event in chat.answer(req, profile, _state.get("engine")):
                yield json.dumps(event) + "\n"
        except Exception as exc:
            logger.exception("Chat failed")
            yield json.dumps(user_error(exc)) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers=_NO_BUFFER)


@app.get("/api/traces")
def traces(limit: int = 20) -> list[dict]:
    return _engine().traces.recent(limit)


@app.get("/api/traces/{trace_id}")
def trace(trace_id: str) -> dict:
    data = _engine().traces.get(trace_id) or demos.demo_trace(trace_id)
    if data is None:
        raise HTTPException(404, "trace not found")
    return data


@app.get("/api/document/{doc_id}")
def document(doc_id: str, q: str | None = None) -> dict:
    """The full text; with ``q`` (the question), also how close each part is to it."""
    doc = _engine().document(doc_id, q)
    if doc is None:
        raise HTTPException(404, "document not found")
    return doc


@app.get("/api/document/{doc_id}/similar")
def similar_cases(doc_id: str) -> dict:
    """The closest other documents in the whole collection (needs data/app/case_vectors.npz)."""
    found = _engine().similar_cases(doc_id)
    if found is None:
        raise HTTPException(503, "case vectors not built (scripts/build_case_vectors.py)")
    return {"doc_id": doc_id, "similar": found}


@app.get("/api/corpus_map")
def corpus_map() -> dict:
    found = _engine().corpus_map()
    if found is None:
        raise HTTPException(503, "case vectors not built (scripts/build_case_vectors.py)")
    return found


@app.get("/api/corpus_map/locate")
def corpus_map_locate(q: str) -> dict:
    found = _engine().locate(q)
    if found is None:
        raise HTTPException(503, "case vectors not built (scripts/build_case_vectors.py)")
    return found


class SimilarityRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    chunk_ids: list[str] = Field(max_length=200)


@app.post("/api/passage_similarity")
def passage_similarity(req: SimilarityRequest) -> dict:
    """Cosine of the question against each chunk, for the "Under the hood" comparison."""
    return {"scores": _engine().passage_similarity(req.query, req.chunk_ids)}


_web_dist = os.environ.get("EXPLORE_WEB_DIST")
if _web_dist and Path(_web_dist).is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_web_dist, html=True), name="web")
