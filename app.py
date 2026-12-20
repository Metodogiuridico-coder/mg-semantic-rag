"""
Micro-servizio UE FastAPI per Metodo Giuridico 3.0 — Settore 10:
- GET  /v1/health
- POST /v1/search/hybrid
- POST /v1/rag/extractive
- POST /v1/compare-theses
Zero salvataggio di query o dati privati di causa nei log (GDPR-by-design).
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import SETTINGS
from ingest_corpus import sync_corpus
from rag_engine import compare_theses, run_extractive_rag
from store import HybridCorpusStore

app = FastAPI(
    title="Metodo Giuridico — Semantic Search & Closed-Corpus RAG API",
    version="1.0.0",
    description="Ricerca semantica ibrida (BM25 + Vettoriale), RAG estrattivo anti-allucinazioni su corpus chiuso e Comparatore di Tesi Difensive.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=SETTINGS.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

store = HybridCorpusStore()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_sync_state: dict[str, Any] = {"running": False, "last_error": "", "completed_types": []}


def _background_initial_sync() -> None:
    if _sync_state["running"]:
        return
    _sync_state["running"] = True
    _sync_state["last_error"] = ""
    try:
        # Ordine progressivo: prima Questioni (<1s), poi Articoli, Sentenze e Norme
        for t in ("questions", "posts", "cases", "norms"):
            try:
                sync_corpus(store, wp_base=SETTINGS.wp_base_url, full=False, types=[t], delay_sec=0.25)
                if t not in _sync_state["completed_types"]:
                    _sync_state["completed_types"].append(t)
            except Exception as exc:
                _sync_state["last_error"] = f"{t}: {exc}"
    finally:
        _sync_state["running"] = False


@app.on_event("startup")
def _on_startup() -> None:
    if store.stats()["total_chunks"] == 0:
        th = threading.Thread(target=_background_initial_sync, daemon=True)
        th.start()


def _check_rate_limit(request: Request) -> None:
    limit = SETTINGS.rate_limit_per_min
    if limit <= 0:
        return
    ip = (request.client.host if request.client else "unknown") or "unknown"
    now = time.monotonic()
    bucket = _rate_buckets[ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(status_code=429, detail="Rate limit superato. Riprova tra pochi secondi.")
    bucket.append(now)


def _check_api_key(x_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> None:
    expected = SETTINGS.public_api_key
    if not expected:
        return
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="API key non valida o mancante.")


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    top_k: int = Field(default=8, ge=1, le=24)
    types: list[str] | None = Field(default=None)
    lang: str | None = Field(default="it")
    area: str | None = Field(default=None)


class ExtractiveRagRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=800)
    top_k: int = Field(default=6, ge=1, le=12)
    types: list[str] | None = Field(default=None)
    lang: str | None = Field(default="it")
    area: str | None = Field(default=None)


class CompareThesesRequest(BaseModel):
    query: str = Field(default="", max_length=800)
    question_slug: str = Field(default="", max_length=160)
    lang: str = Field(default="it")


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Metodo Giuridico Semantic & RAG (Settore 10)",
        "status": "ok",
        "endpoints": ["/v1/health", "/v1/search/hybrid", "/v1/rag/extractive", "/v1/compare-theses"],
    }


@app.get("/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "1.0.0",
        "gdpr_zero_query_logging": True,
        "rag_mode": "extractive_deterministic" if SETTINGS.llm_provider == "none" else SETTINGS.llm_provider,
        "sync": _sync_state,
        "corpus": store.stats(),
    }


@app.post("/v1/search/hybrid", dependencies=[Depends(_check_rate_limit), Depends(_check_api_key)])
def api_search_hybrid(body: HybridSearchRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    hits = store.search_hybrid(
        query=body.query,
        top_k=body.top_k,
        types=body.types,
        lang=body.lang,
        area=body.area,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": body.query.strip(),
        "count": len(hits),
        "elapsed_ms": elapsed_ms,
        "results": [
            {
                "chunk_id": h["chunk_id"],
                "source_id": h["source_id"],
                "source_type": h["source_type"],
                "lang": h["lang"],
                "area": h["area"],
                "title": h["title"],
                "url": h["url"],
                "pinpoint": h["pinpoint"],
                "ecli": h["ecli"],
                "norm_key": h["norm_key"],
                "sha256": h["sha256"],
                "text": h["text"][:420],
                "scores": h["scores"],
            }
            for h in hits
        ],
    }


@app.post("/v1/rag/extractive", dependencies=[Depends(_check_rate_limit), Depends(_check_api_key)])
def api_rag_extractive(body: ExtractiveRagRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = run_extractive_rag(
        store=store,
        query=body.query,
        lang=body.lang,
        top_k=body.top_k,
        types=body.types,
        area=body.area,
    )
    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


@app.post("/v1/compare-theses", dependencies=[Depends(_check_rate_limit), Depends(_check_api_key)])
def api_compare_theses(body: CompareThesesRequest) -> dict[str, Any]:
    if not body.query.strip() and not body.question_slug.strip():
        raise HTTPException(status_code=400, detail="Specificare 'query' oppure 'question_slug'.")
    t0 = time.perf_counter()
    res = compare_theses(
        store=store,
        query=body.query,
        question_slug=body.question_slug,
        lang=body.lang,
    )
    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res
