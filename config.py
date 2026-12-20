"""Configurazione centrale per il micro-servizio Metodo Giuridico Semantic & RAG (Settore 10)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    wp_base_url: str = field(
        default_factory=lambda: os.getenv("MG_WP_BASE_URL", "https://www.metodogiuridico.it").rstrip("/")
    )
    ingest_api_key: str = field(default_factory=lambda: os.getenv("MG_INGEST_API_KEY", "").strip())
    public_api_key: str = field(default_factory=lambda: os.getenv("MG_PUBLIC_API_KEY", "").strip())
    db_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MG_DB_PATH", str(Path(__file__).resolve().parent / "data" / "mg_corpus.sqlite3"))
        )
    )
    # Backend embedding: "auto" (usa fastembed se disponibile, altrimenti hashing-tfidf leggero),
    # "fastembed" oppure "hash_tfidf"
    embed_backend: str = field(default_factory=lambda: os.getenv("MG_EMBED_BACKEND", "auto").strip().lower())
    embed_model: str = field(
        default_factory=lambda: os.getenv("MG_EMBED_MODEL", "intfloat/multilingual-e5-small").strip()
    )
    # Soglie di confidenza per astensione esplicita (corpus chiuso anti-allucinazione)
    rag_min_hybrid_score: float = field(default_factory=lambda: float(os.getenv("MG_RAG_MIN_HYBRID_SCORE", "0.24")))
    rag_min_lexical_overlap: float = field(
        default_factory=lambda: float(os.getenv("MG_RAG_MIN_LEXICAL_OVERLAP", "0.22"))
    )
    # LLM UE opzionale ("none" = 100% estrattivo deterministico; "mistral" | "gemini")
    llm_provider: str = field(default_factory=lambda: os.getenv("MG_RAG_LLM_PROVIDER", "none").strip().lower())
    llm_api_key: str = field(default_factory=lambda: os.getenv("MG_RAG_LLM_API_KEY", "").strip())
    llm_model: str = field(default_factory=lambda: os.getenv("MG_RAG_LLM_MODEL", "").strip())
    cors_origins: list[str] = field(
        default_factory=lambda: _env_list(
            "MG_CORS_ORIGINS",
            "https://www.metodogiuridico.it,https://metodogiuridico.it,http://localhost:3000,http://127.0.0.1:8000",
        )
    )
    rate_limit_per_min: int = field(default_factory=lambda: int(os.getenv("MG_RATE_LIMIT_PER_MIN", "60")))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "7860")))


SETTINGS = Settings()
