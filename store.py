"""Storage ibrido SQLite (FTS5 BM25 + Vettori Coseno + RRF) per Metodo Giuridico Semantic & RAG."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from array import array
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from config import SETTINGS

ITALIAN_STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "della",
    "dello", "dei", "degli", "delle", "a", "al", "alla", "allo", "ai", "agli",
    "alle", "da", "dal", "dalla", "dallo", "dai", "dagli", "dalle", "in", "nel",
    "nella", "nello", "nei", "nelle", "su", "sul", "sulla", "sullo", "sui", "sugli",
    "sulle", "per", "con", "tra", "fra", "e", "ed", "o", "od", "che", "chi", "cui",
    "non", "piu", "più", "come", "quando", "dove", "quale", "quali", "quanto",
    "quanta", "quanti", "quante", "cosa", "sono", "essere", "stato", "stata",
    "anche", "solo", "puo", "può", "deve", "nel", "caso", "casi", "se", "si",
    "ma", "oppure", "ovvero", "the", "of", "and", "or", "in", "to", "for", "is",
    "are", "under", "with", "on", "by", "from", "that", "this", "what", "when",
}

LEGAL_SYNONYMS: dict[str, list[str]] = {
    "buca": ["custodia", "2051", "insidia", "stradale", "dissesto"],
    "stradale": ["custodia", "2051", "insidia", "manutenzione"],
    "custodia": ["2051", "fortuito", "custode", "1227"],
    "2051": ["custodia", "fortuito", "insidia", "danneggiato"],
    "soccorso": ["istruttorio", "101", "offerta", "risultato"],
    "contraddittorio": ["6-bis", "212", "resistenza", "statuto", "contribuente"],
    "autotutela": ["21-nonies", "annullamento", "ufficio", "affidamento"],
    "repechage": ["ricollocazione", "licenziamento", "oggettivo", "reintegrazione"],
    "repêchage": ["repechage", "ricollocazione", "licenziamento", "oggettivo"],
    "fideiussione": ["omnibus", "abi", "1957", "decadenza", "antitrust"],
    "cartiera": ["inesistenti", "iva", "detrazione", "soggettivamente"],
    "interrogatorio": ["preventivo", "291", "cautelare", "riesame"],
    "accesso": ["difensivo", "documentale", "241", "riservatezza"],
    "subappalto": ["119", "cascata", "appalti"],
    "revisione": ["prezzi", "60", "equilibrio", "appalti"],
    "risoluzione": ["1456", "clausola", "espressa", "inadempimento"],
    "patto": ["non", "concorrenza", "2125", "corrispettivo"],
    "notifica": ["pec", "ipa", "reginde", "53/1994"],
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9àèéìòùÀÈÉÌÒÙçÇ]+(?:-[a-zA-Z0-9àèéìòùÀÈÉÌÒÙ]+)*")


def normalize_text(text: str) -> str:
    s = (text or "").lower()
    repl = (
        ("à", "a"), ("è", "e"), ("é", "e"), ("ì", "i"), ("ò", "o"), ("ù", "u"),
        ("ê", "e"), ("ç", "c"), ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
    )
    for a, b in repl:
        s = s.replace(a, b)
    return s


def extract_content_tokens(text: str, expand_synonyms: bool = False) -> list[str]:
    norm = normalize_text(text)
    raw = _TOKEN_RE.findall(norm)
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if len(tok) < 2 or tok in ITALIAN_STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
        if expand_synonyms and tok in LEGAL_SYNONYMS:
            for syn in LEGAL_SYNONYMS[tok]:
                s_norm = normalize_text(syn)
                if s_norm not in seen:
                    seen.add(s_norm)
                    out.append(s_norm)
    return out


def stem_italian(tok: str) -> str:
    if len(tok) <= 4 or tok.isdigit():
        return tok
    for suf in ("zione", "zioni", "mento", "menti", "abile", "ibili", "mente", "tivo", "tiva", "tivi", "tive"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    if tok[-1] in "aeiou" and len(tok) >= 5:
        return tok[:-1]
    return tok


class HashingLegalEmbedder:
    """Embedding leggero deterministico 384-dim (word + stem + char 4-grams + legal synonyms)."""

    dim: int = 384
    name: str = "hash_tfidf_384"

    def embed_one(self, text: str, is_query: bool = False) -> list[float]:
        vec = [0.0] * self.dim
        tokens = extract_content_tokens(text, expand_synonyms=is_query)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            st = stem_italian(tok)
            if st != tok:
                features.append((f"s:{st}", 1.5))
            if len(tok) >= 4 and not tok.isdigit():
                padded = f"^{tok}$"
                for i in range(len(padded) - 3):
                    features.append((f"c:{padded[i:i+4]}", 0.45))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.8))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h_val = int.from_bytes(digest[:4], "little")
            idx = h_val % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [x * inv for x in vec]
        return vec

    def embed_batch(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        return [self.embed_one(t, is_query=is_query) for t in texts]


class FastEmbedWrapper:
    """Wrapper per fastembed ONNX multilingua su CPU (intfloat/multilingual-e5-small)."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding  # type: ignore

        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"
        sample = next(iter(self._model.embed(["passage: test"])))
        self.dim = len(sample)

    def embed_one(self, text: str, is_query: bool = False) -> list[float]:
        prefix = "query: " if is_query else "passage: "
        vec = next(iter(self._model.embed([prefix + (text or "")[:1800]])))
        return [float(x) for x in vec]

    def embed_batch(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        prefix = "query: " if is_query else "passage: "
        prefixed = [prefix + (t or "")[:1800] for t in texts]
        return [[float(x) for x in v] for v in self._model.embed(prefixed)]


def create_embedder(backend: str | None = None, model_name: str | None = None) -> Any:
    choice = (backend or SETTINGS.embed_backend or "auto").lower()
    m_name = model_name or SETTINGS.embed_model
    if choice in ("auto", "fastembed"):
        try:
            return FastEmbedWrapper(m_name)
        except Exception:
            if choice == "fastembed":
                raise
    return HashingLegalEmbedder()


def pack_vector(vec: list[float]) -> bytes:
    arr = array("f", vec)
    return arr.tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


class HybridCorpusStore:
    """Indice ibrido SQLite FTS5 (BM25) + Vettori in RAM (Cosine) con fusione RRF."""

    def __init__(self, db_path: Path | str | None = None, embedder: Any | None = None) -> None:
        self.db_path = Path(db_path or SETTINGS.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or create_embedder()
        self._init_db()
        self._vec_ids: list[str] = []
        self._vec_matrix: Any = None
        self._vec_list: list[list[float]] = []
        self.reload_vectors()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    lang TEXT NOT NULL DEFAULT 'it',
                    area TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    pinpoint TEXT NOT NULL DEFAULT '',
                    ecli TEXT NOT NULL DEFAULT '',
                    norm_key TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL,
                    text TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(source_type);
                CREATE INDEX IF NOT EXISTS idx_chunks_lang ON chunks(lang);
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_norm ON chunks(norm_key);
                CREATE INDEX IF NOT EXISTS idx_chunks_ecli ON chunks(ecli);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    text,
                    pinpoint,
                    ecli,
                    norm_key,
                    tokenize = 'unicode61 remove_diacritics 2'
                );

                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id TEXT PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM chunks;
                DELETE FROM chunks_fts;
                DELETE FROM chunk_vectors;
                """
            )
        self._vec_ids = []
        self._vec_matrix = None
        self._vec_list = []

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sync_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def upsert_chunks(self, chunks: list[dict[str, Any]], batch_size: int = 128) -> int:
        if not chunks:
            return 0
        total = 0
        with self._connect() as conn:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                embed_inputs = [
                    f"{c['title']} {c.get('pinpoint', '')} {c.get('norm_key', '')} {c.get('ecli', '')} {c['text']}"
                    for c in batch
                ]
                vectors = self.embedder.embed_batch(embed_inputs, is_query=False)
                for c, vec in zip(batch, vectors):
                    cid = str(c["chunk_id"])
                    conn.execute(
                        """
                        INSERT INTO chunks(
                            chunk_id, source_id, source_type, lang, area, title, url,
                            pinpoint, ecli, norm_key, sha256, text, meta_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(chunk_id) DO UPDATE SET
                            source_id=excluded.source_id,
                            source_type=excluded.source_type,
                            lang=excluded.lang,
                            area=excluded.area,
                            title=excluded.title,
                            url=excluded.url,
                            pinpoint=excluded.pinpoint,
                            ecli=excluded.ecli,
                            norm_key=excluded.norm_key,
                            sha256=excluded.sha256,
                            text=excluded.text,
                            meta_json=excluded.meta_json,
                            updated_at=excluded.updated_at
                        """,
                        (
                            cid,
                            str(c["source_id"]),
                            str(c["source_type"]),
                            str(c.get("lang", "it")),
                            str(c.get("area", "")),
                            str(c["title"]),
                            str(c["url"]),
                            str(c.get("pinpoint", "")),
                            str(c.get("ecli", "")),
                            str(c.get("norm_key", "")),
                            str(c["sha256"]),
                            str(c["text"]),
                            json.dumps(c.get("meta", {}), ensure_ascii=False),
                            str(c.get("updated_at", "")),
                        ),
                    )
                    conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                    conn.execute(
                        "INSERT INTO chunks_fts(chunk_id, title, text, pinpoint, ecli, norm_key) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            cid,
                            str(c["title"]),
                            str(c["text"]),
                            str(c.get("pinpoint", "")),
                            str(c.get("ecli", "")),
                            str(c.get("norm_key", "")),
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO chunk_vectors(chunk_id, dim, vec) VALUES (?, ?, ?)
                        ON CONFLICT(chunk_id) DO UPDATE SET dim=excluded.dim, vec=excluded.vec
                        """,
                        (cid, len(vec), pack_vector(vec)),
                    )
                    total += 1
        self.set_meta("embed_backend", self.embedder.name)
        return total

    def reload_vectors(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT chunk_id, dim, vec FROM chunk_vectors").fetchall()
        self._vec_ids = []
        vecs: list[list[float]] = []
        expected_dim = self.embedder.dim
        for r in rows:
            if int(r["dim"]) != expected_dim:
                continue
            self._vec_ids.append(str(r["chunk_id"]))
            vecs.append(unpack_vector(r["vec"]))
        if np is not None and vecs:
            self._vec_matrix = np.asarray(vecs, dtype=np.float32)
            # Libera la lista Python per ridurre l'uso RAM da ~650 MB a ~80 MB (essenziale su Render 512 MB)
            self._vec_list = []
        else:
            self._vec_matrix = None
            self._vec_list = vecs

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            by_type = {
                str(r["source_type"]): int(r["cnt"])
                for r in conn.execute("SELECT source_type, COUNT(*) AS cnt FROM chunks GROUP BY source_type")
            }
            total = sum(by_type.values())
        return {
            "total_chunks": total,
            "by_type": by_type,
            "vectors_loaded": len(self._vec_ids),
            "embed_backend": self.get_meta("embed_backend", self.embedder.name),
            "last_sync_at": self.get_meta("last_sync_at", ""),
        }

    def get_chunks_by_source(self, source_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE source_id = ? ORDER BY chunk_id", (source_id,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _row_to_dict(self, r: sqlite3.Row) -> dict[str, Any]:
        meta = {}
        try:
            meta = json.loads(r["meta_json"] or "{}")
        except Exception:
            meta = {}
        return {
            "chunk_id": str(r["chunk_id"]),
            "source_id": str(r["source_id"]),
            "source_type": str(r["source_type"]),
            "lang": str(r["lang"]),
            "area": str(r["area"]),
            "title": str(r["title"]),
            "url": str(r["url"]),
            "pinpoint": str(r["pinpoint"]),
            "ecli": str(r["ecli"]),
            "norm_key": str(r["norm_key"]),
            "sha256": str(r["sha256"]),
            "text": str(r["text"]),
            "meta": meta,
            "updated_at": str(r["updated_at"]),
        }

    def _bm25_search(self, query: str, limit: int = 40) -> list[tuple[str, float]]:
        tokens = extract_content_tokens(query, expand_synonyms=True)[:12]
        if not tokens:
            return []
        safe_terms = [f'"{t.replace(chr(34), "")}"' for t in tokens if len(t) >= 2]
        if not safe_terms:
            return []
        fts_expr = " OR ".join(safe_terms)
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts, 2.0, 1.0, 1.5, 3.0, 3.0) AS score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            return [(str(r["chunk_id"]), float(r["score"])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def _vector_search(self, query: str, limit: int = 40) -> list[tuple[str, float]]:
        if not self._vec_ids:
            return []
        q_vec = self.embedder.embed_one(query, is_query=True)
        if np is not None and self._vec_matrix is not None:
            q_arr = np.asarray(q_vec, dtype=np.float32)
            sims = self._vec_matrix @ q_arr
            k = min(limit, len(sims))
            if k <= 0:
                return []
            top_idx = np.argpartition(-sims, k - 1)[:k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            return [(self._vec_ids[int(i)], float(sims[int(i)])) for i in top_idx if float(sims[int(i)]) > 0.0]

        scored: list[tuple[str, float]] = []
        for cid, v in zip(self._vec_ids, self._vec_list):
            dot = sum(a * b for a, b in zip(q_vec, v))
            if dot > 0.0:
                scored.append((cid, dot))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def search_hybrid(
        self,
        query: str,
        top_k: int = 8,
        types: list[str] | None = None,
        lang: str | None = None,
        area: str | None = None,
    ) -> list[dict[str, Any]]:
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        bm25_hits = self._bm25_search(clean_q, limit=50)
        vec_hits = self._vector_search(clean_q, limit=50)

        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}
        bm25_rank: dict[str, int] = {}
        vec_sim_map: dict[str, float] = {}

        for rank, (cid, _raw_bm25) in enumerate(bm25_hits, start=1):
            bm25_rank[cid] = rank
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (cid, sim) in enumerate(vec_hits, start=1):
            vec_sim_map[cid] = sim
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        if not rrf_scores:
            return []

        candidate_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:80]
        placeholders = ",".join("?" for _ in candidate_ids)
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", candidate_ids).fetchall()
        row_map = {str(r["chunk_id"]): self._row_to_dict(r) for r in rows}

        q_tokens = extract_content_tokens(clean_q, expand_synonyms=False)
        q_stems = {stem_italian(t) for t in q_tokens}
        q_expanded = extract_content_tokens(clean_q, expand_synonyms=True)
        q_exp_stems = {stem_italian(t) for t in q_expanded}
        max_rrf = 2.0 / (rrf_k + 1.0)

        allowed_types = {t.strip().lower() for t in (types or []) if t.strip()}
        results: list[dict[str, Any]] = []

        for cid in candidate_ids:
            item = row_map.get(cid)
            if not item:
                continue
            if allowed_types and item["source_type"] not in allowed_types:
                continue
            if lang and item["lang"] != lang:
                continue
            if area and item["area"] and item["area"] != area:
                continue

            hay_tokens = extract_content_tokens(
                f"{item['title']} {item['pinpoint']} {item['norm_key']} {item['ecli']} {item['text']}",
                expand_synonyms=False,
            )
            hay_stems = {stem_italian(t) for t in hay_tokens}
            direct_overlap = (
                len(q_stems & hay_stems) / max(1, len(q_stems)) if q_stems else 0.0
            )
            expanded_overlap = (
                len(q_exp_stems & hay_stems) / max(1, len(q_stems)) if q_stems else 0.0
            )
            lexical_overlap = min(1.0, max(direct_overlap, expanded_overlap * 0.85))
            vec_sim = max(0.0, min(1.0, vec_sim_map.get(cid, 0.0)))
            rrf_norm = min(1.0, rrf_scores[cid] / max_rrf)

            # Punteggio ibrido calibrato (0..1) per ranking e Groundedness Gate
            hybrid_score = round(0.45 * vec_sim + 0.35 * lexical_overlap + 0.20 * rrf_norm, 4)

            item_out = dict(item)
            item_out["scores"] = {
                "hybrid": hybrid_score,
                "vector": round(vec_sim, 4),
                "lexical_overlap": round(lexical_overlap, 4),
                "bm25_rank": bm25_rank.get(cid),
                "rrf": round(rrf_scores[cid], 6),
            }
            results.append(item_out)

        results.sort(key=lambda x: (x["scores"]["hybrid"], x["scores"]["rrf"]), reverse=True)
        return results[: max(1, min(30, top_k))]
