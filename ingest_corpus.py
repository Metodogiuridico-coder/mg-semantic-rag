"""
Sincronizzatore incrementale read-only da WordPress (GET /wp-json/mg/v1/corpus-export)
verso l'indice ibrido locale SQLite (FTS5 BM25 + Vettori) di Metodo Giuridico.

Chunking deterministico con pinpoint esatti e impronta SHA-256:
- posts     -> chunk per sezione/paragrafo §
- norms     -> chunk per singolo comma + Nota Operativa
- cases     -> chunk per principio di diritto, questione e snodi motivazionali
- questions -> chunk per Quesito, Orientamento A, Orientamento B, Punto di Equilibrio
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from bs4 import BeautifulSoup

from config import SETTINGS
from store import HybridCorpusStore


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u00a0", " ")).strip()


def fetch_export_page(
    wp_base: str,
    item_type: str,
    page: int = 1,
    per_page: int = 50,
    since: str = "",
    api_key: str = "",
    max_retries: int = 4,
) -> dict[str, Any]:
    params = {"type": item_type, "page": str(page), "per_page": str(per_page)}
    if since:
        params["since"] = since
    url = f"{wp_base.rstrip('/')}/wp-json/mg/v1/corpus-export?{urllib.parse.urlencode(params)}"
    headers = {
        "User-Agent": "MetodoGiuridico-SemanticIngest/1.0 (+https://www.metodogiuridico.it/)",
        "Accept": "application/json",
    }
    if api_key:
        headers["X-MG-Ingest-Key"] = api_key

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            wait_s = min(30.0, 3.0 * (2**attempt))
            print(f"[{item_type}] page {page} transient error ({exc}); retry {attempt + 1}/{max_retries} in {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def chunk_post(item: dict[str, Any]) -> list[dict[str, Any]]:
    pid = str(item.get("id", ""))
    title = clean_ws(item.get("title", ""))
    url = str(item.get("url", ""))
    area = str(item.get("area", ""))
    updated_at = str(item.get("updated_at", ""))
    html = str(item.get("content_html", ""))
    excerpt = clean_ws(item.get("excerpt", ""))
    doi = str(item.get("doi", ""))

    chunks: list[dict[str, Any]] = []
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    sec_idx = 0
    current_heading = "Sintesi"
    buf: list[str] = []

    def flush(heading: str, idx: int, parts: list[str]) -> None:
        txt = clean_ws(" ".join(parts))
        if len(txt) < 60:
            return
        # Spezza sezioni molto lunghe in blocchi <= 1100 car. preservando il §
        sub_idx = 0
        while txt:
            sub_idx += 1
            if len(txt) <= 1100:
                piece, txt = txt, ""
            else:
                cut = txt.rfind(". ", 600, 1100)
                if cut == -1:
                    cut = txt.rfind(" ", 600, 1100)
                if cut == -1:
                    cut = 1100
                piece, txt = txt[: cut + 1].strip(), txt[cut + 1 :].strip()
            pin = f"§ {idx}.{sub_idx} ({heading[:48]})" if idx > 0 else f"§ Intro.{sub_idx}"
            chunks.append(
                {
                    "chunk_id": f"post:{pid}:s{idx}_{sub_idx}",
                    "source_id": f"post:{pid}",
                    "source_type": "post",
                    "lang": "it",
                    "area": area,
                    "title": title,
                    "url": url,
                    "pinpoint": pin,
                    "ecli": str(item.get("ecli", "")),
                    "norm_key": "",
                    "sha256": sha256_text(piece),
                    "text": piece,
                    "meta": {"doi": doi, "author": item.get("author", ""), "genre": item.get("genre", "")},
                    "updated_at": updated_at,
                }
            )

    for el in soup.find_all(["h2", "h3", "p", "li"]):
        if el.name in ("h2", "h3"):
            flush(current_heading, sec_idx, buf)
            buf = []
            sec_idx += 1
            current_heading = clean_ws(el.get_text(" ")) or f"Sezione {sec_idx}"
        else:
            t = clean_ws(el.get_text(" "))
            if len(t) >= 30:
                buf.append(t)
    flush(current_heading, sec_idx, buf)

    if not chunks and excerpt:
        chunks.append(
            {
                "chunk_id": f"post:{pid}:abstract",
                "source_id": f"post:{pid}",
                "source_type": "post",
                "lang": "it",
                "area": area,
                "title": title,
                "url": url,
                "pinpoint": "Abstract",
                "ecli": str(item.get("ecli", "")),
                "norm_key": "",
                "sha256": sha256_text(excerpt),
                "text": excerpt,
                "meta": {"doi": doi, "author": item.get("author", "")},
                "updated_at": updated_at,
            }
        )
    return chunks


def chunk_norm(item: dict[str, Any]) -> list[dict[str, Any]]:
    nk = str(item.get("norm_key", ""))
    display = clean_ws(item.get("display_it", nk))
    rubrica = clean_ws(item.get("rubrica_it", ""))
    title = f"{display} — {rubrica}" if rubrica else display
    url = str(item.get("url", ""))
    area = str(item.get("macro_branch", ""))
    updated_at = str(item.get("updated_at", ""))
    v_text = str(item.get("verified_text", "") or "").strip()
    summary = clean_ws(item.get("summary_it", ""))
    ratio = clean_ws(item.get("ratio_it", ""))

    chunks: list[dict[str, Any]] = []
    if v_text:
        # Divide per commi (linee vuote o numerazione "1. ", "2. ", ecc.)
        raw_commas = [clean_ws(p) for p in re.split(r"\n{2,}|\r\n\r\n|(?=(?:^|\n)\s*\d+\s*[\.\)]\s+)", v_text) if clean_ws(p)]
        if not raw_commas:
            raw_commas = [clean_ws(v_text)]
        for idx, c_txt in enumerate(raw_commas[:25], start=1):
            if len(c_txt) < 20:
                continue
            pin = f"Co. {idx}"
            chunks.append(
                {
                    "chunk_id": f"norm:{nk}:co{idx}",
                    "source_id": f"norm:{nk}",
                    "source_type": "norm",
                    "lang": "it",
                    "area": area,
                    "title": title,
                    "url": url,
                    "pinpoint": pin,
                    "ecli": "",
                    "norm_key": nk,
                    "sha256": sha256_text(c_txt),
                    "text": c_txt[:1400],
                    "meta": {"act": item.get("act_label_it", ""), "corpus_code": item.get("corpus_code", "")},
                    "updated_at": updated_at,
                }
            )

    comm_text = clean_ws(" ".join(p for p in [summary, ratio] if p))
    if len(comm_text) >= 40:
        chunks.append(
            {
                "chunk_id": f"norm:{nk}:commentary",
                "source_id": f"norm:{nk}",
                "source_type": "norm",
                "lang": "it",
                "area": area,
                "title": title,
                "url": url,
                "pinpoint": "Nota Operativa",
                "ecli": "",
                "norm_key": nk,
                "sha256": sha256_text(comm_text),
                "text": comm_text[:1500],
                "meta": {"act": item.get("act_label_it", ""), "corpus_code": item.get("corpus_code", "")},
                "updated_at": updated_at,
            }
        )
    return chunks


def chunk_case(item: dict[str, Any]) -> list[dict[str, Any]]:
    ck = str(item.get("case_key", ""))
    head = clean_ws(item.get("head_it", ck))
    ecli = clean_ws(item.get("ecli", ""))
    url = str(item.get("url", ""))
    area = str(item.get("macro_branch", ""))
    updated_at = str(item.get("updated_at", ""))
    content_sha = str(item.get("content_sha256", "") or "")

    issue = clean_ws(item.get("issue_it", ""))
    principle = clean_ws(item.get("principle_it", ""))
    outcome = clean_ws(item.get("outcome_it", ""))
    is_apex = bool(item.get("is_apex", False))

    chunks: list[dict[str, Any]] = []
    principles_raw = item.get("principles")
    if isinstance(principles_raw, list) and len(principles_raw) > 0:
        for idx, pr in enumerate(principles_raw[:12], start=1):
            if not isinstance(pr, dict):
                continue
            p_txt = clean_ws(str(pr.get("principle_it", "")))
            p_tit = clean_ws(str(pr.get("title_it", "")))
            p_iss = clean_ws(str(pr.get("issue_it", "")))
            p_ref = clean_ws(str(pr.get("paragrafo_ref", "")))
            p_nks = pr.get("norm_keys") if isinstance(pr.get("norm_keys"), list) else []
            first_nk = str(p_nks[0]) if p_nks else ""
            body = clean_ws(" ".join(x for x in [p_tit, p_txt, p_iss, outcome if idx == 1 else ""] if x))
            if len(body) < 30:
                continue
            pin_parts = [f"Principio {idx}" if len(principles_raw) > 1 else "Principio di diritto"]
            if p_ref:
                pin_parts.append(p_ref)
            if ecli:
                pin_parts.append(ecli)
            chunks.append(
                {
                    "chunk_id": f"case:{ck}:principle" if (idx == 1 and len(principles_raw) == 1) else f"case:{ck}:principle:{idx}",
                    "source_id": f"case:{ck}",
                    "source_type": "case",
                    "lang": "it",
                    "area": area,
                    "title": head,
                    "url": f"{url}#principio-{idx}" if len(principles_raw) > 1 else url,
                    "pinpoint": " · ".join(pin_parts),
                    "ecli": ecli,
                    "norm_key": first_nk,
                    "sha256": content_sha if (idx == 1 and len(content_sha) == 64) else sha256_text(body),
                    "text": body[:1500],
                    "meta": {
                        "is_apex": is_apex,
                        "apex_label": item.get("apex_label", ""),
                        "court_family": item.get("court_family", ""),
                        "case_year": item.get("case_year", 0),
                        "principle_ord": idx,
                        "principle_title": p_tit,
                        "norm_keys": p_nks,
                    },
                    "updated_at": updated_at,
                }
            )
    else:
        core_txt = clean_ws(" ".join(p for p in [principle, issue, outcome] if p))
        if len(core_txt) >= 30:
            chunks.append(
                {
                    "chunk_id": f"case:{ck}:principle",
                    "source_id": f"case:{ck}",
                    "source_type": "case",
                    "lang": "it",
                    "area": area,
                    "title": head,
                    "url": url,
                    "pinpoint": ecli or "Principio di diritto",
                    "ecli": ecli,
                    "norm_key": "",
                    "sha256": content_sha if len(content_sha) == 64 else sha256_text(core_txt),
                    "text": core_txt[:1500],
                    "meta": {
                        "is_apex": is_apex,
                        "apex_label": item.get("apex_label", ""),
                        "court_family": item.get("court_family", ""),
                        "case_year": item.get("case_year", 0),
                    },
                    "updated_at": updated_at,
                }
            )

    ratio_raw = item.get("ratio_json")
    if isinstance(ratio_raw, list):
        for idx, snodo in enumerate(ratio_raw[:8], start=1):
            s_txt = clean_ws(snodo if isinstance(snodo, str) else json.dumps(snodo, ensure_ascii=False))
            if len(s_txt) < 35:
                continue
            chunks.append(
                {
                    "chunk_id": f"case:{ck}:ratio{idx}",
                    "source_id": f"case:{ck}",
                    "source_type": "case",
                    "lang": "it",
                    "area": area,
                    "title": head,
                    "url": url,
                    "pinpoint": f"Snodo motivazionale {idx}" + (f" · {ecli}" if ecli else ""),
                    "ecli": ecli,
                    "norm_key": "",
                    "sha256": sha256_text(s_txt),
                    "text": s_txt[:1200],
                    "meta": {"is_apex": is_apex, "court_family": item.get("court_family", "")},
                    "updated_at": updated_at,
                }
            )
    return chunks


def chunk_question(item: dict[str, Any]) -> list[dict[str, Any]]:
    slug = str(item.get("slug", ""))
    title = clean_ws(item.get("title_it", slug))
    url = str(item.get("url", ""))
    area = str(item.get("area", ""))
    norm_keys = item.get("norm_keys", [])
    first_nk = str(norm_keys[0]) if isinstance(norm_keys, list) and norm_keys else ""

    meta = {
        "slug": slug,
        "norm_it": item.get("norm_it", ""),
        "norm_en": item.get("norm_en", ""),
        "norm_keys": norm_keys,
        "quesito_it": item.get("quesito_it", ""),
        "quesito_en": item.get("quesito_en", ""),
        "orientamento_a_title_it": item.get("orientamento_a_title_it", ""),
        "orientamento_a_title_en": item.get("orientamento_a_title_en", ""),
        "orientamento_a_it": item.get("orientamento_a_it", ""),
        "orientamento_a_en": item.get("orientamento_a_en", ""),
        "orientamento_b_title_it": item.get("orientamento_b_title_it", ""),
        "orientamento_b_title_en": item.get("orientamento_b_title_en", ""),
        "orientamento_b_it": item.get("orientamento_b_it", ""),
        "orientamento_b_en": item.get("orientamento_b_en", ""),
        "sintesi_it": item.get("sintesi_it", ""),
        "sintesi_en": item.get("sintesi_en", ""),
    }

    sections = [
        ("quesito", "Quesito & Coordinate", f"{item.get('norm_it', '')}. {item.get('quesito_it', '')}"),
        ("tesi_a", f"Tesi A — {item.get('orientamento_a_title_it', '')}", str(item.get("orientamento_a_it", ""))),
        ("tesi_b", f"Tesi B — {item.get('orientamento_b_title_it', '')}", str(item.get("orientamento_b_it", ""))),
        ("sintesi", "Punto di Equilibrio", str(item.get("sintesi_it", ""))),
    ]
    chunks: list[dict[str, Any]] = []
    for key, pin, txt in sections:
        c_txt = clean_ws(txt)
        if len(c_txt) < 25:
            continue
        chunks.append(
            {
                "chunk_id": f"question:{slug}:{key}",
                "source_id": f"question:{slug}",
                "source_type": "question",
                "lang": "it",
                "area": area,
                "title": title,
                "url": url,
                "pinpoint": pin[:96],
                "ecli": "",
                "norm_key": first_nk,
                "sha256": sha256_text(c_txt),
                "text": c_txt,
                "meta": meta,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return chunks


CHUNKERS = {
    "posts": chunk_post,
    "norms": chunk_norm,
    "cases": chunk_case,
    "questions": chunk_question,
}


def sync_corpus(
    store: HybridCorpusStore,
    wp_base: str = SETTINGS.wp_base_url,
    since: str = "",
    full: bool = False,
    types: list[str] | None = None,
    max_pages_per_type: int = 250,
    delay_sec: float = 0.25,
) -> dict[str, int]:
    if full:
        store.clear_all()
        since = ""

    target_types = types or ["questions", "norms", "cases", "posts"]
    counts: dict[str, int] = {}

    for t in target_types:
        chunker = CHUNKERS[t]
        page = 1
        t_chunks = 0
        while page <= max_pages_per_type:
            payload = fetch_export_page(
                wp_base=wp_base,
                item_type=t,
                page=page,
                per_page=50,
                since=since,
                api_key=SETTINGS.ingest_api_key,
            )
            items = payload.get("items", [])
            if not items:
                break
            batch_chunks: list[dict[str, Any]] = []
            for it in items:
                batch_chunks.extend(chunker(it))
            t_chunks += store.upsert_chunks(batch_chunks)
            has_more = bool(payload.get("has_more", False))
            print(f"[{t}] page {page}: {len(items)} items -> {len(batch_chunks)} chunks (has_more={has_more})", flush=True)
            if not has_more:
                break
            page += 1
            if delay_sec > 0:
                time.sleep(delay_sec)
        counts[t] = t_chunks

    now_iso = datetime.now(timezone.utc).isoformat()
    store.set_meta("last_sync_at", now_iso)
    store.reload_vectors()
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingestione incrementale corpus Metodo Giuridico.")
    parser.add_argument("--wp-base", default=SETTINGS.wp_base_url, help="Base URL WordPress")
    parser.add_argument("--since", default="", help="Timestamp ISO-8601 per sync incrementale")
    parser.add_argument("--full", action="store_true", help="Ricostruzione completa dell'indice")
    parser.add_argument("--types", default="questions,norms,cases,posts", help="Tipi da sincronizzare")
    parser.add_argument("--max-pages", type=int, default=200, help="Limite pagine per tipo")
    args = parser.parse_args()

    store = HybridCorpusStore()
    types = [t.strip() for t in args.types.split(",") if t.strip() in CHUNKERS]
    since = args.since or ("" if args.full else store.get_meta("last_sync_at", ""))
    counts = sync_corpus(
        store,
        wp_base=args.wp_base,
        since=since,
        full=args.full,
        types=types,
        max_pages_per_type=args.max_pages,
    )
    print("Sync completato:", json.dumps({"counts": counts, "stats": store.stats()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
