"""Motore RAG Estrattivo su Corpus Chiuso, Groundedness Gate e Comparatore di Tesi (Settore 10)."""

from __future__ import annotations

import re
from typing import Any

from config import SETTINGS
from store import HybridCorpusStore, extract_content_tokens, normalize_text, stem_italian

ABSTENTION_MSG_IT = (
    "Nessun riscontro verificato nel corpus chiuso di Metodo Giuridico per questo profilo. "
    "Il motore si astiene espressamente per prevenire citazioni o ricostruzioni non supportate da fonti sigillate."
)
ABSTENTION_MSG_EN = (
    "No verified match found in Metodo Giuridico's closed corpus for this legal issue. "
    "The engine explicitly abstains to prevent unsupported citations or hallucinations."
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀÈÉÌÒÙ0-9§«\"(])")
_ECLI_RE = re.compile(r"\bECLI:[A-Z]{2}:[A-Z0-9]+:\d{4}:[A-Z0-9.\-_]+\b", re.IGNORECASE)
_ART_RE = re.compile(
    r"\bartt?\.?\s*(\d{1,4}(?:[\s\-]*(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))?)\b",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    parts = _SENT_SPLIT_RE.split(clean)
    return [p.strip() for p in parts if len(p.strip()) >= 28]


def verify_groundedness(sentences: list[str], chunks: list[dict[str, Any]]) -> tuple[list[str], int]:
    """
    Groundedness Gate deterministico (zero-hallucination post-filter):
    verifica che ogni citazione ECLI o numero articolo presente nelle frasi di output
    esista effettivamente nei chunk recuperati dal corpus chiuso.
    """
    corpus_blob = normalize_text(
        " ".join(
            f"{c.get('title', '')} {c.get('pinpoint', '')} {c.get('ecli', '')} {c.get('norm_key', '')} {c.get('text', '')}"
            for c in chunks
        )
    )
    allowed_eclis = {m.group(0).upper() for m in _ECLI_RE.finditer(corpus_blob.upper())}
    allowed_arts = {normalize_text(m.group(1)).replace(" ", "-") for m in _ART_RE.finditer(corpus_blob)}

    verified: list[str] = []
    rejected = 0
    for sent in sentences:
        sent_eclis = {m.group(0).upper() for m in _ECLI_RE.finditer(sent.upper())}
        if sent_eclis and not sent_eclis.issubset(allowed_eclis):
            rejected += 1
            continue
        sent_arts = {normalize_text(m.group(1)).replace(" ", "-") for m in _ART_RE.finditer(sent)}
        if sent_arts and not sent_arts.issubset(allowed_arts):
            rejected += 1
            continue
        verified.append(sent)
    return verified, rejected


def _select_best_extractive_quote(text: str, query_stems: set[str], max_chars: int = 340) -> str:
    sents = _split_sentences(text)
    if not sents:
        return (text or "")[:max_chars].strip()
    best_sent = sents[0]
    best_score = -1.0
    for s in sents:
        s_stems = {stem_italian(t) for t in extract_content_tokens(s, expand_synonyms=False)}
        overlap = len(query_stems & s_stems) / max(1, len(query_stems))
        # Favorisce frasi dense ma leggibili (60..320 car.)
        len_bonus = 0.1 if 60 <= len(s) <= 320 else 0.0
        sc = overlap + len_bonus
        if sc > best_score:
            best_score = sc
            best_sent = s
    if len(best_sent) > max_chars:
        best_sent = best_sent[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return best_sent


def run_extractive_rag(
    store: HybridCorpusStore,
    query: str,
    lang: str = "it",
    top_k: int = 6,
    types: list[str] | None = None,
    area: str | None = None,
) -> dict[str, Any]:
    """Esegue RAG strettamente estrattivo su corpus chiuso con astensione esplicita."""
    clean_q = (query or "").strip()
    is_en = (lang or "it").lower() == "en"
    hits = store.search_hybrid(clean_q, top_k=max(top_k, 6), types=types, lang=lang, area=area)

    if not hits:
        return {
            "query": clean_q,
            "lang": "en" if is_en else "it",
            "abstained": True,
            "abstention_reason": "empty_retrieval",
            "confidence": 0.0,
            "answer": ABSTENTION_MSG_EN if is_en else ABSTENTION_MSG_IT,
            "mode": "extractive_deterministic",
            "groundedness": {"verified_sentences": 0, "rejected_sentences": 0},
            "citations": [],
            "results": [],
        }

    top_hit = hits[0]
    top_hybrid = float(top_hit["scores"]["hybrid"])
    top_lex = float(top_hit["scores"]["lexical_overlap"])
    top_vec = float(top_hit["scores"]["vector"])

    # Gate di astensione rigoroso: evita risposte forzate su quesiti fuori corpus
    should_abstain = (
        top_hybrid < SETTINGS.rag_min_hybrid_score
        or (top_lex < SETTINGS.rag_min_lexical_overlap and top_vec < 0.58)
    )

    if should_abstain:
        return {
            "query": clean_q,
            "lang": "en" if is_en else "it",
            "abstained": True,
            "abstention_reason": "below_confidence_threshold",
            "confidence": round(top_hybrid, 4),
            "answer": ABSTENTION_MSG_EN if is_en else ABSTENTION_MSG_IT,
            "mode": "extractive_deterministic",
            "groundedness": {"verified_sentences": 0, "rejected_sentences": 0},
            "citations": [],
            "results": [],
        }

    q_stems = {stem_italian(t) for t in extract_content_tokens(clean_q, expand_synonyms=True)}
    selected_hits = [
        h for h in hits
        if float(h["scores"]["hybrid"]) >= max(SETTINGS.rag_min_hybrid_score * 0.78, top_hybrid * 0.55)
    ][:top_k]

    citations: list[dict[str, Any]] = []
    candidate_sentences: list[str] = []
    seen_sources: set[str] = set()

    for idx, h in enumerate(selected_hits, start=1):
        quote = _select_best_extractive_quote(h["text"], q_stems)
        pin = h.get("pinpoint") or h.get("ecli") or h.get("norm_key") or f"Fonte {idx}"
        cite_obj = {
            "index": idx,
            "source_id": h["source_id"],
            "source_type": h["source_type"],
            "title": h["title"],
            "url": h["url"],
            "pinpoint": pin,
            "ecli": h.get("ecli", ""),
            "norm_key": h.get("norm_key", ""),
            "sha256": h["sha256"],
            "score": h["scores"]["hybrid"],
            "quote": quote,
        }
        citations.append(cite_obj)

        # Assembla sintesi estrattiva senza ripetere lo stesso source_id più di 2 volte
        src_key = f"{h['source_id']}:{pin}"
        if src_key not in seen_sources and len(candidate_sentences) < 4:
            seen_sources.add(src_key)
            prefix = f"[{idx} · {h['title']}" + (f", {pin}" if pin else "") + "]"
            candidate_sentences.append(f"{prefix} {quote}")

    verified_sents, rejected_cnt = verify_groundedness(candidate_sentences, selected_hits)
    if not verified_sents:
        return {
            "query": clean_q,
            "lang": "en" if is_en else "it",
            "abstained": True,
            "abstention_reason": "groundedness_gate_rejected",
            "confidence": round(top_hybrid, 4),
            "answer": ABSTENTION_MSG_EN if is_en else ABSTENTION_MSG_IT,
            "mode": "extractive_deterministic",
            "groundedness": {"verified_sentences": 0, "rejected_sentences": rejected_cnt},
            "citations": [],
            "results": [],
        }

    return {
        "query": clean_q,
        "lang": "en" if is_en else "it",
        "abstained": False,
        "abstention_reason": "",
        "confidence": round(top_hybrid, 4),
        "answer": "\n\n".join(verified_sents),
        "mode": "extractive_deterministic",
        "groundedness": {
            "verified_sentences": len(verified_sents),
            "rejected_sentences": rejected_cnt,
        },
        "citations": citations,
        "results": [
            {
                "chunk_id": h["chunk_id"],
                "source_id": h["source_id"],
                "source_type": h["source_type"],
                "title": h["title"],
                "url": h["url"],
                "pinpoint": h["pinpoint"],
                "ecli": h["ecli"],
                "norm_key": h["norm_key"],
                "sha256": h["sha256"],
                "snippet": _select_best_extractive_quote(h["text"], q_stems, max_chars=240),
                "scores": h["scores"],
            }
            for h in selected_hits
        ],
    }


def compare_theses(
    store: HybridCorpusStore,
    query: str = "",
    question_slug: str = "",
    lang: str = "it",
) -> dict[str, Any]:
    """
    Costruisce la tabella comparativa strutturata:
    Tesi A (argomenti + precedenti) | Tesi B / Eccezioni Controparte | Punto di Equilibrio.
    """
    is_en = (lang or "it").lower() == "en"
    q_slug = (question_slug or "").strip()
    clean_q = (query or "").strip()

    # 1. Se viene passato question_slug (da /questioni/<slug>/), carica direttamente i chunk del dossier
    dossier_chunks: list[dict[str, Any]] = []
    if q_slug:
        dossier_chunks = store.get_chunks_by_source(f"question:{q_slug}")

    # 2. Altrimenti cerca prima tra le Questioni Controverse nel corpus
    if not dossier_chunks and clean_q:
        q_hits = store.search_hybrid(clean_q, top_k=3, types=["question"], lang=lang)
        if q_hits and float(q_hits[0]["scores"]["hybrid"]) >= 0.34:
            dossier_chunks = store.get_chunks_by_source(q_hits[0]["source_id"])

    if dossier_chunks:
        meta = dossier_chunks[0].get("meta", {})
        title = dossier_chunks[0]["title"]
        url = dossier_chunks[0]["url"]
        norm_keys = meta.get("norm_keys", [])
        norm_label = meta.get("norm_en" if is_en else "norm_it", "")

        thesis_a_title = meta.get("orientamento_a_title_en" if is_en else "orientamento_a_title_it", "Tesi A")
        thesis_a_text = meta.get("orientamento_a_en" if is_en else "orientamento_a_it", "")
        thesis_b_title = meta.get("orientamento_b_title_en" if is_en else "orientamento_b_title_it", "Tesi B")
        thesis_b_text = meta.get("orientamento_b_en" if is_en else "orientamento_b_it", "")
        equilibrium_text = meta.get("sintesi_en" if is_en else "sintesi_it", "")
        quesito = meta.get("quesito_en" if is_en else "quesito_it", clean_q or title)

        # Recupera precedenti verificati dal corpus (sentenze) collegati al quesito e alle tesi
        search_seed = f"{title} {norm_label} {clean_q}".strip()
        case_hits = store.search_hybrid(search_seed, top_k=8, types=["case"], lang=lang)
        a_stems = {stem_italian(t) for t in extract_content_tokens(f"{thesis_a_title} {thesis_a_text}")}
        b_stems = {stem_italian(t) for t in extract_content_tokens(f"{thesis_b_title} {thesis_b_text}")}

        prec_a: list[dict[str, Any]] = []
        prec_b: list[dict[str, Any]] = []
        prec_eq: list[dict[str, Any]] = []

        for ch in case_hits:
            c_stems = {stem_italian(t) for t in extract_content_tokens(f"{ch['title']} {ch['text']}")}
            sc_a = len(c_stems & a_stems)
            sc_b = len(c_stems & b_stems)
            p_item = {
                "title": ch["title"],
                "ecli": ch.get("ecli", ""),
                "url": ch["url"],
                "pinpoint": ch.get("pinpoint", ""),
                "sha256": ch["sha256"],
                "excerpt": (ch["text"] or "")[:210].strip(),
            }
            if ch.get("meta", {}).get("is_apex"):
                prec_eq.append(p_item)
            if sc_a >= sc_b and len(prec_a) < 4:
                prec_a.append(p_item)
            elif len(prec_b) < 4:
                prec_b.append(p_item)

        return {
            "abstained": False,
            "source_mode": "controversial_question_dossier",
            "question_slug": meta.get("slug", q_slug),
            "title": title,
            "quesito": quesito,
            "norm_coordinates": norm_label,
            "norm_keys": norm_keys,
            "url": url,
            "thesis_a": {
                "title": thesis_a_title,
                "summary": thesis_a_text,
                "precedents": prec_a,
            },
            "thesis_b": {
                "title": thesis_b_title,
                "summary": thesis_b_text,
                "precedents": prec_b,
            },
            "equilibrium": {
                "summary": equilibrium_text,
                "precedents": prec_eq[:4],
            },
            "citations": [
                {
                    "source_id": c["source_id"],
                    "title": c["title"],
                    "url": c["url"],
                    "pinpoint": c["pinpoint"],
                    "sha256": c["sha256"],
                }
                for c in dossier_chunks
            ],
        }

    # 3. Quesito libero senza dossier dedicato: usa RAG estrattivo + partizione argomenti/precedenti
    rag = run_extractive_rag(store, clean_q, lang=lang, top_k=6)
    if rag["abstained"]:
        return {
            "abstained": True,
            "source_mode": "free_query_abstained",
            "question_slug": "",
            "title": clean_q,
            "quesito": clean_q,
            "norm_coordinates": "",
            "norm_keys": [],
            "url": "",
            "message": rag["answer"],
            "thesis_a": {"title": "", "summary": "", "precedents": []},
            "thesis_b": {"title": "", "summary": "", "precedents": []},
            "equilibrium": {"summary": "", "precedents": []},
            "citations": [],
        }

    cites = rag["citations"]
    cases = [c for c in cites if c["source_type"] == "case"]
    norms = [c for c in cites if c["source_type"] == "norm"]
    posts = [c for c in cites if c["source_type"] == "post"]

    a_parts = [c["quote"] for c in (norms[:1] + posts[:1] + cases[:1])]
    b_parts = [c["quote"] for c in (cases[1:3] + posts[1:2])]
    if not b_parts:
        b_parts = [
            "Verificare eventuali limiti applicativi, eccezioni di decadenza/onere della prova o profili intertemporali nelle fonti collegate."
            if not is_en
            else "Check statutory carve-outs, burden-of-proof defences, and transitional rules in the linked authorities."
        ]

    return {
        "abstained": False,
        "source_mode": "free_query_extractive",
        "question_slug": "",
        "title": clean_q,
        "quesito": clean_q,
        "norm_coordinates": "; ".join(dict.fromkeys(n["title"] for n in norms[:3])),
        "norm_keys": [n["norm_key"] for n in norms if n.get("norm_key")],
        "url": cites[0]["url"] if cites else "",
        "thesis_a": {
            "title": "Tesi A — Profili costitutivi e riscontri normativi/giurisprudenziali"
            if not is_en
            else "Thesis A — Core Statutory & Case-Law Support",
            "summary": " ".join(a_parts),
            "precedents": [
                {
                    "title": c["title"],
                    "ecli": c.get("ecli", ""),
                    "url": c["url"],
                    "pinpoint": c.get("pinpoint", ""),
                    "sha256": c["sha256"],
                    "excerpt": c["quote"],
                }
                for c in cases[:2]
            ],
        },
        "thesis_b": {
            "title": "Tesi B — Eccezioni prevedibili, limiti e contrappesi"
            if not is_en
            else "Thesis B — Counter-Arguments, Limits & Defences",
            "summary": " ".join(b_parts),
            "precedents": [
                {
                    "title": c["title"],
                    "ecli": c.get("ecli", ""),
                    "url": c["url"],
                    "pinpoint": c.get("pinpoint", ""),
                    "sha256": c["sha256"],
                    "excerpt": c["quote"],
                }
                for c in cases[2:4]
            ],
        },
        "equilibrium": {
            "summary": cites[0]["quote"] if cites else "",
            "precedents": [
                {
                    "title": c["title"],
                    "ecli": c.get("ecli", ""),
                    "url": c["url"],
                    "pinpoint": c.get("pinpoint", ""),
                    "sha256": c["sha256"],
                    "excerpt": c["quote"],
                }
                for c in cases[:2]
            ],
        },
        "citations": cites,
    }
