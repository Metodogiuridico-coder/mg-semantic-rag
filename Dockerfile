# Metodo Giuridico 3.0 — Settore 10 (Semantic Search & Closed-Corpus RAG)
# Pronto per Render.com (Francoforte UE, Free Tier 512 MB, $PORT=10000) e Google Cloud Run Milano ($PORT=8080)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000 \
    MG_DB_PATH=/app/data/mg_corpus.sqlite3 \
    MG_WP_BASE_URL=https://www.metodogiuridico.it

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app
RUN mkdir -p /app/data && chown -R user:user /app/data

USER user
EXPOSE 10000

# Avvio istantaneo sulla porta $PORT; l'indicizzazione progressiva del corpus gira in background al boot
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
