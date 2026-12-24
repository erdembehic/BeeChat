FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf HF_HUB_DISABLE_TELEMETRY=1
RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Yerel modeller imaja gömülür: çalışma anında internet ve API gerekmez.
ARG LOCAL_EMBED_MODEL=intfloat/multilingual-e5-base
ARG LOCAL_RERANK_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
ENV LOCAL_EMBED_MODEL=${LOCAL_EMBED_MODEL} LOCAL_RERANK_MODEL=${LOCAL_RERANK_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${LOCAL_EMBED_MODEL}'); CrossEncoder('${LOCAL_RERANK_MODEL}')" \
 && chown -R 10001 /app/.hf
ENV HF_HUB_OFFLINE=1

COPY --chown=app:app rag ./rag
COPY --chown=app:app api ./api
COPY --chown=app:app parsed ./parsed
COPY --chown=app:app parsed_itu ./parsed_itu
COPY --chown=app:app parsed_external ./parsed_external
COPY --chown=app:app atiflar ./atiflar
COPY --chown=app:app bilgi ./bilgi
COPY --chown=app:app web ./web

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

# Önbellek ve hız sınırı süreç içidir: tek worker, çok iş parçacığı.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
