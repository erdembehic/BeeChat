FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app rag ./rag
COPY --chown=app:app api ./api
COPY --chown=app:app parsed ./parsed
COPY --chown=app:app parsed_external ./parsed_external
COPY --chown=app:app atiflar ./atiflar
COPY --chown=app:app web ./web

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

# Önbellek ve hız sınırı süreç içidir: tek worker, çok iş parçacığı.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
