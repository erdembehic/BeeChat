"""Rerank sağlayıcıları.

  RERANK_PROVIDER=local  (varsayılan) sunucu içinde cross-encoder (rag/local_models.py)
  RERANK_PROVIDER=http   NVIDIA biçiminde bir uç nokta: RERANK_URL + RERANK_MODEL
  RERANK_PROVIDER=none   kapalı: adaylar vektör benzerliği sırasıyla ve skorlarıyla döner

NVIDIA, llama-3.2-nv-rerankqa-1b-v2 uç noktasını 05.2026'da kapattı. HTTP uç noktası 404/410
dönerse rerank süreç boyunca kapatılır (uyarı günlüğe yazılır).
"""
from __future__ import annotations

import logging
import os
import time

import httpx

from . import nvidia

log = logging.getLogger(__name__)

PROVIDER = (os.environ.get("RERANK_PROVIDER") or "local").lower()
URL = os.environ.get("RERANK_URL") or os.environ.get("NVIDIA_RERANK_URL") or ""
MODEL = os.environ.get("RERANK_MODEL", "")
DISABLED = PROVIDER == "none" or (PROVIDER == "http" and not URL)

_http = httpx.Client(timeout=60.0, limits=httpx.Limits(max_connections=32))


def _post(payload: dict) -> dict | None:
    global DISABLED
    headers = {"Authorization": f"Bearer {nvidia.nvidia_key()}", "Accept": "application/json"}
    for attempt in range(4):
        nvidia.gate.acquire(nvidia.GATE_TIMEOUT)
        resp = _http.post(URL, headers=headers, json=payload)
        if resp.status_code in (404, 410):
            log.warning("Rerank uç noktası kullanılamıyor (HTTP %s); rerank kapatıldı.", resp.status_code)
            DISABLED = True
            return None
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Reranker yanıt vermedi.")


def _scores(query: str, documents: list[str]) -> list[float] | None:
    if PROVIDER == "local":
        from . import local_models
        return local_models.rerank_scores(query, documents)
    data = _post({"model": MODEL, "query": {"text": query},
                  "passages": [{"text": d} for d in documents], "truncate": "END"})
    if data is None:
        return None
    out = [float("-inf")] * len(documents)
    for r in data["rankings"]:
        out[r["index"]] = r["logit"]
    return out


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float | None]]:
    """(orijinal_index, skor) listesi, skora göre azalan. Rerank kapalıysa skor None ve sıra korunur."""
    if not documents:
        return []
    top_n = min(top_n, len(documents))
    scores = None if DISABLED else _scores(query, documents)
    if scores is None:
        return [(i, None) for i in range(top_n)]
    ranked = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
    return [(i, scores[i]) for i in ranked[:top_n]]
