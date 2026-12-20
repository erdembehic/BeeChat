"""İsteğe bağlı NVIDIA NIM reranker.

NVIDIA, llama-3.2-nv-rerankqa-1b-v2 uç noktasını 05.2026'da kapattı ve katalogda yerine bir rerank
modeli yok. Bu yüzden varsayılan olarak kapalıdır: adaylar vektör benzerliği sırasıyla ve skorlarıyla
döner. Yeni bir uç nokta çıktığında:  RERANK_URL=...  RERANK_MODEL=...
Uç nokta 404/410 dönerse rerank süreç boyunca kapatılır (uyarı günlüğe yazılır).
"""
from __future__ import annotations

import logging
import os
import time

import httpx

from . import nvidia

log = logging.getLogger(__name__)

URL = os.environ.get("RERANK_URL") or os.environ.get("NVIDIA_RERANK_URL") or ""
MODEL = os.environ.get("RERANK_MODEL", "")
DISABLED = not URL or os.environ.get("RERANK_PROVIDER", "").lower() == "none"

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


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float | None]]:
    """(orijinal_index, skor) listesi. Rerank kapalıysa skor None olur ve sıra korunur."""
    if not documents:
        return []
    top_n = min(top_n, len(documents))
    data = None if DISABLED else _post({
        "model": MODEL,
        "query": {"text": query},
        "passages": [{"text": d} for d in documents],
        "truncate": "END",
    })
    if data is None:
        return [(i, None) for i in range(top_n)]
    ranked = sorted(data["rankings"], key=lambda r: r["logit"], reverse=True)
    return [(r["index"], r["logit"]) for r in ranked[:top_n]]
