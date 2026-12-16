"""NVIDIA NIM reranker. RERANK_PROVIDER=none sıralamayı atlar (yalnızca hata ayıklama)."""
from __future__ import annotations

import os
import time

import httpx

from . import nvidia

MODEL = os.environ.get("RERANK_MODEL", "nvidia/llama-3.2-nv-rerankqa-1b-v2")
URL = os.environ.get(
    "NVIDIA_RERANK_URL",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking",
)
DISABLED = os.environ.get("RERANK_PROVIDER", "nvidia").lower() == "none"

_http = httpx.Client(timeout=60.0, limits=httpx.Limits(max_connections=32))


def _post(payload: dict) -> dict:
    headers = {"Authorization": f"Bearer {nvidia.nvidia_key()}", "Accept": "application/json"}
    for attempt in range(4):
        nvidia.gate.acquire(nvidia.GATE_TIMEOUT)
        resp = _http.post(URL, headers=headers, json=payload)
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Reranker yanıt vermedi.")


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """(orijinal_index, skor) listesi, skora göre azalan sırada."""
    if not documents:
        return []
    top_n = min(top_n, len(documents))
    if DISABLED:
        return [(i, 0.0) for i in range(top_n)]
    data = _post({
        "model": MODEL,
        "query": {"text": query},
        "passages": [{"text": d} for d in documents],
        "truncate": "END",
    })
    ranked = sorted(data["rankings"], key=lambda r: r["logit"], reverse=True)
    return [(r["index"], r["logit"]) for r in ranked[:top_n]]
