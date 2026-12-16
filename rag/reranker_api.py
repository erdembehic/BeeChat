"""Rerank API. RERANK_PROVIDER=nvidia (varsayılan) | cohere | none."""
from __future__ import annotations

import os

PROVIDER = os.environ.get("RERANK_PROVIDER", "nvidia").lower()

_NVIDIA_MODEL = os.environ.get("RERANK_MODEL", "nvidia/llama-3.2-nv-rerankqa-1b-v2")
_NVIDIA_URL = os.environ.get(
    "NVIDIA_RERANK_URL",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking",
)
_COHERE_MODEL = "rerank-multilingual-v3"

_cohere = None


def _rerank_nvidia(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    import httpx
    key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        raise EnvironmentError("NVIDIA_API_KEY ortam değişkeni eksik.")
    resp = httpx.post(
        _NVIDIA_URL,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        json={
            "model":    _NVIDIA_MODEL,
            "query":    {"text": query},
            "passages": [{"text": d} for d in documents],
            "truncate": "END",
        },
        timeout=60,
    )
    resp.raise_for_status()
    ranked = sorted(resp.json()["rankings"], key=lambda r: r["logit"], reverse=True)
    return [(r["index"], r["logit"]) for r in ranked[:top_n]]


def _rerank_cohere(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    global _cohere
    if _cohere is None:
        import cohere
        key = os.environ.get("COHERE_API_KEY")
        if not key:
            raise EnvironmentError("COHERE_API_KEY ortam değişkeni eksik.")
        _cohere = cohere.Client(api_key=key)
    res = _cohere.rerank(query=query, documents=documents, model=_COHERE_MODEL, top_n=top_n)
    return [(r.index, r.relevance_score) for r in res.results]


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """(orijinal_index, skor) listesi, skora göre sıralı."""
    if not documents:
        return []
    top_n = min(top_n, len(documents))
    if PROVIDER == "none":
        return [(i, 0.0) for i in range(top_n)]
    if PROVIDER == "cohere":
        return _rerank_cohere(query, documents, top_n)
    return _rerank_nvidia(query, documents, top_n)
