"""Dense embedding — API tabanlı. EMBED_PROVIDER=nvidia (varsayılan) | voyage."""
from __future__ import annotations

import os
import time

PROVIDER = os.environ.get("EMBED_PROVIDER", "nvidia").lower()
DIM      = int(os.environ.get("EMBED_DIM", "1024"))
BATCH    = 64 if PROVIDER == "nvidia" else 128

_DEFAULT_MODEL = {
    "nvidia": "nvidia/llama-3.2-nv-embedqa-1b-v2",
    "voyage": "voyage-multilingual-2",
}
MODEL = os.environ.get("EMBED_MODEL", _DEFAULT_MODEL.get(PROVIDER, ""))

_client = None


def _nvidia_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY")
        if not key:
            raise EnvironmentError("NVIDIA_API_KEY ortam değişkeni eksik.")
        _client = OpenAI(
            base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            api_key=key,
        )
    return _client


def _voyage_client():
    global _client
    if _client is None:
        import voyageai
        key = os.environ.get("VOYAGE_API_KEY")
        if not key:
            raise EnvironmentError("VOYAGE_API_KEY ortam değişkeni eksik.")
        _client = voyageai.Client(api_key=key)
    return _client


def _embed(texts: list[str], kind: str) -> list[list[float]]:
    if PROVIDER == "voyage":
        resp = _voyage_client().embed(
            texts, model=MODEL,
            input_type="document" if kind == "passage" else "query",
        )
        return resp.embeddings

    extra: dict = {"input_type": kind, "truncate": "END"}
    if "llama-3.2" in MODEL:
        extra["dimensions"] = DIM
    resp = _nvidia_client().embeddings.create(
        input=texts, model=MODEL, encoding_format="float", extra_body=extra,
    )
    return [d.embedding for d in resp.data]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Passage embedding — index'leme için."""
    result: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        result.extend(_embed(texts[i : i + BATCH], "passage"))
        if i + BATCH < len(texts):
            time.sleep(0.05)
    return result


def embed_query(text: str) -> list[float]:
    """Query embedding — sorgulama için."""
    return _embed([text], "query")[0]
