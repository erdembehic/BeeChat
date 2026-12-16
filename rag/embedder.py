"""NVIDIA NIM dense embedding."""
from __future__ import annotations

import os
import time

from . import nvidia
from .cache import TTLCache

MODEL = os.environ.get("EMBED_MODEL") or "nvidia/llama-3.2-nv-embedqa-1b-v2"
DIM = int(os.environ.get("EMBED_DIM", "1024"))
BATCH = 64

_query_cache = TTLCache(maxsize=2048, ttl=24 * 3600)


def _embed(texts: list[str], kind: str) -> list[list[float]]:
    extra: dict = {"input_type": kind, "truncate": "END"}
    if "llama-3.2" in MODEL:
        extra["dimensions"] = DIM
    nvidia.gate.acquire(nvidia.GATE_TIMEOUT)
    resp = nvidia.embed_client().embeddings.create(
        input=texts, model=MODEL, encoding_format="float", extra_body=extra,
    )
    return [d.embedding for d in resp.data]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Passage embedding — index'leme için."""
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        out.extend(_embed(texts[i : i + BATCH], "passage"))
        if i + BATCH < len(texts):
            time.sleep(0.05)
    return out


def embed_queries(texts: list[str]) -> list[list[float]]:
    """Sorgu embedding'leri; önbellekte olmayanlar tek istekte toplanır."""
    result: list[list[float] | None] = [_query_cache.get(t) for t in texts]
    missing = [i for i, v in enumerate(result) if v is None]
    if missing:
        vecs = _embed([texts[i] for i in missing], "query")
        for i, v in zip(missing, vecs):
            _query_cache.set(texts[i], v)
            result[i] = v
    return result  # type: ignore[return-value]


def embed_query(text: str) -> list[float]:
    return embed_queries([text])[0]
