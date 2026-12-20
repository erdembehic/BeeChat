"""NVIDIA NIM dense embedding.

Vektör boyutu modelden otomatik öğrenilir (EMBED_DIM verilirse `dimensions` olarak istenir).
Model `input_type` (query/passage) desteklemiyorsa bir kez denenip bu alan bırakılır.
"""
from __future__ import annotations

import logging
import os
import threading
import time

import openai

from . import nvidia
from .cache import TTLCache
from .config import embed_model, embed_provider

log = logging.getLogger(__name__)

MODEL = embed_model()
LOCAL = embed_provider() == "local"
_FIXED_DIM = int(os.environ["EMBED_DIM"]) if os.environ.get("EMBED_DIM") else None
BATCH = 64

_query_cache = TTLCache(maxsize=2048, ttl=24 * 3600)
_state = {"extra": True, "dim": _FIXED_DIM}
_lock = threading.Lock()


def _request(texts: list[str], kind: str, extra: bool):
    body: dict = {}
    if extra:
        body = {"input_type": kind, "truncate": "END"}
        if _FIXED_DIM:
            body["dimensions"] = _FIXED_DIM
    nvidia.gate.acquire(nvidia.GATE_TIMEOUT)
    return nvidia.embed_client().embeddings.create(
        input=texts, model=MODEL, encoding_format="float", extra_body=body or None,
    )


def _embed(texts: list[str], kind: str) -> list[list[float]]:
    if LOCAL:
        from . import local_models
        return local_models.embed(texts, kind)
    try:
        resp = _request(texts, kind, _state["extra"])
    except (openai.BadRequestError, openai.UnprocessableEntityError) as e:
        if not _state["extra"]:
            raise
        log.warning("%s ek parametreleri (input_type/truncate) kabul etmedi, onlarsız denenecek: %s", MODEL, e)
        _state["extra"] = False
        resp = _request(texts, kind, False)
    vecs = [d.embedding for d in resp.data]
    if vecs and _state["dim"] is None:
        _state["dim"] = len(vecs[0])
    return vecs


def dim() -> int:
    """Embedding boyutu; bilinmiyorsa tek bir deneme isteğiyle öğrenilir."""
    with _lock:
        if _state["dim"] is None and LOCAL:
            from . import local_models
            _state["dim"] = local_models.dim()
        if _state["dim"] is None:
            _embed(["boyut"], "query")
        return _state["dim"]  # type: ignore[return-value]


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
