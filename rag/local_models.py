"""Yerel (sunucu içinde, API'siz) embedding ve rerank modelleri — sentence-transformers, CPU.

Maddeler bir kez vektörlenip Qdrant'ta saklanır; çalışma anında yalnızca kullanıcı sorusu
(kısa metin) aynı modelle vektöre çevrilir ve adaylar cross-encoder ile yeniden sıralanır.

  LOCAL_EMBED_MODEL   (varsayılan intfloat/multilingual-e5-base)
  LOCAL_RERANK_MODEL  (varsayılan cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
  LOCAL_THREADS       torch iş parçacığı sayısı (varsayılan: çekirdek sayısı)

Ölçüm (4 CPU): e5-base ≈ 8 madde/sn (tam indeks ≈ 22 dk, tek seferlik); mMiniLM rerank 20 aday ≈ 1,5 sn.
bge-reranker-v2-m3 aynı işte ≈ 18 sn sürdüğü için yalnızca GPU'lu sunucuda önerilir.
"""
from __future__ import annotations

import os
import threading

DEFAULT_LOCAL_EMBED = "intfloat/multilingual-e5-base"
DEFAULT_LOCAL_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Bazı modeller soru/pasaj için ön ek bekler (e5 ailesi). bge-m3 gibi modeller beklemez.
_PREFIXES = {"e5": ("query: ", "passage: ")}

_embedder = None
_reranker = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()  # CPU'yu paylaşan eşzamanlı çağrılar birbirini yavaşlatmasın


def embed_model_name() -> str:
    return os.environ.get("LOCAL_EMBED_MODEL") or DEFAULT_LOCAL_EMBED


def rerank_model_name() -> str:
    return os.environ.get("LOCAL_RERANK_MODEL") or DEFAULT_LOCAL_RERANK


def _threads() -> None:
    import torch
    n = os.environ.get("LOCAL_THREADS")
    if n:
        torch.set_num_threads(int(n))


def _get_embedder():
    global _embedder
    with _load_lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer
            _threads()
            _embedder = SentenceTransformer(embed_model_name(), device="cpu")
            _embedder.max_seq_length = int(os.environ.get("LOCAL_EMBED_MAX_LEN", "512"))
        return _embedder


def _get_reranker():
    global _reranker
    with _load_lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _threads()
            _reranker = CrossEncoder(rerank_model_name(), device="cpu",
                                     max_length=int(os.environ.get("LOCAL_RERANK_MAX_LEN", "512")))
        return _reranker


def _prefix(kind: str) -> str:
    name = embed_model_name().lower()
    for key, (q, p) in _PREFIXES.items():
        if key in name:
            return q if kind == "query" else p
    return ""


def embed(texts: list[str], kind: str, batch_size: int = 16) -> list[list[float]]:
    model = _get_embedder()
    pre = _prefix(kind)
    with _run_lock:
        vecs = model.encode([pre + t for t in texts], batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def dim() -> int:
    return int(_get_embedder().get_sentence_embedding_dimension())


def rerank_scores(query: str, documents: list[str]) -> list[float]:
    model = _get_reranker()
    with _run_lock:
        scores = model.predict([(query, d) for d in documents], batch_size=32, show_progress_bar=False)
    return [float(s) for s in scores]


def warmup() -> None:
    """Modelleri belleğe yükler (ilk isteğin yavaş olmaması için)."""
    embed(["ısınma"], "query")
    rerank_scores("ısınma", ["ısınma"])
