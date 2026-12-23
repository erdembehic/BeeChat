"""Qdrant index oluşturma (NVIDIA embedding)."""
from __future__ import annotations

import json
import warnings

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, OptimizersConfigDiff, PayloadSchemaType, PointStruct, VectorParams,
)
from tqdm import tqdm

from .chunker import load_all_chunks, search_text
from .config import Config, cfg as default_cfg
from . import embedder
from .embedder import MODEL, embed_documents
from .ids import point_id
from .models import Chunk
from .store import get_client

BATCH = 64
DIM: int | None = None  # testler/demolar için sabit boyut; None ise modelden öğrenilir


def _dim() -> int:
    return DIM or embedder.dim()


def _ensure_collection(client: QdrantClient, cfg: Config, recreate: bool) -> None:
    name = cfg.collection_name
    exists = name in {c.name for c in client.get_collections().collections}
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if exists:
        size = client.get_collection(name).config.params.vectors.size
        if size != _dim():
            raise RuntimeError(
                f"'{name}' koleksiyonu {size} boyutlu, embedding {_dim()} boyutlu ({MODEL}). "
                "Yeniden kurmak için: python -m rag.run_index --recreate"
            )
        return
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=_dim(), distance=Distance.COSINE),
        optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
    )
    with warnings.catch_warnings():  # dosya modunda (QDRANT_PATH) indeks etkisizdir; uyarıyı gizle
        warnings.simplefilter("ignore", UserWarning)
        for field in ("mevzuatNo", "tur"):
            client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.KEYWORD)


def index_chunks(client: QdrantClient, cfg: Config, chunks: list[Chunk]) -> None:
    chunks = sorted(chunks, key=lambda c: len(c.content))  # benzer uzunluklar bir arada: daha az dolgu, daha hızlı
    for i in tqdm(range(0, len(chunks), BATCH), desc="İndeksleniyor"):
        batch = chunks[i : i + BATCH]
        vecs = embed_documents([search_text(c.content, c.metadata) for c in batch])
        points = []
        for chunk, vec in zip(batch, vecs):
            payload = {k: v for k, v in chunk.metadata.items() if k != "atiflar_list"}
            payload["atiflar_json"] = json.dumps(chunk.metadata.get("atiflar_list", []), ensure_ascii=False)
            payload["chunk_id"] = chunk.id
            points.append(PointStruct(id=point_id(chunk.id), vector=vec, payload=payload))
        client.upsert(collection_name=cfg.collection_name, points=points)


def _missing(client: QdrantClient, cfg: Config, chunks: list[Chunk]) -> list[Chunk]:
    """Koleksiyonda henüz olmayan chunk'lar (yarıda kalan indekslemeyi sürdürmek için)."""
    out: list[Chunk] = []
    for i in range(0, len(chunks), 256):
        batch = chunks[i : i + 256]
        have = {str(r.id) for r in client.retrieve(cfg.collection_name, [point_id(c.id) for c in batch],
                                                   with_payload=False, with_vectors=False)}
        out += [c for c in batch if point_id(c.id) not in have]
    return out


def index_status(cfg: Config = default_cfg, client: QdrantClient | None = None) -> tuple[int, int]:
    """(indeksteki eksik chunk sayısı, toplam chunk sayısı)."""
    client = client or get_client(cfg)
    chunks = load_all_chunks(cfg)
    if cfg.collection_name not in {c.name for c in client.get_collections().collections}:
        return len(chunks), len(chunks)
    return len(_missing(client, cfg, chunks)), len(chunks)


def build_index(cfg: Config = default_cfg, recreate: bool = False,
                client: QdrantClient | None = None) -> None:
    client = client or get_client(cfg)
    _ensure_collection(client, cfg, recreate)
    chunks = load_all_chunks(cfg)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk ID'leri benzersiz olmalı"
    todo = chunks if recreate else _missing(client, cfg, chunks)
    if len(todo) < len(chunks):
        print(f"{len(chunks) - len(todo)} chunk zaten indekste; {len(todo)} chunk eklenecek.")
    index_chunks(client, cfg, todo)
    client.update_collection(
        collection_name=cfg.collection_name,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=20_000),
    )
    print(f"\n✓ {len(chunks)} chunk indekste.")

if __name__ == "__main__":
    build_index()
