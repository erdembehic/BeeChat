"""Qdrant index oluşturma (NVIDIA embedding)."""
from __future__ import annotations

import json

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, OptimizersConfigDiff, PayloadSchemaType, PointStruct, VectorParams,
)
from tqdm import tqdm

from .chunker import load_all_chunks
from .config import Config, cfg as default_cfg
from .embedder import DIM, MODEL, embed_documents
from .ids import point_id
from .models import Chunk
from .store import get_client

BATCH = 64


def _ensure_collection(client: QdrantClient, cfg: Config, recreate: bool) -> None:
    name = cfg.collection_name
    exists = name in {c.name for c in client.get_collections().collections}
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if exists:
        size = client.get_collection(name).config.params.vectors.size
        if size != DIM:
            raise RuntimeError(
                f"'{name}' koleksiyonu {size} boyutlu, embedding {DIM} boyutlu ({MODEL}). "
                "Yeniden kurmak için: python -m rag.run_index --recreate"
            )
        return
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
        optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
    )
    for field in ("mevzuatNo", "tur"):
        client.create_payload_index(name, field_name=field, field_schema=PayloadSchemaType.KEYWORD)


def index_chunks(client: QdrantClient, cfg: Config, chunks: list[Chunk]) -> None:
    for i in tqdm(range(0, len(chunks), BATCH), desc="İndeksleniyor"):
        batch = chunks[i : i + BATCH]
        vecs = embed_documents([c.content for c in batch])
        points = []
        for chunk, vec in zip(batch, vecs):
            payload = {k: v for k, v in chunk.metadata.items() if k != "atiflar_list"}
            payload["atiflar_json"] = json.dumps(chunk.metadata.get("atiflar_list", []), ensure_ascii=False)
            payload["chunk_id"] = chunk.id
            points.append(PointStruct(id=point_id(chunk.id), vector=vec, payload=payload))
        client.upsert(collection_name=cfg.collection_name, points=points)


def build_index(cfg: Config = default_cfg, recreate: bool = False,
                client: QdrantClient | None = None) -> None:
    client = client or get_client(cfg)
    _ensure_collection(client, cfg, recreate)
    chunks = load_all_chunks(cfg)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk ID'leri benzersiz olmalı"
    index_chunks(client, cfg, chunks)
    client.update_collection(
        collection_name=cfg.collection_name,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=20_000),
    )
    print(f"\n✓ {len(chunks)} chunk indekslendi.")


if __name__ == "__main__":
    build_index()
