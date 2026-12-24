"""Qdrant index oluşturma (NVIDIA embedding)."""
from __future__ import annotations

import json
import warnings
from dataclasses import replace

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, OptimizersConfigDiff, PayloadSchemaType, PointStruct, VectorParams,
)
from tqdm import tqdm

from .chunker import load_all_chunks, search_text
from .config import Config, cfg as default_cfg
from . import embedder
from .embedder import MODEL, embed_documents, embed_queries
from .ids import point_id
from .knowledge import Knowledge, knowledge
from .knowledge_build import norm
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


_WATCHED = ("raw_text", "aramaBasligi", "kaynak", "tur")  # biri değişirse kayıt yeniden yazılır


def _compare(client: QdrantClient, cfg: Config, chunks: list[Chunk]) -> tuple[list[Chunk], list[str]]:
    """(koleksiyonda olmayan ya da metni değişen chunk'lar, artık belgelerde bulunmayan kayıtlar)."""
    have, offset = {}, None
    while True:
        points, offset = client.scroll(cfg.collection_name, limit=2000, offset=offset, with_vectors=False,
                                       with_payload=list(_WATCHED))
        have |= {str(p.id): tuple(p.payload.get(k) for k in _WATCHED) for p in points}
        if offset is None:
            break
    todo = [c for c in chunks if have.pop(point_id(c.id), None) != tuple(c.metadata.get(k) for k in _WATCHED)]
    return todo, sorted(have)


def questions_name(cfg: Config) -> str:
    return f"{cfg.collection_name}_sorular"


def _question_points(k: Knowledge, chunks: list[Chunk]) -> list[dict]:
    """Öğrenci soruları; her biri, yanıtlayan kuralın geçtiği parçaya bağlanır."""
    parts: dict[str, list[tuple[str, str]]] = {}
    for c in chunks:
        parts.setdefault(c.metadata.get("parent_id", c.id), []).append((c.id, norm(c.content)))
    out = {}
    for soru, pid, rid in k.questions:
        if pid not in parts:
            continue
        quote = norm(k.rules[rid]["alinti"])[:80] if rid else ""
        cid = next((i for i, text in parts[pid] if quote and quote in text), parts[pid][0][0])
        out.setdefault(f"soru|{cid}|{soru}", {"soru": soru, "chunk_id": cid})
    return [{"key": key, **v} for key, v in out.items()]


def index_questions(client: QdrantClient, cfg: Config, chunks: list[Chunk], k: Knowledge | None = None) -> int:
    """Öğrenci sorularını kendi koleksiyonuna yazar; yalnızca yenileri embed eder, artık olmayanları siler."""
    rows = _question_points(k or knowledge(), chunks)
    if not rows:
        return 0
    name = questions_name(cfg)
    _ensure_collection(client, replace(cfg, collection_name=name), recreate=False)
    have, offset = set(), None
    while True:
        points, offset = client.scroll(name, limit=2000, offset=offset, with_payload=False, with_vectors=False)
        have |= {str(p.id) for p in points}
        if offset is None:
            break
    wanted = {point_id(r["key"]): r for r in rows}
    if stale := [i for i in have if i not in wanted]:
        client.delete(name, points_selector=stale)
    todo = [(i, r) for i, r in wanted.items() if i not in have]
    for i in tqdm(range(0, len(todo), BATCH), desc="Öğrenci soruları", disable=not todo):
        batch = todo[i: i + BATCH]
        vecs = embed_queries([r["soru"] for _, r in batch])
        client.upsert(name, points=[PointStruct(id=pid, vector=v, payload={"soru": r["soru"], "chunk_id": r["chunk_id"]})
                                    for (pid, r), v in zip(batch, vecs)])
    return len(rows)


def index_status(cfg: Config = default_cfg, client: QdrantClient | None = None) -> tuple[int, int]:
    """(indeksteki eksik chunk sayısı, toplam chunk sayısı)."""
    client = client or get_client(cfg)
    chunks = load_all_chunks(cfg)
    names = {c.name for c in client.get_collections().collections}
    if cfg.collection_name not in names:
        return len(chunks), len(chunks)
    questions = len({r["key"] for r in _question_points(knowledge(), chunks)})
    have = client.count(questions_name(cfg)).count if questions_name(cfg) in names else 0
    todo, stale = _compare(client, cfg, chunks)
    return len(todo) + len(stale) + abs(questions - have), len(chunks) + questions


def build_index(cfg: Config = default_cfg, recreate: bool = False,
                client: QdrantClient | None = None) -> None:
    client = client or get_client(cfg)
    _ensure_collection(client, cfg, recreate)
    chunks = load_all_chunks(cfg)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk ID'leri benzersiz olmalı"
    todo, stale = _compare(client, cfg, chunks)
    if stale:
        client.delete(cfg.collection_name, points_selector=stale)
    if len(todo) < len(chunks):
        print(f"{len(chunks) - len(todo)} chunk zaten indekste; {len(todo)} chunk eklenecek.")
    index_chunks(client, cfg, todo)
    client.update_collection(
        collection_name=cfg.collection_name,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=20_000),
    )
    n = index_questions(client, cfg, chunks)
    print(f"\n✓ {len(chunks)} chunk ve {n} öğrenci sorusu indekste.")

if __name__ == "__main__":
    build_index()
