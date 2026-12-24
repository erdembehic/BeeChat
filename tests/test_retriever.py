import hashlib
import math
import re

import pytest
from qdrant_client import QdrantClient

from rag import indexer, retriever as retriever_mod
from rag.config import Config
from rag.models import Chunk
from rag.retriever import Retriever

DIM = 1024


def _vec(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _chunk(law, no, text, atiflar=()):
    return Chunk(f"{law}_madde_{no}", text, {
        "mevzuatNo": law, "baslik": f"Kanun {law}", "tur": "yonetmelik", "maddeNo": no,
        "maddeEtiket": f"Madde {no}", "gecici": False, "bolumBaslik": "", "altBaslik": "",
        "raw_text": text, "parent_id": f"{law}_madde_{no}", "part": 0, "parts": 1,
        "atiflar_list": [{"no": a[0], "madde": a[1]} for a in atiflar],
    })


CHUNKS = [
    _chunk("100", 1, "kayıt dondurma süresi iki yarıyıldır", [("200", "5")]),
    _chunk("100", 2, "yatay geçiş başvuruları takvimdedir", [("300", None)]),
    _chunk("200", 1, "bu kanunun amacı genel hükümlerdir"),
    _chunk("200", 5, "disiplin cezası alan öğrenci kaydı silinebilir"),
    _chunk("300", 1, "bu kanunun amacı burs ve kredi vermektir"),
    _chunk("300", 7, "burs kredi geri ödeme koşulları şunlardır"),
]


@pytest.fixture()
def retr(monkeypatch):
    cfg = Config(collection_name="test")
    client = QdrantClient(":memory:")
    monkeypatch.setattr(indexer, "embed_documents", lambda texts: [_vec(t) for t in texts])
    monkeypatch.setattr(retriever_mod, "embed_queries", lambda texts: [_vec(t) for t in texts])
    monkeypatch.setattr(retriever_mod, "rerank", lambda q, docs, top_n: sorted(
        ((i, float(len(set(q.lower().split()) & set(d.lower().split())))) for i, d in enumerate(docs)),
        key=lambda x: -x[1])[:top_n])
    monkeypatch.setattr(indexer, "DIM", DIM)
    indexer._ensure_collection(client, cfg, recreate=False)
    indexer.index_chunks(client, cfg, CHUNKS)
    return Retriever(cfg, client)


def test_specific_reference_is_fetched_by_stable_id(retr):
    retr.cfg.retrieve_top_k = 1  # yalnızca 100_madde_1 dense gelsin; 200_madde_5 atıfla gelmeli
    got = {rc.chunk.id: rc for rc in retr.retrieve("kayıt dondurma süresi")}
    assert "100_madde_1" in got
    assert got["200_madde_5"].source == "ref_expansion"


def test_law_level_reference_searches_inside_referenced_law_only(retr):
    seed = [rc for rc in retr.dense_search("yatay geçiş başvuruları") if rc.chunk.id == "100_madde_2"]
    out = retr.expand_refs(seed, retriever_mod.embed_queries(["burs kredi geri ödeme"])[0])
    refs = [rc for rc in out if rc.source == "ref_expansion"]
    assert refs and all(rc.chunk.metadata["mevzuatNo"] == "300" for rc in refs)
    assert refs[0].chunk.id == "300_madde_7"  # alakalı madde, "madde 1" varsayımı değil


def test_retrieve_multi_merges_queries(retr):
    out = retr.retrieve_multi(["kayıt dondurma", "burs kredi geri ödeme"], "kayıt dondurma burs", top_k=4)
    ids = {rc.chunk.id for rc in out}
    assert "100_madde_1" in ids and "300_madde_7" in ids


def test_reindexing_is_idempotent(retr):
    indexer.index_chunks(retr.client, retr.cfg, CHUNKS)
    assert retr.client.count("test").count == len(CHUNKS)


def test_index_resume_only_adds_missing():
    from qdrant_client import QdrantClient

    from rag import indexer
    from rag.config import Config
    from rag.models import Chunk

    c = QdrantClient(":memory:")
    cfg = Config(collection_name="resume")
    chunks = [Chunk(f"1_madde_{i}", f"metin {i}", {"mevzuatNo": "1", "tur": "kanun"}) for i in range(5)]
    orig_dim, orig_embed = indexer.DIM, indexer.embed_documents
    try:
        indexer.DIM = 4
        indexer.embed_documents = lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
        indexer._ensure_collection(c, cfg, recreate=False)
        indexer.index_chunks(c, cfg, chunks[:2])
        assert [x.id for x in indexer._compare(c, cfg, chunks)[0]] == [f"1_madde_{i}" for i in (2, 3, 4)]
        indexer.index_chunks(c, cfg, indexer._compare(c, cfg, chunks)[0])
        assert indexer._compare(c, cfg, chunks) == ([], [])
        chunks[0].metadata["raw_text"] = "yeni metin"  # metni değişen yeniden yazılır, belgeden çıkan silinir
        todo, stale = indexer._compare(c, cfg, chunks[:-1])
        assert [x.id for x in todo] == [chunks[0].id] and stale == [indexer.point_id(chunks[-1].id)]
    finally:
        indexer.DIM, indexer.embed_documents = orig_dim, orig_embed
