"""NVIDIA katalog değişikliklerine dayanıklılık: boyut algılama, input_type geri dönüşü,
rerank'sız çalışma, düşünen modelde sınıflandırıcı."""
from types import SimpleNamespace

import httpx
import openai
import pytest

from rag import config, embedder, guard, reranker_api
from rag.llm import LLMResponse
from rag.models import Chunk, RetrievedChunk
from rag.retriever import Retriever


class FakeEmbeddings:
    def __init__(self, reject_extra: bool, dim: int = 7):
        self.reject_extra, self.dim, self.calls = reject_extra, dim, []

    def create(self, input, model, encoding_format, extra_body=None):
        self.calls.append(extra_body)
        if extra_body and self.reject_extra:
            req = httpx.Request("POST", "https://x")
            raise openai.BadRequestError("input_type desteklenmiyor", response=httpx.Response(400, request=req),
                                         body=None)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * self.dim) for _ in input])


@pytest.fixture()
def fake_embed(monkeypatch):
    def make(reject_extra):
        fake = FakeEmbeddings(reject_extra)
        monkeypatch.setattr(embedder.nvidia, "embed_client", lambda: SimpleNamespace(embeddings=fake))
        monkeypatch.setattr(embedder, "_state", {"extra": True, "dim": None})
        monkeypatch.setattr(embedder, "LOCAL", False)
        monkeypatch.setattr(embedder.nvidia.gate, "acquire", lambda timeout: None)
        return fake
    return make


def test_dim_is_learned_from_model(fake_embed):
    fake = fake_embed(reject_extra=False)
    assert embedder.dim() == 7
    assert fake.calls[0]["input_type"] == "query"


def test_input_type_falls_back_once(fake_embed):
    fake = fake_embed(reject_extra=True)
    assert len(embedder.embed_documents(["a", "b"])) == 2
    assert len(embedder.embed_documents(["c"])) == 1
    assert fake.calls == [{"input_type": "passage", "truncate": "END"}, None, None]


def test_collection_name_follows_embedding_model(monkeypatch):
    monkeypatch.delenv("COLLECTION_NAME", raising=False)
    monkeypatch.delenv("LOCAL_EMBED_MODEL", raising=False)
    monkeypatch.delenv("EMBED_PROVIDER", raising=False)
    assert config.Config().collection_name == "mevzuat_v2__intfloat_multilingual_e5_base"
    monkeypatch.setenv("EMBED_PROVIDER", "nvidia")
    monkeypatch.setenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
    assert config.Config().collection_name == "mevzuat_v2__nvidia_nemotron_3_5_embed_1b"
    monkeypatch.setenv("EMBED_MODEL", "snowflake/arctic-embed-l")
    assert config.Config().collection_name == "mevzuat_v2__snowflake_arctic_embed_l"


def test_rerank_disabled_keeps_first_stage_order(monkeypatch):
    monkeypatch.setattr(reranker_api, "DISABLED", True)
    from rag import retriever as retr_mod
    monkeypatch.setattr(retr_mod, "rerank", reranker_api.rerank)
    cands = [RetrievedChunk(Chunk(f"1_madde_{i}", "x", {}), s, "dense") for i, s in enumerate([0.8, 0.6, 0.4])]
    cands += [RetrievedChunk(Chunk(f"2547_madde_{i}", "x", {}), 0.0, "ref_expansion") for i in range(5)]
    out = Retriever.__new__(Retriever)
    out.cfg = config.Config(rerank_top_k=2, refs_without_rerank=2)
    res = out.rerank_chunks("soru", cands)
    assert [(r.chunk.id, r.score) for r in res] == [
        ("1_madde_0", 0.8), ("1_madde_1", 0.6), ("2547_madde_0", 0.0), ("2547_madde_1", 0.0)]


def test_rerank_gone_endpoint_disables_itself(monkeypatch):
    monkeypatch.setattr(reranker_api, "DISABLED", False)
    monkeypatch.setattr(reranker_api, "PROVIDER", "http")
    monkeypatch.setattr(reranker_api, "URL", "https://example.invalid/rerank")
    monkeypatch.setattr(reranker_api.nvidia, "nvidia_key", lambda: "k")
    monkeypatch.setattr(reranker_api.nvidia.gate, "acquire", lambda timeout: None)
    monkeypatch.setattr(reranker_api._http, "post", lambda *a, **kw: httpx.Response(410))
    assert reranker_api.rerank("q", ["a", "b", "c"], 2) == [(0, None), (1, None)]
    assert reranker_api.DISABLED is True


@pytest.mark.parametrize("raw,allowed,category", [
    ("**KONU_DISI**", False, "off_topic"),
    ("Sınıf: MEVZUAT", True, "ok"),
    ("MANİPÜLASYON.", False, "manipulation"),
])
def test_classifier_parses_decorated_labels(monkeypatch, raw, allowed, category):
    monkeypatch.setattr(guard, "GUARD_LLM", True)
    monkeypatch.setattr(guard, "_classify_cache", guard.TTLCache(8, 60))
    monkeypatch.setattr(guard.llm, "complete", lambda *a, **kw: LLMResponse(raw, "uzun düşünce"))
    v = guard.classify_query("soru")
    assert (v.allowed, v.category) == (allowed, category)


def test_classifier_empty_answer_fails_open_with_budget(monkeypatch):
    seen = {}

    def complete(*a, **kw):
        seen.update(kw)
        return LLMResponse("", "düşünce bütçeyi bitirdi")

    monkeypatch.setattr(guard, "GUARD_LLM", True)
    monkeypatch.setattr(guard, "_classify_cache", guard.TTLCache(8, 60))
    monkeypatch.setattr(guard.llm, "complete", complete)
    assert guard.classify_query("soru").allowed
    assert seen["max_tokens"] >= 256  # düşünen modele yer bırakılır
