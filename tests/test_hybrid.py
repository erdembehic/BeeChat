import pytest

from rag import jargon
from rag.lexical import BM25, stems
from rag.models import Chunk
from rag.retriever import Retriever
from tests.test_retriever import _chunk, retr  # noqa: F401  (fixture)


def test_bm25_prefers_exact_terms_and_handles_turkish_case():
    bm = BM25(["GÖZETİM LİSTESİ öğrencileri", "yaz öğretimi kredisi", "sınav takvimi"])
    assert bm.scores("gözetim listesine kim girer").argmax() == 0
    assert stems("İzin IŞIK") == ["izin", "ışık"]
    assert BM25([]).scores("x").size == 0


def test_jargon_adds_official_terms_only_when_needed():
    out = jargon.expand("Finali kaçırdım, kaydımı dondurabilir miyim?")
    assert out.startswith("Finali kaçırdım") and "yarıyıl sonu sınavı" in out and "yarıyıl izin" in out
    assert jargon.expand("Danışmanımı değiştirebilir miyim?") == "Danışmanımı değiştirebilir miyim?"


def _part(law, no, i, n, text):
    c = _chunk(law, no, text)
    c.metadata.update(part=i, parts=n)
    if i:
        c.id += f"__p{i}"
    return c


@pytest.mark.parametrize("limit,expected", [
    (1000, "birinci kısım\nkopya cezası\nüçüncü kısım"),
    (26, "[…]\nkopya cezası\nüçüncü kısım"),
])
def test_hit_is_expanded_to_whole_article(retr, limit, expected):  # noqa: F811
    from rag import indexer
    parts = [_part("900", 1, 0, 3, "birinci kısım"), _part("900", 1, 1, 3, "[Madde 1 devamı]\nkopya cezası"),
             _part("900", 1, 2, 3, "[Madde 1 devamı]\nüçüncü kısım")]
    indexer.index_chunks(retr.client, retr.cfg, parts)
    retr.cfg.article_chars = limit if limit > 100 else 58
    hit = next(rc for rc in retr.retrieve("900 kopya cezası") if rc.chunk.id == "900_madde_1")
    assert hit.chunk.content == expected


def test_other_laws_are_penalised_unless_named():
    def law(no, title):
        return Chunk("x", "", {"mevzuatNo": no, "baslik": title, "tur": "kanun"})
    tmk = law("4721", "Türk Medeni Kanunu")
    assert Retriever._other_law("kaydım silinir mi", tmk)
    assert not Retriever._other_law("medeni kanuna göre ayrılık", tmk)
    assert not Retriever._other_law("4721 sayılı kanun", tmk)
    assert not Retriever._other_law("kaydım silinir mi", law("2547", "Yükseköğretim Kanunu"))


def test_unrelated_laws_are_dropped_but_references_stay(monkeypatch):
    from rag import retriever as mod
    from rag.config import Config
    from rag.models import RetrievedChunk

    def rc(cid, no, tur, source="dense"):
        return RetrievedChunk(Chunk(cid, "x", {"mevzuatNo": no, "baslik": "Avukatlık Kanunu", "tur": tur}), 1.0, source)

    r = mod.Retriever.__new__(mod.Retriever)
    r.cfg = Config()
    cands = [rc("a", "22644", "yonetmelik"), rc("b", "1136", "kanun"), rc("c", "1136", "kanun", "ref_expansion")]
    monkeypatch.setattr(mod, "rerank", lambda q, d, top_n: [(i, 5.0) for i in range(len(d))])
    assert [x.chunk.id for x in r.rerank_chunks("itiraz süresi", cands)] == ["a", "c"]
    assert len(r.rerank_chunks("avukatlık kanunu itiraz", cands)) == 3


def test_expired_provisional_articles_need_an_amnesty_question():
    c = Chunk("g", "x", {"mevzuatNo": "2547", "tur": "kanun", "gecici": True})
    assert Retriever._expired("devamsızlıktan kalırsam ne olur", c)
    assert not Retriever._expired("öğrenci affı var mı", c) and not Retriever._expired("af çıkar mı", c)
    assert "VF" in jargon.expand("Derse devam etmezsem ne olur?")


def test_penalty_items_carry_their_penalty():
    from rag.context import label_items
    text = ("  c) Bir yarıyıl uzaklaştırma: Öğrenciye bildirilir. Eylemler şunlardır:\n1) İşgal,\n2) (İptal alt bent: x)\n"
            "5) Kopya çekmek,\n  ç) İki yarıyıl uzaklaştırma: Eylemler şunlardır:\n4) Tehditle kopya çekmek.\n  d) Başka metin.\n1) Madde")
    assert label_items(text).split("\n") == [
        "  c) Bir yarıyıl uzaklaştırma: Öğrenciye bildirilir. Eylemler şunlardır:", "1) İşgal → Bir yarıyıl uzaklaştırma (c-1)",
        "2) (İptal alt bent: x)", "5) Kopya çekmek → Bir yarıyıl uzaklaştırma (c-5)",
        "  ç) İki yarıyıl uzaklaştırma: Eylemler şunlardır:", "4) Tehditle kopya çekmek → İki yarıyıl uzaklaştırma (ç-4)",
        "  d) Başka metin.", "1) Madde"]


def test_a_word_shared_with_a_law_name_does_not_name_the_law():
    c = Chunk("t", "x", {"mevzuatNo": "5237", "tur": "kanun", "baslik": "Türk Ceza Kanunu"})
    assert Retriever._other_law("afiş assam ceza alır mıyım", c)
    assert not Retriever._other_law("ceza kanununda hırsızlık", c)
