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
