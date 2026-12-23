from rag.context import build_context, source_items
from rag.models import Chunk, RetrievedChunk


def rc(madde, source="dense", part=0):
    meta = {"baslik": "Yönetmelik", "maddeNo": madde, "maddeEtiket": f"Madde {madde}"}
    return RetrievedChunk(chunk=Chunk(id=f"y__{madde}__p{part}", content=f"metin {madde}", metadata=meta),
                          score=1.0, source=source)


CHUNKS = [rc(14), rc(14, part=1), rc(44, "ref_expansion"), rc(7), rc(9)]


def test_numbers_match_context_and_parts_share_number():
    ctx = build_context(CHUNKS)
    items = source_items(CHUNKS)
    assert ctx.count('no="1"') == 2 and 'no="4"' in ctx
    for it in items:
        assert f'no="{it["no"]}" belge="Yönetmelik" madde="{it["madde"]}"' in ctx
    assert [i["no"] for i in items] == [1, 3, 4]  # çapraz atıf (2) yalnızca anılırsa gösterilir


def test_only_cited_sources_are_listed():
    items = source_items(CHUNKS, answer="Süre yedi yıldır [2, 4]. Yıl [2024] ve [99] atıf değildir.")
    assert [(i["no"], i["madde"], i["atif"]) for i in items] == [(2, "Madde 44", True), (4, "Madde 9", True)]


def test_each_source_carries_its_article_text_verbatim():
    items = source_items(CHUNKS, answer="x [1]")
    assert items[0]["metin"].split("\n") == [c.chunk.content for c in CHUNKS[:2]]
