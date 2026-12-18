from rag.chunker import MAX_CHARS, load_all_chunks
from rag.config import cfg
from rag.ids import point_id

CHUNKS = load_all_chunks(cfg)
BY_ID = {c.id: c for c in CHUNKS}


def test_point_id_is_deterministic_across_processes():
    assert point_id("2547_madde_44") == "e48e1c29-39f8-506f-9de3-9e90ebe35d0b"


def test_chunk_ids_are_unique():
    assert len(BY_ID) == len(CHUNKS)


def test_gecici_madde_does_not_overwrite_regular_madde():
    assert "15846_madde_1" in BY_ID
    assert any(c.metadata["gecici"] and c.id.startswith("15846_gecici_") for c in CHUNKS)


def test_header_leak_removed():
    assert not any("MEVZUAT NO:" in c.content or "=====" in c.content for c in CHUNKS)


def test_chunks_are_size_bounded():
    assert max(len(c.content) for c in CHUNKS) <= MAX_CHARS + 100


def test_no_empty_mulga_chunks():
    assert not any(c.content.lstrip("( ").lower().startswith("mülga") and len(c.content) < 250 for c in CHUNKS)


def test_madde_without_space_is_parsed():
    # Kaynakta "MADDE10 –" biçiminde yazılmış İTÜ Lisans Yönetmeliği madde 10
    assert "22644_madde_10" in BY_ID


def test_refs_only_on_first_part_and_deduplicated():
    for c in CHUNKS:
        if c.metadata["part"] > 0:
            assert c.metadata["atiflar_list"] == []
        keys = [(a["no"], a["madde"]) for a in c.metadata["atiflar_list"]]
        assert len(keys) == len(set(keys))


def test_regulation_titles_are_full_unique_and_itu_only():
    titles = {c.metadata["mevzuatNo"]: c.metadata["baslik"] for c in CHUNKS if c.metadata["tur"] == "yonetmelik"}
    assert all(t.startswith("İSTANBUL TEKNİK ÜNİVERSİTESİ") for t in titles.values())
    assert len(set(titles.values())) == len(titles)
    assert titles["22644"] == "İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANS EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ"
    assert "31538" not in titles  # Ankara Müzik ve Güzel Sanatlar Üniversitesi yönetmeliği


def test_every_chunk_links_to_official_text():
    for c in CHUNKS:
        assert c.metadata["kaynak"].startswith("https://www.mevzuat.gov.tr/mevzuat?MevzuatNo="), c.id
        assert f"MevzuatNo={c.metadata['mevzuatNo']}&" in c.metadata["kaynak"], c.id
