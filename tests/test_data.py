import json
import re
from pathlib import Path

import pytest

from rag.chunker import MAX_CHARS, load_all_chunks
from rag.config import cfg
from rag.ids import point_id

ROOT = Path(__file__).resolve().parent.parent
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
    assert not any(c.content.lstrip("( ").lower().startswith("mülga") and len(c.content) < 250 and c.metadata["parts"] == 1 for c in CHUNKS)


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
    titles = {c.metadata["mevzuatNo"]: c.metadata["baslik"] for c in CHUNKS if c.metadata["mevzuatNo"].isdigit()
              and c.metadata["tur"] == "yonetmelik"}
    assert all(t.startswith("İSTANBUL TEKNİK ÜNİVERSİTESİ") for t in titles.values())
    assert len(set(titles.values())) == len(titles)
    assert titles["22644"] == "İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANS EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ"
    assert "31538" not in titles  # Ankara Müzik ve Güzel Sanatlar Üniversitesi yönetmeliği


def test_every_chunk_links_to_official_text():
    for c in CHUNKS:
        if not c.metadata["mevzuatNo"].isdigit():
            assert re.match(r"https://(\w+\.)*itu\.edu\.tr/|https://www\.mevzuat\.gov\.tr/", c.metadata["kaynak"]), c.id
            continue
        assert c.metadata["kaynak"].startswith("https://www.mevzuat.gov.tr/mevzuat?MevzuatNo="), c.id
        assert f"MevzuatNo={c.metadata['mevzuatNo']}&" in c.metadata["kaynak"], c.id


def _article(base):
    return "\n".join(c.content for c in CHUNKS if c.metadata["parent_id"] == base)


def test_offences_stay_under_their_penalty():
    # 2547 md.54: alt bentler kendi cezasının altında kalmalı, yoksa eylem yanlış cezayla eşleşir
    t = _article("2547_madde_54")
    order = ["a) Kınama:", "Sınavlarda kopyaya teşebbüs etmek", "b) Yükseköğretim kurumundan bir haftadan bir aya",
             "c) Yükseköğretim kurumundan bir yarıyıl", "ç) Yükseköğretim kurumundan iki yarıyıl"]
    pos = [t.index(x) for x in order]
    assert pos == sorted(pos)
    cheat = t.index("Sınavlarda kopya çekmek")
    assert pos[3] < cheat < pos[4]


def test_heading_belongs_to_the_following_article():
    assert BY_ID["22644_madde_14"].metadata["maddeBaslik"] == "Öğretim süresi ve şekli"
    assert "Öğretim süresi ve şekli" not in _article("22644_madde_13")
    assert BY_ID["22644_madde_14"].metadata["aramaBasligi"].startswith("İTÜ Lisans Eğitim")


_SIGN = re.compile(r"^\s*(?:(?:ek|geçici|mükerrer)\s+)*madde\s*[\dI]+(?:\s*/\s*\w+)?[-–—.\s]*|^\s*\(?\d+\)\s*|^\s*[a-zçğıöşü]\)\s*", re.I)


def _letters(s: str) -> str:
    return re.sub(r"[^a-zçğıöşü0-9]", "", s.replace("İ", "i").replace("I", "ı").lower())


@pytest.mark.parametrize("source,parsed", [("mevzuat", "parsed"), ("external", "parsed_external")])
def test_no_source_line_is_lost(source, parsed):
    """Kaynaktaki her uzun satır ayrıştırılmış metinde de var ("Madde 22 –" + alt satırda başlayan metin kaybolmuştu)."""
    lost = []
    for f in sorted((ROOT / source).glob("*.txt")):
        d = json.loads((ROOT / parsed / f"{f.name.split('_')[0]}.json").read_text(encoding="utf-8"))
        text = _letters(json.dumps([[b["baslik"], b["altBaslik"], [[m["baslik"], [[x["metin"], [y["metin"] for y in x["bentler"]]]
                                    for x in m["fikralar"]]] for m in b["maddeler"]]] for b in d["bolumler"]], ensure_ascii=False)
                        .replace("\\n", " "))
        for line in re.split("={20,}\n", f.read_text(encoding="utf-8"), maxsplit=1)[-1].split("\n"):
            for _ in range(3):
                line = _SIGN.sub("", line)
            if len(line.split()) >= 8 and not line.isupper() and _letters(line) not in text and not re.search(r"Resmî Gazete|Düstur|(Kararnamenin|Kanununun) Tarihi", line):
                lost.append((f.name[:12], line[:80]))
    assert not lost, (len(lost), lost[:5])


def test_added_articles_keep_their_own_number():
    assert BY_ID["2547_madde_ek23"].metadata["maddeEtiket"] == "Ek Madde 23"
    assert "bilimsel araştırmalar" in BY_ID["2547_madde_22"].content
    assert "diploma düzenlenir" in BY_ID["7164_madde_2"].content
