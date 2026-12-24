"""Senato esasları, yönergeler ve enstitü rehberleri (parse_itu.py → parsed_itu/)."""
import json
import re
from pathlib import Path

import pytest

import parse_itu
from rag.chunker import load_chunks
from rag.config import cfg
from rag.context import _url
from rag.knowledge import Knowledge, inherit_scope
from rag.links import internal_refs

EXTRA = json.loads(Path("itu/belgeler.json").read_text(encoding="utf-8"))
CHUNKS = load_chunks(cfg.parsed_senato_dir, tur="senato")


def article(pid):
    parts = [c for c in CHUNKS if c.metadata["parent_id"] == pid]
    return "\n".join(c.content for c in sorted(parts, key=lambda c: c.metadata["part"]))


def test_every_document_is_parsed_and_typed():
    assert {c.metadata["mevzuatNo"] for c in CHUNKS} == set(parse_itu.DOCS)
    assert {c.metadata["tur"] for c in CHUNKS} == {"esas", "rehber", "yok", "yonetmelik"}
    assert not any("_" in slug for slug in parse_itu.DOCS)  # kimlikler "_" ile ayrılır


@pytest.mark.parametrize("path", sorted(Path("parsed_itu").glob("*.json")), ids=lambda p: p.stem)
def test_article_numbers_have_no_gap(path):
    arts = [m for b in json.loads(path.read_text(encoding="utf-8"))["bolumler"] for m in b["maddeler"]]
    nos = {m["no"] for m in arts if not m["gecici"] and isinstance(m["no"], int)}
    absent = {d["ad"]: set(d.get("atlanan", ())) for d in EXTRA}.get(path.stem, set())  # resmî metnin kendisinde olmayanlar
    assert nos | absent == set(range(1, max(nos | absent, default=0) + 1)) and not nos & absent


def test_scanned_percentages_are_read_right():
    text = "\n".join(c.content for c in CHUNKS if c.metadata["mevzuatNo"] == "kktc-kayit-esaslar")
    assert "ücretin %25'ini" in text
    scanned = {d["ad"] for d in EXTRA if d.get("ocr")}
    bad = [c.id for c in CHUNKS if c.metadata["mevzuatNo"] in scanned
           and re.search(r"[“”]0?[1-9]0 ?(?:['’]|oran|burs|ü?ndan)|\b9[06](?:[1-9]\d|50) ?(?:['’]|oran|burs)", c.content)]
    assert not bad


def test_national_framework_is_marked():
    marks = {c.metadata["tur"] for c in CHUNKS if c.metadata["mevzuatNo"].startswith("yok-")}
    assert marks == {"yok"}


def test_graduate_english_rules_are_complete():
    assert "en çok bir takvim yılı süre" in article("lisansustu-esaslar_madde_33")
    assert "en fazla iki yarıyıl içinde yüksek lisans programına başvuran" in article("lisansustu-esaslar_madde_34")
    table = article("ingilizce-sinavlar_madde_b3")
    row = next(x for x in table.split("\n") if x.startswith("Sınav: YDS"))
    assert "(Tezli / 1.öğretim (Tezsiz)): 65 / 100" in row and "Doktora: 65 / 100" in row


def test_outdated_guide_answers_are_left_out():
    text = "\n".join(c.content for c in CHUNKS if c.metadata["tur"] == "rehber")
    assert "%50’sini zorunlu" not in text and "%50'sini zorunlu" not in text  # Senato 19/11/2026-926: %40


def test_expired_amnesty_counts_as_temporary():
    assert all(c.metadata["gecici"] for c in CHUNKS if c.metadata["mevzuatNo"] == "af-7592-esaslar")


def test_madde_n_style_references_are_links():
    refs = dict(internal_refs("Kayıt tarihine kadar Madde 32’de belirtilen koşulları sağlayamayanlar MADDE 33 hükümlerinden yararlanır."))
    assert set(refs) == {"32", "33"}
    assert not internal_refs("2547 sayılı Kanunun 44 üncü maddesi uygulanır.")


def test_only_official_links_are_shown():
    assert _url({"kaynak": "https://www.sis.itu.edu.tr/TR/mevzuat/lisansustu-esaslar.php"})
    assert not _url({"kaynak": "https://itu.edu.tr.example.com/x"})
    assert not _url({"kaynak": "javascript:alert(1)"})


def test_senate_documents_inherit_the_level_of_their_regulation():
    docs = {"1": {"baslik": "LİSANSÜSTÜ EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ", "profil": {"genel": False, "grup": "lisansüstü", "anahtar": ["doktora"]},
                  "maddeler": {}}}
    scope = {"1": [("lisansüst",), ("doktor",), ("teslim",)]}
    out = inherit_scope(scope, docs, {"a": {"baslik": "DOKTORA YÖNERGESİ"}, "b": {"baslik": "PROJE TESLİMİ ESASLARI"}})
    assert out == {"a": sorted(scope["1"])}
    life = {"baslik": "YURT YÖNERGESİ", "profil": {"genel": False, "anahtar": ["barınma"]}}
    out = inherit_scope(scope, docs, {"yurt": {**life, "yasam": True}, "personel": {**life, "idari": True},
                                      "kktc": {**life, "yasam": True, "kapsam": ["kktc"]}})
    assert out == {"personel": [("barınm",)], "kktc": [("kktc",)]}  # yurt yönergesi her soruda aranır


def test_undergraduate_documents_step_back_for_graduate_questions():
    k = Knowledge(undergrad={"22644"}, graduate=[("yüksek", "lisans"), ("doktor",)])
    assert k.other_level("yüksek lisansta cb aldım", "22644")
    assert not k.other_level("lisanstan doktoraya geçiş", "22644")
    assert not k.other_level("cb aldım", "22644")


def test_guide_level_headings_stay_with_their_rule():
    text = article("rehber-lisansustu-basvuru_madde_b6")
    assert "Doktora: Sınav sonuç belgesi olmayan adaylar" in text and "Yüksek lisans: Kayıt hakkı kazanıp" in text
    assert "Hızlı bağlantılar" not in text
