import json

import pytest
from qdrant_client import QdrantClient
from test_retriever import CHUNKS, DIM, _vec, retr  # noqa: F401

from rag import indexer, knowledge, retriever as retriever_mod
from rag.config import Config
from rag.knowledge_build import check, numbers, parse_links, segments, snap, uncovered
from rag.links import Evidence, internal_refs


@pytest.mark.parametrize("text,want", [
    ("Her öğrenci 14 üncü maddenin ikinci fıkrasında tanımlanan çalışmalara yazılır.", ["14"]),
    ("bu Yönetmeliğin 17 nci maddesinin ikinci fıkrası", ["17"]),
    ("14 üncü, 44 üncü ve 46 ncı maddelerine göre", ["14", "44", "46"]),
    ("2547 sayılı Kanunun 44 üncü maddesi uyarınca", []),
    ("2547 sayılı Yükseköğretim Kanununun 7 nci maddesinin (d) bendi ile 14 üncü maddesine dayanılarak", []),
    ("Anayasanın 132 nci maddesi uyarınca", []),
    ("2547 sayılı Kanunun ek 9 uncu maddesi", []),
    ("Lisans Yönetmeliğinin 9 uncu maddesi. Bu durumda 12 nci madde uygulanır.", ["12"]),
])
def test_internal_refs(text, want):
    assert [no for no, _ in internal_refs(text)] == want


ART = "Kredi yükü en çok 22 kredidir. Daha fazlası için en az 2.25 ortalama aranır. Ders on beş gün içinde bırakılır."


def rule(no, sonuc, alinti, **kw):
    return {"no": no, "sonuc": sonuc, "alinti": alinti, **kw}


def test_rules_without_verbatim_quote_or_with_new_numbers_are_dropped():
    d = {"kurallar": [
        rule(1, "En çok 22 kredi", "Kredi yükü en çok 22 kredidir."),
        rule(2, "En çok 30 kredi", "Kredi yükü en çok 22 kredidir."),
        rule(3, "Burs kesilir", "Bursu kesilen öğrenci geri öder."),
        rule(4, "15 gün içinde bırakılır", "Ders on beş gün içinde bırakılır.")],
        "sorular": [{"soru": "Dersi ne zaman bırakabilirim?", "kural": 4}, {"soru": "Burs?", "kural": 3}]}
    got, errors = check(d, ART)
    assert [r["sonuc"] for r in got["kurallar"]] == ["En çok 22 kredi", "15 gün içinde bırakılır"]
    assert [q["kural"] for q in got["sorular"]] == [2, None]
    assert len(errors) == 2


def test_quote_is_snapped_to_source_and_gaps_are_reported():
    assert snap("Daha fazlası için en az 2,25 ortalaması aranır", ART) == "Daha fazlası için en az 2.25 ortalama aranır."
    assert uncovered(ART, [{"alinti": "Kredi yükü en çok 22 kredidir."}, {"alinti": "Ders on beş gün içinde bırakılır"}]) \
        == ["Daha fazlası için en az 2.25 ortalama aranır."]
    assert numbers("yirmi beş gün, 2.50 ve %70") >= {"25", "2.5", "70"}


def test_segments_repeat_the_list_stem():
    text = "Cezalar şunlardır:\n" + "\n".join(f"{x}) " + "fiil " * 60 for x in "abcdef")
    parts = segments(text, 700)
    assert len(parts) > 1 and all(p.startswith("Cezalar şunlardır:") for p in parts)


def test_parse_links_ignores_unknown_ids_and_kinds():
    raw = '{"baglar":[{"a":"A1","b":"B1","tur":"istisna"},{"a":"A1","b":"B9","tur":"istisna"},{"a":"A1","b":"A2","tur":"benzer"}]}'
    assert parse_links(raw, {"A1": "x#1", "A2": "x#2", "B1": "y#1"}) == [{"a": "x#1", "b": "y#1", "tur": "istisna"}]


@pytest.fixture()
def bilgi(tmp_path, monkeypatch):
    (tmp_path / "100.json").write_text(json.dumps({"baslik": "Kanun 100", "maddeler": {
        "100_madde_1": {"etiket": "Madde 1", "kurallar": [rule(1, "iki yarıyıl", "kayıt dondurma süresi iki yarıyıldır")],
                        "sorular": [{"soru": "okula ara verebilir miyim", "kural": 1}]},
        "100_madde_2": {"etiket": "Madde 2", "kurallar": [rule(1, "takvim", "yatay geçiş başvuruları takvimdedir")], "sorular": []}},
        "baglar": [{"a": "100_madde_1#1", "b": "100_madde_2#1", "tur": "sonraki"},
                   {"a": "100_madde_1#1", "b": "100_madde_9#1", "tur": "istisna"}]}), encoding="utf-8")
    k = knowledge.load(tmp_path)
    for mod in (indexer, retriever_mod):
        monkeypatch.setattr(mod, "knowledge", lambda: k)
    return k


def test_links_are_two_way_and_validated(bilgi):
    assert bilgi.links == {"100_madde_1#1": [("100_madde_2#1", "sonraki")], "100_madde_2#1": [("100_madde_1#1", "-sonraki")]}
    assert bilgi.articles["100_madde_2"] == {"100_madde_1": 1}
    assert bilgi.related("100_madde_1") == [{"belge": "Kanun 100", "madde": "Madde 2", "iliski": "sürecin diğer aşaması",
                                             "alinti": "yatay geçiş başvuruları takvimdedir"}]
    assert bilgi.rules_of("100_madde_1", "Kayıt dondurma süresi iki yarıyıldır.") == ["100_madde_1#1"]


def test_student_question_finds_article_with_no_shared_word(retr, bilgi, monkeypatch):  # noqa: F811
    monkeypatch.setattr(indexer, "embed_queries", lambda texts: [_vec(t) for t in texts])
    assert indexer.index_questions(retr.client, retr.cfg, CHUNKS) == 1
    assert indexer.index_questions(retr.client, retr.cfg, CHUNKS) == 1  # ikinci çalıştırma yinelemez
    retr.cfg.rerank_top_k = 1
    hits = retr.retrieve("okula ara verebilir miyim")
    assert hits[0].chunk.id == "100_madde_1"
    assert "100_madde_2" in {rc.chunk.id for rc in hits if rc.source == "ref_expansion"}  # bağlı madde de geldi


def test_removed_questions_leave_the_index(bilgi, monkeypatch):
    monkeypatch.setattr(indexer, "embed_queries", lambda texts: [_vec(t) for t in texts])
    monkeypatch.setattr(indexer, "DIM", DIM)
    client, cfg = QdrantClient(":memory:"), Config(collection_name="t")
    indexer.index_questions(client, cfg, CHUNKS, bilgi)
    bilgi.questions[:] = [("izin alabilir miyim", "100_madde_1", None)]
    indexer.index_questions(client, cfg, CHUNKS, bilgi)
    assert [p.payload["soru"] for p in client.scroll(indexer.questions_name(cfg))[0]] == ["izin alabilir miyim"]


def test_cross_article_link_needs_evidence_in_the_text():
    e = Evidence({"1_madde_4#1": "Gözetim listesi: 21 inci maddede belirtilen öğrenciler",
                  "1_madde_21#1": "ortalaması 1.80 altında olan öğrenci", "1_madde_17#1": "gözetim listesinde bulunan öğrenci",
                  "1_madde_30#1": "ortalama iki hane ile gösterilir"})
    assert e.of("1_madde_4#1", "1_madde_21#1") == "atıf"
    assert e.of("1_madde_4#1", "1_madde_17#1") == "gözet liste"
    assert e.of("1_madde_4#1", "1_madde_30#1") == ""


def test_hint_brings_the_linked_clause_of_another_article(monkeypatch):
    from test_hints import _rc

    from rag import hints
    texts = {f"1_madde_{n}": t for n, t in {
        17: "Kredi yükü en çok 22 kredi olabilir.", 2: "Amaç hükmü burada yazılıdır.", 3: "Kapsam hükmü burada yazılıdır.",
        23: "Mezun olacak öğrenciye kredi sınırı aranmaz. Başka bir konu daha düzenlenir."}.items()}
    k = knowledge.Knowledge(links={"1_madde_17#1": [("1_madde_23#1", "istisna")]},
                            quotes={p: [(f"{p}#1", knowledge.norm(t.split(". ")[0]))] for p, t in texts.items()})
    monkeypatch.setattr(hints, "knowledge", lambda: k)
    monkeypatch.setattr(hints, "rerank", lambda q, docs, top_n: [(0, 5.0)] + [(i, -9.0) for i in range(1, len(docs))])
    chunks = [_rc(p, t) for p, t in texts.items()]
    for c, p in zip(chunks, texts):
        c.chunk.metadata["parent_id"] = p
    found = hints.relevant_clauses("kaç kredi alabilirim", chunks)
    assert (4, "Mezun olacak öğrenciye kredi sınırı aranmaz.") in found
    assert all("Başka bir konu" not in c for _, c in found)


def test_glossary_and_scope_come_from_the_documents(tmp_path):
    def doc(baslik, genel, quote, grup=""):
        return {"baslik": baslik, "profil": {"genel": genel, "grup": grup, "anahtar": []}, "baglar": [], "maddeler": {
            f"{baslik}_madde_1": {"etiket": "Madde 1", "kurallar": [rule(1, "x", quote)], "sorular": []}}}
    files = {"1": doc("LİSANS YÖNETMELİĞİ", True, "yarıyıl sonu sınavına girilir, ders kredisi yazılır"),
             "2": doc("DENİZCİLİK FAKÜLTESİ LİSANS YÖNETMELİĞİ", False, "uniforma giyilir")}
    for no, d in files.items():
        (tmp_path / f"{no}.json").write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "sozluk.json").write_text(json.dumps([
        {"ogrenci": "final", "terim": "yarıyıl sonu sınavı", "oy": 3}, {"ogrenci": "harç", "terim": "katkı payı", "oy": 2},
        {"ogrenci": "gider", "terim": "tekrar al", "oy": 1}]), encoding="utf-8")
    scope = {no: [" ".join(x) for x in v] for no, v in knowledge.derive_scope(files).items()}
    (tmp_path / "kapsam.json").write_text(json.dumps(scope), encoding="utf-8")
    k = knowledge.load(tmp_path)
    assert k.expand("Finale girmedim, harcımı ödedim") == "Finale girmedim, harcımı ödedim (yarıyıl sonu sınavı, katkı payı)"
    assert k.expand("okula gider") == "okula gider"  # tek oylu öneri kullanılmaz
    assert k.off_program("kaç ders alabilirim", "2") and not k.off_program("denizcilikte kaç ders alabilirim", "2")
    assert not k.off_program("kaç ders alabilirim", "1")
