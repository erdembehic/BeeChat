import json
from pathlib import Path

from rag.hints import build_hints, matching_items
from rag.models import Chunk, RetrievedChunk

LIST = """  a) Kınama: Eylemler şunlardır:
5) Sınavlarda kopyaya teşebbüs etmek,
  c) Bir yarıyıl uzaklaştırma: Eylemler şunlardır:
3) Hırsızlık yapmak,
5) Sınavlarda kopya çekmek veya çektirmek,
6) Seminer ve tezlerinde intihal yapmak,
  ç) İki yarıyıl uzaklaştırma: Eylemler şunlardır:
4) Sınavlarda tehditle kopya çekmek veya başkasının yerine sınava girmek."""


def _rc(cid, text="x"):
    return RetrievedChunk(Chunk(cid, text, {"mevzuatNo": "1"}), 1.0, "dense")


def test_all_grades_of_an_offence_are_listed():
    for q in ("Sınavda kopya çekmenin cezası nedir?", "kopya çekerken yakalandım napcam"):
        assert len(matching_items(q, [_rc("a", LIST)])) == 3
    assert matching_items("İntihal yaparsam cezası ne?", [_rc("a", LIST)]) == [
        "Seminer ve tezlerinde intihal yapmak → Bir yarıyıl uzaklaştırma (c-6)"]
    assert matching_items("Kaydımı dondurabilir miyim?", [_rc("a", LIST)]) == []


def test_notes_only_for_matching_question_and_article():
    m14 = [_rc("22644_madde_14")]
    assert "3 yarıyıl" in build_hints("7 yılım doldu, 4 dersim kaldı", m14)
    assert build_hints("Devam zorunluluğu yüzde kaç?", m14) == ""
    assert build_hints("7 yılım doldu", [_rc("1_madde_1")]) == ""
    assert build_hints("Lisansta azami öğrenim süresi kaç yıl?", m14) == ""
    assert "3 yarıyıl" in build_hints("Azami süre dolunca mezun olamazsam ne olur?", m14)
    assert "Madde 15" in build_hints("Üstten ders alabilir miyim?", [])


def test_notes_still_match_the_regulation_text():
    """Mevzuat güncellenip bu cümleler değişirse rag/hints.py özetleri de gözden geçirilmeli."""
    itu = json.dumps(json.loads(Path("parsed/22644.json").read_text(encoding="utf-8")), ensure_ascii=False)
    kanun = json.dumps(json.loads(Path("parsed_external/2547.json").read_text(encoding="utf-8")), ensure_ascii=False)
    assert "ört yıl üst üste" in itu
    assert "iki hafta içerisinde kayıt yaptırdığı bir dersten tümüyle çekilebilir" in itu
    assert "bir yarıyılda en fazla bir ders, lisans öğretimi süresi içerisinde en fazla yedi dersten" in itu
    assert "ön şartlarını sağladıkları dersleri yarıyıl gözetmeksizin alabilirler" in itu
    for s in ("en fazla beş veya en az iki derse indirenlere üç yarıyıl", "sınırsız sınav hakkından yararlanır",
              "ön koşulsuz veya ön koşulunu sağladıkları dersleri çakışmamak",
              "hiç alınmamış veya alınıp da bir kez sınava girme hakkı elde edilememiş dersler için ek sınav hakları kullanılamaz"):
        assert s in itu
    for s in ("ek sınavları almadan beş derse kadar başarısız olan öğrencilere dört yarıyıl", "başarısız oldukları veya alamadıkları",
              "on beş gün içinde üniversite yönetim kuruluna itiraz edilebilir"):
        assert s in kanun


def test_everyday_acts_map_to_the_legal_wording():
    text = ("  b) Bir aya kadar uzaklaştırma: Eylemler şunlardır:\n5) Personelin şeref ve haysiyetini zedeleyen eylemlerde bulunmak,\n"
            "  c) Bir yarıyıl uzaklaştırma: Eylemler şunlardır:\n2) Personele veya öğrencilere fiili saldırıda bulunmak,")
    assert "b-5" in matching_items("Hocaya hakaret ettim cezası ne?", [_rc("a", text)])[0]
    assert "c-2" in matching_items("Arkadaşıma vurdum", [_rc("a", text)])[0]


def test_final_note_and_staff_article():
    from rag.retriever import Retriever
    assert "mazeret sınavına" in build_hints("Final sınavına girmezsem ne olur?", [])
    assert build_hints("Final sınavı ne zaman?", []) == ""
    c = Chunk("2547_madde_53", "x", {"mevzuatNo": "2547"})
    assert Retriever._staff_only("disiplin cezasına itiraz", c)
    assert not Retriever._staff_only("öğretim üyesine verilen ceza", c) and not Retriever._staff_only("madde 53 ne diyor", c)
