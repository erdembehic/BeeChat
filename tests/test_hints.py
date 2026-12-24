import pytest

from rag import hints
from rag.models import Chunk, RetrievedChunk
from rag.retriever import Retriever

LIST = """  a) Kınama: Eylemler şunlardır:
5) Sınavlarda kopyaya teşebbüs etmek,
  c) Bir yarıyıl uzaklaştırma: Eylemler şunlardır:
3) Hırsızlık yapmak,
5) Sınavlarda kopya çekmek veya çektirmek,
6) Seminer ve tezlerinde intihal yapmak,
  ç) İki yarıyıl uzaklaştırma: Eylemler şunlardır:
4) Sınavlarda tehditle kopya çekmek veya başkasının yerine sınava girmek."""


def _rc(cid, text="x", **meta):
    return RetrievedChunk(Chunk(cid, text, {"mevzuatNo": "1", **meta}), 1.0, "dense")


@pytest.fixture
def words_only(monkeypatch):
    """Reranker yalnızca ilk hükmü seçer; gerisi kelimelere kalır."""
    monkeypatch.setattr(hints, "rerank", lambda q, docs, top_n: [(i, 0.0 if not i else -9.0) for i in range(len(docs))])


def test_clauses_split_sentences_and_keep_item_context():
    got = list(hints.clauses("(Değişik:RG-1/1/2020-1) Sınır %70 olarak uygulanır. Ancak en fazla 2.25 kredi alınabilir.\n"
                        "Aşağıdaki öğrenciler listeye alınır:\n  a) Ortalaması 1.80 altında olanlar,\n"
                        "Listeye alınanlar 18 kredi alabilir."))
    assert got == ["Sınır %70 olarak uygulanır.", "Ancak en fazla 2.25 kredi alınabilir.",
                   "Aşağıdaki öğrenciler listeye alınır: a) Ortalaması 1.80 altında olanlar,",
                   "Listeye alınanlar 18 kredi alabilir."]


def test_every_grade_of_an_offence_is_quoted(words_only):
    text = hints.build_hints("Sınavda kopya çekmenin cezası nedir?", [_rc("a", LIST)])
    assert all(x in text for x in ("(a-5)", "(c-5)", "(ç-4)"))


def test_quotes_are_verbatim_and_exceptions_stay_attached(words_only):
    body = "Ücret ödenmezse kayıt yenilenmez. Ancak dört yıl ödenmezse ilişik kesilebilir. Kütüphane her gün açıktır."
    got = [c for _, c in hints.relevant_clauses("Ücret ödenmezse ne olur?", [_rc("a", body)])]
    assert got[:2] == ["Ücret ödenmezse kayıt yenilenmez.", "Ancak dört yıl ödenmezse ilişik kesilebilir."]
    assert all(c in body for c in got)


def test_analysis_quotes_the_whole_item(words_only):
    body = "a) Kaydı dolana ek sınav verilir. Tek derse indiren sınırsız girer.\nb) Kütüphane her gün açıktır."
    q = "Kaydı dolana ek sınav verilir mi?"
    assert not any("sınırsız" in c for _, c in hints.relevant_clauses(q, [_rc("a", body)])[:1])
    assert "sınırsız girer" in hints.build_hints(q, [_rc("a", body)], whole=True)


def test_no_reranker_means_no_hints(monkeypatch):
    monkeypatch.setattr(hints, "rerank", lambda q, docs, top_n: [(i, None) for i in range(len(docs))])
    assert hints.build_hints("Ücret?", [_rc("a", "Ücret her dönem başında ödenir.")]) == ""


def test_staff_articles_are_dropped_unless_asked():
    r = Retriever.__new__(Retriever)
    r._staff_articles = {"m"}
    part = _rc("m__p1", parent_id="m").chunk
    assert r._staff_only("disiplin cezasına itiraz", part)
    assert not r._staff_only("öğretim üyesine verilen ceza", part)
    assert not r._staff_only("disiplin cezasına itiraz", _rc("n").chunk)


def test_grade_is_compared_with_limits_read_from_the_articles():
    text = ("Ağırlıklı genel not ortalaması 1.80'in altında olanlar listeye alınır.\n"
            "Ortalaması 1.90'ın altında olan üçüncü sınıf öğrencileri de alınır.\nMezuniyet için 2,00 ortalama gerekir.\n"
            "4.11.1981 tarihli Kanunun 2.50 sayılı eki uygulanır.")
    out = hints.compare_grades("3. sınıftayım, ortalamam 1,95. 20 kredi alabilir miyim?", [_rc("1_madde_1", text)])
    assert "ALTINDA: 2,00." in out and "üstünde): 1,80; 1,90." in out and "2,50" not in out
    assert "üstünde): 1,80; 1,90; 2,00." in hints.compare_grades("Ortalamam 2.00", [_rc("1_madde_1", text)])


@pytest.mark.parametrize("q", ["Ortalamam düşük", "Ortalamam 1,95 idi, 2,10 oldu", "Dersim 2,50 kredi", "4.11.1981 ortalama"])
def test_no_comparison_without_a_single_grade(q):
    assert hints.compare_grades(q, [_rc("1_madde_1", "Mezuniyet için 2,00 ortalama gerekir.")]) == ""
