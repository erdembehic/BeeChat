from rag.citations import fix_stream, fix_text
from rag.models import Chunk, RetrievedChunk


def _rc(no, text, **meta):
    return RetrievedChunk(Chunk(no, text, {"baslik": "Yönetmelik", "maddeNo": no, "mevzuatNo": "1", **meta}), 1.0, "dense")


SRC = [_rc("7", "Azami süre altı yarıyıldır."), _rc("14", "Ortalama en az 2,00 olmalıdır; 15 inci maddeye bakılır."),
       _rc("22", "AA notu ile geçilen dersler tekrar edilemez.")]


def test_wrong_article_number_is_replaced_by_the_source_record():
    assert fix_text("Ortalama 2,00 olmalıdır (Yönetmelik, Madde 15/b) [2].", SRC).endswith("(Yönetmelik, Madde 14/b) [2].")


def test_wrong_source_number_is_replaced_when_the_text_matches_the_named_article():
    assert fix_text("AA notu ile geçilen dersler tekrar edilemez (Madde 22) [1].", SRC).endswith("(Madde 22) [3].")


def test_correct_provisional_and_ordinary_parentheses_are_untouched():
    for t in ("Süre altı yarıyıldır (Madde 7) [1].", "Çift anadal (ÇAP) öğrencileri", "(Madde 7 ve Madde 14) [1]",
              "yarım (Madde 9", "(Madde 9) [8]"):
        assert fix_text(t, SRC) == t
    assert fix_text("(Geçici Madde 3) [1]", [_rc("5", "x", gecici=True)]) == "(Geçici Madde 3) [1]"


def test_a_bare_number_gets_the_document_and_article_name():
    def f(t):
        return fix_text(t, SRC)
    assert f("Süre altı yarıyıldır [1].") == "Süre altı yarıyıldır (Yönetmelik, Madde 7) [1]."
    assert f("Hak verilir. [2] Madde 14/b\n- Devam [3]") == ("Hak verilir. (Yönetmelik, Madde 14/b) [2]\n"
                                                           "- Devam (Yönetmelik, Madde 22) [3]")
    for t in ("Madde 7'ye göre altı yarıyıldır [1].", "Olur (Madde 7) [1][2].", "Olur (Madde 7) [1], [2]", "bilinmiyor [9]"):
        assert f(t) == t


def test_streaming_gives_the_same_text_and_does_not_hold_everything():
    text = "Çift anadal (ÇAP) için ortalama 2,00 (Yönetmelik, Madde 15) [2]. Sonra devam."
    out = list(fix_stream([("düşünce", "thinking"), *((c, "text") for c in text)], SRC))
    assert out[0] == ("düşünce", "thinking") and len(out) > 30
    assert "".join(t for t, k in out if k == "text") == text.replace("Madde 15", "Madde 14")


def test_document_name_comes_from_the_source_record():
    src = [_rc("4", "Kaybolan diploma", baslik="İSTANBUL TEKNİK ÜNİVERSİTESİ DİPLOMA YÖNETMELİĞİ")]
    assert fix_text("Alınır (Lisans Yönetmeliği, Madde 4) [1].", src) == "Alınır (Diploma Yönetmeliği, Madde 4) [1]."
