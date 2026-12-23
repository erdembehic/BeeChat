import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import prova  # noqa: E402

from tests.test_data import BY_ID  # noqa: E402


def test_document_matches_question_set():
    assert (ROOT / "PROVA.md").read_text(encoding="utf-8") == prova.belge_uret(), "python tools/prova.py --belge"


def test_expected_articles_exist_and_are_recognised_as_sources():
    for s in prova.sorular():
        for m in s["madde"]:
            meta = BY_ID[m].metadata
            assert prova.eslesir(meta["mevzuatNo"], meta["baslik"])
        for p in s["icerik"]:
            assert re.search(p, s["beklenen"], re.I), (s["soru"], p)


def test_grading():
    s = next(x for x in prova.sorular() if x["soru"].startswith("AA "))
    src = [{"belge": BY_ID["22644_madde_22"].metadata["baslik"], "madde": "Madde 22"}]
    assert prova.degerlendir(s, {"sonuc": "ok", "yanit": "Hayır.", "kaynaklar": src})[0] == "✓"
    assert prova.degerlendir(s, {"sonuc": "ok", "yanit": "Evet.", "kaynaklar": src})[0] == "✗"
    assert prova.degerlendir(s, {"sonuc": "ok", "yanit": "Hayır.", "kaynaklar": []})[0] == "✗"
    assert prova.degerlendir({"grup": "engel", "engel": True}, {"sonuc": "ok"})[0] == "?"
