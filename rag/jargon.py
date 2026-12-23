"""Öğrenci dili → mevzuat dili. Yönetmelikler "final", "harç", "kayıt dondurma" demez; arama sorgusuna
resmî karşılıkları eklenir. Yalnızca aramada kullanılır, LLM'e ve kullanıcıya giden metin değişmez."""
from __future__ import annotations

import re

# (kelime başı kalıbı, eklenecek resmî terimler)
_TERMS: list[tuple[str, str]] = [
    (r"final", "yarıyıl sonu sınavı"),
    (r"vize(?!siz)", "yarıyıl içi sınavı ara sınav"),
    (r"rapor(um|lu|la)", "mazeret sağlık raporu mazeret sınavı"),
    (r"(harç|harc)", "öğrenci katkı payı öğrenim ücreti"),
    (r"(dondur|donduru)", "izin hakların saklı tutulması yarıyıl izin"),
    (r"(gno|agno|not ortalama|ortalama)", "ağırlıklı genel not ortalaması"),
    (r"(mezun|mezuniyet)", "öğretimi bitirme diploma mezuniyet için en az genel not ortalaması"),
    (r"(atıl(ır|dı|ma|aca)|okuldan at)", "ilişik kesme ilişiği kesilir"),
    (r"kayd\w* sil", "ilişik kesme ilişiği kesilir"),
    (r"(çap|çift ana ?dal)\b", "çift anadal programı"),
    (r"bitirme (proje|ödev|tez)", "tasarım projesi diploma projesi"),
    (r"yaz (okul|dönem)", "yaz öğretimi"),
    (r"(erasmus|exchange|değişim)", "öğrenci değişim programı yurt dışı"),
    (r"(master|yükseklisans)", "yüksek lisans"),
    (r"(asker)", "askere alınma izin"),
    (r"(devamsızlı|yoklama|ders\w* (devam et|git|gir|katıl)m)",
     "derslere devam zorunluluğu yarıyıl içi başarı koşulu VF"),
    (r"(final|sınav)\w* (gir|git|katıl)(e|a)?m[ei]", "sınava giremeyen mazeret sınavı"),
    (r"(sınama|gözetim)", "gözetim listesi"),
    (r"(kopya)", "disiplin cezası kopya çekmek"),
    (r"(dersi? bırak|ders\w* çekil|withdraw)", "dersten çekilme"),
    (r"(transkript)", "öğrenim belgesi"),
    (r"alttan", "başarısız ders tekrar"),
    (r"üstten", "üst yarıyıl dersleri en fazla kredi yükü"),
    (r"not\w* (yanlış|hatalı|eksik|düşük)", "ders notuna itiraz başarı durumu listesi"),
]
_COMPILED = [(re.compile(r"(?<!\w)" + p), t) for p, t in _TERMS]


def expand(query: str) -> str:
    low = query.replace("İ", "i").replace("I", "ı").lower()
    extra = [t for p, t in _COMPILED if p.search(low) and t not in low]
    return f"{query} ({', '.join(extra)})" if extra else query
