"""Öğrenci dili → mevzuat dili. Yönetmelikler "final", "harç", "kayıt dondurma" demez; arama sorgusuna
resmî karşılıkları eklenir. Yalnızca aramada kullanılır, LLM'e ve kullanıcıya giden metin değişmez."""
from __future__ import annotations

import os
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
    (r"(devamsızlı|yoklama|(ders|laboratuvar|lab|atölye)\w* (\w+ ){0,3}(devam et|git|gir|katıl)\w*m[aeıi])",
     "derslere devam zorunluluğu yarıyıl içi başarı koşulu VF"),
    (r"(final|sınav)\w* (gir|git|katıl)(e|a)?m[ei]", "sınava giremeyen mazeret sınavı"),
    (r"(sınama|gözetim)", "gözetim listesi"),
    (r"(hakaret|küfür|küfret|sövd)", "öğrenci disiplin cezası şeref ve haysiyetini zedeleyen eylem uzaklaştırma"),
    (r"(vurdu|vurur|vurma|döv|yumruk|kavga|tokat)", "öğrenci disiplin cezası fiili saldırıda bulunmak uzaklaştırma"),
    (r"(kopya)", "disiplin cezası kopya çekmek"),
    (r"(dersi? bırak|ders\w* çekil|withdraw)", "dersten çekilme"),
    (r"(transkript)", "öğrenim belgesi"),
    (r"alttan", "başarısız ders tekrar"),
    (r"(üstten|üst sınıf|üst dönem)", "ön koşulsuz veya ön koşulunu sağladıkları üst yarıyıl dersleri kredi sınırı"),
    (r"not\w* (yanlış|hatalı|eksik|düşük)", "ders notuna itiraz başarı durumu listesi"),
]
_COMPILED = [(re.compile(r"(?<!\w)" + p), t) for p, t in _TERMS]


def expand(query: str) -> str:
    if os.environ.get("X_JARGON", "1") == "0":
        return query
    if os.environ.get("X_JARGON") == "2":
        from .knowledge import knowledge
        return knowledge().expand(query)
    low = query.replace("İ", "i").replace("I", "ı").lower()
    extra = [t for p, t in _COMPILED if p.search(low) and t not in low]
    return f"{query} ({', '.join(extra)})" if extra else query
