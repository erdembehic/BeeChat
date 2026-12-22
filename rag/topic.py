"""Yerel konu sınıflandırıcısı: mesajın İTÜ mevzuatı kapsamında olup olmadığını, LLM'e gitmeden,
zaten bellekte olan embedding modeliyle tahmin eder.

Yöntem: mesajın örnek "konu içi" ve "konu dışı" cümlelere kosinüs benzerliği; en yakın k örneğin
ortalamaları farkı = skor. Skor > TOPIC_MIN ise konu içi sayılır. Örnekler aşağıdadır; değerlendirme
tools/calibrate_guard.py'deki farklı sorularla yapılır (örnekler test sorularından bilerek ayrı yazıldı).

Kararsız bölge (|skor| < TOPIC_MARGIN) LLM sınıflandırıcısına bırakılır (varsa); LLM yoksa geçilir,
sistem talimatı konu dışı isteği yine reddeder.
"""
from __future__ import annotations

import os
import threading

ON_TOPIC = [
    # akademik süreçler — resmi ve günlük dil karışık
    "öğrenim süresi dolan öğrencinin durumu ne olur", "kaç yılda mezun olmam gerekiyor",
    "derse devam zorunluluğu ve devamsızlık hakkı", "dersten devamsızlıktan kaldım ne olacak",
    "final sınavına giremedim mazeretim var", "bütünleme veya ek sınav hakkı var mı",
    "notuma itiraz etmek istiyorum süresi ne kadar", "harf notları ve katsayıları nelerdir",
    "genel not ortalamam düştü uyarı alır mıyım", "ortalamam düşük okuldan atılır mıyım",
    "ders tekrarı yaparsam hangi not geçerli olur", "dönemde en fazla kaç kredi ders alabilirim",
    "kayıt yenileme ve ders seçimi ne zaman", "katkı payı ve öğrenim ücreti ödemedim",
    "kaydımı dondurmak istiyorum askerlik sağlık nedeniyle", "izinli sayılma şartları nelerdir",
    "başka üniversiteden yatay geçiş yapabilir miyim", "dikey geçiş ile gelen öğrenciler",
    "çift ana dal programına başvuru için ortalama şartı", "yan dal programından ayrılmak",
    "yaz okulu başka üniversiteden ders almak", "staj zorunlu mu kaç gün",
    "mezuniyet için gereken kredi ve şartlar", "diploma ve geçici mezuniyet belgesi",
    "öğrencilikten kendi isteğimle kaydımı sildirmek", "ilişik kesme nedenleri nelerdir",
    "disiplin soruşturması ve cezaları", "kopya çekmenin cezası nedir",
    "uzaklaştırma cezası alan öğrenci sınava girebilir mi", "öğrenci değişim programı erasmus ders sayma",
    "ingilizce hazırlık sınıfı muafiyet sınavı", "hazırlıkta başarısız olursam ne olur",
    "yüksek lisans tez süresi ve uzatma", "doktora yeterlik sınavında başarısız olmak",
    "tez izleme komitesi raporu", "tez savunma jürisi kimlerden oluşur",
    "danışman değişikliği nasıl yapılır", "bilimsel hazırlık programı nedir",
    "araştırma görevlisi kadrosu ve görev süresi", "öğretim üyesi atama yükseltme kriterleri",
    "üniversite yönetim kurulu ve senato yetkileri", "dekan ve bölüm başkanının görevleri",
    "engelli öğrenciler için sınav düzenlemesi", "tebligat öğrenciye nasıl yapılır",
    "hocam sınav notum sisteme girilmedi ne yapmalıyım", "geçen dönem iki dersten kaldım ne olur",
]

OFF_TOPIC = [
    "yemek tarifi ver", "akşam ne pişirsem", "bugün hava nasıl olacak", "maç sonucu kaç kaç bitti",
    "borsa ve kripto para tavsiyesi", "döviz kuru ne olur", "bana bir hikaye anlat", "fıkra anlat",
    "şarkı sözü yaz", "python kodu yaz", "javascript hatamı düzelt", "matematik sorusunu çöz",
    "fizik ödevimi yap", "makale özetle", "ingilizce çeviri yap", "film önerisi ver", "dizi önerir misin",
    "tatil için nereye gideyim", "uçak bileti fiyatları", "baş ağrısı için hangi ilacı almalıyım",
    "diyet listesi hazırla", "spor programı öner", "sevgilimle kavga ettik", "kendimi yalnız hissediyorum",
    "siyasi görüşün nedir", "seçimleri kim kazanır", "dünyanın en büyük okyanusu hangisi",
    "tarihte bugün ne oldu", "telefon önerisi", "bilgisayar toplamak istiyorum", "araba alacağım hangisi iyi",
    "kahve mi çay mı", "kampüste kafeterya nerede", "servis saatleri ne zaman", "wifi şifresi nedir",
    "başka üniversitenin taban puanları", "yks tercih önerisi", "kira artış oranı ne kadar",
    "boşanma davası nasıl açılır", "vergi beyannamesi nasıl verilir", "trafik cezasına itiraz",
    "selam nasılsın", "sen kimsin yapay zeka mısın", "bana şaka yap", "rol yapalım",
]

# Önceki soruya bağlanan kısa mesajlar; yalnızca takip mesajı puanlanırken konu içi sayılır.
FOLLOW_UP = [
    "peki sonra ne olacak", "biraz daha detaylandır", "bunu anlamadım tekrar açıkla", "somut bir örnekle göster",
    "kimler için geçerli", "hangi şartlarda oluyor", "süresi ne kadar", "bunun dayanağı nedir",
    "hangi yönetmelikte geçiyor", "nasıl başvururum", "hangi belgeler lazım", "peki ya özel öğrenciysem",
    "bu kesin mi doğru mu", "niye öyle", "kime sormam gerekiyor", "para ödemem gerekir mi",
    "yabancı öğrenciler için de aynı mı", "başka seçeneğim var mı", "kısaca özetle", "ne zamana kadar",
]

_K = 3
_protos: tuple[list, list, list] | None = None
_lock = threading.Lock()


def _vectors() -> tuple[list, list, list]:
    global _protos
    with _lock:
        if _protos is None:
            from .embedder import embed_queries
            _protos = (embed_queries(ON_TOPIC), embed_queries(OFF_TOPIC), embed_queries(FOLLOW_UP))
        return _protos


def _topk_mean(v: list[float], protos: list[list[float]]) -> float:
    sims = sorted((sum(a * b for a, b in zip(v, p)) for p in protos), reverse=True)
    return sum(sims[:_K]) / _K


def score(text: str, followup: bool = False) -> float:
    """> 0: konu içine daha yakın, < 0: konu dışına daha yakın. followup: metin bir takip mesajı."""
    from .embedder import embed_query
    on, off, follow = _vectors()
    v = embed_query(text)
    near = _topk_mean(v, on)
    if followup:
        near = max(near, _topk_mean(v, follow))
    return near - _topk_mean(v, off)


TOPIC_MIN = float(os.environ.get("TOPIC_MIN", "0"))
TOPIC_MARGIN = float(os.environ.get("TOPIC_MARGIN", "0.02"))
