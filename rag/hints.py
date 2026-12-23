"""Soruya özel ipuçları: uzun kaynakta kolay kaçan hükümler LLM'e sorunun hemen yanında yeniden verilir.

1. Ceza listesi gibi "fiil → sonuç" bentlerinden soruyla eşleşenler (koddan bulunur, modele bırakılmaz).
2. Öğrenci diliyle sorulan terimlerin anlamı.
3. Dili çok dolambaçlı maddelerin sade özeti. Özetler elle yazılmıştır: madde değişirse güncellenmelidir
   (tests/test_hints.py maddedeki dayanak cümlelerin hâlâ yerinde olduğunu denetler)."""
from __future__ import annotations

import re

from .context import label_items
from .lexical import stems
from .models import RetrievedChunk

_MAX_ITEMS = 5
_GENERIC = set(stems("ceza cezası cezam ne nedir olur öğrenci yükseköğretim kurum kurumu kurumunda okul yapmak yaparsam "
                     "yapar etmek etmem kullanmak için veya ile bir disiplin sınav sınavda sınavlarda çekmek çekmenin"))

_ACTS = [
    (re.compile(r"hakaret|küfür|küfret|sövd"), "şeref ve haysiyetini zedeleyen"),
    (re.compile(r"(?<!\w)(vurdu|vurur|vurma|döv|yumruk|kavga|tokat)"), "fiili saldırı"),
]

_TERMS = [
    (re.compile(r"üst(ten| sınıf\w*| yarıyıl\w*| dönem\w*) .*ders|ders\w* üstten"),
     "\"Üstten ders almak\", kendi yarıyılından ileri bir yarıyılın dersini almaktır (yaz öğretimi ya da başka "
     "üniversiteden ders değildir). Lisansta dayanağı Madde 15'tir: ön koşulsuz veya ön koşulu sağlanmış dersler, "
     "çakışmamak ve Madde 17'deki kredi sınırlarına uymak şartıyla alınabilir. İlk yarıyılda ise birinci yarıyıl "
     "derslerini almak zorunludur."),
    (re.compile(r"final\w* (\w+ ){0,2}(gir|git|katıl|kaçır)"),
     "Finale girmemek VF notu değildir (VF, dönem içi koşulunu sağlamayanlara verilir ve finale girmeyi engeller). "
     "Geçerli mazereti olan 5 iş günü içinde fakülteye başvurup mazeret sınavına girebilir (Madde 24). Mazeretsiz "
     "girmemenin sonucu kaynaklarda açıkça yazmıyorsa yazmadığını söyle."),
    (re.compile(r"harç|harc"),
     "\"Harç\", mevzuattaki öğrenci katkı payı veya öğrenim ücretidir. Yanıta doğrudan sonuçla başla."),
]

# (madde kimliği, soru kalıbı, özet)
_NOTES = [
    ("22644_madde_17", re.compile(r"çekil|ders\w* (bırak|değiştir|sil)|ekle.?(bırak|sil)|withdraw"),
     "Lisans Yönetmeliği Madde 17'deki süre ve sınırların hepsini yaz: ders değiştirme ilk 1 hafta içinde (danışman "
     "onayıyla); dersten çekilme ilk 2 hafta içinde; birinci yarıyılda çekilme yok, sonra yarıyılda en fazla 1 ders, "
     "lisans boyunca en fazla 7 ders."),
    ("22644_madde_21", re.compile(r"gözetim|sınama|gno|ortalama\w*|atıl"),
     "Lisans Yönetmeliği Madde 21 (gözetim listesi; 1-2. sınıfta 1,80, 3. sınıfta 1,90, 4. sınıfta 2,00 altı): kredi "
     "yükü en fazla 18 olur. Daha önce başarısız olunan, şartlı geçilen veya ön şartı sağlanan dersler, hangi yarıyılın "
     "dersi olduğuna bakılmadan alınabilir; ön şart aranmaya devam eder. Ortalama sınırın üstüne çıkınca normal "
     "statüye dönülür. Düşük ortalama tek başına ilişik kesme nedeni olarak yazılmamıştır."),
    ("22644_madde_33", re.compile(r"(harç|harc|katkı pay|öğrenim ücret)(?!.*(kaç lira|kaç tl|ne kadar))"),
     "Katkı payı/öğrenim ücreti ödenmezse üç sonucu da yaz: (1) o dönem kayıt yapılmaz veya yenilenmez, öğrencilik "
     "haklarından yararlanılamaz (Madde 5); (2) azami süre içinde yalnızca bu nedenle ilişik kesilmez (Madde 33); "
     "(3) ama dört yıl üst üste ödenmez ve kayıt yenilenmezse Senato kararı ve Yükseköğretim Kurulu onayıyla ilişik "
     "kesilebilir (Madde 33)."),
    ("22644_madde_23", re.compile(r"devam(?!\w* ed)|yoklama|(ders|lab|atölye)\w* (\w+ ){0,3}g[ie][tl]"),
     "Lisans Yönetmeliği Madde 23'te iki ayrı devam oranı vardır: dersler ve laboratuvar/atölye gibi uygulamalar. "
     "İkisini de yaz."),
    ("2547_madde_54", re.compile(r"disiplin|ceza|kopya|intihal|hakaret|kavga|vurdu|itiraz|soruşturma"),
     "Öğrenci disiplin cezasına itiraz, 15 gün içinde üniversite yönetim kuruluna yapılır (Yükseköğretim Kanunu, "
     "Madde 54). İtiraz yolu kullanılmadan doğrudan idari yargıya da gidilebilir."),
    ("22644_madde_14", re.compile(r"azami.*(aş|geç|sonra|sonu|mezun ol)|süre\w* (dol|bit|aş)|yıl\w* dol|7 yıl|yedi yıl|ek sınav|ek süre|uzat"),
     """Lisans Yönetmeliği Madde 14'ün özeti (azami süresi dolan son sınıf öğrencisi). Yanıtta dördünü de yaz: iki \
ek sınav, 3 veya 4 yarıyıl ek süre, tek ders kalırsa sınırsız sınav, sonunda ilişik kesme:
  * Kayıt hemen silinmez; başarısız dersler için iki ek sınav hakkı vardır (ilk iki yarıyıl sonu sınav döneminde).
  * İki ek sınavdan sonra 2-5 başarısız ders kalırsa 3 yarıyıl ek süre verilir. Bu sayıya hiç alınmamış dersler de \
dâhildir.
  * Ek sınavlara girmeden başarısız ders sayısı en fazla 5 ise 4 yarıyıl ek süre verilir (2547 Madde 44).
  * Tek ders kalırsa sınırsız sınav hakkı vardır (Tasarım Projesi hariç).
  * Ek süre sonunda da mezun olamayanın ilişiği kesilir.
  * Hiç alınmamış dersler: yönetmelik ek sınav hakkı vermez, 2547 Madde 44 (30/7/2026 değişikliği) verir. Öğrencinin \
hiç almadığı dersi varsa bu farkı açıkça yaz ve Öğrenci İşlerine sormasını söyle."""),
]


def _low(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def matching_items(question: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Sorudaki en ayırt edici kelimeyi içeren "fiil → sonuç" bentleri."""
    items = [line.strip() for rc in chunks for line in label_items(rc.chunk.content).split("\n") if " → " in line]
    q = _low(question)
    for pat, official in _ACTS:  # günlük fiil yerine kanundaki karşılığı aranır
        if pat.search(q):
            return [re.sub(r"^\d+\) ", "", i) for i in dict.fromkeys(items) if official in _low(i)][:_MAX_ITEMS]
    words = set(stems(question)) - _GENERIC
    hits: dict[str, list[str]] = {}
    for item in dict.fromkeys(items):
        for w in words & set(stems(item.split(" → ")[0])):
            hits.setdefault(w, []).append(re.sub(r"^\d+\) ", "", item))
    best = min(hits.values(), key=len, default=[])
    return best if len(best) <= _MAX_ITEMS else []


def build_hints(question: str, chunks: list[RetrievedChunk]) -> str:
    q, out = _low(question), []
    if items := matching_items(question, chunks):
        out.append("Kaynaklarda soruyla eşleşen bentler; soruyla ilgili olanların hepsini cezasıyla ayrı satırda yaz:\n"
                   + "\n".join(f"  * {i}" for i in items))
    out += [note for pat, note in _TERMS if pat.search(q)]
    ids = {rc.chunk.metadata.get("parent_id", rc.chunk.id) for rc in chunks}
    out += [note for mid, pat, note in _NOTES if mid in ids and pat.search(q)]
    return "".join(f"\n- {o}" for o in out)
