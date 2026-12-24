"""Belgeden üretilmiş bilgi katmanı (bilgi/*.json, üreten: tools/build_knowledge.py).

- Öğrenci soruları: "öğrenci bu maddeyi nasıl sorardı?" Aramada soru-soru eşleşmesi için ikinci koleksiyonda tutulur.
- Bağlar: kural → istisnası, sonraki aşaması, tanımı; metindeki "N inci madde" atıfları.
Yanıta giren metin her zaman maddenin kendisinden aynen alınan alıntıdır; modelin özeti kullanıcıya gösterilmez."""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .knowledge_build import GENERIC, distinctive, norm
from .lexical import stems

DIR = Path(os.environ.get("BILGI_DIR", Path(__file__).resolve().parent.parent / "bilgi"))
# Ekranda gösterilen ilişki adları; önem sırasıyla
RELATION = {"istisna": "istisna ya da ek koşul", "-istisna": "istisna ya da ek koşul", "paralel": "benzer hüküm",
            "sonraki": "sürecin diğer aşaması", "-sonraki": "sürecin diğer aşaması", "tanim": "tanım", "-tanim": "tanım"}


@dataclass
class Knowledge:
    rules: dict[str, dict] = field(default_factory=dict)                      # "22644_madde_17#3" → kural
    questions: list[tuple[str, str, str | None]] = field(default_factory=list)  # (soru, madde, kural)
    answers: dict[tuple[str, str], str] = field(default_factory=dict)          # (madde, öğrenci sorusu) → yanıtlayan cümle
    links: dict[str, list[tuple[str, str]]] = field(default_factory=dict)     # kural → [(bağlı kural, tür)], iki yönlü
    articles: dict[str, dict[str, int]] = field(default_factory=dict)         # madde → {bağlı madde: bağ sayısı}
    labels: dict[str, tuple[str, str]] = field(default_factory=dict)          # madde → (belge, etiket)
    refs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)      # madde → [(atıf yapılan madde, cümle)]
    quotes: dict[str, list[tuple[str, str]]] = field(default_factory=dict)    # madde → [(kural, sadeleştirilmiş alıntı)]

    programs: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)  # özel belge → onu andıran kelime kökleri
    groups: dict[str, str] = field(default_factory=dict)                      # özel belge → uygulandığı grup ("lisansüstü")
    undergrad: set[str] = field(default_factory=set)                          # adında "lisans" geçen genel belgeler
    graduate: list[tuple[str, ...]] = field(default_factory=list)             # lisansüstü düzeyinin kendi adları


    def off_program(self, question: str, law: str) -> bool:
        """Belge yalnızca belirli bir düzeye/birime ait (Kapsam maddesinden) ve soru onu anmıyor mu?"""
        keys = self.programs.get(law)
        if keys is None:
            return False
        words = _words(question)
        return not any(_has(words, key) for key in keys)

    def other_level(self, question: str, law: str) -> bool:
        """Soru lisansüstünü anıyor, lisanstan söz etmiyor; belge ise yalnızca lisans öğrencileri için mi?"""
        if law not in self.undergrad:
            return False
        words = _words(question)
        plain = any(w.startswith("lisans") and not w.startswith("lisansüst") and words[i - 1: i] != ["yüksek"]
                    for i, w in enumerate(words))
        return not plain and any(_has(words, k) for k in self.graduate)

    def related(self, article: str, limit: int = 5) -> list[dict]:
        """Maddeyle birlikte okunması gereken diğer maddeler: ilişkisi ve kendi sözüyle ilgili hüküm."""
        found: dict[str, tuple[str, str]] = {}
        order = list(RELATION)
        near = [(order.index(kind), b, kind) for rid, _ in self.quotes.get(article, []) for b, kind in self.links.get(rid, [])
                if _article(b) != article and kind in RELATION]
        for b, sentence in self.refs.get(article, []):  # metindeki açık atıf kesindir, önce gelir
            found.setdefault(b, ("bu maddede atıf yapılıyor", sentence))
        for _, b, kind in sorted(near):
            found.setdefault(_article(b), (RELATION[kind], self.rules[b]["alinti"]))
        return [{"belge": self.labels[b][0], "madde": self.labels[b][1], "iliski": how, "alinti": quote}
                for b, (how, quote) in list(found.items())[:limit] if b in self.labels]

    def rules_of(self, article: str, clause: str) -> list[str]:
        """Alıntısı bu hükümde geçen ya da bu hükmü içeren kurallar."""
        c = norm(clause)
        return [rid for rid, q in self.quotes.get(article, []) if q in c or (len(c) > 20 and c in q)]


def low(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zçğıöşüâîû0-9]+", low(text).replace("ön lisans", "önlisans"))


_SOFT = {"ç": "c", "p": "b", "t": "d", "k": "ğ"}


def _starts(word: str, root: str) -> bool:
    """"harç" → "harcı": kökün son sessizi ek alınca yumuşayabilir."""
    return word.startswith(root) or (root[-1] in _SOFT and len(root) > 2 and word.startswith(root[:-1] + _SOFT[root[-1]]))


def _has(words: list[str], key: tuple[str, ...]) -> bool:
    """Kökler metinde art arda geçiyor mu? ("yükse", "lisan") → "yüksek lisansta" """
    n = len(key)
    return any(all(_starts(words[i + j], key[j]) for j in range(n)) for i in range(len(words) - n + 1))


def derive_scope(docs: dict[str, dict]) -> dict[str, list[tuple[str, ...]]]:
    """Genel lisans öğrencisine uygulanmayan her belge için, soruda geçince o belgeyi andıran kelimeler: belge adının
    ve kapsamının ayırt edici kelimeleri + öğrenci sorularında yalnızca o belgede yoğunlaşan kelimeler + önerilen
    kelimeler. Genel belgelerde de geçen kelime ayırt edici sayılmaz."""
    profiled = {no: d for no, d in docs.items() if "genel" in d.get("profil", {})}
    general = [no for no, d in profiled.items() if d["profil"]["genel"]]
    if not general:
        return {}
    asked = {no: " ".join(q["soru"] for a in d["maddeler"].values() for q in a["sorular"]) for no, d in docs.items()}
    texts = {no: [_words(" ".join([*(r["alinti"] for r in a["kurallar"]), *(q["soru"] for q in a["sorular"])]))
                  for a in d["maddeler"].values()] for no, d in profiled.items()}
    usual = [t for no in general for t in texts[no]]

    def typical(no: str, key: tuple[str, ...], least: float) -> bool:
        """Kelime bu belgenin maddelerinde, genel belgelerdekinden en az `least` kat sık mı geçiyor?"""
        common = sum(_has(t, key) for t in usual) / len(usual)
        return common == 0 or sum(_has(t, key) for t in texts[no]) / max(1, len(texts[no])) >= least * common

    plain = set(stems(" ".join(docs[no]["baslik"] for no in general))) | set(stems(" ".join(GENERIC)))
    out = {}
    for no, d in profiled.items():
        if no in general:
            continue
        keys = set()
        for text in (d["baslik"], d["profil"]["grup"]):
            w = ["lisansüst" if x.startswith("lisansüst") else x[:5] for x in _words(text) if len(x) > 1]
            keys |= {(x,) for x in w if x not in plain and len(x) > 3 and typical(no, (x,), 2)}
        keys |= {(w,) for w in distinctive(asked[no], {k: v for k, v in asked.items() if k != no}) if typical(no, (w,), 4)}
        keys |= {k for x in d["profil"]["anahtar"] if (k := tuple(w[:6] for w in _words(x))) and typical(no, k, 4)}
        # Birden çok öbeğin ortak kelimesi tek başına da ayırt edicidir: "tez danışmanı", "tez jürisi" → "tez"
        heads = Counter(w for k in keys if len(k) > 1 for w in set(k))
        keys |= {(w,) for w, n in heads.items() if n > 1 and w not in plain and typical(no, (w,), 4)}
        out[no] = sorted(k for k in keys if not any((x,) in keys for x in k if len(k) > 1))
    # Birkaç özel belgenin paylaştığı kelime en genel olanına (kısa adlı) kalır: "hazırlık" hazırlık yönetmeliğini
    # andırır, çift diploma hazırlığını değil; o belge kendi adıyla ("çift diploma", "uolp") anılır.
    for key in {k for v in out.values() for k in v}:
        rate = {no: sum(_has(t, key) for t in texts[no]) / max(1, len(texts[no])) for no, v in out.items() if key in v}
        owner = min((no for no in rate if rate[no] >= max(rate.values()) / 2), key=lambda no: len(docs[no]["baslik"]))
        for no in rate:
            if no != owner and len(out[no]) > 1:
                out[no].remove(key)
    return out


def level_keys(doc: dict, keys: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Belgenin kapsam kelimelerinden, düzeyin kendi adı olanlar (belge adında, grubunda ya da önerilen kelimelerde geçer):
    lisansüstü yönetmeliğinde "lisansüst", "doktor", "yüksek lisans"; "teslim" değil."""
    p = doc.get("profil", {})
    names = [_words(x) for x in (doc["baslik"], p.get("grup", ""), *p.get("anahtar", []))]
    return [k for k in keys if any(_has(w, k) for w in names)]


def parents(doc: dict, docs: dict[str, dict], scope: dict[str, list[tuple[str, ...]]]) -> list[str]:
    """Senato esasının dayandığı yönetmelikler: adında ya da grubunda aynı düzeyi anan yönetmelik; genel belgede genel olanlar."""
    if doc.get("profil", {}).get("genel"):
        return [no for no, d in docs.items() if d.get("profil", {}).get("genel")]
    name = _words(f"{doc['baslik']} {doc.get('profil', {}).get('grup', '')}")
    name = [w for w in name if w not in ("birim", "birimi", "birimleri", "personel", "personeli")]
    return [no for no, keys in scope.items() if "ÖĞRETİM" in docs[no]["baslik"]
            and any(_has(name, k) for k in level_keys(docs[no], keys))]


def inherit_scope(scope: dict[str, list[tuple[str, ...]]], docs: dict[str, dict],
                  children: dict[str, dict]) -> dict[str, list[tuple[str, ...]]]:
    """Senato esasları ve rehberler: adı ya da grubu bir yönetmeliğin düzeyini anıyorsa ("lisansüstü", "hazırlık") onun
    kelimelerini devralır; kendi önerilen kelimeleri de eklenir. Genel belgeler ve hiç kelimesi olmayanlar listelenmez.
    `kapsam`: belge listesinde elle verilen kelimeler (KKTC yerleşkesi, laboratuvar); `yasam`: yurt, burs gibi herkese açık
    öğrenci yaşamı belgesi, bir düzeye bağlı değilse sınırlanmaz; `idari`: düzey devralmaz."""
    usual = [_words(" ".join(r["alinti"] for r in a["kurallar"])) for no, d in docs.items()
             if d.get("profil", {}).get("genel") for a in d["maddeler"].values()]
    out = {}
    for no, d in children.items():
        p = d.get("profil", {})
        if p.get("genel") and not d.get("kapsam"):
            continue
        if d.get("kapsam"):
            out[no] = sorted((w,) for w in d["kapsam"])
            continue
        keys = set() if d.get("idari") else {k for parent in parents(d, docs, scope) for k in scope[parent]}
        if d.get("yasam") and not keys:
            continue
        for x in p.get("anahtar", []):
            k = tuple(w[:6] for w in _words(x))
            if k and sum(_has(t, k) for t in usual) <= 0.03 * len(usual):
                keys.add(k)
        if keys:
            out[no] = sorted(keys)
    return out


def _article(ref: str) -> str:
    return ref.split("#")[0]


def load(path: Path = DIR) -> Knowledge:
    k = Knowledge()
    links: dict[str, list] = defaultdict(list)
    arts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_no = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(path.glob("*.json")) if f.stem != "kapsam"}
    docs = list(by_no.values())
    scope = path / "kapsam.json"  # üretimde hesaplanır (derive_scope)
    if scope.exists():
        k.programs = {no: [tuple(x.split()) for x in v] for no, v in json.loads(scope.read_text(encoding="utf-8")).items()}
    for no, d in by_no.items():
        title = _words(d["baslik"])
        if no in k.programs and (group := d.get("profil", {}).get("grup")):
            k.groups[no] = group
        if no not in k.programs and "lisans" in title:
            k.undergrad.add(no)
        if no.isdigit() and "lisansüstü" in title:
            k.graduate += level_keys(d, k.programs.get(no, []))
    for d in docs:
        for pid, a in d["maddeler"].items():
            k.labels[pid] = (d["baslik"], a["etiket"])
            for i, r in enumerate(a["kurallar"], 1):
                k.rules[f"{pid}#{i}"] = r
            k.quotes[pid] = [(f"{pid}#{i}", norm(r["alinti"])) for i, r in enumerate(a["kurallar"], 1)]
            k.answers.update({(pid, q["soru"]): a["kurallar"][q["kural"] - 1]["alinti"] for q in a["sorular"] if q["kural"]})
            k.questions += [(q["soru"], pid, f"{pid}#{q['kural']}" if q["kural"] else None) for q in a["sorular"]]
    for d in docs:
        for x in d.get("baglar", []):
            a, b = x["a"], x["b"]
            if x["tur"] != "atif":
                if a not in k.rules or b not in k.rules:
                    continue
                links[a].append((b, x["tur"]))
                links[b].append((a, x["tur"] if x["tur"] in ("derece", "paralel") else f"-{x['tur']}"))
            else:
                k.refs.setdefault(a, []).append((b, x["alinti"]))
            pa, pb = _article(a), _article(b)
            if pa != pb:
                arts[pa][pb] += 1
                arts[pb][pa] += 1
    k.links = dict(links)
    k.articles = {a: dict(sorted(v.items(), key=lambda x: -x[1])) for a, v in arts.items()}
    return k


@lru_cache(maxsize=1)
def knowledge() -> Knowledge:
    return load()
