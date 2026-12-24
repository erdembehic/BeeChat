"""Maddeler arası bağlar: "17 nci maddenin birinci fıkrası" gibi atıflar metinden kesin kuralla çıkarılır.

"2547 sayılı Kanunun 44 üncü maddesi" başka belgeye, "21 inci maddenin (a) bendi" veya "bu Yönetmeliğin 17 nci
maddesi" aynı belgeye atıftır. Model kullanılmaz; belge değişince bağlar da kendiliğinden değişir."""
from __future__ import annotations

import re
from collections import defaultdict

from .lexical import stems

_ORD = r"\d+\s*(?:\.|[iıuü]?nc[iıuü])"
_REF = re.compile(rf"(?P<nos>(?:{_ORD}\s*(?:,|ve|veya|ila|ile)\s*(?:de\s+)?)*{_ORD})\s*madde(?!\s*başlı)\w*"
                  r"|\bmadde\s+(?P<tek>\d+)(?=\s*['’]|\s+hüküm|\s*\(\w\)\s*(?:bendi|['’]))", re.I)
_DOC = re.compile(r"(?P<bu>\bbu\s+)?(?:kanun|yönetmeli|kararname|tüzü|yönerge|esas|usul|tebliğ|yasa|anayasa)(?:\w|['’])*"
                  r"(?:\s*\([^()]*\))?\s*(?:ek|geçici|mülga|değişik)?\s*$", re.I)
_KIND = re.compile(r"\b(ek|geçici)\s*$", re.I)


def internal_refs(text: str) -> list[tuple[str, str]]:
    """[(madde no, atfın geçtiği cümle)]: yalnızca metnin kendi belgesine yaptığı atıflar."""
    out: dict[str, str] = {}
    ext_end = -1  # başka belgeye yapılan son atfın bittiği yer
    for m in _REF.finditer(text):
        before = text[max(0, m.start() - 160): m.start()]
        doc = _DOC.search(before)
        gap = text[ext_end: m.start()] if ext_end >= 0 else "\n"
        chained = "\n" not in gap and ". " not in gap and re.search(r"\b(ile|ve|veya)\s*$", gap)  # "… Kanunun 7 nci … ile 14 üncü"
        if (doc and not doc["bu"]) or (chained and not doc) or _KIND.search(before) or re.search(r"\bsayılı\s*$", before):
            ext_end = m.end()
            continue
        start = max(text.rfind(". ", 0, m.start()) + 2 if ". " in text[:m.start()] else 0, text.rfind("\n", 0, m.start()) + 1)
        ends = [e for e in (text.find(". ", m.end()), text.find("\n", m.end())) if e > 0]
        for no in re.findall(r"\d+", m["nos"] or m["tek"]):
            out.setdefault(no, text[start: min(ends, default=len(text))].strip())
    return list(out.items())


_COMMON = set(stems("ile ve veya bir bu olan olarak daha önce için göre kadar her da de ise en az çok fazla sonra içinde "
                    "ilgili belirtilen tarafından verilir yapılır olmak üzere şekilde halinde durumunda itibaren"))


def terms(text: str) -> set[tuple[str, str]]:
    """Metindeki ikili kavramlar: ("gözet", "liste"), ("azami", "süre") …"""
    s = stems(text)
    return {(a, b) for a, b in zip(s, s[1:]) if not (a in _COMMON or b in _COMMON or a.isdigit() or b.isdigit())}


class Evidence:
    """Maddeler arası bağın metindeki kanıtı: açık atıf ya da belgede nadir geçen ortak kavram."""

    def __init__(self, quotes: dict[str, str], rare: int = 3):
        self.terms = {rid: terms(q) for rid, q in quotes.items()}
        self.refs = {rid: {no for no, _ in internal_refs(q)} for rid, q in quotes.items()}
        self.rare = rare
        where: dict[tuple[str, str], set[str]] = defaultdict(set)
        for rid, ts in self.terms.items():
            for t in ts:
                where[t].add(rid.split("#")[0])
        self.count = {t: len(v) for t, v in where.items()}

    def of(self, a: str, b: str) -> str:
        (la, _, na), (lb, _, nb) = (x.split("#")[0].split("_")[:3] for x in (a, b))
        if la == lb and (nb in self.refs[a] or na in self.refs[b]):
            return "atıf"
        shared = sorted((t for t in self.terms[a] & self.terms[b]), key=self.count.get)
        if shared and (self.count[shared[0]] <= self.rare or len(shared) >= 3):
            return " ".join(shared[0])
        return ""
