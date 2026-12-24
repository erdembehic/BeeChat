"""Soruyla en ilgili hükümler, dokümandaki sözleriyle, sorunun hemen yanında yeniden verilir.

Uzun maddelerde model ortadaki bir süreyi ya da istisnayı atlayabiliyor. Bulunan maddeler cümle ve bentlere
ayrılır; kelime araması (BM25) ve reranker soruya göre seçer, seçilenler aynen alıntılanır. Burada mevzuat bilgisi
YOKTUR: hangi hükmün gösterileceğini yalnızca doküman ve soru belirler; mevzuat güncellenince kod değişmez."""
from __future__ import annotations

import re

from . import jargon
from .context import label_items
from .knowledge import knowledge
from .lexical import BM25
from .models import RetrievedChunk
from .reranker_api import rerank

_ARTICLES = 3    # hükümleri incelenen madde sayısı
_POOL = 40       # reranker'a giden en çok hüküm
_TOP = 6         # reranker'ın seçtiği en çok hüküm
_TOP_WORDS = 4   # soruyla ortak ayırt edici kelimeye göre seçilen en çok hüküm
_LINKS = 6       # seçilen hükümlere bağlı en çok ek hüküm (istisna, sonraki aşama, tanım)
_MARGIN = 4.0    # en iyi hükümden bu kadar düşük puanlılar gösterilmez
_NOTE = re.compile(r"\((?:Değişik|Ek|Mülga|İptal|Yeniden)[^()]*(?:\([^()]*\)[^()]*)*\)\s*")
_SENT = re.compile(r"(?<=[^\d\s.][.;])\s+(?=[A-ZÇĞİÖŞÜ(])")
_ITEM = re.compile(r"^\s*(?:[a-zçğıöşü]{1,2}|\d{1,2})\)\s")
_LINKED = re.compile(r"^(Ancak|Bu |Bunlar|Aksi|Şu kadar|Ayrıca)")  # öncekini sınırlayan ya da sürdüren cümle


def clauses(text: str) -> dict[str, int]:
    """{hüküm: satır no}. Madde cümle ve bentlere ayrılır; bent, bağlı olduğu "… şunlardır:" cümlesiyle birlikte verilir."""
    out: dict[str, int] = {}
    stem = ""
    for n, line in enumerate(label_items(text).split("\n")):
        line = _NOTE.sub("", line).strip()
        item = bool(_ITEM.match(line))
        for i, s in enumerate(x.strip() for x in _SENT.split(line)):
            if len(s) < 12 or (s.endswith((":", ";")) and not item):  # başlık ya da liste girişi: bentleriyle birlikte gelir
                continue
            out.setdefault(f"{stem} {s}" if item and i == 0 and stem and " → " not in s else s, n)
        if not item and len(line) >= 12:
            stem = _SENT.split(line)[-1].strip() if line.endswith((":", ";")) else ""
    return out


def _other_program(q: str, rc: RetrievedChunk) -> bool:
    return knowledge().off_program(q, str(rc.chunk.metadata.get("mevzuatNo", "")))


_KINDS = ("istisna", "sonraki", "-istisna", "-tanim", "tanim", "derece")


def _follow_links(pool: list[tuple[int, str]], keep: set[int], chunks: list[RetrievedChunk]) -> set[int]:
    """Seçilen hükümlere belgede bağlı olan hükümler: istisnası, sonraki aşaması, aynı fiilin diğer hâli …
    Bağlar belgeden çıkarılmıştır (bilgi/); eklenen de yine maddenin kendi cümlesidir."""
    k = knowledge()
    if not k.links:
        return set()
    pid = {no: rc.chunk.metadata.get("parent_id", rc.chunk.id) for no, rc in enumerate(chunks, 1)}
    where: dict[str, int] = {}
    for i, (no, clause) in enumerate(pool):
        for rid in k.rules_of(pid[no], clause):
            where.setdefault(rid, i)
    found: dict[int, tuple] = {}
    for rid, i in where.items():
        if i not in keep:
            continue
        for other, kind in k.links.get(rid, []):
            j = where.get(other)
            if j is not None and j not in keep and kind in _KINDS:
                rank = (_KINDS.index(kind), pool[j][0] != pool[i][0], abs(i - j))
                found[j] = min(found.get(j, rank), rank)
    return set(sorted(found, key=found.get)[:_LINKS])


def relevant_clauses(question: str, chunks: list[RetrievedChunk], whole: bool = False) -> list[tuple[int, str]]:
    """[(kaynak no, hüküm)]: soruyla en ilgili hükümler, belgedeki sırayla. whole: en ilgili maddede seçilen
    bendin tamamı verilir (aşamalı süreçlerde sonraki aşama aynı bendin devam cümlesindedir)."""
    q = question.replace("İ", "i").replace("I", "ı").lower()
    use = [(no, rc) for no, rc in enumerate(chunks, 1)
           if no == 1 or not (_other_program(q, rc) or rc.chunk.metadata.get("gecici"))]
    parts = [(no, c, line) for no, rc in use[:_ARTICLES] for c, line in clauses(rc.chunk.content).items()]
    pool = [(no, c) for no, c, _ in parts]
    if not pool:
        return []
    expanded, bm25 = jargon.expand(question)[:400], BM25([c for _, c in pool])
    words = bm25.scores(question)
    wide = words + bm25.scores(expanded)
    short = sorted(sorted(range(len(pool)), key=lambda i: -wide[i])[:_POOL])
    ranked = rerank(expanded, [pool[i][1][:400] for i in short], top_n=len(short))
    if not ranked or ranked[0][1] is None:  # reranker yok: ipucu verilmez, tam maddeler zaten bağlamda
        return []
    keep = {short[i] for i, s in ranked[:_TOP] if s >= ranked[0][1] - _MARGIN}
    keep |= {i for i in sorted(range(len(pool)), key=lambda i: -words[i])[:_TOP_WORDS] if words[i] >= max(words) / 2 > 0}
    for i in sorted(keep):  # "Ancak …" gibi istisna cümlesi, sınırladığı cümleden ayrılmaz
        if i + 1 < len(pool) and pool[i + 1][0] == pool[i][0] and _LINKED.match(pool[i + 1][1]):
            keep.add(i + 1)
        if i and pool[i - 1][0] == pool[i][0] and _LINKED.match(pool[i][1]):
            keep.add(i - 1)
    # Geri kalan maddeler soruyla değil, yalnızca seçilen hükümlere bağlıysa alıntılanır
    parts += [(no, c, line) for no, rc in use[_ARTICLES:] for c, line in clauses(rc.chunk.content).items()]
    pool = [(no, c) for no, c, _ in parts]
    keep |= _follow_links(pool, keep, chunks)
    if whole:
        best = pool[short[ranked[0][0]]][0]
        lines = {parts[i][2] for i in keep if pool[i][0] == best}
        keep |= {i for i, (no, _, line) in enumerate(parts) if no == best and line in lines}
    return [pool[i] for i in sorted(keep)]


_GRADE = re.compile(r"(?<![\d.,])[0-4][.,]\d{1,2}(?![\d]|[.,]\d)")
_ABOUT_GRADE = re.compile(r"ortalama|\ba?gno\b", re.IGNORECASE)


def compare_grades(question: str, chunks: list[RetrievedChunk]) -> str:
    """Sorudaki not ortalamasının, bulunan maddelerdeki eşiklere göre yeri. Dil modelleri 1,95 ile 1,90'ı
    karıştırabiliyor; eşikler maddelerden okunur, karşılaştırma burada yapılır."""
    given = {float(x.replace(",", ".")) for x in _GRADE.findall(question)}
    if len(given) != 1 or not _ABOUT_GRADE.search(question):
        return ""
    q, value = question.replace("İ", "i").replace("I", "ı").lower(), given.pop()
    limits = sorted({float(x.replace(",", ".")) for rc in chunks if not _other_program(q, rc)
                     for c in clauses(rc.chunk.content) if _ABOUT_GRADE.search(c) for x in _GRADE.findall(c)})
    if not limits:
        return ""

    def show(xs: list[float]) -> str:
        return "; ".join(f"{x:.2f}".replace(".", ",") for x in xs) or "yok"
    return (f"\n\nOrtalama karşılaştırması (hesaplandı, kesindir; buna uy): {show([value])} ortalama şu eşiklerin ALTINDA: "
            f"{show([x for x in limits if value < x])}. Şu eşiklerin ALTINDA DEĞİL (eşit ya da üstünde): "
            f"{show([x for x in limits if value >= x])}.")


def build_hints(question: str, chunks: list[RetrievedChunk], whole: bool = False) -> str:
    found = relevant_clauses(question, chunks, whole)
    grades = compare_grades(question, chunks)
    if not found:
        return grades
    return ("\n\nKaynaklarda soruya en yakın hükümler (aynen alıntı; başındaki sayı kaynak no'sudur). Soruyla ilgili "
            "olanlardaki her süreyi, sayıyı, koşulu ve istisnayı yanıta al, ilgisiz olanları geç:\n"
            + "\n".join(f"- [{no}] {c}" for no, c in found) + grades)
