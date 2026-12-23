"""Yanıttaki "(…, Madde 15) [2]" atıflarını kaynak kaydıyla karşılaştırır.

Model bazen maddenin içinde geçen başka bir madde numarasını yazıyor. Doğru numara kaynağın kaydında bulunduğu için
modele bırakılmaz: [2] hangi maddeyse o yazılır. Yazılan madde bağlamdaki başka bir kaynaksa, cümleyle ortak
kelimesi çok olan kaynak esas alınır. Yalnız "[2]" bırakılan yere de belge ve madde adı eklenir: okuyan, hangi hükme
dayanıldığını her cümlede görür."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

from .context import _etiket, unique_sources
from .lexical import stems
from .models import RetrievedChunk

_CITE = re.compile(r"\(([^()]*)\)(\s*)\[(\d{1,2})\]"
                   r"|\[(\d{1,2})\](?:\s+Madde \d+(/[a-zçğıöşü]\b|, [a-zçğıöşü] bend\w*)?)?")  # ikinci seçenek: yalın "[2]"
_TAIL = 24  # "[2] Madde 14, b bendi" biçimi için numaradan sonra beklenen karakter
_MADDE = re.compile(r"\b([Mm])adde (\d+)(?!\d)")
_NAMED = re.compile(r"[^,()\d]*(?:Yönetmeli|Kanun|Yönerge|Esas)[^,()\d]*,\s*((?:Geçici |Ek )?[Mm]adde \d.*)$", re.S)
_HOLD = 260  # atıf bundan uzunsa beklemeden gösterilir


def short_title(title: str) -> str:
    """"İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANS EĞİTİM VE …" → "Lisans Eğitim ve …"."""
    if title == title.upper():
        words = title.replace("İ", "i").replace("I", "ı").lower().split()
        title = " ".join(w if w in ("ve", "ile", "veya") else {"i": "İ", "ı": "I"}.get(w[0], w[0].upper()) + w[1:]
                         for w in words)
    return title.removeprefix("İstanbul Teknik Üniversitesi ").strip()


class CitationFixer:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.src = {no: (str(rc.chunk.metadata.get("maddeNo", "")), rc) for no, rc in enumerate(unique_sources(chunks), 1)
                    if str(rc.chunk.metadata.get("maddeNo", "")).isdigit() and not rc.chunk.metadata.get("gecici")}
        self.name = {no: f"{short_title(rc.chunk.metadata.get('baslik', ''))}, {_etiket(rc.chunk.metadata)}"
                     for no, rc in enumerate(unique_sources(chunks), 1)}
        self.buf = self.said = ""

    def _bare(self, m: re.Match, before: str) -> str:
        line = before.rsplit("\n", 1)[-1]
        since = re.split(r"\]", line)[-1]  # önceki atıftan bu yana yazılan
        if int(m[4]) not in self.name or _MADDE.search(since) or ("]" in line and len(since.strip(" ,;ve")) < 3):
            return m[0]
        return f"({self.name[int(m[4])]}{m[5] or ''}) [{m[4]}]"

    def _fix(self, m: re.Match, before: str) -> str:
        if m[4]:
            return self._bare(m, before)
        inside, gap, no = m[1], m[2], int(m[3])
        if no in self.src and (cut := _NAMED.match(inside)):  # belge adı da kaynak kaydından yazılır
            inside = f"{short_title(self.src[no][1].chunk.metadata.get('baslik', ''))}, {cut[1]}"
        named = _MADDE.findall(inside)
        if no not in self.src or len(named) != 1 or named[0][1] == self.src[no][0]:
            return f"({inside}){gap}[{no}]"
        others = [n for n, (madde, _) in self.src.items() if madde == named[0][1]]
        words = set(stems(re.split(r"[.;:\n]\s", before.rstrip(" ."))[-1]))
        best = max([no, *others], key=lambda n: len(words & set(stems(self.src[n][1].chunk.content))))
        if best != no:
            if _NAMED.match(inside):
                inside = f"{short_title(self.src[best][1].chunk.metadata.get('baslik', ''))}, {_NAMED.match(inside)[1]}"
            return f"({inside}){gap}[{best}]"
        return f"({_MADDE.sub(lambda x: f'{x[1]}adde {self.src[no][0]}', inside)}){gap}[{no}]"

    def feed(self, token: str) -> str:
        self.buf += token
        i = self.buf.rfind("(")
        if i >= 0 and len(self.buf) - i < _HOLD and not re.match(r"\([^()]*\)(\s*[^\s\[]|\s*\[[^\]]*\])", self.buf[i:]):
            return self._emit(i)  # atıf henüz tamamlanmadı
        j = self.buf.rfind("[")
        if j >= 0 and len(self.buf) - j < _TAIL + 4 and "\n" not in self.buf[j:]:
            opened = re.search(r"\([^()]*\)\s*$", self.buf[:j])
            return self._emit(opened.start() if opened else j)
        return self._emit(len(self.buf))

    def flush(self) -> str:
        return self._emit(len(self.buf))

    def _emit(self, end: int) -> str:
        part, self.buf = self.buf[:end], self.buf[end:]
        out, at = "", 0
        for m in _CITE.finditer(part):
            out += part[at: m.start()]
            out += self._fix(m, self.said + out)  # önceki atıflar düzeltilmiş hâliyle görülür
            at = m.end()
        out += part[at:]
        self.said = (self.said + out)[-2000:]
        return out


def fix_stream(stream: Iterable[tuple[str, str]], chunks: list[RetrievedChunk]) -> Iterator[tuple[str, str]]:
    fixer = CitationFixer(chunks)
    for token, kind in stream:
        if kind == "text":
            token = fixer.feed(token)
            if not token:
                continue
        yield token, kind
    rest = fixer.flush()
    if rest:
        yield rest, "text"


def fix_text(text: str, chunks: list[RetrievedChunk]) -> str:
    fixer = CitationFixer(chunks)
    return fixer.feed(text) + fixer.flush()
