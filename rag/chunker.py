"""Ayrıştırılmış JSON → Chunk. Madde bazlı, benzersiz ID'li, boyutu sınırlı."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .models import Chunk

# Embedding 512, reranker 256 token görür: parça bu sınırların içinde kalmalı. LLM'e maddenin tamamı gider.
MAX_CHARS = int(os.environ.get("CHUNK_MAX_CHARS", "1000"))
MAX_REFS_PER_CHUNK = 30

# Bazı ilk maddelerin başlığına belge üst bilgisi sızmıştır.
_HEADER_RE = re.compile(r"MEVZUAT NO:.*?={10,}\s*", re.S)
_MULGA_RE = re.compile(r"^\(?\s*mülga", re.I)
_SENTENCE_RE = re.compile(r"(?<=[.;:!?])\s+")


def _clean(text: str, title: str) -> str:
    text = _HEADER_RE.sub("", text or "")
    if title and text.startswith(title):
        text = text[len(title):]
    return text.strip()


def _is_mulga(text: str) -> bool:
    return len(text) < 250 and bool(_MULGA_RE.match(text))


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE_RE.split(text):
        while len(sent) > limit:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sent[:limit])
            sent = sent[limit:]
        if cur and len(cur) + len(sent) + 1 > limit:
            pieces.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip() if cur else sent
    if cur:
        pieces.append(cur)
    return pieces


def _units(madde: dict, title: str) -> list[str]:
    units: list[str] = []
    baslik = _clean(madde.get("baslik") or "", title)
    if baslik:
        units.append(baslik)
    for f in madde.get("fikralar", []):
        lines = [_clean(f.get("metin", ""), title)]
        for bent in f.get("bentler", []):
            lines.append(f"  {bent['harf']}) {_clean(bent.get('metin', ''), title)}")
        block = "\n".join(line for line in lines if line.strip())
        if block:
            units += block.split("\n")
    return units


_ENDS = (".", ";", ":", ",", ")", "”", '"')


def _pop_next_heading(units: list[str]) -> str:
    """Kaynakta madde başlığı, maddeden önceki satırdadır ve ayrıştırmada önceki maddenin son satırı
    olarak kalır. Noktalamasız kısa son satır başlıktır: çıkarılıp sonraki maddeye verilir."""
    if len(units) > 1:
        last = units[-1].strip()
        if len(last) <= 90 and len(last.split()) <= 12 and last[:1].isupper() and not last.endswith(_ENDS):
            units.pop()
            return last
    return ""


def short_title(title: str) -> str:
    """'İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANS ... YÖNETMELİĞİ' → 'İTÜ Lisans ... Yönetmeliği'"""
    out = []
    for w in title.replace("İSTANBUL TEKNİK ÜNİVERSİTESİ", "İTÜ").split():
        out.append(w if w == "İTÜ" else w[:1] + w[1:].replace("I", "ı").replace("İ", "i").lower())
    return " ".join(out)


def search_text(content: str, metadata: dict) -> str:
    """Aranan (embed edilen, kelime indeksine giren, rerank edilen) metin: belge, madde ve başlık + içerik."""
    head = metadata.get("aramaBasligi")
    return f"{head}\n{content}" if head else content


def _pack(units: list[str], limit: int) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for unit in units:
        for piece in _split_long(unit, limit):
            if cur and size + len(piece) + 1 > limit:
                parts.append("\n".join(cur))
                cur, size = [], 0
            cur.append(piece)
            size += len(piece) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts


def load_chunks(parsed_dir: Path, tur: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pf in sorted(Path(parsed_dir).glob("*.json")):
        if pf.name == "index.json":
            continue
        data = json.loads(pf.read_text(encoding="utf-8"))
        meta_base = data["meta"]
        senato = tur == "senato"
        doc_tur = meta_base["tur"] if senato else tur  # "esas" (Senato kararı) | "rehber" (web sayfası) | "yok" (YÖK yönetmeliği) | "yonetmelik" (eski RG)
        law = str(meta_base["mevzuatNo"])
        title = meta_base["baslik"]
        if tur == "yonetmelik" and not title.startswith("İSTANBUL TEKNİK ÜNİVERSİTESİ"):
            continue  # İTÜ dışı kurumların yönetmelikleri (ör. 31538) asistanın kapsamı dışındadır
        used: dict[str, int] = {}
        heading = ""

        for bolum in data["bolumler"]:
            for madde in bolum["maddeler"]:
                units = _units(madde, title)
                if senato:  # başlıklar ayrıştırmada yerine konmuştur
                    own_heading = madde["baslik"]
                else:
                    own_heading, heading = heading, _pop_next_heading(units)
                parts = _pack(units, MAX_CHARS)
                if not parts:
                    continue
                if len(parts) == 1 and _is_mulga(parts[0]):
                    continue

                gecici = bool(madde.get("gecici", False))
                kind = "gecici" if gecici else "madde"
                base_id = f"{law}_{kind}_{madde['no']}"
                n = used.get(base_id, 0) + 1
                used[base_id] = n
                if n > 1:
                    base_id = f"{base_id}_dup{n}"

                refs: dict[tuple[str, str | None], dict] = {}
                for a in madde.get("atiflar", []):
                    if a.get("tip") in ("sayili", "tarihli_sayili") and a.get("no"):
                        key = (str(a["no"]), a.get("referansMadde"))
                        refs.setdefault(key, {"no": key[0], "madde": key[1]})
                atiflar = list(refs.values())[:MAX_REFS_PER_CHUNK]
                etiket = madde.get("etiket") or (f"Geçici Madde {madde['no']}" if gecici else f"Madde {madde['no']}")

                arama = f"{short_title(title)}, {etiket}" + (f" – {own_heading}" if own_heading else "")
                for i, text in enumerate(parts):
                    if i:
                        text = f"[{etiket} devamı]\n{text}"
                    chunks.append(Chunk(
                        id=base_id if i == 0 else f"{base_id}__p{i}",
                        content=text,
                        metadata={
                            "mevzuatNo":    law,
                            "baslik":       title,
                            "kaynak":       meta_base.get("kaynak", ""),
                            "tur":          doc_tur,
                            "maddeNo":      madde["no"],
                            "maddeEtiket":  etiket,
                            "gecici":       gecici,
                            "bolumBaslik":  bolum["baslik"],
                            "altBaslik":    bolum.get("altBaslik", ""),
                            "maddeBaslik":  own_heading,
                            "aramaBasligi": arama,
                            "raw_text":     text,
                            "parent_id":    base_id,
                            "part":         i,
                            "parts":        len(parts),
                            "atiflar_list": atiflar if i == 0 else [],
                        },
                    ))
    return chunks


def load_all_chunks(cfg) -> list[Chunk]:
    itu = load_chunks(cfg.parsed_itu_dir, tur="yonetmelik")
    senato = load_chunks(cfg.parsed_senato_dir, tur="senato")
    ext = load_chunks(cfg.parsed_ext_dir, tur="kanun")
    print(f"Chunk: {len(itu)} yönetmelik + {len(senato)} Senato esası/rehber + {len(ext)} kanun = "
          f"{len(itu) + len(senato) + len(ext)} toplam")
    return itu + senato + ext
