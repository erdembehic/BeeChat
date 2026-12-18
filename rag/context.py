"""LLM bağlamı: kaynakları veri olarak etiketler (prompt injection'a karşı sınırlı)."""
from __future__ import annotations

from .models import RetrievedChunk

MAX_CONTEXT_CHARS = 18000


def _etiket(meta: dict) -> str:
    return meta.get("maddeEtiket") or f"Madde {meta.get('maddeNo', '?')}"


def source_label(rc: RetrievedChunk) -> str:
    m = rc.chunk.metadata
    return f"{m['baslik']} — {_etiket(m)}"


def unique_sources(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for rc in chunks:
        label = source_label(rc)
        if label not in seen:
            seen.add(label)
            out.append(rc)
    return out


def _escape(text: str) -> str:
    return text.replace("</kaynak", "‹/kaynak").replace("</soru", "‹/soru")


def build_context(chunks: list[RetrievedChunk], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    parts: list[str] = []
    total = 0
    for i, rc in enumerate(chunks, 1):
        m = rc.chunk.metadata
        xref = ' atif="çapraz referans"' if rc.source == "ref_expansion" else ""
        belge = m["baslik"].replace('"', "'")
        block = (
            f'<kaynak no="{i}" belge="{belge}" madde="{_etiket(m)}"{xref}>\n'
            f"{_escape(rc.chunk.content)}\n</kaynak>"
        )
        if parts and total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def build_user_message(soru: str, chunks: list[RetrievedChunk]) -> str:
    return f"<kaynaklar>\n{build_context(chunks)}\n</kaynaklar>\n\n<soru>\n{_escape(soru)}\n</soru>"


def _url(meta: dict) -> str:
    url = meta.get("kaynak") or ""
    return url if url.startswith("https://www.mevzuat.gov.tr/") else ""


def source_items(chunks: list[RetrievedChunk], limit: int = 6) -> list[dict]:
    """Kullanıcıya gösterilecek kaynaklar: yalnızca doğrudan bulunan maddeler (çapraz atıflar bağlamdır)."""
    out = []
    for rc in unique_sources(chunks):
        if rc.source != "dense":
            continue
        m = rc.chunk.metadata
        out.append({"belge": m["baslik"], "madde": _etiket(m), "url": _url(m)})
        if len(out) == limit:
            break
    return out


def footer_from_items(items: list[dict]) -> str:
    if not items:
        return ""
    lines = []
    for it in items:
        label = f"{it['belge']} — {it['madde']}"
        lines.append(f"- [{label}]({it['url']})" if it.get("url") else f"- {label}")
    return "\n\n---\n**Kaynaklar:**\n" + "\n".join(lines)


def sources_footer(chunks: list[RetrievedChunk], limit: int = 6) -> str:
    return footer_from_items(source_items(chunks, limit))
