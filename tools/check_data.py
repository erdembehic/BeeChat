#!/usr/bin/env python3
"""LLM'siz veri kontrolü: chunk kalitesi, ID benzersizliği, atıf çözümü.

Kullanım: python tools/check_data.py [--json reports/data_check.json]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import MAX_CHARS, load_all_chunks  # noqa: E402
from rag.config import cfg  # noqa: E402

HEADER = re.compile(r"MEVZUAT NO:|KAYNAK:\s*https?://|={10,}")
GARBLED = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]|Ã.|Ä±")
LIST_MARKER = re.compile(r"^\s*[a-zçğıöşü0-9]{1,3}\)", re.M)
UNBALANCED = re.compile(r"\s(ve|veya|ile|için|olan|gibi|ancak|ayrıca)\s*$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="Ayrıntılı bulguları bu dosyaya yaz")
    args = ap.parse_args()

    chunks = load_all_chunks(cfg)
    issues: list[dict] = []

    def flag(chunk, kind: str, detail: str = "") -> None:
        issues.append({"id": chunk.id, "law": chunk.metadata["mevzuatNo"], "issue": kind, "detail": detail})

    ids = Counter(c.id for c in chunks)
    for cid, n in ids.items():
        if n > 1:
            issues.append({"id": cid, "law": cid.split("_")[0], "issue": "DUPLICATE_ID", "detail": str(n)})

    for c in chunks:
        t = c.metadata["raw_text"]
        if len(t.strip()) < 15:
            flag(c, "TOO_SHORT", t)
        if len(t) > MAX_CHARS * 1.05:
            flag(c, "TOO_LONG", str(len(t)))
        if HEADER.search(t):
            flag(c, "HEADER_LEAK", t[:80])
        if GARBLED.search(t):
            flag(c, "GARBLED_CHARS")
        if c.metadata["parts"] == 1 and UNBALANCED.search(t.rstrip(".;: ")[-30:]):
            flag(c, "DANGLING_END", t[-60:])
        body = LIST_MARKER.sub("", t)
        if body.count("(") != body.count(")") and c.metadata["parts"] == 1:
            flag(c, "UNBALANCED_PARENS")

    # Madde numarası boşlukları: ham JSON'a göre (Mülga maddeler boşluk sayılmaz)
    gaps = {}
    for d in (cfg.parsed_itu_dir, cfg.parsed_senato_dir, cfg.parsed_ext_dir):
        for pf in sorted(Path(d).glob("*.json")):
            if pf.name == "index.json":
                continue
            data = json.loads(pf.read_text(encoding="utf-8"))
            nums = {m["no"] for b in data["bolumler"] for m in b["maddeler"]
                    if not m.get("gecici") and isinstance(m["no"], int)}
            missing = sorted(set(range(1, max(nums, default=0) + 1)) - nums)
            if missing:
                gaps[data["meta"]["mevzuatNo"]] = missing

    # Atıf çözümü
    ids_set = set(ids)
    laws_indexed = {c.metadata["mevzuatNo"] for c in chunks}
    spec = resolved = law_level = law_missing = 0
    unresolved = Counter()
    for c in chunks:
        for a in c.atiflar:
            if a.madde:
                spec += 1
                if f"{a.no}_madde_{a.madde}" in ids_set:
                    resolved += 1
                else:
                    unresolved[a.no] += 1
            elif a.no in laws_indexed:
                law_level += 1
            else:
                law_missing += 1
                unresolved[a.no] += 1

    kinds = Counter(i["issue"] for i in issues)
    print(f"\nChunk: {len(chunks)} | benzersiz ID: {len(ids)} | kanun/yönetmelik: {len(laws_indexed)}")
    print("Sorunlar:", dict(kinds) or "yok")
    print(f"Madde numarası boşluğu olan belge: {len(gaps)} (örn. {dict(list(gaps.items())[:3])})")
    print(f"Atıflar: belirli madde {spec} (çözülen {resolved}), kanun düzeyi {law_level}, "
          f"indekste olmayan kanun {law_missing}")
    print("İndekste bulunmayan/çözülemeyen en sık atıflar:", unresolved.most_common(6))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"issues": issues, "gaps": gaps, "unresolved": unresolved.most_common()},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print("Ayrıntı:", args.json)
    return 1 if kinds.get("DUPLICATE_ID") or kinds.get("HEADER_LEAK") or kinds.get("GARBLED_CHARS") else 0


if __name__ == "__main__":
    sys.exit(main())
