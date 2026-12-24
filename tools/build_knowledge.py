#!/usr/bin/env python3
"""Belgelerden bilgi katmanı üretir: kurallar, öğrenci soruları, maddeler arası bağlar → bilgi/<mevzuatNo>.json

  python tools/build_knowledge.py                 # İTÜ yönetmelikleri + 2547; değişmeyen maddeler atlanır
  python tools/build_knowledge.py --belge 22644   # tek belge

Kesilirse kaldığı yerden sürer: her madde metninin özeti saklanır, yalnızca metni değişen madde yeniden işlenir."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import knowledge_build as kb  # noqa: E402
from rag import llm, nvidia  # noqa: E402
from rag.chunker import load_all_chunks, short_title  # noqa: E402
from rag.config import DEFAULT_LLM_MODEL, cfg  # noqa: E402
from rag.embedder import embed_documents  # noqa: E402
from rag.knowledge import derive_scope  # noqa: E402
from rag.links import Evidence, internal_refs  # noqa: E402
from rag.retriever import CORE_LAW, _join  # noqa: E402

OUT = ROOT / "bilgi"
STATS: Counter = Counter()


def ask(model: str, system: str, user: str, max_tokens: int, parse, temperature: float = 0.0):
    """Modeli çağırır; bozuk JSON ve geçici hatalarda yeniden dener."""
    err = None
    for i in range(4):
        try:
            nvidia.gate.acquire(120)
            r = nvidia.llm_client().with_options(timeout=100, max_retries=0).chat.completions.create(
                model=model, temperature=temperature if i == 0 else 0.3, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body=llm._extra_body(model, None))
            STATS["istek"] += 1
            return parse(r.choices[0].message.content or "")
        except Exception as e:  # noqa: BLE001
            err = e
            STATS["yeniden"] += 1
            time.sleep(2 * i)
    raise RuntimeError(f"{type(err).__name__}: {str(err)[:160]}")


def articles() -> dict[str, list]:
    parts = defaultdict(list)
    for c in load_all_chunks(cfg):
        m = c.metadata
        if (m["tur"] != "kanun" or m["mevzuatNo"] == CORE_LAW) and not m["gecici"]:
            parts[m["parent_id"]].append(c)
    return {k: sorted(v, key=lambda c: c.metadata["part"]) for k, v in parts.items()}


def extract(model: str, meta: dict, text: str) -> dict:
    rules, questions, dropped = [], [], []
    for seg in kb.segments(text):
        msg = kb.user_message(meta["baslik"], meta["maddeEtiket"], meta["maddeBaslik"], seg)

        def add(user: str, src: str = seg) -> None:
            d, errors = ask(model, kb.SYSTEM, user, 9000, lambda raw: kb.check(kb.parse(raw), src))
            known = {(kb.norm(r["alinti"]), kb.norm(r["sonuc"])) for r in rules}
            base = len(rules)
            index = {}
            for i, r in enumerate(d["kurallar"], 1):
                if (kb.norm(r["alinti"]), kb.norm(r["sonuc"])) not in known:
                    rules.append(r)
                    index[i] = len(rules)
            STATS["kural"] += len(rules) - base
            questions.extend({**q, "kural": index.get(q["kural"])} for q in d["sorular"])
            dropped.extend(errors)
        add(msg)
        left = kb.uncovered(seg, rules)
        if left:
            STATS["ikinci tur"] += 1
            add(msg + "\n\nŞu cümleler için henüz kural yazılmadı. YALNIZCA bunlardaki kuralları çıkar, sorular boş olsun:\n- "
                + "\n- ".join(left))
        STATS["kapsanmayan cümle"] += len(kb.uncovered(seg, rules))
    STATS["atılan"] += len(dropped)
    return {"hash": kb.text_hash(text), "etiket": meta["maddeEtiket"], "baslik": meta["maddeBaslik"],
            "kurallar": rules, "sorular": questions}


def linked(model: str, own: list, near: list) -> list[dict]:
    keys, body = {}, []
    for tag, mark, rows in (("madde", "A", own), ("yakin", "B", near)):
        lines = []
        for i, (rid, r, label) in enumerate(rows, 1):
            keys[f"{mark}{i}"] = rid
            lines.append(kb.rule_line(f"{mark}{i}", r, label))
        body.append(f"<{tag}>\n" + "\n".join(lines) + f"\n</{tag}>")
    return ask(model, kb.LINK_SYSTEM, "\n".join(body), 1600, lambda raw: kb.parse_links(raw, keys))


def verified(model: str, links: list[dict], by_id: dict) -> list[dict]:
    """Maddeler arası bağları tek tek sınar: birlikte okunmazsa yanıt yanlış olur mu?"""
    if not links:
        return []
    body = "\n\n".join(f"{i}. ({x['tur']})\n{kb.rule_line('A', *by_id[x['a']])}\n{kb.rule_line('B', *by_id[x['b']])}"
                       for i, x in enumerate(links, 1))
    yes = ask(model, kb.VERIFY_SYSTEM, body, 300, lambda raw: json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["evet"])
    return [x for i, x in enumerate(links, 1) if i in yes]


def glossary(model: str, workers: int, articles: list[tuple[str, str]], guarded) -> None:
    """Öğrenci kelimesi → resmî terim sözlüğü (bilgi/sozluk.json). Öneriler oylanır: kaç madde grubunda çıktığı saklanır."""
    groups, size = [[]], 0
    for _, text in articles:
        if size > 2500:
            groups.append([])
            size = 0
        groups[-1].append(text)
        size += len(text)
    votes: Counter = Counter()

    def one(text: str, heat: float) -> None:
        votes.update(set(ask(model, kb.TERMS_SYSTEM, text, 3000, lambda raw: kb.parse_terms(raw, text), heat)))

    with ThreadPoolExecutor(workers) as ex:
        for i, g in enumerate(groups):
            for heat in (0.0, 0.6, 0.6):  # bağımsız okumalar: tek seferlik uydurma kelime düşük oy alır
                ex.submit(guarded, f"sözlük {i}", lambda g=g, heat=heat: one("\n\n".join(g), heat))
    rows = [{"ogrenci": w, "terim": t, "oy": n} for (w, t), n in sorted(votes.items(), key=lambda x: (x[0][0], -x[1]))]
    (OUT / "sozluk.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"sözlük: {len(rows)} eşleme, {len(groups)} grup", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--belge", nargs="*")
    ap.add_argument("--model", default=DEFAULT_LLM_MODEL)
    ap.add_argument("--asama", choices=("kural", "profil", "sozluk", "bag", "hepsi"), default="hepsi")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    arts = articles()
    docs = defaultdict(list)
    for pid, cs in arts.items():
        docs[cs[0].metadata["mevzuatNo"]].append(pid)
    todo = [d for d in docs if not args.belge or d in args.belge]
    # öğrenci yönetmelikleri önce: kesilirse en gerekli kısım hazır olur
    todo.sort(key=lambda d: (("UYGULAMA VE ARAŞTIRMA" in arts[docs[d][0]][0].metadata["baslik"]), d == CORE_LAW, d))
    data = {d: json.loads((OUT / f"{d}.json").read_text(encoding="utf-8")) if (OUT / f"{d}.json").exists() else
            {"baslik": arts[docs[d][0]][0].metadata["baslik"], "maddeler": {}, "baglar": []} for d in todo}

    def for_students(d: str) -> bool:
        """Eğitim-öğretim yönetmelikleri ve 2547; enstitü/merkez kuruluş yönetmeliklerinde yalnızca metindeki atıflar alınır."""
        return d == CORE_LAW or "ÖĞRETİM" in data[d]["baslik"]

    texts = {p: _join(arts[p]) for d in todo for p in docs[d]}
    lock, failed, t0 = threading.Lock(), [], time.time()

    def save(d: str) -> None:
        with lock:
            order = {p: data[d]["maddeler"][p] for p in docs[d] if p in data[d]["maddeler"]}
            data[d]["maddeler"] = order
            tmp = OUT / f"{d}.tmp"
            tmp.write_text(json.dumps(data[d], ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(OUT / f"{d}.json")

    def guarded(name: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed.append(f"{name}: {e}")
        STATS["iş"] += 1
        if STATS["iş"] % 40 == 0:
            print(f"[{time.time() - t0:.0f} sn] {dict(STATS)} hata={len(failed)}", flush=True)

    def one(d: str, p: str) -> None:
        got = extract(args.model, arts[p][0].metadata, texts[p])
        data[d]["maddeler"][p] = got
        save(d)

    def profile(d: str) -> None:
        asked = [q["soru"] for a in data[d]["maddeler"].values() for q in a["sorular"]]
        body = (f"{data[d]['baslik']}\n\n" + "\n\n".join(texts[p][:900] for p in docs[d][:4])
                + "\n\nMadde başlıkları: " + "; ".join(arts[p][0].metadata["maddeBaslik"] for p in docs[d])[:1500]
                + "\n\nÖğrenci soruları: " + " ".join(asked[:: max(1, len(asked) // 40)]))
        data[d]["profil"] = ask(args.model, kb.PROFILE_SYSTEM, body, 400, kb.parse_profile)
        save(d)

    if args.asama in ("profil", "hepsi"):
        with ThreadPoolExecutor(args.workers) as ex:
            for d in todo:
                if d != CORE_LAW and "genel" not in data[d].get("profil", {}):
                    ex.submit(guarded, f"{d} profil", lambda d=d: profile(d))
        docs_all = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in OUT.glob("[0-9]*.json")}
        scope = {no: [" ".join(k) for k in v] for no, v in sorted(derive_scope(docs_all).items())}
        (OUT / "kapsam.json").write_text(json.dumps(scope, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.asama == "profil":
        print(f"BİTTİ hata {len(failed)}: {failed[:20]}")
        return 1 if failed else 0

    if args.asama in ("sozluk", "hepsi"):
        glossary(args.model, args.workers, [(p, texts[p]) for d in todo if for_students(d) for p in docs[d]
                                            if data[d]["maddeler"].get(p, {}).get("sorular")], guarded)
    if args.asama == "sozluk":
        print(f"BİTTİ hata {len(failed)}: {failed[:20]}")
        return 1 if failed else 0

    with ThreadPoolExecutor(args.workers) as ex:
        for d in todo:
            data[d]["maddeler"] = {p: v for p, v in data[d]["maddeler"].items() if p in texts}
            for p in docs[d]:
                if data[d]["maddeler"].get(p, {}).get("hash") != kb.text_hash(texts[p]):
                    ex.submit(guarded, p, lambda d=d, p=p: one(d, p))
    print(f"kurallar bitti [{time.time() - t0:.0f} sn] {dict(STATS)}", flush=True)

    if args.asama == "kural":
        print(f"BİTTİ hata {len(failed)}: {failed[:20]}", flush=True)
        return 1 if failed else 0

    # ── Bağlar ──────────────────────────────────────────────────────────
    # Aday bağlar: maddenin metinde andığı maddeler (kesin) + anlamca en yakın kurallar (yerel embedding modeli).
    if CORE_LAW not in data and (OUT / f"{CORE_LAW}.json").exists():
        data[CORE_LAW] = json.loads((OUT / f"{CORE_LAW}.json").read_text(encoding="utf-8"))

    def name(d: str, label: str) -> str:
        return f"{short_title(data[d]['baslik'])[:60]} {label}"

    rules = [(f"{p}#{i}", r, name(d, a["etiket"]), d, p, bool(a["sorular"]))
             for d in data if for_students(d) for p, a in data[d]["maddeler"].items() if a["sorular"] for i, r in enumerate(a["kurallar"], 1)]
    vecs = np.asarray(embed_documents([f"{r['kosul']} {r['sonuc']} {r['istisna']}"[:500] for _, r, *_ in rules]), dtype=np.float32)
    doc_of, art_of = np.array([x[3] for x in rules]), np.array([x[4] for x in rules])
    useful = np.array([x[5] for x in rules])
    print(f"kural vektörleri hazır [{time.time() - t0:.0f} sn] {len(rules)}", flush=True)
    by_id = {rid: (r, label) for rid, r, label, *_ in rules}
    evidence = {d: Evidence({x[0]: x[1]["alinti"] for x in rules if x[3] in (d, CORE_LAW)}) for d in todo}
    found = defaultdict(list)

    cache_file = OUT.parent / ".bag_onbellek.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def link(d: str, p: str, refs: set[str]) -> None:
        mine = np.flatnonzero(art_of == p)
        allowed = useful & (art_of != p) & ((doc_of == d) | (doc_of == CORE_LAW))
        sims = np.where(allowed, (vecs @ vecs[mine].T).max(axis=1), -1)
        near = [i for i in np.argsort(-sims)[:24] if sims[i] > 0]
        near += [i for i in np.flatnonzero(np.isin(art_of, list(refs)))[:30] if i not in near]
        key = kb.text_hash("|".join([*(rules[i][0] + rules[i][1]["alinti"] for i in [*mine, *near]), *sorted(refs)]))
        if key in cache:
            found[d].extend(cache[key])
            return
        result: list[dict] = []
        for k in range(0, len(mine), 40):
            got = linked(args.model, [rules[i][:3] for i in mine[k: k + 40]], [rules[i][:3] for i in near])
            inner = [x for x in got if x["b"].startswith(f"{p}#")]
            cross = [x for x in got if not x["b"].startswith(f"{p}#")]
            STATS["aday bağ"] += len(cross)
            cross = [{**x, "kanit": k} for x in cross if (k := evidence[d].of(x["a"], x["b"]))]
            STATS["kanıtlı aday"] += len(cross)
            cross = verified(args.model, cross, by_id)
            STATS["maddeler arası bağ"] += len(cross)
            result += inner + cross
        with lock:
            found[d].extend(result)
            cache[key] = result
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    done_before = len(failed)
    with ThreadPoolExecutor(args.workers) as ex:
        for d in todo:
            refs = {p: [(q, c) for no, c in internal_refs(texts[p]) if (q := f"{d}_madde_{no}") in texts and q != p] for p in docs[d]}
            found[d] = [{"a": p, "b": q, "tur": "atif", "alinti": c[:300]} for p, qs in refs.items() for q, c in qs]
            for p in docs[d]:
                a = data[d]["maddeler"].get(p)
                if a and a["kurallar"] and a["sorular"] and for_students(d):
                    ex.submit(guarded, f"{p} bağ", lambda d=d, p=p, r={q for q, _ in refs[p]}: link(d, p, r))
    for d in todo:
        uniq = {}
        for x in found[d]:
            uniq.setdefault((*sorted((x["a"], x["b"])),), x)
        data[d]["baglar"] = sorted(uniq.values(), key=lambda x: (x["tur"] != "atif", x["a"], x["b"]))
        save(d)
    print(f"bağ hatası: {len(failed) - done_before}")
    print(f"BİTTİ [{time.time() - t0:.0f} sn] {dict(STATS)}\nhata {len(failed)}: {failed[:20]}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
