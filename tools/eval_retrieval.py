#!/usr/bin/env python3
"""Getirme (retrieval) doğruluğunu altın soru setiyle ölçer: eval/gold.jsonl.

Her soru için beklenen madde(ler) bilinir; sistemin bu maddeyi bulup bulmadığına bakılır.
  - aday@K   : karma aramanın (vektör + kelime) ilk K adayında doğru madde var mı (rerank öncesi)
  - isabet@1 : rerank sonrası en üstteki kaynak doğru mu
  - isabet@3 : ilk 3 kaynak içinde doğru madde var mı
  - isabet@N : LLM'e giden tüm kaynaklar (rerank_top_k) içinde var mı
  - MRR      : doğru maddenin sırasının tersi (ortalama)

  python tools/eval_retrieval.py              # gerçek sistem (kurulu indeks)
  python tools/eval_retrieval.py --offline    # anahtarsız taban çizgi (basit yerel taklitlerle)
  python tools/eval_retrieval.py --gold eval/holdout.jsonl   # ayar yapılırken kullanılmayan sorular
  python tools/eval_retrieval.py --gold eval/prova.json      # prova seti (LLM'siz)
  python tools/eval_retrieval.py -v           # yanlış bulunan soruları ayrıntılı göster
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def parent(chunk_id: str) -> str:
    return chunk_id.split("__p")[0]


def load_gold(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":  # prova seti
        return [{"q": s["soru"], "expect": s["madde"], "analiz": s.get("analiz")}
                for s in json.loads(text) if s["madde"] and not s.get("once")]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def evaluate(retriever, gold: list[dict], verbose: bool = False) -> dict:
    n = len(gold)
    k_cand = retriever.cfg.retrieve_top_k
    tot = {"aday": 0, "h1": 0, "h3": 0, "hN": 0, "mrr": 0.0}
    times: list[float] = []
    for item in gold:
        expect = set(item["expect"])
        cands = [parent(cid) for cid in retriever.candidates(item["q"])]
        t0 = time.monotonic()
        # Durum analizinde sorguları LLM çıkarır; burada yalnızca ham metinle, yani en kötü durumla ölçülür
        hits = retriever.retrieve_multi([item["q"]], item["q"]) if item.get("analiz") else retriever.retrieve(item["q"])
        final = [parent(rc.chunk.id) for rc in hits]
        times.append(time.monotonic() - t0)
        rank = next((i for i, cid in enumerate(final, 1) if cid in expect), None)
        tot["aday"] += bool(expect & set(cands))
        tot["h1"] += rank == 1
        tot["h3"] += bool(rank and rank <= 3)
        tot["hN"] += bool(rank)
        tot["mrr"] += 1 / rank if rank else 0.0
        if verbose and rank != 1:
            durum = f"sıra {rank}" if rank else "BULUNAMADI"
            print(f"✗ [{durum}] {item['q']}\n    beklenen: {sorted(expect)}\n    bulunan : {final[:3]}")
    res = {
        f"aday@{k_cand}": tot["aday"] / n, "isabet@1": tot["h1"] / n, "isabet@3": tot["h3"] / n,
        f"isabet@{retriever.cfg.rerank_top_k}": tot["hN"] / n, "MRR": tot["mrr"] / n, "soru": n,
        "süre_p50": sorted(times)[n // 2], "süre_max": max(times),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="NVIDIA'sız taban çizgi")
    ap.add_argument("--gold", default=str(ROOT / "eval" / "gold.jsonl"))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    gold = load_gold(Path(args.gold))
    if args.offline:
        sys.path.insert(0, str(ROOT / "tools"))
        import demo_offline
        retriever = demo_offline.offline_retriever(top_k=6)
    else:
        from rag.retriever import Retriever
        retriever = Retriever()

    res = evaluate(retriever, gold, args.verbose)
    if args.offline:
        label = "Çevrimdışı taban çizgi (yerine konan modeller)"
    else:
        from rag import embedder, reranker_api
        rr = reranker_api.PROVIDER if reranker_api.DISABLED or reranker_api.PROVIDER != "local" else \
            __import__("rag.local_models", fromlist=["x"]).rerank_model_name()
        label = f"embedding={embedder.MODEL} | rerank={'kapalı' if reranker_api.DISABLED else rr}"
    print(f"\n{label} — {res.pop('soru')} soru")
    for k, v in res.items():
        if k.startswith("süre"):
            print(f"  {k:<10} {v:6.2f} sn")
        else:
            print(f"  {k:<10} {v:6.1%}" if k != "MRR" else f"  {k:<10} {v:6.3f}")


if __name__ == "__main__":
    main()
