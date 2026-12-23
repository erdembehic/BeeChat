"""Kelime tabanlı arama (BM25). Vektör araması anlamı, bu ise "gözetim listesi", "%70" gibi birebir
terimleri yakalar. İndeks Qdrant'taki metinlerden ilk kullanımda bellekte kurulur."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_K1, _B = 1.2, 0.75
_WORD = re.compile(r"[a-zçğıöşüâîû0-9]+")


def stems(text: str) -> list[str]:
    """Türkçe ekler sona geldiği için kelimenin ilk 5 harfi kök yerine geçer."""
    low = text.replace("İ", "i").replace("I", "ı").lower()
    return [w[:5] for w in _WORD.findall(low) if len(w) > 1]


class BM25:
    def __init__(self, texts: list[str]):
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lens = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(stems(text))
            lens[i] = sum(counts.values())
            for w, tf in counts.items():
                postings[w][0].append(i)
                postings[w][1].append(tf)
        self.n = len(texts)
        norm = _K1 * (1 - _B + _B * lens / max(float(lens.mean()), 1.0)) if self.n else lens
        self._post = {}
        for w, (ids, tfs) in postings.items():
            idx, tf = np.array(ids), np.array(tfs, dtype=np.float32)
            idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            self._post[w] = (idx, idf * tf * (_K1 + 1) / (tf + norm[idx]))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for w in set(stems(query)):
            if w in self._post:
                idx, val = self._post[w]
                out[idx] += val
        return out
