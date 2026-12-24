"""Karma arama (vektör + kelime) → çapraz atıflar → rerank → maddenin tamamı.

Arama küçük parçalarda yapılır (embedding ve reranker uzun maddeyi keserdi), LLM'e ise bulunan
parçanın ait olduğu maddenin bütünü verilir."""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from dataclasses import replace

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from . import jargon
from .chunker import search_text
from .config import Config
from .config import cfg as default_cfg
from .embedder import embed_queries
from .ids import point_id
from .indexer import questions_name
from .knowledge import knowledge
from .lexical import BM25, stems
from .models import Chunk, RetrievedChunk
from .reranker_api import rerank
from .store import get_client

CORE_LAW = "2547"  # Yükseköğretim Kanunu: öğrenciyi doğrudan ilgilendiren tek kanun
_RRF_K = 20
_AMNESTY = re.compile(r"geçici|(?<!\w)af(?!\w)|(?<!\w)aff[ıe]")
_STAFF = re.compile(r"personel|öğretim (üye|elem|gör)|araştırma gör|memur|akademisyen|rektör|dekan|madde \d")
_STAFF_TEXT = re.compile(r"personel|öğretim eleman|öğretim üye|memur|aylık|kademe|kamu görevi")
_RRF_PENALTY = 0.012   # aday seçiminde: anılmayan program/kanun ve geçici maddeler
_GECICI_PENALTY = 1.0  # rerank skoru biriminde
_RRF_MIX = 50.0        # rerank skoruna eklenen ilk aşama payı


def _low(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def _join(chunks: list[Chunk]) -> str:
    out = []
    for c in chunks:
        text = c.content
        if c.metadata.get("part") and text.startswith("["):
            text = text.split("\n", 1)[-1]  # "[Madde 14 devamı]" satırı
        out.append(text)
    return "\n".join(out)


class Retriever:
    _staff_articles: set[str] = set()
    _has_questions: bool | None = None

    def __init__(self, cfg: Config = default_cfg, client: QdrantClient | None = None):
        self.cfg = cfg
        self.client = client or get_client(cfg)
        self._lex: tuple[BM25, list[str]] | None = None
        self._lex_lock = threading.Lock()

    @staticmethod
    def _to_chunk(payload: dict, score: float, source: str) -> RetrievedChunk:
        atiflar = json.loads(payload.get("atiflar_json", "[]"))
        chunk = Chunk(
            id=payload["chunk_id"],
            content=payload.get("raw_text", ""),
            metadata={**payload, "atiflar_list": atiflar},
        )
        return RetrievedChunk(chunk=chunk, score=score, source=source)

    def _search(self, vec: list[float], limit: int, qfilter: Filter | None = None,
                source: str = "dense") -> list[RetrievedChunk]:
        res = self.client.query_points(
            collection_name=self.cfg.collection_name,
            query=vec,
            limit=limit,
            query_filter=qfilter,
            with_payload=True,
        )
        return [self._to_chunk(p.payload, p.score, source) for p in res.points if p.payload]

    def dense_search(self, query: str, limit: int | None = None,
                     qfilter: Filter | None = None) -> list[RetrievedChunk]:
        vec = embed_queries([query])[0]
        return self._search(vec, limit or self.cfg.retrieve_top_k, qfilter)

    # ── Çapraz referans genişletme ────────────────────────────────────── #

    def expand_refs(self, retrieved: list[RetrievedChunk], vec: list[float]) -> list[RetrievedChunk]:
        """Belirli madde atıflarını ID ile çeker; madde numarası olmayan atıflarda
        atıf yapılan kanun içinde sorguya en yakın maddeleri arar."""
        cfg = self.cfg
        existing = {rc.chunk.id for rc in retrieved}
        specific: dict[str, str] = {}    # chunk_id -> kanun no
        law_level: dict[str, None] = {}  # kanun no (sıralı küme)

        for rc in retrieved:
            own = str(rc.chunk.metadata.get("mevzuatNo"))
            for atif in rc.chunk.atiflar:
                if atif.no == own:
                    continue
                if atif.madde:
                    cid = f"{atif.no}_madde_{atif.madde}"
                    if cid not in existing and len(specific) < cfg.max_ref_fetch:
                        specific[cid] = atif.no
                elif len(law_level) < cfg.max_ref_laws:
                    law_level[atif.no] = None

        extra: list[RetrievedChunk] = []
        if specific:
            ids = list(specific)
            records = self.client.retrieve(
                collection_name=cfg.collection_name,
                ids=[point_id(c) for c in ids],
                with_payload=True,
            )
            found = {r.payload["chunk_id"] for r in records if r.payload}
            extra += [self._to_chunk(r.payload, 0.0, "ref_expansion") for r in records if r.payload]
            for cid in ids:
                if cid not in found and len(law_level) < cfg.max_ref_laws:
                    law_level[specific[cid]] = None

        for no in law_level:
            flt = Filter(must=[FieldCondition(key="mevzuatNo", match=MatchValue(value=no))])
            extra += self._search(vec, cfg.ref_law_hits, flt, source="ref_expansion")

        seen = set(existing)
        out = list(retrieved)
        for rc in extra:
            if rc.chunk.id not in seen:
                seen.add(rc.chunk.id)
                out.append(rc)
        return out

    def _linked(self, scored: list[tuple[RetrievedChunk, float]]) -> list[RetrievedChunk]:
        """En iyi adayların, belgede açıkça atıf yaptığı ya da istisna/aşama/tanım bağıyla bağlı olduğu maddeler."""
        arts = knowledge().articles
        have = {rc.chunk.metadata.get("parent_id", rc.chunk.id) for rc, _ in scored}
        ids: dict[str, None] = {}
        for pid in list(dict.fromkeys(rc.chunk.metadata.get("parent_id", rc.chunk.id) for rc, _ in scored))[:4]:
            ids.update({q: None for q in list(arts.get(pid, {}))[:4] if q not in have})
        return list(self._fetch(list(ids)[:8], "ref_expansion").values())

    # ── Öğrenci soruları ──────────────────────────────────────────────── #

    def _similar_questions(self, vec: list[float]) -> dict[str, tuple[float, str]]:
        """Kendisine ait öğrenci sorularından biri sorulana benzeyen parçalar: {parça: (benzerlik, soru)}, sırayla."""
        name = questions_name(self.cfg)
        if self._has_questions is None:
            self._has_questions = name in {c.name for c in self.client.get_collections().collections}
        if not self._has_questions:
            return {}
        points = self.client.query_points(name, query=vec, limit=self.cfg.pool // 2, with_payload=True).points
        out: dict[str, tuple[float, str]] = {}
        for p in points:
            out.setdefault(p.payload["chunk_id"], (p.score, p.payload["soru"]))
        return out

    # ── Kelime araması ve birleştirme ─────────────────────────────────── #

    def _lexical(self) -> tuple[BM25, list[str]]:
        with self._lex_lock:
            if self._lex is None:
                ids, texts, offset = [], [], None
                staff: Counter[str] = Counter()
                while True:
                    points, offset = self.client.scroll(
                        self.cfg.collection_name, limit=2000, offset=offset, with_vectors=False,
                        with_payload=["chunk_id", "raw_text", "aramaBasligi", "tur", "parent_id"])
                    for p in points:
                        ids.append(p.payload["chunk_id"])
                        texts.append(search_text(p.payload.get("raw_text", ""), p.payload))
                        if p.payload.get("tur") == "kanun":
                            low = _low(p.payload.get("raw_text", ""))
                            staff[p.payload.get("parent_id") or ids[-1]] += (len(_STAFF_TEXT.findall(low))
                                                                            - 3 * low.count("öğrenci"))
                    if offset is None:
                        break
                self._staff_articles = {pid for pid, n in staff.items() if n > 1}
                self._lex = BM25(texts), ids
            return self._lex

    def _fetch(self, ids: list[str], source: str = "dense") -> dict[str, RetrievedChunk]:
        if not ids:
            return {}
        records = self.client.retrieve(self.cfg.collection_name, ids=[point_id(c) for c in ids], with_payload=True)
        return {r.payload["chunk_id"]: self._to_chunk(r.payload, 0.0, source) for r in records if r.payload}

    def _hybrid(self, text: str, vec: list[float], limit: int,
                qfilter: Filter | None = None, known: bool = True) -> list[tuple[RetrievedChunk, float]]:
        """known: sözlük (jargon) sorudaki öğrenci sözünü tanıdı mı? Tanımadıysa benzer sorulara daha çok yer verilir.
        Vektör ve kelime sıralarını birleştirir (reciprocal rank fusion). [(parça, puan)]"""
        found = {rc.chunk.id: rc for rc in self._search(vec, self.cfg.pool, qfilter)}
        points = {cid: 1 / (_RRF_K + i) for i, cid in enumerate(found)}
        if qfilter is None:
            bm25, ids = self._lexical()
            scores = bm25.scores(text)
            top = [int(i) for i in scores.argsort()[::-1][: self.cfg.pool] if scores[i] > 0]
            for rank, i in enumerate(top):
                points[ids[i]] = points.get(ids[i], 0.0) + 1 / (_RRF_K + rank)
            found.update(self._fetch([ids[i] for i in top if ids[i] not in found]))
        asked = self._similar_questions(vec) if qfilter is None and self.cfg.question_slots_unknown else {}
        found.update(self._fetch([cid for cid in asked if cid not in found]))
        for cid in asked:
            points.setdefault(cid, 0.0)
            if cid in found:
                m = found[cid].chunk.metadata
                found[cid].similar, soru = asked[cid]
                quote = knowledge().answers.get((m.get("parent_id", cid), soru))
                found[cid].passage = search_text(quote, m) if quote else ""
        q = _low(text)
        ranked = [(found[cid], p - _RRF_PENALTY * (self._off_program(q, found[cid].chunk)
                                                   + self._other_law(q, found[cid].chunk)
                                                   + bool(found[cid].chunk.metadata.get("gecici"))))
                  for cid, p in points.items() if cid in found]
        ranked.sort(key=lambda x: -x[1])
        # Benzer öğrenci sorusu bir maddeyi ek aday yapar (öğrenci dili sözlükte olmasa da madde bulunur);
        # diğer adayların yerini almaz, sırasını maddenin kendi metni belirler (bkz. _asked_before).
        top = ranked[:limit]
        have = {rc.chunk.id for rc, _ in top}
        by_id = {rc.chunk.id: (rc, p) for rc, p in ranked}
        extra = [by_id[c] for c in asked if c in by_id and c not in have and not self._off_program(q, by_id[c][0].chunk)]
        return top + extra[: self.cfg.question_slots if known else self.cfg.question_slots_unknown]

    # ── Sıralama cezaları ─────────────────────────────────────────────── #

    @staticmethod
    def _off_program(q: str, chunk: Chunk) -> bool:
        """Sorunun anmadığı bir programa ait yönetmelik mi? (Belgelerin kapsamından türetilir, bkz. bilgi/kapsam.json)"""
        return knowledge().off_program(q, str(chunk.metadata.get("mevzuatNo", "")))

    @staticmethod
    def _other_law(q: str, chunk: Chunk) -> bool:
        """2547 dışında, sorunun adıyla ya da numarasıyla anmadığı bir kanun mu? (Medeni Kanun, TTK …)"""
        m = chunk.metadata
        no = str(m.get("mevzuatNo", ""))
        if m.get("tur") != "kanun" or no == CORE_LAW or no in q:
            return False
        name = set(stems(m.get("baslik", ""))) - {"kanun", "hakkı", "ile", "ve", "bazı", "dair", "türk"}
        if len(name) < 2 and "kanun" not in q and "yasa" not in q:
            return True  # "ceza alır mıyım" sorusu Türk Ceza Kanununu anmış sayılmaz
        return not name or len(name & set(stems(q))) < max(1, (len(name) + 1) // 2)

    @staticmethod
    def _expired(q: str, chunk: Chunk) -> bool:
        """Geçici madde (çoğu süresi dolmuş öğrenci affı): yalnızca af ya da geçici madde sorulursa."""
        return bool(chunk.metadata.get("gecici")) and not _AMNESTY.search(q)

    def _staff_only(self, q: str, chunk: Chunk) -> bool:
        """Bütünü öğrenciden değil personelden söz eden kanun maddesi mi? (Metinden sayılır, bkz. _lexical)"""
        return chunk.metadata.get("parent_id", chunk.id) in self._staff_articles and not _STAFF.search(q)

    def _unfit(self, q: str, chunk: Chunk) -> bool:
        return self._expired(q, chunk) or self._staff_only(q, chunk)

    def _penalty(self, q: str, chunk: Chunk) -> float:
        return (self.cfg.program_penalty * self._off_program(q, chunk)
                + self.cfg.other_law_penalty * self._other_law(q, chunk)
                + self.cfg.level_penalty * knowledge().other_level(q, str(chunk.metadata.get("mevzuatNo", "")))
                + self.cfg.guide_penalty * {"rehber": 1, "yok": 2}.get(chunk.metadata.get("tur"), 0)
                + _GECICI_PENALTY * bool(chunk.metadata.get("gecici")))

    def _asked_before(self, rc: RetrievedChunk) -> float:
        """Soru, maddeye ait bir öğrenci sorusuyla neredeyse aynıysa (e5 benzerliği 0,92'den sonra anlamlıdır) madde öne geçer."""
        return self.cfg.question_bonus * min(1.0, max(0.0, (rc.similar - self.cfg.question_floor) / 0.05))

    # ── Rerank ────────────────────────────────────────────────────────── #

    def rerank_chunks(self, query: str, candidates: list[RetrievedChunk], top_k: int | None = None,
                      prior: dict[str, float] | None = None) -> list[RetrievedChunk]:
        """En iyi `top_k` madde (madde başına en iyi parça) + en fazla `ref_slots` çapraz atıf maddesi.
        Skorlar ham rerank skorudur; cezalar yalnızca sırayı etkiler (RELEVANCE_MIN bozulmaz)."""
        if not candidates:
            return candidates
        top_n = top_k or self.cfg.rerank_top_k
        # Uzun maddenin sorulan bendi öteki bentlerin arasında kaybolmasın: benzer sorunun yanıtı olan cümle ayrıca puanlanır
        docs = [search_text(rc.chunk.content, rc.chunk.metadata) for rc in candidates]
        extra = [i for i, rc in enumerate(candidates) if rc.passage]
        ranked = rerank(query, docs + [candidates[i].passage for i in extra], top_n=len(docs) + len(extra))
        if extra and not any(score is None for _, score in ranked):
            best: dict[int, float] = {}
            for idx, score in ranked:
                i = idx if idx < len(docs) else extra[idx - len(docs)]
                best[i] = max(score, best.get(i, score))
            ranked = sorted(best.items(), key=lambda x: -x[1])
        else:
            ranked = [x for x in ranked if x[0] < len(docs)]
        if ranked and all(score is None for _, score in ranked):  # rerank yok: ilk aşamanın sırası kalır
            order = [(rc, 0.0) for rc in candidates]
            n_refs = self.cfg.refs_without_rerank
        else:
            q = _low(query)
            order = []
            for idx, score in ranked:
                rc = candidates[idx]
                rc.score = score
                order.append((rc, score - self._penalty(q, rc.chunk)
                              + self._asked_before(rc) + _RRF_MIX * (prior or {}).get(rc.chunk.id, 0.0)))
            order.sort(key=lambda x: -x[1])
            n_refs = self.cfg.ref_slots
        main: dict[str, RetrievedChunk] = {}
        refs: dict[str, RetrievedChunk] = {}
        q = _low(query)
        order = [x for x in order if not self._unfit(q, x[0].chunk)] or order
        for i, (rc, _) in enumerate(order):
            if i and main and rc.source != "ref_expansion" and self._other_law(q, rc.chunk):
                continue  # Avukatlık Kanunu vb.: yalnızca adı anılırsa, atıfla geldiyse ya da en iyi sonuçsa girer
            pid = rc.chunk.metadata.get("parent_id", rc.chunk.id)
            if rc.source == "ref_expansion":
                refs.setdefault(pid, rc)
            elif len(main) < top_n:
                main.setdefault(pid, rc)
        # İlk maddelere bağlı olup sırada geride kalan aday da atıf maddesi sayılır
        linked = {b for pid in list(main)[:3] for b in list(knowledge().articles.get(pid, {}))[:6]}
        for rc, _ in order:
            pid = rc.chunk.metadata.get("parent_id", rc.chunk.id)
            if pid in linked and pid not in main and rc.source != "ref_expansion" and pid not in refs:
                refs[pid] = replace(rc, source="ref_expansion")
        # Herkese uygulanan genel kanun en iyi sonuç olsa da öğrenciye özgü hükümlerin arkasında durur; sorunun anmadığı
        # programın belgesi de öyle (model ilk kaynağın kuralını öteki belgenin adıyla yazabiliyor)
        hits = sorted(main.values(), key=lambda rc: (self._other_law(q, rc.chunk), self._off_program(q, rc.chunk)))
        return hits + [rc for pid, rc in refs.items() if pid not in main][:n_refs]

    # ── Maddeyi tamamlama ─────────────────────────────────────────────── #

    def _whole_articles(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Bulunan parçaları maddenin tamamına genişletir. Madde `article_chars` sınırından uzunsa
        bulunan parçadan başlayıp önce sonrasını, sonra öncesini ekleyerek sınıra kadar alır."""
        ids = []
        for rc in hits:
            m = rc.chunk.metadata
            pid = m.get("parent_id", rc.chunk.id)
            ids += [pid if i == 0 else f"{pid}__p{i}" for i in range(int(m.get("parts", 1)))]
        parts = self._fetch(ids) if len(ids) > len(hits) else {}
        for rc in hits:
            m = rc.chunk.metadata
            n = int(m.get("parts", 1))
            if n == 1:
                continue
            pid, lo = m.get("parent_id", rc.chunk.id), int(m.get("part", 0))
            hi, size = lo, len(rc.chunk.content)
            got = {lo: rc.chunk}
            grew = True
            while grew:
                grew = False
                for i in (hi + 1, lo - 1):
                    other = parts.get(pid if i == 0 else f"{pid}__p{i}") if 0 <= i < n else None
                    if other and size + len(other.chunk.content) <= self.cfg.article_chars:
                        got[i] = other.chunk
                        size += len(other.chunk.content)
                        lo, hi, grew = min(lo, i), max(hi, i), True
            text = _join([got[i] for i in sorted(got)])
            text = ("[…]\n" if lo else "") + text + ("\n[…]" if hi < n - 1 else "")
            rc.chunk = Chunk(id=pid, content=text, metadata={**m, "raw_text": text, "part": 0})
        return hits

    # ── Ana metotlar ──────────────────────────────────────────────────── #

    def _finish(self, query: str, vec: list[float], scored: list[tuple[RetrievedChunk, float]],
                top_k: int | None = None) -> list[RetrievedChunk]:
        candidates = [rc for rc, _ in scored]
        if self.cfg.expand_refs:
            candidates = self.expand_refs(candidates + self._linked(scored), vec)
        prior = {rc.chunk.id: s for rc, s in scored}
        return self._whole_articles(self.rerank_chunks(query, candidates, top_k, prior))

    def candidates(self, query: str) -> list[str]:
        """Rerank'e giden aday parçaların ID'leri (değerlendirme aracı için)."""
        text = jargon.expand(query)
        return [rc.chunk.id for rc, _ in self._hybrid(text, embed_queries([text])[0], self.cfg.retrieve_top_k,
                                                      known=text != query)]

    def retrieve(self, query: str, qfilter: Filter | None = None) -> list[RetrievedChunk]:
        text = jargon.expand(query)
        vec = embed_queries([text])[0]
        return self._finish(text, vec, self._hybrid(text, vec, self.cfg.retrieve_top_k, qfilter, text != query))

    def retrieve_multi(self, queries: list[str], final_query: str,
                       top_k: int = 10) -> list[RetrievedChunk]:
        """Birden çok sorguyu tek embedding isteği ve tek rerank ile birleştirir."""
        texts = [jargon.expand(q) for q in dict.fromkeys([*queries, final_query])]
        known = set(texts) - {*queries, final_query}
        final = jargon.expand(final_query)
        vecs = embed_queries(texts)
        per_query = max(self.cfg.retrieve_top_k // 2, 5)
        best: dict[str, tuple[RetrievedChunk, float]] = {}
        for text, vec in zip(texts, vecs):
            for rc, s in self._hybrid(text, vec, per_query, known=text in known):
                if rc.chunk.id not in best or s > best[rc.chunk.id][1]:
                    best[rc.chunk.id] = (rc, s)
        scored = sorted(best.values(), key=lambda x: -x[1])[: self.cfg.retrieve_top_k * 2]
        return self._finish(final, vecs[texts.index(final)], scored, top_k)
