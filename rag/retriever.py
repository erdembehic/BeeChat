"""Dense retrieval + çapraz referans genişletme + reranking."""
from __future__ import annotations

import json

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from .config import PROGRAM_DOCS, Config, cfg as default_cfg
from .embedder import embed_queries
from .ids import point_id
from .models import Chunk, RetrievedChunk
from .reranker_api import rerank
from .store import get_client


class Retriever:
    def __init__(self, cfg: Config = default_cfg, client: QdrantClient | None = None):
        self.cfg = cfg
        self.client = client or get_client(cfg)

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

    # ── Rerank ────────────────────────────────────────────────────────── #

    def rerank_chunks(self, query: str, candidates: list[RetrievedChunk],
                      top_k: int | None = None) -> list[RetrievedChunk]:
        if not candidates:
            return candidates
        top_n = top_k or self.cfg.rerank_top_k
        ranked = rerank(query, [rc.chunk.content for rc in candidates], top_n=len(candidates))
        if ranked and all(score is None for _, score in ranked):
            # Rerank yok: en iyi vektör sonuçları + çapraz atıfla gelen maddeler (yoksa hiç sığmazlar)
            dense = sorted((rc for rc in candidates if rc.source == "dense"), key=lambda r: -r.score)
            refs = [rc for rc in candidates if rc.source == "ref_expansion"]
            return dense[:top_n] + refs[: self.cfg.refs_without_rerank]
        ranked = self._program_prior(query, candidates, ranked)[:top_n]
        result = []
        for idx, score in ranked:
            rc = candidates[idx]
            if score is not None:  # rerank kapalıysa vektör benzerliği skoru kalır
                rc.score = score
            result.append(rc)
        return result

    def _program_prior(self, query: str, candidates: list[RetrievedChunk],
                       ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Sorunun anmadığı program yönetmeliklerini sıralamada geriye iter (bkz. config.PROGRAM_DOCS).
        Döndürülen skorlar ham rerank skorlarıdır; ceza yalnızca sırayı etkiler (alaka eşiği bozulmaz)."""
        pen = self.cfg.program_penalty
        if not pen:
            return ranked
        q = query.replace("İ", "i").replace("I", "ı").lower()

        def adjusted(item: tuple[int, float]) -> float:
            kws = PROGRAM_DOCS.get(str(candidates[item[0]].chunk.metadata.get("mevzuatNo", "")))
            return item[1] - pen if kws and not any(k in q for k in kws) else item[1]

        return sorted(ranked, key=adjusted, reverse=True)

    # ── Ana metotlar ──────────────────────────────────────────────────── #

    def retrieve(self, query: str, qfilter: Filter | None = None) -> list[RetrievedChunk]:
        vec = embed_queries([query])[0]
        candidates = self._search(vec, self.cfg.retrieve_top_k, qfilter)
        if self.cfg.expand_refs:
            candidates = self.expand_refs(candidates, vec)
        return self.rerank_chunks(query, candidates)

    def retrieve_multi(self, queries: list[str], final_query: str,
                       top_k: int = 10) -> list[RetrievedChunk]:
        """Birden çok sorguyu tek embedding isteği ve tek rerank ile birleştirir."""
        vecs = embed_queries(queries + [final_query])
        per_query = max(self.cfg.retrieve_top_k // 2, 5)
        merged: dict[str, RetrievedChunk] = {}
        for vec in vecs[:-1]:
            for rc in self._search(vec, per_query):
                best = merged.get(rc.chunk.id)
                if best is None or rc.score > best.score:
                    merged[rc.chunk.id] = rc
        candidates = sorted(merged.values(), key=lambda r: r.score, reverse=True)
        candidates = candidates[: self.cfg.retrieve_top_k * 2]
        if self.cfg.expand_refs:
            candidates = self.expand_refs(candidates, vecs[-1])
        return self.rerank_chunks(final_query, candidates, top_k=top_k)
