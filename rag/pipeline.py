"""End-to-end RAG pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client.models import FieldCondition, Filter, MatchValue

from . import llm
from .citations import fix_stream, fix_text
from .config import Config
from .config import cfg as default_cfg
from .context import build_user_message
from .models import RAGResult, RetrievedChunk
from .retriever import Retriever


@dataclass
class Prepared:
    system: str
    user: str
    chunks: list[RetrievedChunk]
    meta: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, cfg: Config = default_cfg, retriever: Retriever | None = None):
        self.cfg = cfg
        self.retriever = retriever or Retriever(cfg)

    def prepare(self, soru: str, qfilter: Filter | None = None) -> Prepared:
        chunks = self.retriever.retrieve(soru, qfilter)
        return Prepared(self.cfg.system_prompt, build_user_message(soru, chunks), chunks)

    def query(self, soru: str, stream: bool = False, qfilter: Filter | None = None) -> RAGResult:
        prep = self.prepare(soru, qfilter)
        if not prep.chunks:
            return RAGResult(answer="İlgili mevzuat bulunamadı.", chunks=[], query=soru)

        if stream:
            parts = []
            for text, kind in fix_stream(llm.stream(prep.system, prep.user), prep.chunks):
                if kind == "text":
                    print(text, end="", flush=True)
                    parts.append(text)
            print()
            answer = "".join(parts)
        else:
            answer = fix_text(llm.complete(prep.system, prep.user).text, prep.chunks)
        return RAGResult(answer=answer, chunks=prep.chunks, query=soru)

    def query_with_filter(self, soru: str, sadece_yonetmelik: bool = False,
                          mevzuat_no: str | None = None) -> RAGResult:
        conditions = []
        if sadece_yonetmelik:
            conditions.append(FieldCondition(key="tur", match=MatchValue(value="yonetmelik")))
        if mevzuat_no:
            conditions.append(FieldCondition(key="mevzuatNo", match=MatchValue(value=str(mevzuat_no))))
        return self.query(soru, qfilter=Filter(must=conditions) if conditions else None)
