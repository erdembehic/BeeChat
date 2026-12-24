"""Veri modelleri."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Atif:
    no: str
    madde: Optional[str] = None


@dataclass
class Chunk:
    id:       str           # "{mevzuatNo}_madde_{no}" | "{mevzuatNo}_gecici_{no}" (+ "__pN" devam parçaları)
    content:  str           # LLM'e verilen ve embed edilen metin
    metadata: dict          # Qdrant payload

    @property
    def atiflar(self) -> list[Atif]:
        return [Atif(**a) for a in self.metadata.get("atiflar_list", [])]


@dataclass
class RetrievedChunk:
    chunk:    Chunk
    score:    float
    source:   str           # "dense" | "ref_expansion"
    similar: float = 0.0  # maddeye ait öğrenci sorularından sorulana en çok benzeyenin benzerliği
    passage: str = ""      # benzer öğrenci sorusunun yanıtı olan cümle (uzun maddede tek başına da puanlanır)


@dataclass
class RAGResult:
    answer:   str
    chunks:   list[RetrievedChunk]
    query:    str

    def sources(self) -> list[str]:
        from .context import source_label, unique_sources
        return [source_label(rc) for rc in unique_sources(self.chunks)]
