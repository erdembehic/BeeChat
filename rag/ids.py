"""Süreçler arası kararlı point ID'leri (Python hash() her süreçte farklıdır)."""
import uuid

_NS = uuid.UUID("6f1c2f0e-0b8e-4f55-9a54-2d1d3a6b7c11")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))
