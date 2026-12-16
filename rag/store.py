"""Qdrant istemcisi (süreç başına tek örnek)."""
from __future__ import annotations

import os
import threading

from qdrant_client import QdrantClient

from .config import Config, cfg as default_cfg

_client: QdrantClient | None = None
_lock = threading.Lock()


def get_client(cfg: Config = default_cfg) -> QdrantClient:
    global _client
    with _lock:
        if _client is None:
            url = os.environ.get("QDRANT_URL", f"http://{cfg.qdrant_host}:{cfg.qdrant_port}")
            _client = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=30)
        return _client
