"""Qdrant istemcisi (süreç başına tek örnek).

QDRANT_PATH verilirse sunucu gerekmez: veriler o klasörde dosya olarak tutulur (tek süreç;
yerel sunum ve küçük kurulumlar için). Aksi halde QDRANT_URL'deki sunucuya bağlanılır.
"""
from __future__ import annotations

import atexit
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
            path = os.environ.get("QDRANT_PATH")
            if path:
                _client = QdrantClient(path=path)
                atexit.register(_client.close)  # kapanışta dosya kilidini temiz bırak
            else:
                url = os.environ.get("QDRANT_URL", f"http://{cfg.qdrant_host}:{cfg.qdrant_port}")
                _client = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=30)
        return _client
