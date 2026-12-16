"""NVIDIA NIM bağlantısı: ortak istemci, anahtar ve dakika başına istek kapısı."""
from __future__ import annotations

import os
import threading

from openai import OpenAI

from .ratelimit import RateGate

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

# NVIDIA_RPM=0 kapıyı devre dışı bırakır. Ücretsiz katman limitini hesabınızdan doğrulayın.
gate = RateGate(int(os.environ.get("NVIDIA_RPM", "40")))
GATE_TIMEOUT = float(os.environ.get("NVIDIA_GATE_TIMEOUT", "30"))

_clients: dict[tuple[str, str], OpenAI] = {}
_lock = threading.Lock()


def nvidia_base_url() -> str:
    return os.environ.get("NVIDIA_BASE_URL", DEFAULT_BASE_URL)


def nvidia_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        raise EnvironmentError("NVIDIA_API_KEY ortam değişkeni eksik.")
    return key


def llm_base_url() -> str:
    return os.environ.get("LLM_BASE_URL") or nvidia_base_url()


def llm_key() -> str:
    if os.environ.get("LLM_BASE_URL"):  # yerel vLLM/Ollama anahtar istemeyebilir
        return os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY") or "dummy"
    return nvidia_key()


def get_client(base_url: str, api_key: str) -> OpenAI:
    with _lock:
        c = _clients.get((base_url, api_key))
        if c is None:
            c = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0, max_retries=4)
            _clients[(base_url, api_key)] = c
        return c


def llm_client() -> OpenAI:
    return get_client(llm_base_url(), llm_key())


def embed_client() -> OpenAI:
    return get_client(nvidia_base_url(), nvidia_key())
