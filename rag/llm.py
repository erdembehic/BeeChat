"""LLM katmanı: NVIDIA NIM (OpenAI uyumlu). LLM_BASE_URL ile yerel vLLM/Ollama da kullanılabilir.

Düşünme (reasoning) çıktıları ("text" yerine "thinking" türüyle) ayrıştırılır:
  - <think>...</think> etiketleri (DeepSeek-R1, Qwen vb.), etiket parçalı gelse bile
  - delta.reasoning_content alanı
"""
from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from . import nvidia
from .config import cfg


@dataclass(frozen=True)
class UserLLM:
    """Kullanıcının kendi getirdiği OpenAI uyumlu uç nokta. Anahtar yalnızca bu istek boyunca bellekte durur."""
    base_url: str
    api_key: str
    model: str

    def __repr__(self) -> str:  # anahtar asla günlüğe/hata mesajına düşmesin
        return f"UserLLM(base_url={self.base_url!r}, model={self.model!r})"


def resolve_model(model: str | None = None, user: UserLLM | None = None) -> str:
    if user:
        return user.model
    return model or os.environ.get("LLM_MODEL") or cfg.llm_model


@contextmanager
def _client(user: UserLLM | None):
    """Sunucu anahtarı: paylaşılan istemci + NVIDIA kapısı. Kullanıcı anahtarı: istek başına istemci, kapı yok."""
    if user is None:
        nvidia.gate.acquire(nvidia.GATE_TIMEOUT)
        yield nvidia.llm_client()
        return
    client = OpenAI(base_url=user.base_url, api_key=user.api_key, timeout=60.0, max_retries=1)
    try:
        yield client
    finally:
        client.close()


def _extra_body() -> dict | None:
    """LLM_EXTRA_BODY: modele özel ek alanlar (JSON), ör. düşünmeyi kapatmak için
    {"chat_template_kwargs": {"enable_thinking": false}} — desteklenip desteklenmediği modele bağlıdır."""
    raw = os.environ.get("LLM_EXTRA_BODY", "").strip()
    return json.loads(raw) if raw else None


@dataclass
class LLMResponse:
    text: str
    thinking: str | None


class ThinkSplitter:
    """Akan metinden <think> bloklarını ayırır; yarım kalan etiketleri bekletir."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def _kind(self) -> str:
        return "thinking" if self.in_think else "text"

    def feed(self, s: str) -> list[tuple[str, str]]:
        self.buf += s
        out: list[tuple[str, str]] = []
        while True:
            tag = self.CLOSE if self.in_think else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append((self.buf[:i], self._kind()))
                self.buf = self.buf[i + len(tag):]
                self.in_think = not self.in_think
                continue
            keep = 0
            for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((emit, self._kind()))
            self.buf = self.buf[len(self.buf) - keep:]
            return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        return [(rest, self._kind())] if rest else []


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_thinking(raw: str) -> LLMResponse:
    thoughts = _THINK_RE.findall(raw)
    answer = _THINK_RE.sub("", raw).strip()
    return LLMResponse(text=answer, thinking="\n\n".join(thoughts).strip() or None)


def _messages(system: str, user: str) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": user})
    return msgs


def stream(
    system: str,
    user: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    user_llm: UserLLM | None = None,
) -> Iterator[tuple[str, str]]:
    """(token, tür) çiftleri üretir; tür "text" veya "thinking"."""
    with _client(user_llm) as client:
        resp = client.chat.completions.create(
            model=resolve_model(model, user_llm),
            messages=_messages(system, user),
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=temperature,
            stream=True,
            extra_body=_extra_body(),
        )
        splitter = ThinkSplitter()
        try:
            for chunk in resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if reasoning:
                    yield reasoning, "thinking"
                if delta.content:
                    yield from splitter.feed(delta.content)
            yield from splitter.flush()
        finally:
            resp.close()


def complete(
    system: str,
    user: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    user_llm: UserLLM | None = None,
) -> LLMResponse:
    with _client(user_llm) as client:
        resp = client.chat.completions.create(
            model=resolve_model(model, user_llm),
            messages=_messages(system, user),
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=temperature,
            extra_body=_extra_body(),
        )
    msg = resp.choices[0].message
    result = split_thinking(msg.content or "")
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning and not result.thinking:
        result.thinking = reasoning
    return result
