"""LLM katmanı: NVIDIA NIM (OpenAI uyumlu). LLM_BASE_URL ile yerel vLLM/Ollama da kullanılabilir.

Düşünme (reasoning) çıktıları ("text" yerine "thinking" türüyle) ayrıştırılır:
  - <think>...</think> etiketleri (DeepSeek-R1, Qwen vb.), etiket parçalı gelse bile
  - delta.reasoning_content alanı
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import httpx
import openai
from openai import OpenAI

from . import nvidia
from .config import FALLBACK_LLM_MODEL, cfg

log = logging.getLogger(__name__)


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
        yield nvidia.llm_client().with_options(timeout=httpx.Timeout(60, connect=10, read=READ_TIMEOUT), max_retries=1)
        return
    client = OpenAI(base_url=user.base_url, api_key=user.api_key, timeout=60.0, max_retries=1)
    try:
        yield client
    finally:
        client.close()


# NVIDIA'da düşünmesi kapatılabilen modeller. Kapalıyken yanıt saniyeler içinde başlar.
_NO_THINK = ("nvidia/nemotron-3", "qwen/qwen4")
# Sunucu bu süre boyunca hiç veri göndermezse bağlantı bırakılır (varsa yedek modele geçilir).
READ_TIMEOUT = float(os.environ.get("LLM_READ_TIMEOUT", "25"))
HEDGE_AFTER = float(os.environ.get("LLM_HEDGE_AFTER", "6"))  # bkz. _hedged


# Çok dilli modeller Türkçe metnin arasına nadiren başka alfabeden bir kelime sızdırıyor (ör. Devanagari).
_FOREIGN = re.compile("[\u0400-\u1cff\u2e80-\ud7ff\uf900-\ufaff]")


def _extra_body(model: str, user: UserLLM | None) -> dict | None:
    """LLM_EXTRA_BODY (JSON) verilirse o; yoksa NVIDIA'daki düşünen modellerde düşünmeyi kapatır."""
    raw = os.environ.get("LLM_EXTRA_BODY", "").strip()
    if raw:
        return json.loads(raw)
    base = user.base_url if user else nvidia.llm_base_url()
    if "integrate.api.nvidia.com" in base and model.startswith(_NO_THINK):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def _attempts(model: str | None, user: UserLLM | None) -> list[str]:
    """Sırayla denenecek modeller. Yedek yalnızca sunucunun kendi NVIDIA anahtarıyla kullanılır."""
    first = resolve_model(model, user)
    fallback = os.environ.get("LLM_FALLBACK", FALLBACK_LLM_MODEL)
    if user or not fallback or fallback == first or "integrate.api.nvidia.com" not in nvidia.llm_base_url():
        return [first]
    return [first, fallback]


def _can_fall_back(e: Exception) -> bool:
    """Kopan bağlantı, zaman aşımı, yoğunluk veya kaldırılmış model. Anahtar hatasında yedek işe yaramaz."""
    return (isinstance(e, (openai.APIConnectionError, httpx.TransportError, openai.InternalServerError,
                           openai.RateLimitError, openai.NotFoundError))
            or getattr(e, "status_code", None) == 410)


@dataclass
class LLMResponse:
    text: str
    thinking: str | None


class ThinkSplitter:
    """Akan metinden <think> bloklarını ayırır; yarım kalan etiketleri bekletir."""

    def __init__(self, tag: str = "think") -> None:
        self.OPEN, self.CLOSE = f"<{tag}>", f"</{tag}>"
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


_THINK_RE = re.compile(r"<(?:think|notlar)>(.*?)</(?:think|notlar)>", re.DOTALL)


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
    temperature: float = 0.0,
    user_llm: UserLLM | None = None,
) -> Iterator[tuple[str, str]]:
    """(token, tür) çiftleri üretir; tür "text" veya "thinking". Henüz metin gelmeden hata olursa yedek
    modele geçer; metin başladıysa geçmez (kullanıcı iki yanıtın karışımını görmesin)."""
    models = _attempts(model, user_llm)
    once = _stream_once if user_llm else _hedged  # kullanıcının anahtarından ikinci istek harcanmaz
    for i, name in enumerate(models):
        started = False
        try:
            for token, kind in once(name, system, user, max_tokens, temperature, user_llm):
                started = started or kind == "text"
                yield token, kind
            return
        except Exception as e:
            if started or i + 1 == len(models) or not _can_fall_back(e):
                raise
            log.warning("%s yanıt vermedi (%s); yedek model: %s", name, type(e).__name__, models[i + 1])


def _hedged(model: str, *args) -> Iterator[tuple[str, str]]:
    """NVIDIA bazen bağlantıyı hemen kabul edip ilk veriyi 30+ sn sonra gönderiyor; arada boş sinyal yolladığı için
    okuma zaman aşımı da çalışmıyor. HEDGE_AFTER sn içinde veri gelmezse ikinci istek açılır, önce gelen kullanılır."""
    q: queue.Queue = queue.Queue()
    stops: list[threading.Event] = []
    opened = threading.Event()

    def start() -> None:
        no, stop = len(stops), threading.Event()
        stops.append(stop)

        def run() -> None:
            gen = _stream_once(model, *args, opened)
            try:
                for item in gen:
                    if stop.is_set():
                        break
                    q.put((no, item, None))
                q.put((no, None, None))
            except Exception as e:
                q.put((no, None, e))
            finally:
                gen.close()
        threading.Thread(target=run, daemon=True, name=f"llm-{no}").start()

    start()
    winner, failed = None, 0
    try:
        while True:
            try:
                no, item, err = q.get(timeout=HEDGE_AFTER if len(stops) == 1 and winner is None else None)
            except queue.Empty:
                if opened.is_set():  # hız sınırı sırasında bekleniyorsa ikinci istek yükü artırırdı
                    log.warning("%s %.0f sn'dir veri göndermedi; ikinci istek açılıyor", model, HEDGE_AFTER)
                    start()
                continue
            if winner is None and err is not None and failed + 1 < len(stops):
                failed += 1  # diğer istek hâlâ yanıt verebilir
                continue
            if winner is None:
                winner = no
                for i, stop in enumerate(stops):
                    if i != no:
                        stop.set()
            if no != winner:
                continue
            if err is not None:
                raise err
            if item is None:
                return
            yield item
    finally:
        for stop in stops:
            stop.set()


def _stream_once(model: str, system: str, user: str, max_tokens: int | None, temperature: float,
                 user_llm: UserLLM | None, opened: threading.Event | None = None) -> Iterator[tuple[str, str]]:
    t0, marks = time.monotonic(), {}  # hangi aşamanın beklettiği günlükten görülsün

    def mark(name: str) -> None:
        marks.setdefault(name, round(time.monotonic() - t0, 1))

    with _client(user_llm) as client:
        mark("sıra")
        if opened:
            opened.set()
        resp = client.chat.completions.create(
            model=model,
            messages=_messages(system, user),
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=temperature,
            stream=True,
            extra_body=_extra_body(model, user_llm),
        )
        splitter, notes = ThinkSplitter(), ThinkSplitter("notlar")  # notlar: bkz. context.NOTES
        written, answered = "", False
        mark("bağlantı")
        try:
            for chunk in resp:
                if not chunk.choices:
                    continue
                mark("ilk_veri")
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if reasoning:
                    yield reasoning, "thinking"
                if delta.content:
                    for part, kind in splitter.feed(_FOREIGN.sub("", delta.content)):
                        for token, k in notes.feed(part) if kind == "text" else [(part, kind)]:
                            if k == "text" and not answered:
                                token = token.lstrip()  # notlardan sonraki boş satırlar
                                if not token:
                                    continue
                                answered = True
                                mark("ilk_metin")
                            elif k == "thinking" and kind == "text":
                                written += token
                            yield token, k
            for part, kind in splitter.flush():
                yield from notes.feed(part) if kind == "text" else [(part, kind)]
            for token, k in notes.flush():
                written += token if k == "thinking" else ""
                answered = answered or k == "text"
                yield token, k
            if written and not answered:  # not bloğu kapanmadı: boş yanıt yerine yazılanı göster
                yield written, "text"
        finally:
            mark("son")
            log.info("llm süre (sn): %s", " ".join(f"{k}={v}" for k, v in marks.items()))
            resp.close()


def complete(
    system: str,
    user: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    user_llm: UserLLM | None = None,
) -> LLMResponse:
    name = resolve_model(model, user_llm)
    with _client(user_llm) as client:
        resp = client.chat.completions.create(
            model=name,
            messages=_messages(system, user),
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=temperature,
            extra_body=_extra_body(name, user_llm),
        )
    msg = resp.choices[0].message
    result = split_thinking(msg.content or "")
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning and not result.thinking:
        result.thinking = reasoning
    return result
