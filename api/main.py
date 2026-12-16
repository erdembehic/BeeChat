"""BeeChat API — OpenAI uyumlu, kimlik doğrulamalı, hız sınırlı.

Open WebUI bu uca bağlanır. Tek süreç, çok iş parçacığı çalışır: önbellek ve hız sınırlayıcılar
süreç içidir, bu yüzden uvicorn --workers 1 ile çalıştırın (iş yükü G/Ç ağırlıklıdır).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Iterator

import anyio.to_thread
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from rag import guard, llm
from rag.cache import TTLCache
from rag.context import sources_footer
from rag.pipeline import Prepared, RAGPipeline
from rag.ratelimit import GateTimeout, SlidingWindowLimiter
from rag.situation import DurumAnalizoru

log = logging.getLogger("beechat.api")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


API_KEYS = [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]
ALLOW_NO_AUTH = os.environ.get("ALLOW_NO_AUTH") == "1"
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
RATE_PER_MIN = _int("RATE_PER_MIN", 10)
RATE_PER_DAY = _int("RATE_PER_DAY", 150)
MAX_CONCURRENT = _int("MAX_CONCURRENT", 8)
MAX_QUEUE = _int("MAX_QUEUE", MAX_CONCURRENT * 3)
QUEUE_TIMEOUT = float(os.environ.get("QUEUE_TIMEOUT", "25"))
THREADS = _int("API_THREADS", 64)
MAX_BODY_BYTES = _int("MAX_BODY_BYTES", 64 * 1024)

MODELS = ("beechat", "beechat-analiz")
REPLY_BUSY = "Sistem şu anda çok yoğun. Lütfen birkaç saniye sonra tekrar deneyin."
REPLY_ERROR = "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin. (Hata kodu: {rid})"
REPLY_EMPTY_ANSWER = "Yanıt üretilemedi. Lütfen sorunuzu yeniden yazın."

_per_min = SlidingWindowLimiter(RATE_PER_MIN, 60)
_per_day = SlidingWindowLimiter(RATE_PER_DAY, 86400)
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
_waiting = 0
_waiting_lock = threading.Lock()
_answers = TTLCache(maxsize=512, ttl=6 * 3600)

_rag: RAGPipeline | None = None
_analiz: DurumAnalizoru | None = None
_init_lock = threading.Lock()


def get_rag() -> RAGPipeline:
    global _rag
    with _init_lock:
        if _rag is None:
            _rag = RAGPipeline()
        return _rag


def get_analiz() -> DurumAnalizoru:
    global _analiz
    with _init_lock:
        if _analiz is None:
            _analiz = DurumAnalizoru(retriever=get_rag().retriever)
        return _analiz


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not API_KEYS and not ALLOW_NO_AUTH:
        raise RuntimeError("API_KEYS tanımlı değil. Geliştirme için ALLOW_NO_AUTH=1 kullanın.")
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADS
    yield


app = FastAPI(title="BeeChat API", version="2.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)

if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])


@app.middleware("http")
async def limit_body(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None:
            return JSONResponse(_err("Content-Length gerekli.", "invalid_request_error"), status_code=411)
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            return JSONResponse(_err("İstek çok büyük.", "invalid_request_error"), status_code=413)
    return await call_next(request)


def _err(message: str, kind: str) -> dict:
    return {"error": {"message": message, "type": kind}}


# ── Kimlik doğrulama ve kullanıcı belirleme ──────────────────────────────── #

def require_auth(request: Request) -> None:
    if not API_KEYS and ALLOW_NO_AUTH:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    ok = False
    for key in API_KEYS:  # tüm anahtarlar sabit zamanlı karşılaştırılır
        ok |= hmac.compare_digest(token.encode(), key.encode())
    if not ok:
        raise HTTPException(401, "Geçersiz veya eksik API anahtarı.", headers={"WWW-Authenticate": "Bearer"})


def client_id(request: Request) -> str:
    """Open WebUI ENABLE_FORWARD_USER_INFO_HEADERS ile kullanıcı kimliğini iletir;
    API yalnızca anahtarı doğrulanmış çağrıları kabul ettiği için bu başlığa güvenilir."""
    uid = request.headers.get("x-openwebui-user-id")
    return f"u:{uid}" if uid else f"ip:{request.client.host if request.client else '?'}"


# ── İstek şeması (OpenAI) ────────────────────────────────────────────────── #

class Msg(BaseModel):
    role: str
    content: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _flatten(cls, v):
        if v is None:
            return ""
        if isinstance(v, list):  # çok parçalı içerik: yalnızca metin parçaları
            return " ".join(p.get("text", "") for p in v if isinstance(p, dict))
        return v


class ChatRequest(BaseModel):
    model: str = "beechat"
    messages: list[Msg] = Field(min_length=1, max_length=60)
    stream: bool = False


# ── Çekirdek akış ────────────────────────────────────────────────────────── #

def _norm(s: str) -> str:
    return " ".join(guard._tr_lower(s).split())


def _acquire_slot() -> bool:
    """Boş yer yoksa kısa bir kuyrukta bekler; kuyruk doluysa iş parçacığı harcamadan hemen reddeder."""
    global _waiting
    if _slots.acquire(blocking=False):
        return True
    with _waiting_lock:
        if _waiting >= MAX_QUEUE:
            return False
        _waiting += 1
    try:
        return _slots.acquire(timeout=QUEUE_TIMEOUT)
    finally:
        with _waiting_lock:
            _waiting -= 1


def _generate(rid: str, analiz: bool, current: str, previous: str | None, info: dict) -> Iterator[str]:
    """Metin parçaları üretir. info["outcome"] günlük için doldurulur."""
    try:
        verdict = guard.screen(current, previous)
        if not verdict.allowed:
            info["outcome"] = f"blocked:{verdict.category}"
            yield verdict.reply or guard.REPLY_BLOCKED
            return

        key = ("A|" if analiz else "S|") + _norm(verdict.query)
        cached = _answers.get(key)
        if cached:
            info["outcome"] = "cache"
            yield cached
            return

        if not _acquire_slot():
            info["outcome"] = "busy"
            yield REPLY_BUSY
            return
        try:
            verdict = guard.classify_query(verdict.query)
            if not verdict.allowed:
                info["outcome"] = f"blocked:{verdict.category}"
                yield verdict.reply or guard.REPLY_BLOCKED
                return

            prep: Prepared = (get_analiz().prepare(current) if analiz
                              else get_rag().prepare(verdict.query))
            if not guard.relevance_ok(prep.chunks):
                info["outcome"] = "no_source"
                yield guard.REPLY_NO_SOURCE
                return

            parts: list[str] = []
            for token, kind in llm.stream(prep.system, prep.user):
                if kind == "text":
                    parts.append(token)
                    yield token
            if not "".join(parts).strip():
                info["outcome"] = "empty_answer"
                yield REPLY_EMPTY_ANSWER
                return
            footer = sources_footer(prep.chunks)
            if footer:
                yield footer
            _answers.set(key, "".join(parts) + footer)
            info["outcome"] = "ok"
        finally:
            _slots.release()
    except GateTimeout:
        info["outcome"] = "busy"
        yield REPLY_BUSY
    except Exception:
        info["outcome"] = "error"
        log.exception("rid=%s istek işlenirken hata", rid)
        yield REPLY_ERROR.format(rid=rid)


def _logged(rid: str, uid: str, analiz: bool, qlen: int, gen: Iterator[str], info: dict) -> Iterator[str]:
    t0 = time.monotonic()
    try:
        yield from gen
    finally:
        log.info("rid=%s user=%s mode=%s outcome=%s qlen=%d ms=%d", rid,
                 hashlib.sha1(uid.encode()).hexdigest()[:8], "analiz" if analiz else "soru",
                 info.get("outcome", "aborted"), qlen, (time.monotonic() - t0) * 1000)


def _chunk(rid: str, model: str, content: str | None = None, finish: str | None = None,
           role: bool = False) -> str:
    delta: dict = {}
    if role:
        delta["role"] = "assistant"
    if content:
        delta["content"] = content
    data = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sse(rid: str, model: str, gen: Iterator[str]) -> Iterator[str]:
    yield _chunk(rid, model, role=True)
    for text in gen:
        yield _chunk(rid, model, text)
    yield _chunk(rid, model, finish="stop")
    yield "data: [DONE]\n\n"


# ── Uç noktalar ──────────────────────────────────────────────────────────── #

@app.get("/healthz")
async def healthz():  # olay döngüsünde çalışır; iş parçacığı havuzu dolu olsa da yanıt verir
    return {"ok": True}


@app.get("/v1/models", dependencies=[Depends(require_auth)])
def list_models():
    now = int(time.time())
    return {"object": "list",
            "data": [{"id": m, "object": "model", "created": now, "owned_by": "itu"} for m in MODELS]}


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
def chat(req: ChatRequest, request: Request):
    uid = client_id(request)
    retry = _per_min.hit(uid) or _per_day.hit(uid)
    if retry:
        return JSONResponse(
            _err("Çok fazla istek gönderdiniz. Lütfen biraz bekleyip tekrar deneyin.", "rate_limit_error"),
            status_code=429, headers={"Retry-After": str(int(retry) + 1)},
        )

    users = [m.content.strip() for m in req.messages if m.role == "user" and m.content.strip()]
    current = users[-1] if users else ""
    previous = users[-2][:500] if len(users) > 1 else None
    analiz = req.model == "beechat-analiz"
    if current.lower().startswith("durum:"):
        analiz, current = True, current[6:].strip()

    rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    model = "beechat-analiz" if analiz else "beechat"
    info: dict = {}
    gen = _logged(rid, uid, analiz, len(current), _generate(rid, analiz, current, previous, info), info)
    headers = {"X-Request-ID": rid}

    if req.stream:
        return StreamingResponse(_sse(rid, model, gen), media_type="text/event-stream", headers=headers)

    content = "".join(gen)
    return JSONResponse({
        "id": rid, "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }, headers=headers)
