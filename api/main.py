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
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

import anyio.to_thread
import openai
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from rag import guard, llm
from rag.cache import TTLCache
from rag.citations import fix_stream
from rag.context import footer_from_items, source_items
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
MAX_CONCURRENT = _int("MAX_CONCURRENT", 24)
MAX_QUEUE = _int("MAX_QUEUE", MAX_CONCURRENT * 3)
QUEUE_TIMEOUT = float(os.environ.get("QUEUE_TIMEOUT", "25"))
THREADS = _int("API_THREADS", 128)
MAX_BODY_BYTES = _int("MAX_BODY_BYTES", 64 * 1024)
# Yerleşik web arayüzü: "/" sayfası ve anahtarsız /ui/chat ucu (IP başına hız sınırlı).
WEB_UI = os.environ.get("WEB_UI") == "1"
# Ters vekil (Caddy/nginx) arkasında gerçek istemci IP'si X-Forwarded-For'dan okunur.
TRUST_PROXY = os.environ.get("TRUST_PROXY") == "1"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# ── Ücretsiz mod / kullanıcının kendi anahtarı (web arayüzü) ──
# Ücretsiz mod sunucunun NVIDIA anahtarıyla çalışır; günlük kotası daha düşüktür. FREE_MODE=0 kapatır.
FREE_MODE = os.environ.get("FREE_MODE", "1") == "1"
FREE_RATE_PER_DAY = _int("FREE_RATE_PER_DAY", 30)
# Kullanıcı yalnızca bu sağlayıcılara yönlendirebilir (HTTPS). İç ağa istek atılmasını (SSRF) önler.
USER_LLM_HOSTS = [h.strip().lower() for h in os.environ.get(
    "USER_LLM_HOSTS",
    "integrate.api.nvidia.com,api.openai.com,openrouter.ai,api.groq.com,api.together.xyz,"
    "api.mistral.ai,api.deepseek.com,generativelanguage.googleapis.com,api.fireworks.ai",
).split(",") if h.strip()]
_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/@-]{1,120}$")
_KEY_RE = re.compile(r"^[\x21-\x7e]{8,400}$")

MODELS = ("beechat", "beechat-analiz")
REPLY_BUSY = "Sistem şu anda çok yoğun. Lütfen birkaç saniye sonra tekrar deneyin."
REPLY_ERROR = "Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin. (Hata kodu: {rid})"
REPLY_EMPTY_ANSWER = "Yanıt üretilemedi. Lütfen sorunuzu yeniden yazın."
REPLY_USER_KEY = ("Model sağlayıcınız isteği reddetti ({why}). Ayarlardan adres, anahtar ve model adını "
                  "kontrol edin.")

_per_min = SlidingWindowLimiter(RATE_PER_MIN, 60)
_per_day = SlidingWindowLimiter(RATE_PER_DAY, 86400)
_free_day = SlidingWindowLimiter(FREE_RATE_PER_DAY, 86400)
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
_waiting = 0
_waiting_lock = threading.Lock()
_answers = TTLCache(maxsize=512, ttl=6 * 3600)

_rag: RAGPipeline | None = None
_analiz: DurumAnalizoru | None = None
_ready = threading.Event()  # yerel modeller ve indeks bellekte: /healthz "ready"
_init_lock = threading.RLock()  # get_analiz kilidi tutarken get_rag de alır: yeniden girilebilir olmalı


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


def _warmup() -> None:
    """Yerel modelleri arka planda belleğe yükler; ilk kullanıcı beklemesin."""
    from rag import embedder, reranker_api, topic
    try:
        if embedder.LOCAL:
            embedder.embed_query("ısınma")
        if reranker_api.PROVIDER == "local" and not reranker_api.DISABLED:
            reranker_api.rerank("ısınma", ["ısınma"], 1)
        if guard.GUARD_TOPIC:
            topic.score("azami öğrenim süresi")
        get_rag().retriever.retrieve("azami öğrenim süresi")  # indeks de belleğe alınsın
        log.info("Yerel modeller hazır")
    except Exception:
        log.exception("Yerel model ısınması başarısız")
    finally:
        _ready.set()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not API_KEYS and not ALLOW_NO_AUTH and not WEB_UI:
        raise RuntimeError("API_KEYS tanımlı değil. Yalnızca web arayüzü için WEB_UI=1, "
                           "geliştirme için ALLOW_NO_AUTH=1 kullanın.")
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADS
    if os.environ.get("LOCAL_WARMUP", "1") == "1":
        threading.Thread(target=_warmup, daemon=True).start()
    else:
        _ready.set()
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
    if not API_KEYS:  # yalnızca WEB_UI açık: OpenAI uyumlu uç kapalı kalır
        raise HTTPException(401, "API anahtarı tanımlı değil.", headers={"WWW-Authenticate": "Bearer"})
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
    return f"u:{uid}" if uid else client_ip(request)


def client_ip(request: Request) -> str:
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return "ip:" + fwd.split(",")[-1].strip()  # en sağdaki: vekilimizin gördüğü adres
    return f"ip:{request.client.host if request.client else '?'}"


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


def _generate(rid: str, analiz: bool, current: str, previous: str | None, info: dict,
              user_llm: llm.UserLLM | None = None) -> Iterator[str]:
    """Yanıt metnini parça parça üretir. info["outcome"] günlük için, info["sources"] ise
    gösterilecek kaynaklar için doldurulur (metne eklenmez; biçimi çağıran uç seçer)."""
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
            info["sources"] = cached["sources"]
            yield cached["text"]
            return

        if not _acquire_slot():
            info["outcome"] = "busy"
            yield REPLY_BUSY
            return
        try:
            verdict = guard.classify_query(verdict.query, user_llm, verdict.followup)
            if not verdict.allowed:
                info["outcome"] = f"blocked:{verdict.category}"
                yield verdict.reply or guard.REPLY_BLOCKED
                return

            prep: Prepared = (get_analiz().prepare(current, user_llm) if analiz
                              else get_rag().prepare(verdict.query))
            if not guard.relevance_ok(prep.chunks):
                info["outcome"] = "no_source"
                yield guard.REPLY_NO_SOURCE
                return

            parts: list[str] = []
            last_beat = 0.0
            for token, kind in fix_stream(llm.stream(prep.system, prep.user, user_llm=user_llm), prep.chunks):
                if kind == "text":
                    parts.append(token)
                    yield token
                elif not parts and time.monotonic() - last_beat > 2:
                    last_beat = time.monotonic()
                    yield ""  # model düşünüyor: bağlantıyı canlı tutar, arayüz durumu gösterir
            if not "".join(parts).strip():
                info["outcome"] = "empty_answer"
                yield REPLY_EMPTY_ANSWER
                return
            info["sources"] = source_items(prep.chunks, answer="".join(parts))
            if user_llm is None:  # kullanıcı modelinin yanıtı paylaşılan önbelleğe yazılmaz
                _answers.set(key, {"text": "".join(parts), "sources": info["sources"]})
            info["outcome"] = "ok"
        finally:
            _slots.release()
    except GateTimeout:
        info["outcome"] = "busy"
        yield REPLY_BUSY
    except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError,
            openai.BadRequestError, openai.RateLimitError) as e:
        if user_llm is None:
            info["outcome"] = "error"
            log.exception("rid=%s istek işlenirken hata", rid)
            yield REPLY_ERROR.format(rid=rid)
            return
        info["outcome"] = "user_llm_error"
        why = {401: "anahtar geçersiz", 403: "yetki yok", 404: "model bulunamadı",
               429: "sağlayıcı hız sınırı"}.get(getattr(e, "status_code", 0), "geçersiz istek")
        log.warning("rid=%s kullanıcı LLM hatası: HTTP %s", rid, getattr(e, "status_code", "?"))
        yield REPLY_USER_KEY.format(why=why)
    except Exception:
        info["outcome"] = "error"
        log.exception("rid=%s istek işlenirken hata", rid)
        yield REPLY_ERROR.format(rid=rid)


def _logged(rid: str, uid: str, analiz: bool, qlen: int, gen: Iterator[str], info: dict) -> Iterator[str]:
    t0 = time.monotonic()
    try:
        yield from gen
    finally:
        log.info("rid=%s user=%s mode=%s llm=%s outcome=%s qlen=%d ms=%d", rid,
                 hashlib.sha1(uid.encode()).hexdigest()[:8], "analiz" if analiz else "soru",
                 "kullanici" if info.get("byok") else "sunucu",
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


def _with_footer(gen: Iterator[str], info: dict) -> Iterator[str]:
    yield from gen
    footer = footer_from_items(info.get("sources") or [])
    if footer:
        yield footer


def _sse(rid: str, model: str, gen: Iterator[str]) -> Iterator[str]:
    yield _chunk(rid, model, role=True)
    for text in gen:
        yield _chunk(rid, model, text)
    yield _chunk(rid, model, finish="stop")
    yield "data: [DONE]\n\n"


# ── Uç noktalar ──────────────────────────────────────────────────────────── #

@app.get("/healthz")
async def healthz():  # olay döngüsünde çalışır; iş parçacığı havuzu dolu olsa da yanıt verir
    return {"ok": True, "ready": _ready.is_set()}


@app.get("/v1/models", dependencies=[Depends(require_auth)])
def list_models():
    now = int(time.time())
    return {"object": "list",
            "data": [{"id": m, "object": "model", "created": now, "owned_by": "itu"} for m in MODELS]}


def _rate_limited(uid: str) -> JSONResponse | None:
    retry = _per_min.hit(uid) or _per_day.hit(uid)
    if not retry:
        return None
    return JSONResponse(
        _err("Çok fazla istek gönderdiniz. Lütfen biraz bekleyip tekrar deneyin.", "rate_limit_error"),
        status_code=429, headers={"Retry-After": str(int(retry) + 1)},
    )


def _parse(req: ChatRequest) -> tuple[bool, str, str | None]:
    users = [m.content.strip() for m in req.messages if m.role == "user" and m.content.strip()]
    current = users[-1] if users else ""
    previous = users[-2][:500] if len(users) > 1 else None
    analiz = req.model == "beechat-analiz"
    if current.lower().startswith("durum:"):
        analiz, current = True, current[6:].strip()
    return analiz, current, previous


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
def chat(req: ChatRequest, request: Request):
    uid = client_id(request)
    limited = _rate_limited(uid)
    if limited:
        return limited
    analiz, current, previous = _parse(req)

    rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    model = "beechat-analiz" if analiz else "beechat"
    info: dict = {}
    gen = _with_footer(_logged(rid, uid, analiz, len(current),
                               _generate(rid, analiz, current, previous, info), info), info)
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


# ── Yerleşik web arayüzü (WEB_UI=1) ──────────────────────────────────────── #

def free_available() -> bool:
    return FREE_MODE and bool(os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY")
                              or os.environ.get("LLM_BASE_URL"))


def _rate_limited_free(ip: str) -> JSONResponse | None:
    retry = _free_day.hit(ip)
    if not retry:
        return None
    return JSONResponse(
        _err(f"Ücretsiz günlük soru hakkınız ({FREE_RATE_PER_DAY}) doldu. Yarın tekrar deneyebilir ya da "
             "ayarlardan kendi model sağlayıcınızın anahtarını girebilirsiniz.", "rate_limit_error"),
        status_code=429, headers={"Retry-After": str(int(retry) + 1)},
    )


def user_llm_from_headers(request: Request) -> llm.UserLLM | None:
    """X-LLM-Base-URL / X-LLM-Key / X-LLM-Model başlıklarından kullanıcı uç noktası; yoksa None.
    Yalnızca izinli sağlayıcılara HTTPS ile gidilir; anahtar saklanmaz ve günlüğe yazılmaz."""
    base = request.headers.get("x-llm-base-url", "").strip()
    key = request.headers.get("x-llm-key", "").strip()
    model = request.headers.get("x-llm-model", "").strip()
    if not (base or key or model):
        return None
    if not (base and key and model):
        raise ValueError("Kendi sağlayıcınızı kullanmak için adres, anahtar ve model adının üçü de gerekli.")
    try:
        u = urlsplit(base)
        port = u.port
    except ValueError:
        raise ValueError("Sağlayıcı adresi geçersiz.") from None
    host = (u.hostname or "").lower()
    if u.scheme != "https" or u.username or u.password or port not in (None, 443) or u.query or u.fragment:
        raise ValueError("Sağlayıcı adresi https://alan-adi/yol biçiminde olmalı.")
    if host not in USER_LLM_HOSTS:
        raise ValueError("Bu sağlayıcıya izin verilmiyor. İzinli olanlar: " + ", ".join(USER_LLM_HOSTS))
    if not _KEY_RE.match(key):
        raise ValueError("Anahtar biçimi geçersiz.")
    if not _MODEL_RE.match(model):
        raise ValueError("Model adı geçersiz.")
    return llm.UserLLM(f"https://{host}{u.path.rstrip('/')}", key, model)


@app.get("/ui/config", include_in_schema=False)
async def web_config():
    if not WEB_UI:
        raise HTTPException(404)
    return {"free": free_available(), "free_per_day": FREE_RATE_PER_DAY, "hosts": USER_LLM_HOSTS}


def _ui_events(rid: str, gen: Iterator[str], info: dict) -> Iterator[str]:
    """Sayfa için sade SSE: {"t": metin} parçaları, model düşünürken {"thinking": true}, sonda {"sources": [...], "outcome": ...}."""
    for text in gen:
        if not text:
            yield 'data: {"thinking": true}\n\n'
            continue
        yield f"data: {json.dumps({'t': text}, ensure_ascii=False)}\n\n"
    done = {"done": True, "id": rid, "sources": info.get("sources") or [], "outcome": info.get("outcome")}
    yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"


@app.get("/", include_in_schema=False)
async def web_index():
    if not WEB_UI:
        raise HTTPException(404)
    return FileResponse(WEB_DIR / "index.html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                   "script-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                   "frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    })


@app.post("/ui/chat", include_in_schema=False)
def web_chat(req: ChatRequest, request: Request):
    if not WEB_UI:
        raise HTTPException(404)
    ip = client_ip(request)
    try:
        user_llm = user_llm_from_headers(request)
    except ValueError as e:
        return JSONResponse(_err(str(e), "invalid_request_error"), status_code=400)
    if user_llm is None and not free_available():
        return JSONResponse(_err("Bu sunucuda ücretsiz kullanım kapalı. Ayarlardan kendi model "
                                 "sağlayıcınızın adresini ve anahtarını girin.", "auth_required"), status_code=402)
    limited = _rate_limited(ip) or (None if user_llm else _rate_limited_free(ip))
    if limited:
        return limited
    analiz, current, previous = _parse(req)
    rid = f"web-{uuid.uuid4().hex[:12]}"
    info: dict = {"byok": user_llm is not None}
    gen = _logged(rid, ip, analiz, len(current),
                  _generate(rid, analiz, current, previous, info, user_llm), info)
    return StreamingResponse(_ui_events(rid, gen, info), media_type="text/event-stream",
                             headers={"X-Request-ID": rid, "Cache-Control": "no-cache"})
