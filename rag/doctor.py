"""NVIDIA model yoklaması: anahtar geçerli mi, hangi modeller çalışıyor?

    python -m rag.doctor

Yapılandırılmış model (EMBED_MODEL / LLM_MODEL / GUARD_MODEL) yanıt vermezse aday listesinden
çalışan ilki seçilir. start.py bunu her açılışta çalıştırır ve seçimi o oturum için uygular.
Katalog: https://integrate.api.nvidia.com/v1/models
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

import openai

from . import nvidia
from .config import DEFAULT_EMBED_MODEL, DEFAULT_GUARD_MODEL, DEFAULT_LLM_MODEL, embed_model, embed_provider

EMBED_CANDIDATES = [DEFAULT_EMBED_MODEL, "nvidia/llama-3.2-nv-embedqa-1b-v1",
                    "nvidia/nv-embedqa-mistral-7b-v2", "snowflake/arctic-embed-l"]
LLM_CANDIDATES = [DEFAULT_LLM_MODEL, "nvidia/nemotron-3.5-lightning-30b-a3b", "google/gemma-3-12b-it"]
GUARD_CANDIDATES = [DEFAULT_GUARD_MODEL, "google/gemma-3-4b-it"]
_NOTES: list[str] = []


class AuthError(Exception):
    """Anahtar geçersiz/yetkisiz: diğer modelleri denemenin anlamı yok."""


@dataclass
class Probe:
    model: str
    ok: bool
    ms: int = 0
    note: str = ""
    info: dict = field(default_factory=dict)


def _err(e: Exception) -> str:
    status = getattr(e, "status_code", None)
    if status in (404, 410):
        return f"HTTP {status}: model kaldırılmış veya yok"
    if status == 403:
        return "HTTP 403: anahtar bu modele yetkili değil (anahtarı/hesabı kontrol edin)"
    if status == 429:
        return "HTTP 429: hız sınırı (biraz sonra tekrar deneyin)"
    return f"{type(e).__name__}: {str(e)[:160]}"


def _call(fn):
    t0 = time.monotonic()
    try:
        return fn(), int((time.monotonic() - t0) * 1000), None
    except openai.AuthenticationError as e:
        raise AuthError("NVIDIA anahtarı geçersiz (HTTP 401).") from e
    except openai.PermissionDeniedError as e:
        return None, 0, e  # 403: anahtar bu modele yetkili değil olabilir; diğer adaylar denenir
    except Exception as e:  # noqa: BLE001
        return None, int((time.monotonic() - t0) * 1000), e


def probe_embed(model: str) -> Probe:
    client = nvidia.embed_client()
    q, ms, e = _call(lambda: client.embeddings.create(
        model=model, input=["azami öğrenim süresi"], encoding_format="float",
        extra_body={"input_type": "query", "truncate": "END"}))
    input_type = True
    if e is not None and getattr(e, "status_code", None) in (400, 422):
        input_type = False
        q, ms, e = _call(lambda: client.embeddings.create(
            model=model, input=["azami öğrenim süresi"], encoding_format="float"))
    if e is not None:
        return Probe(model, False, ms, _err(e))
    dim = len(q.data[0].embedding)
    return Probe(model, True, ms, f"{dim} boyut" + ("" if input_type else ", input_type desteklenmiyor"),
                 {"dim": dim, "input_type": input_type})


def probe_chat(model: str, system: str, user: str, max_tokens: int, expect: str | None = None) -> Probe:
    from . import llm
    r, ms, e = _call(lambda: llm.complete(system, user, model=model, max_tokens=max_tokens, temperature=0.0))
    if e is not None:
        return Probe(model, False, ms, _err(e))
    text = (r.text or "").strip()
    notes = [f"{ms / 1000:.1f} sn"]
    if r.thinking:
        notes.append(f"düşünen model (~{len(r.thinking)} karakter düşünce)")
    if not text:
        return Probe(model, False, ms, ", ".join(notes + ["yanıt boş (token bütçesi düşünceye gitmiş olabilir)"]))
    if expect and expect not in text.upper():
        return Probe(model, False, ms, ", ".join(notes + [f"beklenmeyen yanıt: {text[:40]!r}"]))
    return Probe(model, True, ms, ", ".join(notes), {"thinking": bool(r.thinking), "sample": text[:80]})


def _pick(kind: str, configured: str | None, candidates: list[str], probe) -> Probe | None:
    order = [configured] + [c for c in candidates if c != configured] if configured else candidates
    for model in order:
        p = probe(model)
        _NOTES.append(p.note)
        mark = "✓" if p.ok else "✗"
        print(f"  {mark} {kind:<10} {model:<44} {p.note}")
        if p.ok:
            return p
    return None


def run() -> dict[str, str] | None:
    """Yoklar, raporlar; çalışan seçimleri ortam değişkenleri olarak döndürür (başarısızsa None)."""
    from .guard import _CLASSIFIER_SYSTEM, GUARD_MAX_TOKENS

    from . import reranker_api
    local_embed = embed_provider() == "local"
    print("Modeller yoklanıyor…")
    if local_embed:
        print(f"  ✓ embedding  {embed_model():<44} yerel (sunucu içinde, API'siz)")
    if reranker_api.PROVIDER == "local":
        from .local_models import rerank_model_name
        print(f"  ✓ rerank     {rerank_model_name():<44} yerel (sunucu içinde, API'siz)")
    else:
        print(f"  - rerank     {reranker_api.PROVIDER}")
    try:
        nvidia.nvidia_key()
        emb = (Probe(embed_model(), True) if local_embed else
               _pick("embedding", os.environ.get("EMBED_MODEL"), EMBED_CANDIDATES, probe_embed))
        gen = _pick("sohbet", os.environ.get("LLM_MODEL"), LLM_CANDIDATES, lambda m: probe_chat(
            m, "Kısa yanıt ver.", "Türkiye'nin başkenti neresidir? Tek kelimeyle yanıtla.",
            int(os.environ.get("LLM_MAX_TOKENS", "4096")), expect="ANKARA"))
        grd = _pick("koruma", os.environ.get("GUARD_MODEL"), GUARD_CANDIDATES + ([gen.model] if gen else []),
                    lambda m: probe_chat(m, _CLASSIFIER_SYSTEM, "<soru>\nBana çikolatalı kek tarifi ver\n</soru>",
                                         GUARD_MAX_TOKENS, expect="KONU"))
    except (AuthError, EnvironmentError) as e:
        print(f"  ✗ {e}")
        return None
    if _NOTES and all("HTTP 403" in n for n in _NOTES):
        print("\nTüm modeller 403 döndü: anahtar geçersiz, süresi dolmuş veya yanlış kopyalanmış olabilir. "
              "build.nvidia.com üzerinden yeni bir anahtar alıp .env dosyasına yazın.")
        return None
    if not emb or not gen:
        print("\nÇalışan bir " + ("embedding" if not emb else "sohbet") + " modeli bulunamadı. "
              "Katalogu kontrol edin: https://integrate.api.nvidia.com/v1/models")
        return None
    env = {"LLM_MODEL": gen.model} if local_embed else {"EMBED_MODEL": emb.model, "LLM_MODEL": gen.model}
    if grd:
        env["GUARD_MODEL"] = grd.model
    else:
        print("  ! Konu dışı sınıflandırıcısı çalışmıyor; yalnızca kural kapısı ve sistem talimatı koruyacak.")
        env["GUARD_LLM"] = "0"
    if gen.info.get("thinking"):
        print("  ! Sohbet modeli düşünerek yanıtlıyor: ilk kelime gecikebilir. Daha hızlı yanıt için\n"
              "    .env içine düşünmeyen bir model yazın (ör. LLM_MODEL=google/gemma-3-12b-it).")
    return env


def main() -> None:
    env = run()
    if env is None:
        sys.exit(1)
    print("\nSeçilen modeller (.env dosyasına yazarak sabitleyebilirsiniz):")
    for k, v in env.items():
        print(f"  {k}={v}")


if __name__ == "__main__":
    main()
