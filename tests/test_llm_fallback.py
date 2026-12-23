import threading

import httpx
import openai
import pytest

from rag import llm

REQ = httpx.Request("POST", "https://integrate.api.nvidia.com/v1")


def _run(monkeypatch, behaviour, user=None):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "a")
    monkeypatch.setenv("LLM_FALLBACK", "b")
    calls = []

    def once(model, *a):
        calls.append(model)
        yield from behaviour(model)
    monkeypatch.setattr(llm, "_stream_once", once)
    return calls, llm.stream("s", "u", user_llm=user)


def test_falls_back_before_any_text(monkeypatch):
    def b(model):
        if model == "a":
            yield "düşünce", "thinking"
            raise openai.APIConnectionError(request=REQ)
        yield "yanıt", "text"
    calls, gen = _run(monkeypatch, b)
    assert [t for t, k in gen if k == "text"] == ["yanıt"] and calls == ["a", "b"]


def test_no_fallback_after_text_started_or_with_user_key(monkeypatch):
    def b(model):
        yield "yarım", "text"
        raise httpx.ReadTimeout("x")
    calls, gen = _run(monkeypatch, b)
    with pytest.raises(httpx.ReadTimeout):
        list(gen)
    assert calls == ["a"]

    def c(model):
        raise openai.APIConnectionError(request=REQ)
        yield
    calls, gen = _run(monkeypatch, c, llm.UserLLM("https://api.openai.com/v1", "k", "m"))
    with pytest.raises(openai.APIConnectionError):
        list(gen)
    assert calls == ["m"]


def test_thinking_is_disabled_only_on_nvidia(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_EXTRA_BODY", raising=False)
    assert llm._extra_body("qwen/qwen4-35b-a3b", None)
    assert llm._extra_body("qwen/qwen4-35b-a3b", llm.UserLLM("https://openrouter.ai/api/v1", "k", "x")) is None
    assert llm._extra_body("google/gemma", None) is None


def test_foreign_script_is_removed_but_turkish_stays():
    assert llm._FOREIGN.sub("", "kayıt करवाएं 时间 ĞÜŞİÖÇ ğüşıöç “%70” → ≥ 1,90 é") == "kayıt   ĞÜŞİÖÇ ğüşıöç “%70” → ≥ 1,90 é"


def _slow_first(monkeypatch, opened_first):
    release, calls = threading.Event(), []

    def once(model, *a):
        calls.append(model)
        if len(calls) == 1:
            if opened_first:
                a[-1].set()
            release.wait(0.5)
            yield "geç", "text"
        else:
            yield "hızlı", "text"
    monkeypatch.setattr(llm, "_stream_once", once)
    monkeypatch.setattr(llm, "HEDGE_AFTER", 0.05)
    out = [t for t, _ in llm._hedged("m", "s", "u", None, 0.0, None)]
    release.set()
    return calls, out


def test_a_silent_server_gets_a_second_request_and_answers_are_not_mixed(monkeypatch):
    assert _slow_first(monkeypatch, True) == (["m", "m"], ["hızlı"])


def test_no_second_request_while_waiting_for_the_rate_gate(monkeypatch):
    assert _slow_first(monkeypatch, False) == (["m"], ["geç"])
