import pytest

from rag.cache import TTLCache
from rag.llm import ThinkSplitter, split_thinking
from rag.ratelimit import GateTimeout, RateGate, SlidingWindowLimiter


def _run(parts):
    s, out = ThinkSplitter(), []
    for p in parts:
        out += s.feed(p)
    out += s.flush()
    text = "".join(t for t, k in out if k == "text")
    think = "".join(t for t, k in out if k == "thinking")
    return text, think


def test_think_tags_split_across_chunks():
    assert _run(["<th", "ink>düş", "ünce</thi", "nk>cevap"]) == ("cevap", "düşünce")


def test_plain_text_and_lone_angle_bracket_pass_through():
    assert _run(["a <", " b"]) == ("a < b", "")
    assert _run(["merhaba ", "dünya"]) == ("merhaba dünya", "")


def test_split_thinking_nonstream():
    r = split_thinking("<think>x</think>cevap")
    assert (r.text, r.thinking) == ("cevap", "x")


def test_sliding_window_blocks_then_reports_retry_after():
    lim = SlidingWindowLimiter(2, 60)
    assert lim.hit("u") == 0 and lim.hit("u") == 0
    assert lim.hit("u") > 0
    assert lim.hit("other") == 0


def test_rate_gate_times_out_instead_of_exceeding_rpm():
    gate = RateGate(2)
    gate.acquire(0.1)
    gate.acquire(0.1)
    with pytest.raises(GateTimeout):
        gate.acquire(0.05)


def test_ttl_cache_expires_and_evicts():
    c = TTLCache(maxsize=2, ttl=60)
    for k, v in (("a", 1), ("b", 2), ("c", 3)):
        c.set(k, v)
    assert c.get("a") is None and c.get("c") == 3
    short = TTLCache(maxsize=2, ttl=-1)
    short.set("x", 1)
    assert short.get("x") is None


def test_private_notes_are_not_shown(monkeypatch):
    from types import SimpleNamespace as NS

    from rag import llm

    def run(*tokens):
        class Resp(list):
            def close(self): pass
        chunks = Resp(NS(choices=[NS(delta=NS(content=t))]) for t in tokens)
        api = NS(chat=NS(completions=NS(create=lambda **k: chunks)))
        client = type("C", (), {"__enter__": lambda s: api, "__exit__": lambda s, *a: None})()
        monkeypatch.setattr(llm, "_client", lambda u: client)
        return "".join(t for t, k in llm._stream_once("m", "", "", None, 0.0, None) if k == "text")

    assert run("<not", "lar>Madde 5 [1]</no", "tlar>\n", "\nEvet, ", "alabilirsiniz.") == "Evet, alabilirsiniz."
    assert run("Doğrudan ", "yanıt.") == "Doğrudan yanıt."
    assert run("<notlar>yarım kaldı") == "yarım kaldı"
    assert llm.split_thinking("<notlar>x</notlar>\nEvet").text == "Evet"
