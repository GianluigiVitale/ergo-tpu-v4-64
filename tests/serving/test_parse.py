"""OutputParser on scripted token streams (real tokenizer ids)."""
from __future__ import annotations

import json

import pytest

from ergo_tpu.serving.parse import OutputParser

C1, C2, C3, C4, C100, EOS, C0 = 8, 9, 10, 11, 248, 1, 7


def run(tok, ids, thinking_open=True, chunk=1):
    p = OutputParser(thinking_open, tok)
    deltas = [p.feed(ids[k:k + chunk]) for k in range(0, len(ids), chunk)]
    deltas.append(p.finish())
    return p, deltas


def joined(deltas, key):
    return "".join(d[key] for d in deltas)


@pytest.mark.parametrize("chunk", [1, 2, 5, 1000])
def test_reasoning_then_content(tok, chunk):
    ids = tok.encode("Let me think: 2+2 is 4 🤗.") + [C2] + tok.encode("The answer is **4**. Ünïcode ok.") + [C100]
    p, deltas = run(tok, ids, chunk=chunk)
    assert p.reasoning == joined(deltas, "reasoning") == "Let me think: 2+2 is 4 🤗."
    assert p.content == joined(deltas, "content") == "The answer is **4**. Ünïcode ok."
    assert p.tool_calls == [] and p.finished and p.stop_token == C100 and not p.warnings
    assert all("�" not in d["reasoning"] + d["content"] for d in deltas)


def test_thinking_closed_prompt_is_content(tok):
    ids = tok.encode("Just content.") + [EOS]
    p, _ = run(tok, ids, thinking_open=False)
    assert p.reasoning == "" and p.content == "Just content." and p.stop_token == EOS


def test_ctrl1_in_content_opens_reasoning(tok):
    ids = [C1] + tok.encode("hmm") + [C2] + tok.encode("ok") + [C100]
    p, _ = run(tok, ids, thinking_open=False)
    assert p.reasoning == "hmm" and p.content == "ok"


@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_two_tool_calls_split_json(tok, chunk):
    j1 = '{"name":"get_weather","arguments":{"city":"Paris","days":[1,2]}}'
    j2 = '{"name":"now","arguments":{}}'
    ids = (tok.encode("I will call tools.") + [C2] + tok.encode("Checking.") + [C3] + tok.encode(j1) + [C4]
           + [C3] + tok.encode(j2) + [C4] + [C100])
    assert len(tok.encode(j1)) > 5                 # the JSON really spans many tokens
    p, deltas = run(tok, ids, chunk=chunk)
    assert p.reasoning == "I will call tools." and p.content == "Checking."
    calls = [c for d in deltas for c in d["tool_calls"]]
    assert calls == p.tool_calls and len(calls) == 2
    assert [c["index"] for c in calls] == [0, 1]
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris", "days": [1, 2]}
    assert calls[1]["function"] == {"name": "now", "arguments": "{}"}
    assert calls[0]["type"] == "function" and calls[0]["id"].startswith("call_") and calls[0]["id"] != calls[1]["id"]
    assert not p.warnings


def test_malformed_tool_json_becomes_content(tok):
    ids = [C2] + [C3] + tok.encode('{"name": "f", "arguments": {oops}') + [C4] + tok.encode(" tail") + [C100]
    p, _ = run(tok, ids)
    assert p.tool_calls == []
    assert p.content == '<ctrl3>{"name": "f", "arguments": {oops}<ctrl4> tail'
    assert p.warnings and "malformed" in p.warnings[0]


def test_unterminated_tool_call_at_finish(tok):
    ids = [C2] + tok.encode("x") + [C3] + tok.encode('{"name":"f","argu')
    p, _ = run(tok, ids)
    assert p.content == 'x<ctrl3>{"name":"f","argu' and p.tool_calls == [] and "unterminated" in p.warnings[0]


def test_stop_mid_reasoning(tok):
    ids = tok.encode("partial thought") + [C100] + tok.encode("ignored after stop")
    p, _ = run(tok, ids)
    assert p.reasoning == "partial thought" and p.content == "" and p.finished and p.stop_token == C100


def test_length_stop_mid_reasoning_flushes(tok):
    ids = tok.encode("cut off 🤗")[:-1]        # incomplete byte-fallback tail
    p, deltas = run(tok, ids)
    assert p.reasoning.startswith("cut off") and p.content == ""


def test_unexpected_special_dropped_with_warning(tok):
    ids = [C2] + tok.encode("a") + [C0] + tok.encode("b") + [C100]
    p, _ = run(tok, ids)
    assert p.content == "ab" and p.warnings


def test_requires_tokenizer():
    with pytest.raises(TypeError):
        OutputParser(True)
