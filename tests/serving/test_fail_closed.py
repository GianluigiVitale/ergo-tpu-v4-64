"""Track serve-policy (2): the OpenAI API fails closed. A parameter the engine does not implement, set to a
non-default value, is answered with HTTP 400 naming it (it used to be silently ignored through extra="allow");
the default values and harmless unknown fields (user, metadata, store, ...) are still served."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ergo_tpu.serving import protocol as P
from ergo_tpu.serving.openai_server import create_app

from .fake_engine import FakeEngine

KEY = "test-key-123"
AUTH = {"Authorization": f"Bearer {KEY}"}
MSGS = [{"role": "user", "content": "What is 2+2?"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


@pytest.fixture()
def client(tok):
    engine = FakeEngine(lambda r: [tok.encode("4") + [248]])
    return TestClient(create_app(engine, tok, api_key=KEY, model_id="amazon-ergo"))


REFUSED_CHAT = [
    {"logprobs": True}, {"top_logprobs": 3}, {"presence_penalty": 0.5}, {"frequency_penalty": -1.0},
    {"repetition_penalty": 1.1}, {"logit_bias": {"42": 5}}, {"response_format": {"type": "json_object"}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}},
    {"guided_json": {"type": "object"}}, {"guided_regex": "a+"}, {"guided_choice": ["a", "b"]},
    {"structured_outputs": {"json": {}}}, {"tool_choice": "required", "tools": TOOLS},
    {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "tools": TOOLS},
    {"tool_choice": "none", "tools": TOOLS}, {"parallel_tool_calls": False, "tools": TOOLS},
    {"functions": [{"name": "f", "parameters": {}}]}, {"function_call": {"name": "f"}},
    {"n": 2}, {"best_of": 2}, {"top_k": 40}, {"min_p": 0.05}, {"min_tokens": 4}, {"ignore_eos": True},
    {"use_beam_search": True}, {"modalities": ["text", "audio"]}, {"audio": {"voice": "x"}},
    {"prediction": {"type": "content", "content": "x"}}, {"web_search_options": {}},
]


@pytest.mark.parametrize("extra", REFUSED_CHAT, ids=lambda d: next(k for k in d if k != "tools"))
def test_chat_refuses_unsupported_non_default(client, extra):
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, **extra})
    assert r.status_code == 400, r.text
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    name = next(k for k in extra if k != "tools")
    assert name in err["message"], err


ACCEPTED_CHAT = [
    {}, {"logprobs": False}, {"logprobs": None}, {"top_logprobs": 0}, {"presence_penalty": 0},
    {"frequency_penalty": 0.0}, {"repetition_penalty": 1.0}, {"logit_bias": {}}, {"response_format": {"type": "text"}},
    {"tool_choice": "auto", "tools": TOOLS}, {"tool_choice": "none"}, {"parallel_tool_calls": True, "tools": TOOLS},
    {"n": 1}, {"best_of": 1}, {"top_k": -1}, {"top_k": 0}, {"min_p": 0}, {"ignore_eos": False},
    {"modalities": ["text"]}, {"functions": []}, {"function_call": "auto"},
    {"user": "u-1", "metadata": {"a": "b"}, "store": False, "service_tier": "auto", "reasoning_effort": "high",
     "some_future_field": 3},
]


@pytest.mark.parametrize("extra", ACCEPTED_CHAT, ids=lambda d: ",".join(d)[:40] or "plain")
def test_chat_accepts_defaults_and_harmless_fields(client, extra):
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "max_tokens": 8, **extra})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("extra", [{"logprobs": 1}, {"best_of": 3}, {"suffix": "end"}, {"presence_penalty": 1},
                                   {"logit_bias": {"1": -100}}, {"prompt_logprobs": 1}, {"n": 3}])
def test_completions_refuses_unsupported_non_default(client, extra):
    r = client.post("/v1/completions", headers=AUTH, json={"prompt": "Hi", **extra})
    assert r.status_code == 400, r.text
    assert next(iter(extra)) in r.json()["error"]["message"]


def test_completions_accepts_defaults(client):
    r = client.post("/v1/completions", headers=AUTH,
                    json={"prompt": "Hi", "logprobs": None, "best_of": 1, "suffix": "", "echo": False, "user": "x"})
    assert r.status_code == 200, r.text


def test_unsupported_params_lists_every_offender():
    req = P.ChatCompletionRequest.model_construct(messages=[], tool_choice=None, tools=None)
    assert P.unsupported_params(req) == []
    with pytest.raises(ValueError, match=r"logprobs=True.*top_k=5"):
        P.ChatCompletionRequest(messages=MSGS, logprobs=True, top_k=5)
