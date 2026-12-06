"""OpenAI server end-to-end with a FakeEngine via TestClient (buffered + SSE, tools, reasoning_content, auth,
disconnect -> cancel, models, health, metrics, completions)."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from ergo_tpu.serving.chat import render_chat
from ergo_tpu.serving.openai_server import create_app

from .fake_engine import FakeEngine

C1, C2, C3, C4, C100, EOS = 8, 9, 10, 11, 248, 1
KEY = "test-key-123"
AUTH = {"Authorization": f"Bearer {KEY}"}


def chunks_of(ids, n=2):
    return [ids[k:k + n] for k in range(0, len(ids), n)]


@pytest.fixture()
def make_client(tok):
    def make(script, **kw):
        api_key = kw.pop("api_key", KEY)
        engine = FakeEngine(script, **kw)
        app = create_app(engine, tok, api_key=api_key, model_id="amazon-ergo")
        return TestClient(app), engine
    return make


def think_answer(tok, reasoning="Two plus two is four.", answer="The answer is 4."):
    return tok.encode(reasoning) + [C2] + tok.encode(answer) + [C100]


def sse_events(text):
    out = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: ")
        data = block[6:]
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


MSGS = [{"role": "user", "content": "What is 2+2?"}]


def test_chat_buffered(tok, make_client):
    client, engine = make_client(lambda r: chunks_of(think_answer(tok), 3))
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "amazon-ergo", "messages": MSGS, "max_tokens": 100, "seed": 7})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "amazon-ergo"
    ch = body["choices"][0]
    assert ch["message"] == {"role": "assistant", "content": "The answer is 4.",
                             "reasoning_content": "Two plus two is four."}
    assert ch["finish_reason"] == "stop"
    n = len(think_answer(tok))
    req = engine.requests[0]
    assert body["usage"] == {"prompt_tokens": len(req.prompt_ids), "completion_tokens": n,
                             "total_tokens": len(req.prompt_ids) + n}
    assert req.prompt_ids == render_chat(MSGS, tokenizer=tok).ids and req.prompt_ids[-1] == C1
    assert (req.max_new_tokens, req.temperature, req.top_p, req.seed) == (100, 1.0, 0.99, 7)


def test_chat_stream_sse(tok, make_client):
    client, _ = make_client(lambda r: chunks_of(think_answer(tok), 2))
    with client.stream("POST", "/v1/chat/completions", headers=AUTH,
                       json={"messages": MSGS, "stream": True, "stream_options": {"include_usage": True}}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    ev = sse_events(text)
    assert ev[-1] == "[DONE]"
    assert ev[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    chunks = [e for e in ev[:-1] if e["choices"]]
    reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in chunks)
    content = "".join(e["choices"][0]["delta"].get("content") or "" for e in chunks)
    assert reasoning == "Two plus two is four." and content == "The answer is 4."
    assert len([e for e in chunks if e["choices"][0]["delta"].get("reasoning_content")]) > 1   # really streamed
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(e["object"] == "chat.completion.chunk" for e in ev[:-1])
    usage = ev[-2]
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == len(think_answer(tok))


def tool_script(tok):
    j1 = '{"name":"get_weather","arguments":{"city":"Paris"}}'
    j2 = '{"name":"get_weather","arguments":{"city":"Roma"}}'
    return (tok.encode("Need the weather tool.") + [C2] + [C3] + tok.encode(j1) + [C4] + [C3] + tok.encode(j2)
            + [C4] + [C100])


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                           "parameters": {"type": "object",
                                                          "properties": {"city": {"type": "string"}}}}}]


def test_tool_call_buffered(tok, make_client):
    client, engine = make_client(lambda r: chunks_of(tool_script(tok), 3))
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"messages": [{"role": "user", "content": "Weather in Paris and Roma?"}], "tools": TOOLS})
    assert r.status_code == 200, r.text
    ch = r.json()["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    msg = ch["message"]
    assert msg["content"] is None and msg["reasoning_content"] == "Need the weather tool."
    assert len(msg["tool_calls"]) == 2
    tc = msg["tool_calls"][0]
    assert set(tc) == {"id", "type", "function"} and tc["type"] == "function"
    assert tc["function"]["name"] == "get_weather" and json.loads(tc["function"]["arguments"]) == {"city": "Paris"}
    assert "The tool definition is:" in tok.decode(engine.requests[0].prompt_ids)

    # the tool-call turn round-trips through the template on the next request
    follow = [{"role": "user", "content": "Weather in Paris and Roma?"}, msg,
              {"role": "tool", "tool_call_id": msg["tool_calls"][1]["id"], "content": "18C"},
              {"role": "tool", "tool_call_id": tc["id"], "content": "12C"}]
    r2 = client.post("/v1/chat/completions", headers=AUTH, json={"messages": follow, "tools": TOOLS})
    assert r2.status_code == 200, r2.text
    prompt = tok.decode(engine.requests[1].prompt_ids)
    assert '<ctrl3>{"name":"get_weather","arguments":{"city": "Paris"}}<ctrl4>' in prompt
    assert prompt.index("CodeExecutor<ctrl0>12C") < prompt.index("CodeExecutor<ctrl0>18C")


def test_tool_call_stream(tok, make_client):
    client, _ = make_client(lambda r: chunks_of(tool_script(tok), 1))
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"messages": [{"role": "user", "content": "w?"}], "tools": TOOLS, "stream": True})
    ev = sse_events(r.text)
    calls = [c for e in ev[:-1] for c in e["choices"][0]["delta"].get("tool_calls", [])]
    assert [c["index"] for c in calls] == [0, 1]
    assert all(c["id"].startswith("call_") and c["type"] == "function" for c in calls)
    assert json.loads(calls[1]["function"]["arguments"]) == {"city": "Roma"}
    assert ev[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_enable_thinking_false(tok, make_client):
    client, engine = make_client(lambda r: [tok.encode("Direct answer.") + [C100]])
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"messages": MSGS, "chat_template_kwargs": {"enable_thinking": False}})
    assert engine.requests[0].prompt_ids[-2:] == (C1, C2)
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "Direct answer." and msg["reasoning_content"] is None


def test_auth(tok, make_client):
    client, engine = make_client(lambda r: [[C100]])
    assert client.post("/v1/chat/completions", json={"messages": MSGS}).status_code == 401
    r = client.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong"}, json={"messages": MSGS})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    assert client.get("/v1/models").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/health").status_code == 200          # health is open
    assert client.get("/").status_code == 200                # UI page is open (it sends the key itself)
    assert engine.requests == []
    assert client.get("/v1/models", headers=AUTH).status_code == 200
    open_client, _ = make_client(lambda r: [[C100]], api_key=None)
    assert open_client.get("/v1/models").status_code == 200


def test_models_health_metrics(tok, make_client):
    client, _ = make_client(lambda r: [think_answer(tok)])
    m = client.get("/v1/models", headers=AUTH).json()
    assert m["object"] == "list" and m["data"][0]["id"] == "amazon-ergo" and m["data"][0]["max_model_len"] == 4096
    h = client.get("/health").json()
    assert h["ready"] is True and "lanes_busy" in h
    client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS})
    text = client.get("/metrics", headers=AUTH).text
    assert "ergo_server_requests_total 1" in text and "ergo_server_completion_tokens_total" in text


def test_completions_raw_prompt_is_content(tok, make_client):
    client, engine = make_client(lambda r: [tok.encode(" jumps over the lazy dog.") + [EOS]])
    r = client.post("/v1/completions", headers=AUTH,
                    json={"prompt": "The quick brown fox", "max_tokens": 50, "temperature": 0})
    assert r.status_code == 200, r.text
    ch = r.json()["choices"][0]
    assert ch["text"] == " jumps over the lazy dog." and "reasoning_content" not in ch
    assert ch["finish_reason"] == "stop" and r.json()["object"] == "text_completion"
    req = engine.requests[0]
    assert req.prompt_ids == tuple(tok.encode("The quick brown fox")) and req.temperature == 0.0


def test_completions_control_strings(tok, make_client):
    client, engine = make_client(lambda r: [tok.encode("thinking") + [C2] + tok.encode("done") + [C100]])
    raw = "User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>"
    # default: control strings are sanitized -> prompt does not end in ctrl1 -> everything is content
    r = client.post("/v1/completions", headers=AUTH, json={"prompt": raw})
    assert engine.requests[0].prompt_ids[-1] != C1
    assert r.json()["choices"][0]["text"] == "thinkingdone"
    # parse_special (operator extension): real control ids -> thinking open -> reasoning split out
    r = client.post("/v1/completions", headers=AUTH, json={"prompt": raw, "parse_special": True})
    assert engine.requests[1].prompt_ids[-1] == C1
    ch = r.json()["choices"][0]
    assert ch["text"] == "done" and ch["reasoning_content"] == "thinking"
    # token-id prompt
    r = client.post("/v1/completions", headers=AUTH, json={"prompt": list(engine.requests[1].prompt_ids),
                                                           "stream": True})
    ev = sse_events(r.text)
    assert "".join(e["choices"][0]["text"] for e in ev[:-1] if e["choices"]) == "done"
    assert "".join(e["choices"][0].get("reasoning_content", "") for e in ev[:-1] if e["choices"]) == "thinking"


def test_completions_return_token_ids_opt_in(tok, make_client):
    """L5 v2 extension: return_token_ids adds prompt_token_ids + EVERY emitted id (stop id included) to the buffered
    choice and to the final stream chunk only; without it the response is unchanged."""
    gen = tok.encode(" jumps over the lazy dog.") + [EOS]
    client, engine = make_client(lambda r: chunks_of(gen, 2))
    body = {"prompt": "The quick brown fox", "max_tokens": 50, "temperature": 0}
    r = client.post("/v1/completions", headers=AUTH, json=body)
    ch = r.json()["choices"][0]
    assert "token_ids" not in ch and "prompt_token_ids" not in ch
    r = client.post("/v1/completions", headers=AUTH, json=dict(body, return_token_ids=True))
    ch, usage = r.json()["choices"][0], r.json()["usage"]
    assert ch["text"] == " jumps over the lazy dog." and ch["finish_reason"] == "stop"
    assert ch["prompt_token_ids"] == list(engine.requests[1].prompt_ids) == tok.encode("The quick brown fox")
    assert ch["token_ids"] == gen and len(ch["token_ids"]) == usage["completion_tokens"]
    assert len(ch["prompt_token_ids"]) == usage["prompt_tokens"]
    r = client.post("/v1/completions", headers=AUTH,
                    json=dict(body, return_token_ids=True, stream=True, stream_options={"include_usage": True}))
    ev = [e for e in sse_events(r.text) if e != "[DONE]"]
    with_ids = [e for e in ev if e["choices"] and "token_ids" in e["choices"][0]]
    assert len(with_ids) == 1 and with_ids[0]["choices"][0]["finish_reason"] == "stop"
    assert with_ids[0]["choices"][0]["token_ids"] == gen
    assert with_ids[0]["choices"][0]["prompt_token_ids"] == tok.encode("The quick brown fox")
    r = client.post("/v1/completions", headers=AUTH, json=dict(body, stream=True))
    assert not [e for e in sse_events(r.text) if e != "[DONE]" and e["choices"] and "token_ids" in e["choices"][0]]


def test_length_finish(tok, make_client):
    client, _ = make_client(lambda r: chunks_of(tok.encode("a long long long reasoning text that goes on"), 2))
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "max_tokens": 4})
    body = r.json()
    assert body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 4
    assert body["choices"][0]["message"]["content"] == ""


def test_stop_string_and_stop_token_ids(tok, make_client):
    ids = [C2] + tok.encode("one two STOP three four") + [C100]
    client, engine = make_client(lambda r: chunks_of(ids, 1), delay=0.002)
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "stop": ["STOP"]})
    ch = r.json()["choices"][0]
    assert ch["message"]["content"] == "one two " and ch["finish_reason"] == "stop"
    assert engine.wait_all()
    assert engine.handles[0].cancelled.is_set()
    # streaming with a stop string split across tokens
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"messages": MSGS, "stop": "two ST", "stream": True})
    ev = sse_events(r.text)
    assert "".join(e["choices"][0]["delta"].get("content") or "" for e in ev[:-1] if e["choices"]) == "one "
    # stop_token_ids (token-level, post-filtered)
    three = tok.encode(" three")[0]
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "stop_token_ids": [three]})
    assert r.json()["choices"][0]["message"]["content"] == "one two STOP"


def test_errors(tok, make_client):
    client, engine = make_client(lambda r: [[C100]], queue_limit=0)
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS})
    assert r.status_code == 503 and r.json()["error"]["code"] == "engine_unavailable"
    client, engine = make_client(lambda r: [[C100]])
    assert client.post("/v1/chat/completions", headers=AUTH,
                       json={"model": "gpt-4", "messages": MSGS}).status_code == 404
    assert client.post("/v1/chat/completions", headers=AUTH, json={"messages": []}).status_code == 400
    assert client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "n": 2}).status_code == 400
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": [{"role": "robot", "content": "x"}]})
    assert r.status_code == 400 and "role" in r.json()["error"]["message"]
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS, "max_tokens": 10 ** 6})
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
    client, engine = make_client(lambda r: [[]], finish_reason="error", error="device health check failed")
    r = client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS})
    assert r.status_code == 500 and "health" in r.json()["error"]["message"]


def test_default_max_tokens_is_remaining_context(tok, make_client):
    client, engine = make_client(lambda r: [[C100]], max_seq=1000)
    client.post("/v1/chat/completions", headers=AUTH, json={"messages": MSGS})
    req = engine.requests[0]
    assert req.max_new_tokens == 1000 - len(req.prompt_ids)


# ---- disconnect -> RequestHandle.cancel (raw ASGI driver: the client goes away mid-stream) --------------------
def _drive_disconnect(app, payload, disconnect_after_first_body: bool):
    async def main():
        body = json.dumps(payload).encode()
        pending = [{"type": "http.request", "body": body, "more_body": False}]
        gone = asyncio.Event()
        if not disconnect_after_first_body:
            gone.set()
        sent = []

        async def receive():
            if pending:
                return pending.pop(0)
            if not gone.is_set():
                await gone.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            sent.append(msg)
            if msg["type"] == "http.response.body" and msg.get("body"):
                gone.set()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                             (b"authorization", f"Bearer {KEY}".encode())],
                 "client": ("127.0.0.1", 1234), "server": ("test", 80)}
        await asyncio.wait_for(app(scope, receive, send), 10)
        return sent
    return asyncio.run(main())


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_cancels(tok, stream):
    engine = FakeEngine(lambda r: [tok.encode(" word")] * 10_000, delay=0.01, max_seq=100_000)
    app = create_app(engine, tok, api_key=KEY)
    _drive_disconnect(app, {"messages": MSGS, "stream": stream, "max_tokens": 50_000},
                      disconnect_after_first_body=stream)
    assert engine.wait_all(5.0)
    h = engine.handles[0]
    assert h.cancelled.is_set()
    assert len(h.emitted) < 5_000


def test_ui_page(tok, make_client):
    client, _ = make_client(lambda r: [[C100]])
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/v1/chat/completions" in r.text and "reasoning_content" in r.text and "amazon-ergo" in r.text


def test_sse_keepalive_when_idle(tok, monkeypatch):
    import ergo_tpu.serving.openai_server as srv
    monkeypatch.setattr(srv, "_KEEPALIVE_S", 0.05)
    engine = FakeEngine(lambda r: [tok.encode("slow")] + [[C100]], delay=0.3)
    client = TestClient(create_app(engine, tok, api_key=None))
    r = client.post("/v1/chat/completions", json={"messages": MSGS, "stream": True})
    assert ": keepalive" in r.text
    blocks = [b for b in r.text.split("\n\n") if b.strip() and not b.startswith(":")]
    assert blocks[-1] == "data: [DONE]"


# ---- real uvicorn server: streaming over a socket and client disconnect -> cancel --------------------------------
def test_uvicorn_stream_and_disconnect(tok):
    import socket
    import threading
    import time

    import httpx2
    import uvicorn

    engine = FakeEngine(lambda r: [tok.encode(" word")] * 10_000, delay=0.01, max_seq=100_000)
    app = create_app(engine, tok, api_key=KEY)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.02)
        assert server.started
        with httpx2.Client(base_url=f"http://127.0.0.1:{port}", headers=AUTH, timeout=10) as c:
            with c.stream("POST", "/v1/chat/completions",
                          json={"messages": MSGS, "stream": True, "max_tokens": 50_000}) as r:
                assert r.status_code == 200
                got = 0
                for line in r.iter_lines():
                    if line.startswith("data: {"):
                        got += 1
                    if got >= 5:
                        break            # leave mid-stream: the connection is closed on exit
        assert engine.wait_all(5.0)
        h = engine.handles[0]
        assert h.cancelled.is_set() and len(h.emitted) < 5_000
    finally:
        server.should_exit = True
        th.join(5)
