"""FastAPI app: /v1/chat/completions, /v1/completions, /v1/models, /health, /metrics; bearer auth; SSE streaming;
cancellation on disconnect (group G).

The app talks to the runtime only through ``EngineClient`` (DESIGN §2.6): it renders the prompt to ids
(``serving.chat``), submits a ``GenerationRequest``, and turns the ``TokenEvent`` stream into OpenAI responses with
``OutputParser`` (reasoning_content / content / tool_calls). The blocking ``RequestHandle.events()`` iterator is
drained by one daemon thread per request into an asyncio queue, so no thread-pool slot is held per stream.
Extra stops: ``stop_token_ids`` (token level) and ``stop`` strings (matched on content) are post-filtered here: the
output is truncated and the engine request cancelled; the engine itself only stops on ids 1 / 248.

Also serves a minimal browser chat page at ``/`` (``serving.ui``).
"""
from __future__ import annotations

import asyncio
import hmac
import html
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from ergo_tpu.runtime.engine_api import GenerationRequest, TokenEvent
from ergo_tpu.serving import protocol as P
from ergo_tpu.serving.chat import ChatTemplateError, render_chat
from ergo_tpu.serving.parse import OutputParser

DEFAULT_TEMPERATURE = 1.0      # generation_config.json
DEFAULT_TOP_P = 0.99
_POLL_S = 0.25                 # disconnect check period for buffered responses
_KEEPALIVE_S = 5.0             # SSE comment when no token arrived for this long (queueing / long prefill)
_END = object()
_KEEPALIVE = ": keepalive" + "\n" * 2


# ---------------------------------------------------------------------------------------------------------------
class _Counters:
    """Server-side counters rendered in Prometheus text (merged with F's registry when given)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.v: dict[str, float] = {}

    def inc(self, name: str, by: float = 1.0) -> None:
        with self._lock:
            self.v[name] = self.v.get(name, 0.0) + by

    def render(self) -> str:
        with self._lock:
            items = sorted(self.v.items())
        lines = []
        for k, val in items:
            lines.append(f"# TYPE ergo_server_{k} counter")
            lines.append(f"ergo_server_{k} {val:g}")
        return "\n".join(lines) + "\n"


class StopFilter:
    """Post-filter for ``stop`` strings on a text stream: holds back a tail that may begin a stop string."""

    def __init__(self, stops: list[str]) -> None:
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.hit = False

    def push(self, text: str) -> str:
        if not self.stops or self.hit:
            return "" if self.hit else text
        self.buf += text
        cut = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out, self.buf, self.hit = self.buf[:cut], "", True
            return out
        if len(self.buf) <= self.hold:
            return ""
        out, self.buf = self.buf[:len(self.buf) - self.hold], self.buf[len(self.buf) - self.hold:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


class _Generation:
    """One submitted request: event pump thread -> asyncio queue; parser; stop handling; cancellation."""

    def __init__(self, app_state: "_State", gen_req: GenerationRequest, thinking_open: bool,
                 stops: list[str], stop_token_ids: list[int]) -> None:
        self.s = app_state
        self.req = gen_req
        self.parser = OutputParser(thinking_open, app_state.tokenizer)
        self.stop_filter = StopFilter(stops)
        self.stop_ids = set(int(i) for i in stop_token_ids)
        self.prompt_tokens = len(gen_req.prompt_ids)
        self.completion_tokens = 0
        self.raw_ids: list[int] = []   # every id the engine emitted (before stop post-filtering): return_token_ids
        self.finish_reason: str | None = None
        self.error: str | None = None
        self.done = False
        self.reasoning = ""            # emitted (post-filter) output, for buffered responses
        self.content = ""
        self.tool_calls: list[dict] = []
        self.handle = None
        self.loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue = asyncio.Queue()
        self._get_task: asyncio.Future | None = None

    def start(self) -> None:
        try:
            self.handle = self.s.engine.submit(self.req)
        except Exception as e:  # queue full / engine closed
            self.s.counters.inc("rejected_total")
            raise P.ApiError(f"engine rejected the request: {e}", status=503, kind="server_error",
                             code="engine_unavailable") from e
        self.s.counters.inc("requests_total")
        threading.Thread(target=self._pump, name=f"ergo-pump-{self.req.request_id[-8:]}", daemon=True).start()

    def _put(self, item) -> bool:
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)
            return True
        except RuntimeError:       # event loop closed (server shutting down)
            return False

    def _pump(self) -> None:
        try:
            for ev in self.handle.events():
                if not self._put(ev) or ev.finished:
                    break
        except Exception as e:  # engine failure surfaces as an error event
            self._put(TokenEvent(self.req.request_id, (), finished=True, finish_reason="error", error=repr(e)))
        finally:
            self._put(_END)

    def cancel(self) -> None:
        if self.handle is not None and not self.done:
            self.done = True
            self.s.counters.inc("cancelled_total")
            try:
                self.handle.cancel()
            except Exception:
                pass

    async def next_event(self, timeout: float | None = None):
        """Next event; raises ``asyncio.TimeoutError`` after ``timeout`` without losing an item (the pending
        ``queue.get`` task is kept for the next call instead of being cancelled, unlike ``wait_for``)."""
        if self._get_task is None:
            self._get_task = asyncio.ensure_future(self.queue.get())
        done, _ = await asyncio.wait({self._get_task}, timeout=timeout)
        if not done:
            raise asyncio.TimeoutError
        task, self._get_task = self._get_task, None
        return task.result()

    def close(self) -> None:
        """Cancel the engine request if still running and drop the pending queue read."""
        if not self.done:
            self.cancel()
        if self._get_task is not None and not self._get_task.done():
            self._get_task.cancel()
        self._get_task = None

    def apply(self, ev) -> dict:
        """Event -> parser delta (after stop post-filtering). Sets ``done`` / ``finish_reason``."""
        delta = {"reasoning": "", "content": "", "tool_calls": []}
        if ev is _END:
            if not self.done:
                self.done, self.finish_reason = True, self.finish_reason or "error"
                self.error = self.error or "engine stream ended without a finished event"
            return self._merge(delta, self.parser.finish(), final=True)
        if ev.prompt_tokens:
            self.prompt_tokens = ev.prompt_tokens
        ids = list(ev.token_ids)
        self.raw_ids.extend(int(t) for t in ids)
        stopped_by_id = False
        if self.stop_ids:
            for k, t in enumerate(ids):
                if t in self.stop_ids:
                    ids, stopped_by_id = ids[:k], True
                    break
        self.completion_tokens += len(ids) + (1 if stopped_by_id else 0)
        self.s.counters.inc("completion_tokens_total", len(ids))
        d = self.parser.feed(ids)
        self._merge(delta, d)
        if self.stop_filter.hit:
            stopped_by_id = True
        final = False
        if stopped_by_id or self.parser.finished:
            self.finish_reason = "stop"
            final = True
            if not ev.finished:
                self.cancel()
        elif ev.finished:
            final = True
            self.finish_reason = {"stop": "stop", "length": "length", "cancelled": "stop",
                                  "error": "error"}.get(ev.finish_reason or "stop", "stop")
            if ev.error or ev.finish_reason == "error":
                self.error = ev.error or "engine error"
        if final:
            self.done = True
            if ev.completion_tokens and not self.stop_ids and not self.stop_filter.stops:
                self.completion_tokens = ev.completion_tokens
            self._merge(delta, self.parser.finish(), final=True)
        return delta

    def _merge(self, delta: dict, d: dict, final: bool = False) -> dict:
        delta["reasoning"] += d["reasoning"]
        self.reasoning += d["reasoning"]
        if not self.stop_filter.hit:
            c = self.stop_filter.push(d["content"])
            if self.stop_filter.hit:
                d["tool_calls"] = []         # anything after a stop string is dropped
            elif final:
                c += self.stop_filter.flush()
            delta["content"] += c
            self.content += c
            delta["tool_calls"] += d["tool_calls"]
            self.tool_calls += d["tool_calls"]
        return delta

    def token_ids(self) -> dict:
        """return_token_ids (extension): the prompt ids and every emitted id (stop id included)."""
        return {"prompt_token_ids": [int(i) for i in self.req.prompt_ids], "token_ids": list(self.raw_ids)}

    def openai_finish(self) -> str:
        if self.error:
            return "error"
        if self.tool_calls and self.finish_reason == "stop":
            return "tool_calls"
        return self.finish_reason or "stop"


class _State:
    def __init__(self, engine, tokenizer, api_key, model_id, metrics, default_max_tokens) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.api_key = api_key
        self.model_id = model_id
        self.metrics = metrics
        self.default_max_tokens = default_max_tokens
        self.counters = _Counters()
        self.created = int(time.time())
        self.aliases = {model_id}
        try:
            info = engine.model_info() or {}
            if info.get("id"):
                self.aliases.add(str(info["id"]))
        except Exception:
            pass


def _sse(obj: Any) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _error_response(e: P.ApiError) -> JSONResponse:
    return JSONResponse(e.body(), status_code=e.status)


class _BearerAuth:
    """Pure ASGI bearer-key check on /v1/* and /metrics (no BaseHTTPMiddleware: it would interfere with streaming
    and disconnect propagation)."""

    def __init__(self, app, state: "_State") -> None:
        self.app = app
        self.st = state

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and self.st.api_key:
            path = scope.get("path", "")
            if path.startswith("/v1/") or path == "/metrics":
                got = b""
                for k, v in scope.get("headers", ()):
                    if k.lower() == b"authorization":
                        got = v
                        break
                scheme, _, token = got.decode("latin-1").partition(" ")
                if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip().encode(),
                                                                         self.st.api_key.encode()):
                    self.st.counters.inc("auth_failures_total")
                    resp = _error_response(P.ApiError("invalid or missing API key", 401, "authentication_error",
                                                      code="invalid_api_key"))
                    await resp(scope, receive, send)
                    return
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------------------------------------------
def create_app(engine, tokenizer, *, api_key: str | None, model_id: str = "amazon-ergo",
               metrics: Any = None, default_max_tokens: int | None = None, enable_ui: bool = True) -> FastAPI:
    """Build the OpenAI-compatible app.

    engine: an ``EngineClient`` (runtime.engine.Engine on the pod; a fake in tests).
    tokenizer: ``ErgoTokenizer``. api_key: bearer token required on /v1/* and /metrics (None = open).
    metrics: optional F registry (object with ``render() -> str`` or a zero-arg callable) appended to /metrics.
    default_max_tokens: cap when a chat request gives no max_tokens (default: the engine's remaining context).
    """
    st = _State(engine, tokenizer, api_key, model_id, metrics, default_max_tokens)
    app = FastAPI(title="ergo-tpu", version="0.1", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.ergo = st

    @app.exception_handler(P.ApiError)
    async def _api_error(_req: Request, e: P.ApiError):
        return _error_response(e)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_req: Request, e: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg')}" for err in e.errors())
        return _error_response(P.ApiError(msg or "invalid request", 400))

    app.add_middleware(_BearerAuth, state=st)

    # ---- helpers -------------------------------------------------------------------------------------------------
    def check_model(name: str | None) -> None:
        if name and name not in st.aliases:
            raise P.ApiError(f"unknown model: {name}", 404, code="model_not_found", param="model")

    def max_new_for(prompt_len: int, budget: int | None) -> int:
        info = {}
        try:
            info = st.engine.model_info() or {}
        except Exception:
            pass
        max_seq = info.get("max_seq")
        room = (int(max_seq) - prompt_len) if max_seq else None
        if room is not None and room < 1:
            raise P.ApiError(f"prompt is {prompt_len} tokens, the context is {max_seq}", 400,
                             code="context_length_exceeded", param="messages")
        n = budget if budget is not None else (st.default_max_tokens or room or 4096)
        if room is not None and n > room:
            if budget is not None:
                raise P.ApiError(f"max_tokens {budget} + prompt {prompt_len} exceeds the context {max_seq}", 400,
                                 code="context_length_exceeded", param="max_tokens")
            n = room
        return int(n)

    def gen_request(prefix: str, ids: tuple[int, ...], req, budget: int | None) -> GenerationRequest:
        if not ids:
            raise P.ApiError("empty prompt", 400, param="prompt")
        bad = [i for i in ids if not 0 <= i < tokenizer.vocab_size]
        if bad:
            raise P.ApiError(f"token id out of range: {bad[0]}", 400, param="prompt")
        return GenerationRequest(
            request_id=P.new_id(prefix), prompt_ids=tuple(int(i) for i in ids),
            max_new_tokens=max_new_for(len(ids), budget),
            temperature=DEFAULT_TEMPERATURE if req.temperature is None else float(req.temperature),
            top_p=DEFAULT_TOP_P if req.top_p is None else float(req.top_p),
            seed=req.seed)

    async def collect(g: _Generation, request: Request) -> None:
        """Drain a generation for a buffered response, cancelling if the client goes away (checked every
        ``_POLL_S`` whether or not events are flowing)."""
        last_check = time.monotonic()
        while not g.done:
            ev = None
            try:
                ev = await g.next_event(_POLL_S)
            except asyncio.TimeoutError:
                pass
            if ev is not None:
                g.apply(ev)
                if ev is _END:
                    break
            if time.monotonic() - last_check >= _POLL_S:
                last_check = time.monotonic()
                if await request.is_disconnected():
                    g.cancel()
                    return

    # ---- routes --------------------------------------------------------------------------------------------------
    @app.get("/health")
    async def health():
        try:
            h = dict(st.engine.health() or {})
        except Exception as e:
            return JSONResponse({"ready": False, "error": repr(e)}, status_code=503)
        return JSONResponse(h, status_code=200 if h.get("ready", True) else 503)

    @app.get("/v1/models")
    async def models():
        try:
            info = st.engine.model_info() or {}
        except Exception:
            info = {}
        return P.models_response(st.model_id, st.created, info)

    @app.get("/metrics")
    async def metrics_route():
        parts = [st.counters.render()]
        if st.metrics is not None:
            try:
                parts.append(st.metrics() if callable(st.metrics) else st.metrics.render())
            except Exception as e:  # never fail the scrape
                parts.append(f"# metrics registry error: {e!r}\n")
        return PlainTextResponse("".join(parts), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat_completions(req: P.ChatCompletionRequest, request: Request):
        check_model(req.model)
        try:
            rendered = render_chat([m.for_template() for m in req.messages],
                                   tools=[t.model_dump(exclude_unset=True) for t in req.tools] if req.tools else None,
                                   enable_thinking=req.enable_thinking(), tokenizer=tokenizer)
        except ChatTemplateError as e:
            raise P.ApiError(str(e), 400, param="messages") from e
        except (TypeError, ValueError, AttributeError) as e:
            raise P.ApiError(f"cannot render the conversation: {e}", 400, param="messages") from e
        greq = gen_request("chatcmpl", rendered.ids, req, req.budget())
        thinking_open = greq.prompt_ids[-1] == tokenizer.control_ids["ctrl1"]
        g = _Generation(st, greq, thinking_open, req.stop_list(), req.stop_token_ids or [])
        g.start()
        created = P.now()
        rid = greq.request_id
        model = req.model or st.model_id
        if not req.stream:
            try:
                await collect(g, request)
            finally:
                g.close()
            if g.error and not (g.content or g.reasoning or g.tool_calls):
                raise P.ApiError(f"generation failed: {g.error}", 500, "server_error")
            return P.chat_response(rid, created, model, content=g.content, reasoning=g.reasoning,
                                   tool_calls=g.tool_calls, finish_reason=g.openai_finish(),
                                   prompt_tokens=g.prompt_tokens,
                                   completion_tokens=g.completion_tokens)
        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def stream() -> AsyncIterator[str]:
            try:
                yield _sse(P.chat_chunk(rid, created, model, {"role": "assistant", "content": ""}))
                while True:
                    try:
                        ev = await g.next_event(_KEEPALIVE_S)
                    except asyncio.TimeoutError:
                        yield _KEEPALIVE     # SSE comment; also surfaces a vanished client early
                        continue
                    d = g.apply(ev)
                    if d["reasoning"]:
                        yield _sse(P.chat_chunk(rid, created, model, {"reasoning_content": d["reasoning"]}))
                    if d["content"]:
                        yield _sse(P.chat_chunk(rid, created, model, {"content": d["content"]}))
                    for c in d["tool_calls"]:
                        yield _sse(P.chat_chunk(rid, created, model, {"tool_calls": [c]}))
                    if g.done or ev is _END:
                        break
                if g.error:
                    yield _sse({"error": {"message": f"generation failed: {g.error}", "type": "server_error"}})
                yield _sse(P.chat_chunk(rid, created, model, {}, g.openai_finish()))
                if include_usage:
                    yield _sse(P.chat_chunk(rid, created, model, {}, usage_=P.usage(g.prompt_tokens,
                                                                                    g.completion_tokens),
                                            choices=False))
                yield "data: [DONE]\n\n"
            finally:
                g.close()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/completions")
    async def completions(req: P.CompletionRequest, request: Request):
        check_model(req.model)
        if isinstance(req.prompt, str):
            ids = tuple(tokenizer.encode(req.prompt, allow_special=req.parse_special))
        else:
            ids = tuple(int(i) for i in req.prompt)
        greq = gen_request("cmpl", ids, req, req.budget())
        thinking_open = greq.prompt_ids[-1] == tokenizer.control_ids["ctrl1"]
        g = _Generation(st, greq, thinking_open, req.stop_list(), req.stop_token_ids or [])
        g.start()
        created = P.now()
        rid = greq.request_id
        model = req.model or st.model_id
        echo = (req.prompt if isinstance(req.prompt, str) else tokenizer.decode(ids)) if req.echo else ""
        if not req.stream:
            try:
                await collect(g, request)
            finally:
                g.close()
            if g.error and not (g.content or g.reasoning):
                raise P.ApiError(f"generation failed: {g.error}", 500, "server_error")
            return P.completion_response(rid, created, model, text=echo + g.content,
                                         reasoning=g.reasoning, tool_calls=g.tool_calls,
                                         finish_reason=g.openai_finish(), prompt_tokens=g.prompt_tokens,
                                         completion_tokens=g.completion_tokens,
                                         token_ids=g.token_ids() if req.return_token_ids else None)
        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def stream() -> AsyncIterator[str]:
            try:
                if echo:
                    yield _sse(P.completion_chunk(rid, created, model, echo))
                while True:
                    try:
                        ev = await g.next_event(_KEEPALIVE_S)
                    except asyncio.TimeoutError:
                        yield _KEEPALIVE     # SSE comment; also surfaces a vanished client early
                        continue
                    d = g.apply(ev)
                    if d["content"] or d["reasoning"]:
                        yield _sse(P.completion_chunk(rid, created, model, d["content"], reasoning=d["reasoning"]))
                    if g.done or ev is _END:
                        break
                if g.error:
                    yield _sse({"error": {"message": f"generation failed: {g.error}", "type": "server_error"}})
                yield _sse(P.completion_chunk(rid, created, model, "", g.openai_finish(),
                                              token_ids=g.token_ids() if req.return_token_ids else None))
                if include_usage:
                    yield _sse(P.completion_chunk(rid, created, model, "", usage_=P.usage(g.prompt_tokens,
                                                                                           g.completion_tokens),
                                                  choices=False))
                yield "data: [DONE]\n\n"
            finally:
                g.close()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    if enable_ui:
        from ergo_tpu.serving.ui import CHAT_HTML

        @app.get("/", response_class=HTMLResponse)
        async def ui():
            page = CHAT_HTML.replace('"__MODEL_ID__"', json.dumps(st.model_id))
            return HTMLResponse(page.replace("__MODEL_ID__", html.escape(st.model_id)))

    return app
