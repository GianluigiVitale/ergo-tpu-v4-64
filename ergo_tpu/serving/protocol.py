"""OpenAI request/response models (pydantic) for chat completions, completions, models (group G).

Requests are validated with pydantic (unknown fields tolerated, as OpenAI clients send many); responses are built as
plain dicts by the helpers below (exact OpenAI wire shape, plus ``reasoning_content`` on messages / deltas).

Fail closed (track serve-policy (2)): a request that sets a parameter the engine does not implement (logprobs,
penalties, logit_bias, structured output, forced tool_choice, best_of, top_k, ...) to a non-default value is refused
with HTTP 400 naming the parameter, instead of being served as if the parameter were absent. Harmless unknown fields
(user, metadata, store, service_tier, ...) are still accepted and ignored.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _none_or(*ok):
    return lambda v: v is None or any(v == x and type(v) is not bool for x in ok)


def _none_or_false(v) -> bool:
    return v is None or v is False


def _text_format(v) -> bool:
    return v is None or (isinstance(v, dict) and v.get("type", "text") == "text" and set(v) <= {"type"})


def _text_modalities(v) -> bool:
    return v is None or (isinstance(v, list) and all(m == "text" for m in v))


# parameter -> predicate "value is the default (no effect)"; any other value is refused (HTTP 400). Values are read
# from declared fields or from the extras (ConfigDict(extra="allow")).
UNSUPPORTED_PARAMS: dict[str, Any] = {
    "logprobs": _none_or_false,
    "top_logprobs": _none_or(0),
    "prompt_logprobs": _none_or(0),
    "presence_penalty": _none_or(0),
    "frequency_penalty": _none_or(0),
    "repetition_penalty": _none_or(1),
    "length_penalty": _none_or(1),
    "logit_bias": lambda v: v is None or v == {},
    "response_format": _text_format,
    "json_schema": lambda v: v is None,
    "guided_json": lambda v: v is None,
    "guided_regex": lambda v: v is None,
    "guided_choice": lambda v: v is None,
    "guided_grammar": lambda v: v is None,
    "structured_outputs": lambda v: v is None,
    "best_of": _none_or(1),
    "use_beam_search": _none_or_false,
    "top_k": _none_or(0, -1),
    "min_p": _none_or(0),
    "min_tokens": _none_or(0),
    "ignore_eos": _none_or_false,
    "suffix": lambda v: v is None or v == "",
    "prediction": lambda v: v is None,
    "audio": lambda v: v is None,
    "modalities": _text_modalities,
    "web_search_options": lambda v: v is None,
    "functions": lambda v: v is None or v == [],
    "function_call": lambda v: v is None or v in ("auto", "none"),
    "parallel_tool_calls": lambda v: v is None or v is True,
}


def unsupported_params(req: BaseModel) -> list[str]:
    """Names (with values) of the parameters of `req` that are set to an unsupported non-default value."""
    extra = req.model_extra or {}
    bad = []
    for name, is_default in UNSUPPORTED_PARAMS.items():
        v = getattr(req, name) if name in type(req).model_fields else extra.get(name)
        if not is_default(v):
            bad.append(f"{name}={v!r}"[:120])
    return bad


class ApiError(Exception):
    """An error answered as ``{"error": {...}}`` with an HTTP status."""

    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error",
                 code: str | None = None, param: str | None = None) -> None:
        super().__init__(message)
        self.message, self.status, self.kind, self.code, self.param = message, status, kind, code, param

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="allow")


class FunctionCall(_Lenient):
    name: str
    arguments: str | dict | None = None


class ToolCall(_Lenient):
    id: str | None = None
    type: str = "function"
    function: FunctionCall


class ChatMessage(_Lenient):
    role: str
    content: str | list[Any] | None = None
    reasoning_content: str | list[Any] | None = None
    reasoning: str | None = None                 # alias some clients send back (vLLM >= 0.10 field name)
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    def for_template(self) -> dict:
        """Dict for ``render_chat`` (only fields that were given; ``reasoning`` folded into reasoning_content)."""
        d = self.model_dump(exclude_unset=True, exclude_none=False)
        if "reasoning_content" not in d and d.get("reasoning") is not None:
            d["reasoning_content"] = d["reasoning"]
        d.pop("reasoning", None)
        return d


class FunctionDef(_Lenient):
    name: str
    description: str | None = None
    parameters: dict | None = None


class Tool(_Lenient):
    type: Literal["function"] = "function"
    function: FunctionDef


class StreamOptions(_Lenient):
    include_usage: bool = False


class _SamplingFields(_Lenient):
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None      # extension (vLLM): token-level stops beyond 1/248, post-filtered
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int | None = 1
    user: str | None = None

    @field_validator("n")
    @classmethod
    def _one_choice(cls, v):
        if v not in (None, 1):
            raise ValueError("only n=1 is supported")
        return v

    @field_validator("stop")
    @classmethod
    def _stops(cls, v):
        if isinstance(v, str):
            v = [v]
        if v is not None:
            if len(v) > 8:
                raise ValueError("at most 8 stop sequences")
            v = [s for s in v if s]
        return v or None

    def stop_list(self) -> list[str]:
        return list(self.stop or [])

    @model_validator(mode="after")
    def _fail_closed(self):
        bad = unsupported_params(self) + self._unsupported_extra()
        if bad:
            raise ValueError(f"unsupported parameter(s): {', '.join(bad)}. This server does not implement them; "
                             "omit them or send the default value")
        return self

    def _unsupported_extra(self) -> list[str]:
        return []


class ChatCompletionRequest(_SamplingFields):
    messages: list[ChatMessage]
    tools: list[Tool] | None = None
    tool_choice: str | dict | None = None
    max_completion_tokens: int | None = Field(default=None, ge=1)
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None          # accepted and ignored: "Amazon Ergo always reasons" (fixed effort)

    @field_validator("messages")
    @classmethod
    def _nonempty(cls, v):
        if not v:
            raise ValueError("messages must not be empty")
        return v

    def _unsupported_extra(self) -> list[str]:
        """tool_choice: "auto" (or absent) is what the server does; "none" is honoured only without tools (it is not
        enforced on the model); "required" or a named function would need constrained decoding."""
        tc = self.tool_choice
        if tc is None or tc == "auto" or (tc == "none" and not self.tools):
            return []
        return [f"tool_choice={tc!r}"[:120]]

    def enable_thinking(self) -> bool:
        """vLLM ``resolve_thinking``: ``thinking`` or ``enable_thinking`` in chat_template_kwargs, default True."""
        kw = self.chat_template_kwargs or {}
        v = kw.get("thinking")
        if v is None:
            v = kw.get("enable_thinking")
        return True if v is None else bool(v)

    def budget(self) -> int | None:
        return self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens


class CompletionRequest(_SamplingFields):
    prompt: str | list[int]
    max_tokens: int | None = Field(default=16, ge=1)   # OpenAI legacy default
    echo: bool = False
    parse_special: bool = False                  # extension: control strings in a text prompt become control ids
    # extension (L5 v2 oracle judge, notes/serve-smoke-handover.md): default False = the response is unchanged; True
    # adds `prompt_token_ids` (the ids the engine was fed) and `token_ids` (EVERY id the engine emitted, stop id
    # included, before the server's stop / stop_token_ids post-filter) to the choice of the buffered response and of
    # the final (finish_reason) stream chunk
    return_token_ids: bool = False

    def budget(self) -> int | None:
        return self.max_tokens


# ---------------------------------------------------------------------------------------------------------------
# response builders
# ---------------------------------------------------------------------------------------------------------------
def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def now() -> int:
    return int(time.time())


def usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}


def chat_response(rid: str, created: int, model: str, *, content: str, reasoning: str, tool_calls: list,
                  finish_reason: str, prompt_tokens: int, completion_tokens: int) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content if (content or not tool_calls) else None,
                               "reasoning_content": reasoning or None}
    if tool_calls:
        message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in tool_calls]
    return {"id": rid, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish_reason}],
            "usage": usage(prompt_tokens, completion_tokens)}


def chat_chunk(rid: str, created: int, model: str, delta: dict, finish_reason: str | None = None,
               usage_: dict | None = None, *, choices: bool = True) -> dict:
    out = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}]
           if choices else []}
    if usage_ is not None:
        out["usage"] = usage_
    return out


def completion_response(rid: str, created: int, model: str, *, text: str, reasoning: str, tool_calls: list,
                        finish_reason: str, prompt_tokens: int, completion_tokens: int,
                        token_ids: dict | None = None) -> dict:
    choice: dict[str, Any] = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}
    if token_ids is not None:                    # CompletionRequest.return_token_ids (extension)
        choice.update(token_ids)
    if reasoning:
        choice["reasoning_content"] = reasoning
    if tool_calls:
        choice["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in tool_calls]
    return {"id": rid, "object": "text_completion", "created": created, "model": model, "choices": [choice],
            "usage": usage(prompt_tokens, completion_tokens)}


def completion_chunk(rid: str, created: int, model: str, text: str, finish_reason: str | None = None,
                     reasoning: str = "", usage_: dict | None = None, *, choices: bool = True,
                     token_ids: dict | None = None) -> dict:
    choice: dict[str, Any] = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}
    if reasoning:
        choice["reasoning_content"] = reasoning
    if token_ids is not None:                    # CompletionRequest.return_token_ids (extension)
        choice.update(token_ids)
    out = {"id": rid, "object": "text_completion", "created": created, "model": model,
           "choices": [choice] if choices else []}
    if usage_ is not None:
        out["usage"] = usage_
    return out


def models_response(model_id: str, created: int, info: dict | None = None) -> dict:
    card = {"id": model_id, "object": "model", "created": created, "owned_by": "ergo-tpu"}
    if info and info.get("max_seq"):
        card["max_model_len"] = int(info["max_seq"])
    return {"object": "list", "data": [card]}
