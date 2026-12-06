"""render_chat() reproducing fixtures/tokenizer/chat_template.jinja exactly, control ids inserted directly (group G).

The template is re-implemented in Python (no copied code) so that control tokens are emitted as ids and every text
segment is encoded with the sanitizing tokenizer: a user writing ``<ctrl1>`` gets ordinary pieces, never id 8.
``RenderedPrompt.text`` is byte-identical to the HF render of the jinja template (HF ``apply_chat_template``
semantics: ``tojson`` = ``json.dumps(ensure_ascii=False)``, jinja ``unique`` is case-insensitive), and ``ids`` equal
the HF tokenizer applied to that text segment-wise (text runs between control tokens encoded independently).
Tested against a jinja2 render of the real template in ``tests/serving/test_chat.py``.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

LABELS = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant",
          "tool": "CodeExecutor", "function": "CodeExecutor"}
DEFAULT_SYSTEM_PROMPT = ("You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
                         "Do not present yourself as a real human being; act as a helpful assistant.")
_TOOL_ROLES = ("tool", "function")


class ChatTemplateError(ValueError):
    """The conversation cannot be rendered (the jinja template would raise_exception or fail)."""


class _Missing:
    """Stand-in for jinja's Undefined: never equal to anything (not even None), falsy."""
    __slots__ = ()

    def __bool__(self) -> bool:
        return False

    def __eq__(self, other) -> bool:
        return isinstance(other, _Missing)

    def __hash__(self) -> int:
        return 0

    def __repr__(self) -> str:
        return "<missing>"


MISSING = _Missing()


@dataclasses.dataclass(frozen=True)
class Ctrl:
    name: str   # key of ErgoTokenizer.control_ids / config.CTRL


C0, C1, C2, C3, C4, C100 = (Ctrl(n) for n in ("ctrl0", "ctrl1", "ctrl2", "ctrl3", "ctrl4", "ctrl100"))
_CTRL_TEXT = {"ctrl0": "<ctrl0>", "ctrl1": "<ctrl1>", "ctrl2": "<ctrl2>", "ctrl3": "<ctrl3>", "ctrl4": "<ctrl4>",
              "ctrl100": "<ctrl100>"}


@dataclasses.dataclass(frozen=True)
class RenderedPrompt:
    ids: tuple[int, ...]
    text: str
    thinking_open: bool   # informational: ids[-1] == ctrl1 (the engine derives its state from the ids)
    segments: tuple = ()  # (str | Ctrl, ...) maximal text runs and control tokens, for debugging / tests


def _get(obj: Any, key: str) -> Any:
    """jinja attribute lookup on a mapping / object: missing -> MISSING."""
    if isinstance(obj, Mapping):
        return obj.get(key, MISSING) if key in obj else MISSING
    return getattr(obj, key, MISSING)


def _as_dict(m: Any) -> Any:
    if hasattr(m, "model_dump"):        # pydantic message models
        return m.model_dump(exclude_unset=True)
    return m


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is MISSING or content is None:
        return ""
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
        elif _get(part, "type") == "text":
            t = _get(part, "text")
            out.append("" if t is MISSING or t is None else str(t))
        else:
            raise ChatTemplateError(f"Ergo supports text content only, got {_get(part, 'type')}")
    return "".join(out)


def _tojson(x: Any, separators=None) -> str:
    try:
        return json.dumps(x, ensure_ascii=False, separators=separators, sort_keys=False)
    except TypeError as e:
        raise ChatTemplateError(f"value is not JSON serializable: {e}") from e


def tool_definitions_block(tools) -> str:
    """The ``tool_definitions`` macro: full schemas in client key order, missing root ``type``/``properties``
    added the way the template adds them."""
    defs = []
    for tool in tools:
        function = _get(tool, "function")
        if not isinstance(function, Mapping):
            raise ChatTemplateError("each tool needs a 'function' object")
        parameters = function.get("parameters")
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, Mapping):
            raise ChatTemplateError("Tool parameters must be a JSON object")
        schema: dict = {}
        if "type" not in parameters:
            schema = {"type": "object"}
            if "properties" not in parameters:
                schema = dict(schema, properties={})
        for key, value in parameters.items():
            schema = dict(schema, **{key: value})
            if key == "type" and "properties" not in parameters:
                schema = dict(schema, properties={})
        name = function.get("name", MISSING)
        if name is MISSING:
            raise ChatTemplateError("tool function needs a 'name'")
        defs.append({"type": "function", "function": {"name": name, "description": function.get("description") or "",
                                                      "parameters": schema}})
    return "\nThe tool definition is:\n\n```json\n" + _tojson(defs, separators=(",", ":")) + "\n```"


def _jinja_unique(values: list) -> list:
    """jinja2 ``unique`` filter (case_sensitive=False): first occurrence wins, strings compared lower-cased."""
    seen, out = set(), []
    for v in values:
        k = v.lower() if isinstance(v, str) else v
        try:
            hash(k)
        except TypeError as e:
            raise ChatTemplateError("tool call ids must be hashable") from e
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


class _Renderer:
    def __init__(self, tools) -> None:
        self.started = False
        self.tools = tools
        self.answered = False
        self.out: list = []           # str | Ctrl

    def emit(self, *xs) -> None:
        self.out.extend(xs)

    def turn(self, message) -> None:
        role = _get(message, "role")
        if not isinstance(role, str) or role not in LABELS:
            raise ChatTemplateError(f"Unsupported Ergo chat role: {role}")
        self.emit(("\n" if self.started else "") + LABELS[role], C0)
        self.started = True
        if role == "assistant":
            self.emit(C1, _text_of(_get(message, "reasoning_content")), C2, _text_of(_get(message, "content")))
            calls = _get(message, "tool_calls")
            for call in calls or []:
                function = _get(call, "function")
                if function is MISSING or function is None:
                    raise ChatTemplateError("tool call needs a 'function' object")
                name = _get(function, "name")
                if name is MISSING:
                    raise ChatTemplateError("tool call function needs a 'name'")
                arguments = _get(function, "arguments") or {}
                if isinstance(arguments, str):
                    body = '{"name":' + _tojson(name) + ',"arguments":' + arguments + "}"
                else:
                    body = _tojson({"name": name, "arguments": arguments}, separators=(",", ":"))
                self.emit(C3, body, C4)
        else:
            self.emit(_text_of(_get(message, "content")))
            if LABELS[role] == "System" and self.tools:
                self.emit(tool_definitions_block(self.tools))
                self.tools = None
        self.emit(C100)


def render_segments(messages, tools=None, *, enable_thinking: bool | None = True,
                    add_generation_prompt: bool = True) -> list:
    """The template as a flat list of ``str`` (maximal text runs) and ``Ctrl`` markers."""
    messages = [_as_dict(m) for m in messages]
    tools = [_as_dict(t) for t in tools] if tools else tools
    r = _Renderer(tools)
    if not any(_get(m, "role") in ("system", "developer") for m in messages):
        r.turn({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    for idx, message in enumerate(messages):
        role = _get(message, "role")
        if role in _TOOL_ROLES and r.answered:
            continue                   # already written right after the assistant turn it answers
        r.answered = False
        r.turn(message)
        calls = _get(message, "tool_calls")
        if role == "assistant" and calls:
            r.answered = True
            results = []
            for result in messages[idx + 1:]:
                if _get(result, "role") not in _TOOL_ROLES:
                    break
                results.append(result)
            call_ids = _jinja_unique([_get(c, "id") for c in calls if _get(c, "id") is not MISSING])
            for call_id in call_ids:
                for result in results:
                    if _get(result, "tool_call_id") == call_id:
                        r.turn(result)
            for result in results:
                if _get(result, "tool_call_id") not in call_ids:
                    r.turn(result)
    if add_generation_prompt:
        r.emit("\nAssistant", C0, C1)
        if enable_thinking is not None and not enable_thinking:
            r.emit(C2)
    # merge adjacent text pieces into maximal runs, drop empty ones
    segs: list = []
    for x in r.out:
        if isinstance(x, str):
            if not x:
                continue
            if segs and isinstance(segs[-1], str):
                segs[-1] += x
                continue
        segs.append(x)
    return segs


def segments_text(segs) -> str:
    return "".join(s if isinstance(s, str) else _CTRL_TEXT[s.name] for s in segs)


def render_chat(messages, tools=None, enable_thinking: bool = True, *, tokenizer=None,
                add_generation_prompt: bool = True) -> RenderedPrompt:
    """Render an OpenAI-style message list like ``chat_template.jinja`` (HF ``apply_chat_template`` with
    ``add_generation_prompt=True``). ``enable_thinking=False`` closes the reasoning block (appends ``<ctrl2>``).
    Without a tokenizer only ``text`` is produced (``ids`` empty)."""
    segs = render_segments(messages, tools, enable_thinking=enable_thinking,
                           add_generation_prompt=add_generation_prompt)
    text = segments_text(segs)
    if tokenizer is None:
        return RenderedPrompt(ids=(), text=text, thinking_open=text.endswith("<ctrl1>"), segments=tuple(segs))
    ctrl = tokenizer.control_ids
    ids: list[int] = []
    for s in segs:
        if isinstance(s, str):
            ids += tokenizer.encode(s)
        else:
            ids.append(ctrl[s.name])
    return RenderedPrompt(ids=tuple(ids), text=text, thinking_open=bool(ids) and ids[-1] == ctrl["ctrl1"],
                          segments=tuple(segs))
