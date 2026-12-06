"""Streaming reasoning / content / tool-call parser over token ids (group G).

Output grammar (tokenizer_config ``response_template``): ``[<ctrl1>] reasoning <ctrl2> content (<ctrl3>{json}<ctrl4>
content)* (<ctrl100> | <eos>)``. When the prompt ends in ``<ctrl1>`` (thinking open) generation starts inside the
reasoning block; otherwise it starts in content (``enable_thinking=False`` prompts end in ``<ctrl2>``; raw completion
prompts usually end elsewhere). Text between control ids is detokenized incrementally (UTF-8 safe).

Tool calls: the JSON between ``<ctrl3>`` and ``<ctrl4>`` is buffered (possibly split over many tokens) and parsed at
``<ctrl4>``; ``{"name": str, "arguments": obj}`` becomes an OpenAI tool call (``arguments`` re-serialized as a JSON
string). Malformed JSON, or a call left open at the end, is returned as content (verbatim, with the control markers)
and a warning is recorded.
"""
from __future__ import annotations

import json
import uuid
from typing import Iterable

from ergo_tpu.serving.tokenizer import DetokenizeStream

REASONING, CONTENT, TOOL, DONE = "reasoning", "content", "tool", "done"


def _empty() -> dict:
    return {"reasoning": "", "content": "", "tool_calls": []}


def _tool_call_from_json(text: str, index: int) -> dict | None:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
        return None
    arguments = obj.get("arguments", {})
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):           # tolerate a pre-serialized arguments string
        args_text = arguments
    else:
        args_text = json.dumps(arguments, ensure_ascii=False)
    return {"index": index, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": obj["name"], "arguments": args_text}}


class OutputParser:
    """Feed generated token ids incrementally; every call returns a delta
    ``{"reasoning": str, "content": str, "tool_calls": [ ... ]}``.

    ``thinking_open`` must be ``prompt_ids[-1] == ctrl1`` (same rule as the engine). ``tokenizer`` is an
    ``ErgoTokenizer`` (needed to detokenize; keyword for compatibility with the documented one-argument form).
    """

    def __init__(self, thinking_open: bool, tokenizer=None) -> None:
        if tokenizer is None:
            raise TypeError("OutputParser needs the ErgoTokenizer (OutputParser(thinking_open, tokenizer))")
        self._tok = tokenizer
        c = tokenizer.control_ids
        self._c1, self._c2, self._c3, self._c4 = c["ctrl1"], c["ctrl2"], c["ctrl3"], c["ctrl4"]
        self._stops = {c["ctrl100"], c["eos"]}
        self.state = REASONING if thinking_open else CONTENT
        self._stream = DetokenizeStream(tokenizer)
        self._tool_ids: list[int] = []
        self.n_tool_calls = 0
        self.stop_token: int | None = None      # the id that ended the output, if any
        self.warnings: list[str] = []
        # full accumulations (for buffered responses)
        self.reasoning = ""
        self.content = ""
        self.tool_calls: list[dict] = []

    @property
    def finished(self) -> bool:
        return self.state == DONE

    # ---- internals ----------------------------------------------------------------------------------------------
    def _route(self, delta: dict, text: str) -> None:
        if not text:
            return
        key = "reasoning" if self.state == REASONING else "content"
        delta[key] += text

    def _flush_text(self, delta: dict) -> None:
        self._route(delta, self._stream.flush())
        self._stream = DetokenizeStream(self._tok)

    def _close_tool(self, delta: dict, closed: bool) -> None:
        text = self._tok.decode(self._tool_ids)
        self._tool_ids = []
        call = _tool_call_from_json(text, self.n_tool_calls) if closed else None
        if call is not None:
            self.n_tool_calls += 1
            delta["tool_calls"].append(call)
        else:
            why = "malformed tool-call JSON" if closed else "unterminated tool call"
            self.warnings.append(f"{why}: {text[:200]!r}")
            delta["content"] += "<ctrl3>" + text + ("<ctrl4>" if closed else "")

    def _accumulate(self, delta: dict) -> dict:
        self.reasoning += delta["reasoning"]
        self.content += delta["content"]
        self.tool_calls += delta["tool_calls"]
        return delta

    # ---- API ----------------------------------------------------------------------------------------------------
    def feed(self, ids: Iterable[int]) -> dict:
        """-> delta {"reasoning": str, "content": str, "tool_calls": list}."""
        delta = _empty()
        for t in ids:
            t = int(t)
            if self.state == DONE:
                break
            if self.state == TOOL:
                if t == self._c4:
                    self._close_tool(delta, closed=True)
                    self.state = CONTENT
                elif t in self._stops:
                    self._close_tool(delta, closed=False)
                    self.stop_token = t
                    self.state = DONE
                else:
                    self._tool_ids.append(t)
                continue
            if t in self._stops:
                self._flush_text(delta)
                self.stop_token = t
                self.state = DONE
            elif t == self._c1 and self.state == CONTENT:
                self._flush_text(delta)
                self.state = REASONING
            elif t == self._c2 and self.state == REASONING:
                self._flush_text(delta)
                self.state = CONTENT
            elif t == self._c3:
                self._flush_text(delta)
                self.state = TOOL
            elif self._tok.is_special(t):
                if t in (self._c1, self._c2):
                    continue        # redundant open/close marker: nothing to show
                self._flush_text(delta)
                self.warnings.append(f"unexpected special id {t} ({self._tok.id_to_piece(t)}) dropped")
            else:
                self._route(delta, self._stream.push([t]))
        return self._accumulate(delta)

    def finish(self) -> dict:
        """End of generation (length / cancel / stop): release buffered text and any unterminated tool call."""
        delta = _empty()
        if self.state == TOOL:
            self._close_tool(delta, closed=False)
            self.state = CONTENT
        if self.state != DONE:
            self._flush_text(delta)
            self.state = DONE
        return self._accumulate(delta)
