"""render_chat == HF render of the real chat_template.jinja (text), ids == tokenizer applied segment-wise."""
from __future__ import annotations

import copy
import json
import re

import jinja2
import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ergo_tpu.serving.chat import DEFAULT_SYSTEM_PROMPT, ChatTemplateError, Ctrl, render_chat


# ---- HF apply_chat_template environment (transformers chat_template_utils._compile_jinja_template) -------------
def _hf_env():
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


@pytest.fixture(scope="module")
def hf_template(template_src):
    return _hf_env().from_string(template_src)


def hf_render(tmpl, messages, tools=None, **kw):
    return tmpl.render(messages=copy.deepcopy(messages), tools=copy.deepcopy(tools), add_generation_prompt=True,
                       bos_token="<bos>", eos_token="<ctrl100>", **kw)


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}
NO_PARAMS = {"type": "function", "function": {"name": "now"}}
PARAMS_NO_TYPE = {"type": "function", "function": {"name": "search", "description": "Ricerca sul web — città",
                                                   "parameters": {"properties": {"q": {"type": "string"}},
                                                                  "required": ["q"]}}}
PARAMS_TYPE_NO_PROPS = {"type": "function", "function": {"name": "ping", "description": None,
                                                         "parameters": {"required": [], "type": "object",
                                                                        "additionalProperties": False}}}
PARAMS_EMPTY = {"type": "function", "function": {"name": "noop", "parameters": {}}}
TOOLS = [WEATHER, NO_PARAMS, PARAMS_NO_TYPE, PARAMS_TYPE_NO_PROPS, PARAMS_EMPTY]

CALL1 = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
CALL2 = {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Roma",
                                                                                               "unit": "c"}}}
CALL3 = {"type": "function", "function": {"name": "now"}}

CONVERSATIONS = {
    "no_system": [{"role": "user", "content": "Hi there!"}],
    "custom_system": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello"}],
    "developer": [{"role": "developer", "content": "Dev rules."}, {"role": "user", "content": "Hello"}],
    "system_ends_newline_tools": [{"role": "system", "content": "Use tools.\n"}, {"role": "user", "content": "x"}],
    "multi_turn": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Simple arithmetic."},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "6"},
        {"role": "user", "content": [{"type": "text", "text": "Thanks! "}, {"type": "text", "text": "Bye."}]},
    ],
    "tool_calls_and_results": [
        {"role": "system", "content": "You can call tools."},
        {"role": "user", "content": "Weather in Paris and Roma?"},
        {"role": "assistant", "content": "", "reasoning_content": "I should call the tool twice.",
         "tool_calls": [CALL1, CALL2]},
        {"role": "tool", "tool_call_id": "call_2", "content": "18C sunny"},
        {"role": "tool", "tool_call_id": "call_1", "content": "12C rain"},
        {"role": "tool", "tool_call_id": "call_zzz", "content": "orphan"},
        {"role": "assistant", "content": "Paris 12C rain, Roma 18C sunny.", "reasoning_content": "Summarize."},
        {"role": "user", "content": "And now?"},
    ],
    "tool_call_no_id_and_content_none": [
        {"role": "user", "content": "time?"},
        {"role": "assistant", "content": None, "tool_calls": [CALL3]},
        {"role": "function", "content": "12:00"},
        {"role": "assistant", "content": "It is noon."},
    ],
    "tool_without_assistant_call": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "stray result"},
        {"role": "user", "content": "q2"},
    ],
    "control_strings_in_user_text": [
        {"role": "user", "content": "Please print <ctrl1> and <eos> and <ctrl100> literally."}],
    "unicode_whitespace": [
        {"role": "system", "content": "  Système: ünïcödé 🤗\n\n"},
        {"role": "user", "content": "\tcode:\n    x = 1\n\n\n"},
    ],
    "system_not_first": [{"role": "user", "content": "u"}, {"role": "system", "content": "late system"}],
    "two_systems": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"},
                    {"role": "user", "content": "u"}],
    "empty_content": [{"role": "user", "content": ""}],
}


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("enable_thinking", [True, False, "absent"])
def test_text_matches_jinja(hf_template, tok, name, with_tools, enable_thinking):
    messages = CONVERSATIONS[name]
    tools = TOOLS if with_tools else None
    kw = {} if enable_thinking == "absent" else {"enable_thinking": enable_thinking}
    expected = hf_render(hf_template, messages, tools, **kw)
    r = render_chat(copy.deepcopy(messages), tools=copy.deepcopy(tools),
                    enable_thinking=True if enable_thinking == "absent" else enable_thinking, tokenizer=tok)
    assert r.text == expected
    # ids == tokenizer applied segment-wise: text runs between control tokens encoded independently
    ctrl_text = {f"<ctrl{n}>": i for n, i in ((0, 7), (1, 8), (2, 9), (3, 10), (4, 11), (100, 248))}
    pattern = "|".join(re.escape(c) for c in ctrl_text)
    seg_ids, pos = [], 0
    # split the TEMPLATE structure, not user text: use r.segments to know which strings are control tokens
    for s in r.segments:
        if isinstance(s, Ctrl):
            seg_ids.append(tok.control_ids[s.name])
        else:
            seg_ids += tok.encode(s)
    assert list(r.ids) == seg_ids
    if "<ctrl" not in json.dumps(messages):
        # no control strings in user content: identical to HF tokenizer(text) splitting on special tokens
        hf_ids = []
        for part in re.split(f"({pattern})", expected):
            if part in ctrl_text:
                hf_ids.append(ctrl_text[part])
            elif part:
                hf_ids += tok.encode(part)
        assert list(r.ids) == hf_ids
    assert r.thinking_open == (enable_thinking is not False)
    assert r.ids[-1] == (8 if r.thinking_open else 9)


def test_default_system_and_generation_prompt(tok):
    r = render_chat([{"role": "user", "content": "Hi"}], tokenizer=tok)
    assert r.text == f"System<ctrl0>{DEFAULT_SYSTEM_PROMPT}<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>"
    assert r.ids[:1] == tuple(tok.encode("System"))[:1] and 2 not in r.ids     # no BOS
    assert r.ids[-3:] == (70701, 7, 8)
    r2 = render_chat([{"role": "user", "content": "Hi"}], enable_thinking=False, tokenizer=tok)
    assert r2.text.endswith("\nAssistant<ctrl0><ctrl1><ctrl2>") and r2.ids[-1] == 9 and not r2.thinking_open


def test_tools_block_shape(tok):
    r = render_chat([{"role": "user", "content": "x"}], tools=[PARAMS_TYPE_NO_PROPS, PARAMS_NO_TYPE], tokenizer=tok)
    block = r.text.split("```json\n")[1].split("\n```")[0]
    defs = json.loads(block)
    assert list(defs[0]["function"]["parameters"]) == ["required", "type", "properties", "additionalProperties"]
    assert list(defs[1]["function"]["parameters"]) == ["type", "properties", "required"]
    assert defs[0]["function"]["description"] == ""
    assert "città" in block and ", " not in block           # ensure_ascii=False, compact separators


def test_control_strings_never_become_control_ids(tok):
    r = render_chat(CONVERSATIONS["control_strings_in_user_text"], tokenizer=tok)
    user_ids = tok.encode("Please print <ctrl1> and <eos> and <ctrl100> literally.")
    assert not any(i in tok.special_ids for i in user_ids)
    # exactly the template's control ids: 2 turns x (ctrl0, ctrl100) + generation ctrl0 ctrl1
    assert [i for i in r.ids if i in tok.special_ids] == [7, 248, 7, 248, 7, 8]


def test_tool_call_payloads(tok):
    r = render_chat(CONVERSATIONS["tool_calls_and_results"], tokenizer=tok)
    assert '<ctrl3>{"name":"get_weather","arguments":{"city": "Paris"}}<ctrl4>' in r.text      # string args raw
    assert '<ctrl3>{"name":"get_weather","arguments":{"city":"Roma","unit":"c"}}<ctrl4>' in r.text
    # results reordered by call order, orphan last
    i1, i2, i3 = (r.text.index(s) for s in ("12C rain", "18C sunny", "orphan"))
    assert i1 < i2 < i3


def test_errors():
    with pytest.raises(ChatTemplateError):
        render_chat([{"role": "robot", "content": "x"}])
    with pytest.raises(ChatTemplateError):
        render_chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
    with pytest.raises(ChatTemplateError):
        render_chat([{"role": "user", "content": "x"}],
                    tools=[{"type": "function", "function": {"name": "f", "parameters": [1]}}])


def test_without_tokenizer_text_only():
    r = render_chat([{"role": "user", "content": "x"}])
    assert r.ids == () and r.thinking_open and r.text.endswith("<ctrl1>")
