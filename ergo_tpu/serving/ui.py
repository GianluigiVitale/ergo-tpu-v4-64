"""Minimal browser chat page served at ``/`` by ``openai_server`` (group G).

Self-contained HTML + JS (no external assets): keeps the conversation client-side, streams
``/v1/chat/completions`` over SSE, shows ``reasoning_content`` in a collapsible block, and sends the bearer key from
a password field (kept in localStorage). Embedded as a string so it ships with the package without package-data
configuration.
"""
from __future__ import annotations

CHAT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ergo-tpu chat</title>
<style>
  :root { color-scheme: light dark; --bg:#fafafa; --fg:#1d1d1f; --muted:#6e6e73; --card:#fff; --line:#d2d2d7;
          --accent:#0a66c2; }
  @media (prefers-color-scheme: dark) { :root { --bg:#161617; --fg:#f5f5f7; --muted:#a1a1a6; --card:#232325;
          --line:#3a3a3c; --accent:#4da3ff; } }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--fg);
         display:flex; flex-direction:column; height:100vh; }
  header { display:flex; gap:12px; align-items:center; flex-wrap:wrap; padding:10px 16px;
           border-bottom:1px solid var(--line); }
  header h1 { font-size:16px; margin:0 8px 0 0; }
  header label { color:var(--muted); font-size:13px; display:flex; gap:4px; align-items:center; }
  header input[type=number] { width:80px; }
  #log { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:12px; }
  .msg { max-width:860px; width:100%; margin:0 auto; background:var(--card); border:1px solid var(--line);
         border-radius:10px; padding:10px 14px; white-space:pre-wrap; word-wrap:break-word; }
  .msg.user { border-left:3px solid var(--accent); }
  .role { font-size:12px; color:var(--muted); margin-bottom:4px; }
  details { color:var(--muted); font-size:13px; margin-bottom:6px; }
  .tool { font-family:ui-monospace, monospace; font-size:13px; color:var(--muted); }
  .err { color:#d70015; }
  form { display:flex; gap:8px; padding:12px 16px; border-top:1px solid var(--line); max-width:892px; width:100%;
         margin:0 auto; }
  textarea { flex:1; resize:vertical; min-height:56px; font:inherit; padding:8px; border-radius:8px;
             border:1px solid var(--line); background:var(--card); color:var(--fg); }
  button { font:inherit; padding:8px 16px; border-radius:8px; border:0; background:var(--accent); color:#fff;
           cursor:pointer; }
  button.secondary { background:transparent; color:var(--fg); border:1px solid var(--line); }
</style>
</head>
<body>
<header>
  <h1>__MODEL_ID__</h1>
  <label>API key <input id="key" type="password" size="14" autocomplete="off"></label>
  <label><input id="think" type="checkbox" checked> thinking</label>
  <label>temperature <input id="temp" type="number" step="0.1" min="0" max="2" value="1.0"></label>
  <label>max tokens <input id="maxtok" type="number" min="1" value="2048"></label>
  <label>system <input id="system" type="text" size="24" placeholder="(default system prompt)"></label>
  <button id="reset" class="secondary" type="button">New chat</button>
</header>
<div id="log"></div>
<form id="form">
  <textarea id="input" placeholder="Message (Enter to send, Shift+Enter for a new line)"></textarea>
  <button id="send" type="submit">Send</button>
</form>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const MODEL = "__MODEL_ID__";
let history = [];
let controller = null;
$("key").value = localStorage.getItem("ergo-key") || "";
$("key").addEventListener("change", () => localStorage.setItem("ergo-key", $("key").value));
$("reset").addEventListener("click", () => { if (controller) controller.abort(); history = []; $("log").innerHTML = ""; });

function bubble(role) {
  const el = document.createElement("div");
  el.className = "msg " + role;
  const r = document.createElement("div"); r.className = "role"; r.textContent = role; el.appendChild(r);
  $("log").appendChild(el);
  return el;
}
function addText(el, text) { const d = document.createElement("div"); d.textContent = text; el.appendChild(d); return d; }

async function send(text) {
  history.push({ role: "user", content: text });
  addText(bubble("user"), text);
  const el = bubble("assistant");
  const details = document.createElement("details");
  const summary = document.createElement("summary"); summary.textContent = "reasoning";
  const reasoningEl = document.createElement("div");
  details.appendChild(summary); details.appendChild(reasoningEl);
  const contentEl = document.createElement("div");
  el.appendChild(details); el.appendChild(contentEl);
  let reasoning = "", content = "", calls = [];
  const messages = [];
  if ($("system").value.trim()) messages.push({ role: "system", content: $("system").value });
  const body = { model: MODEL, stream: true, messages: messages.concat(history),
                 temperature: parseFloat($("temp").value), max_tokens: parseInt($("maxtok").value, 10),
                 chat_template_kwargs: { enable_thinking: $("think").checked },
                 stream_options: { include_usage: true } };
  const headers = { "Content-Type": "application/json" };
  if ($("key").value) headers["Authorization"] = "Bearer " + $("key").value;
  controller = new AbortController();
  $("send").textContent = "Stop";
  try {
    const resp = await fetch("/v1/chat/completions", { method: "POST", headers, body: JSON.stringify(body),
                                                      signal: controller.signal });
    if (!resp.ok) { const t = await resp.text(); addText(el, "HTTP " + resp.status + ": " + t).className = "err";
                    history.pop(); return; }
    const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        const obj = JSON.parse(data);
        if (obj.error) { addText(el, obj.error.message).className = "err"; continue; }
        if (obj.usage && !(obj.choices || []).length) {
          addText(el, obj.usage.prompt_tokens + " prompt + " + obj.usage.completion_tokens + " completion tokens")
            .className = "role";
          continue;
        }
        const ch = (obj.choices || [])[0]; if (!ch) continue;
        const d = ch.delta || {};
        if (d.reasoning_content) { reasoning += d.reasoning_content; reasoningEl.textContent = reasoning; }
        if (d.content) { content += d.content; contentEl.textContent = content; }
        for (const c of d.tool_calls || []) {
          calls.push({ id: c.id, type: "function", function: c.function });
          addText(el, "tool call: " + c.function.name + " " + c.function.arguments).className = "tool";
        }
        if (ch.finish_reason && ch.finish_reason !== "stop") {
          addText(el, "[finish: " + ch.finish_reason + "]").className = "role";
        }
        $("log").scrollTop = $("log").scrollHeight;
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") addText(el, String(e)).className = "err";
  } finally {
    controller = null; $("send").textContent = "Send";
  }
  if (!reasoning) details.remove();
  const msg = { role: "assistant", content: content, reasoning_content: reasoning };
  if (calls.length) msg.tool_calls = calls;
  history.push(msg);
}

$("form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  if (controller) { controller.abort(); return; }
  const text = $("input").value; if (!text.trim()) return;
  $("input").value = ""; send(text);
});
$("input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); $("form").requestSubmit(); }
});
</script>
</body>
</html>
"""
