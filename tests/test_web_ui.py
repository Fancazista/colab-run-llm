"""Tests for zero-dependency browser chat UI (reasoning streaming and vision uploads)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from colab_llm.web_ui import render_chat_html

_INLINE_SCRIPT_RE = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.S | re.I)
_CONFIG_SCRIPT_RE = re.compile(
    r'<script\s+id="app-config"\s+type="application/json">(.*?)</script>', re.S
)


def _extract_js_scripts(html_text: str) -> list[str]:
    scripts: list[str] = []
    for match in _INLINE_SCRIPT_RE.finditer(html_text):
        attrs = match.group("attrs")
        if "application/json" in attrs:
            continue
        scripts.append(match.group("body"))
    return scripts


def _require_node() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    return node


def _run_chat_js_harness(
    html_text: str,
    harness_js: str,
    tmp_path: Path,
) -> dict:
    node = _require_node()
    scripts = _extract_js_scripts(html_text)
    assert len(scripts) == 2
    config_match = _CONFIG_SCRIPT_RE.search(html_text)
    assert config_match is not None
    app_config_json = config_match.group(1)

    driver = f"""
const APP_CONFIG_JSON = {json.dumps(app_config_json)};
const APP_SCRIPT_SRC = {json.dumps(scripts[1])};
{harness_js}
"""
    script_path = tmp_path / "harness.mjs"
    script_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run(
        [node, str(script_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


_DOM_MOCK_JS = r"""
class ClassList {
  constructor(initial = []) { this._set = new Set(initial); }
  add(...names) { names.forEach((n) => this._set.add(n)); }
  remove(...names) { names.forEach((n) => this._set.delete(n)); }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) { this._set.delete(name); return false; }
      this._set.add(name); return true;
    }
    if (force) this._set.add(name); else this._set.delete(name);
    return Boolean(force);
  }
  contains(name) { return this._set.has(name); }
}

class FakeElement {
  constructor(tagName = "div", id = "", classes = []) {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.classList = new ClassList(classes);
    this._className = classes.join(" ");
    this.attrs = {};
    this.children = [];
    this.listeners = {};
    this._textContent = "";
    this.value = "";
    this.disabled = false;
    this.open = false;
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.files = [];
    this.src = "";
    this.alt = "";
    this.type = "";
    this.parentElement = null;
    this.isConnected = true;
  }
  get className() { return this._className; }
  set className(val) {
    this._className = String(val || "");
    this.classList = new ClassList(this._className.split(/\s+/).filter(Boolean));
  }
  get textContent() { return this._textContent; }
  set textContent(val) {
    this._textContent = String(val ?? "");
    this.children = [];
  }
  set innerHTML(_val) {
    throw new Error("innerHTML must never be used");
  }
  get innerHTML() {
    throw new Error("innerHTML must never be read");
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  appendChild(child) {
    child.parentElement = this;
    child.isConnected = true;
    this.children.push(child);
    return child;
  }
  remove() {
    this.isConnected = false;
    if (this.parentElement) {
      this.parentElement.children = this.parentElement.children.filter((c) => c !== this);
      this.parentElement = null;
    }
  }
  focus() {}
  click() {
    this.dispatchEvent({ type: "click", preventDefault() {} });
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  async dispatchEvent(evt) {
    evt.preventDefault = evt.preventDefault || (() => {});
    const fns = this.listeners[evt.type] || [];
    for (const fn of fns) {
      await fn(evt);
    }
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  querySelectorAll(selector) {
    const out = [];
    const cls = selector.startsWith(".") ? selector.slice(1) : null;
    const tag = !cls ? selector.toUpperCase() : null;
    const walk = (el) => {
      for (const ch of el.children) {
        if ((cls && ch.classList.contains(cls)) || (tag && ch.tagName === tag)) {
          out.push(ch);
        }
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
}

function createFakeDoc(configJson) {
  const byId = new Map();
  const make = (tag, id, classes = []) => {
    const el = new FakeElement(tag, id, classes);
    if (id) byId.set(id, el);
    return el;
  };
  const cfgEl = make("script", "app-config");
  cfgEl.textContent = configJson;
  make("section", "gate");
  make("nav", "chat-nav", ["hidden"]);
  const messages = make("main", "messages", ["hidden"]);
  const empty = make("div", "empty");
  messages.appendChild(empty);
  make("section", "composer-area", ["hidden"]);
  make("form", "login-form");
  make("input", "api-key-input");
  make("div", "gate-error");
  make("form", "chat-form");
  make("textarea", "prompt-input");
  make("button", "send-btn");
  make("button", "stop-btn", ["hidden"]);
  make("button", "clear-btn");
  make("button", "logout-btn");
  make("button", "attach-btn", ["hidden"]);
  make("input", "image-input", ["hidden"]);
  make("div", "attachment-strip", ["hidden"]);
  make("div", "status");

  const doc = {
    documentElement: make("html"),
    getElementById(id) { return byId.get(id) || null; },
    createElement(tag) { return new FakeElement(tag); },
    querySelectorAll(sel) {
      if (sel === ".theme-btn" || sel === ".prompt-btn") return [];
      return messages.querySelectorAll(sel);
    },
  };
  return { doc, byId };
}

function makeSseResponse(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return {
    ok: true,
    status: 200,
    statusText: "OK",
    body: {
      getReader() {
        return {
          async read() {
            if (idx >= chunks.length) return { value: undefined, done: true };
            return { value: enc.encode(chunks[idx++]), done: false };
          },
        };
      },
    },
    async text() { return ""; },
  };
}

class FakeFileReader {
  readAsDataURL(file) {
    this.result = file._dataUrl;
    if (this.onload) this.onload({ target: this });
  }
}

const flush = () => new Promise((r) => setTimeout(r, 20));
"""


def test_chat_ui_js_syntax_and_safety(tmp_path: Path) -> None:
    node = _require_node()
    html_text = render_chat_html(model_id="demo/model", supports_vision=True).decode("utf-8")
    assert "innerHTML" not in html_text
    style_match = re.search(r"<style>(.*?)</style>", html_text, flags=re.S)
    assert style_match is not None
    css = style_match.group(1)
    assert css.count("{") == css.count("}")
    scripts = _extract_js_scripts(html_text)
    assert len(scripts) == 2
    for idx, src in enumerate(scripts):
        p = tmp_path / f"script_{idx}.js"
        p.write_text(src, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
        assert proc.returncode == 0, f"JS syntax error in script {idx}:\n{proc.stderr}"


def test_chat_ui_reasoning_then_content_stream(tmp_path: Path) -> None:
    html_text = render_chat_html(model_id="qwen4/test", supports_vision=False).decode("utf-8")
    harness = (
        _DOM_MOCK_JS
        + r"""
const { doc, byId } = createFakeDoc(APP_CONFIG_JSON);
const fetchCalls = [];
const statuses = [];
const origStatusDesc = Object.getOwnPropertyDescriptor(FakeElement.prototype, "textContent");
Object.defineProperty(byId.get("status"), "textContent", {
  get() { return this._textContent; },
  set(v) {
    const s = String(v ?? "");
    statuses.push(s);
    this._textContent = s;
  },
});

const step1 = makeSseResponse([
  'data: {"choices":[{"delta":{"reasoning_content":"<img src=x onerror=alert(1)> let me think"}}]}\n\n',
  'data: {"choices":[{"delta":{"content":"final "}}]}\n\n',
  'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n',
  'data: [DONE]\n\n',
]);
const step2 = makeSseResponse([
  'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
  'data: [DONE]\n\n',
]);
const responses = [step1, step2];

globalThis.document = doc;
globalThis.window = { location: { hash: "", pathname: "/", search: "" }, history: { replaceState() {} }, matchMedia: null };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.FileReader = FakeFileReader;
globalThis.fetch = async (url, opts) => {
  if (url === "/health") return { ok: true, status: 200 };
  fetchCalls.push({ url, body: JSON.parse(opts.body) });
  return responses.shift();
};

eval(APP_SCRIPT_SRC);
byId.get("api-key-input").value = "sk-test";
await byId.get("login-form").dispatchEvent({ type: "submit" });
byId.get("prompt-input").value = "question 1";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

const msgs = byId.get("messages").querySelectorAll(".msg");
const assistantRow = msgs[1];
const details = assistantRow.querySelector("details");
const summary = details.querySelector("summary");
const reasoningBody = details.querySelector(".thinking-body");
const body = assistantRow.querySelector(".msg-body");

byId.get("prompt-input").value = "follow up";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

console.log(JSON.stringify({
  attachHidden: byId.get("attach-btn").classList.contains("hidden"),
  statuses,
  detailsHidden: details.classList.contains("hidden"),
  detailsOpenAfterContent: details.open,
  summaryText: summary.textContent,
  reasoningText: reasoningBody.textContent,
  bodyText: body.textContent,
  secondRequestMessages: fetchCalls[1].body.messages,
}));
"""
    )
    res = _run_chat_js_harness(html_text, harness, tmp_path)
    assert res["attachHidden"] is True
    assert "thinking" in res["statuses"]
    assert "streaming" in res["statuses"]
    assert res["detailsHidden"] is False
    assert res["detailsOpenAfterContent"] is False
    assert "<img src=x onerror=alert(1)>" in res["reasoningText"]
    assert res["bodyText"] == "final answer"
    # Reasoning must NOT be copied into assistant history content
    assert res["secondRequestMessages"] == [
        {"role": "user", "content": "question 1"},
        {"role": "assistant", "content": "final answer"},
        {"role": "user", "content": "follow up"},
    ]


def test_chat_ui_reasoning_only_and_empty_responses(tmp_path: Path) -> None:
    html_text = render_chat_html(model_id="qwen4/test", supports_vision=False).decode("utf-8")
    harness = (
        _DOM_MOCK_JS
        + r"""
const { doc, byId } = createFakeDoc(APP_CONFIG_JSON);
const fetchCalls = [];
const responses = [
  makeSseResponse([
    'data: {"choices":[{"delta":{"reasoning_content":"partial thought..."}}]}\n\n',
    'data: [DONE]\n\n',
  ]),
  makeSseResponse([
    'data: [DONE]\n\n',
  ]),
  makeSseResponse([
    'data: {"choices":[{"delta":{"content":"recovered"}}]}\n\n',
    'data: [DONE]\n\n',
  ]),
];

globalThis.document = doc;
globalThis.window = { location: { hash: "", pathname: "/", search: "" }, history: { replaceState() {} }, matchMedia: null };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.FileReader = FakeFileReader;
globalThis.fetch = async (url, opts) => {
  if (url === "/health") return { ok: true, status: 200 };
  fetchCalls.push(JSON.parse(opts.body));
  return responses.shift();
};

eval(APP_SCRIPT_SRC);
byId.get("api-key-input").value = "sk-test";
await byId.get("login-form").dispatchEvent({ type: "submit" });

byId.get("prompt-input").value = "think only";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

byId.get("prompt-input").value = "truly empty";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

byId.get("prompt-input").value = "third";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

const msgs = byId.get("messages").querySelectorAll(".msg");
const r1Details = msgs[1].querySelector("details");
const r1Body = msgs[1].querySelector(".msg-body");
const r2Body = msgs[3].querySelector(".msg-body");

console.log(JSON.stringify({
  r1DetailsOpen: r1Details.open,
  r1Reasoning: r1Details.querySelector(".thinking-body").textContent,
  r1Summary: r1Details.querySelector("summary").textContent,
  r1Body: r1Body.textContent,
  r2Body: r2Body.textContent,
  thirdRequestMessages: fetchCalls[2].messages,
}));
"""
    )
    res = _run_chat_js_harness(html_text, harness, tmp_path)
    assert res["r1DetailsOpen"] is True
    assert res["r1Reasoning"] == "partial thought..."
    assert res["r1Body"] != "(empty response)"
    assert "thinking" in res["r1Body"].lower()
    assert res["r2Body"] == "(empty response)"
    # Neither empty nor reasoning-only turn corrupts history
    assert res["thirdRequestMessages"] == [{"role": "user", "content": "third"}]


def test_chat_ui_vision_attachment_validation_and_payload(tmp_path: Path) -> None:
    html_text = render_chat_html(model_id="vl/test", supports_vision=True).decode("utf-8")
    harness = (
        _DOM_MOCK_JS
        + r"""
const { doc, byId } = createFakeDoc(APP_CONFIG_JSON);
const fetchCalls = [];
const responses = [
  makeSseResponse(['data: {"choices":[{"delta":{"content":"saw it"}}]}\n\n', 'data: [DONE]\n\n']),
  makeSseResponse(['data: {"choices":[{"delta":{"content":"img only"}}]}\n\n', 'data: [DONE]\n\n']),
];

globalThis.document = doc;
globalThis.window = { location: { hash: "", pathname: "/", search: "" }, history: { replaceState() {} }, matchMedia: null };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.FileReader = FakeFileReader;
globalThis.fetch = async (url, opts) => {
  if (url === "/health") return { ok: true, status: 200 };
  fetchCalls.push(JSON.parse(opts.body));
  return responses.shift();
};

eval(APP_SCRIPT_SRC);
byId.get("api-key-input").value = "sk-test";
await byId.get("login-form").dispatchEvent({ type: "submit" });

const attachHidden = byId.get("attach-btn").classList.contains("hidden");
const input = byId.get("image-input");
const strip = byId.get("attachment-strip");

// Reject SVG
input.files = [{ name: "bad.svg", type: "image/svg+xml", size: 100, _dataUrl: "data:image/svg+xml;base64,AAAA" }];
await input.dispatchEvent({ type: "change" });
await flush();
const svgStatus = byId.get("status").textContent;
const countAfterSvg = strip.querySelectorAll(".attachment-chip").length;

// Reject spoofed MIME whose data URL is SVG
input.files = [{ name: "spoof.png", type: "image/png", size: 100, _dataUrl: "data:image/svg+xml;base64,AAAA" }];
await input.dispatchEvent({ type: "change" });
await flush();
const countAfterSpoof = strip.querySelectorAll(".attachment-chip").length;

// Reject oversized (>4 MiB)
input.files = [{ name: "huge.png", type: "image/png", size: 5 * 1024 * 1024, _dataUrl: "data:image/png;base64,AAAA" }];
await input.dispatchEvent({ type: "change" });
await flush();
const sizeStatus = byId.get("status").textContent;
const countAfterSize = strip.querySelectorAll(".attachment-chip").length;

// Accept valid PNG and remove it
input.files = [{ name: "one.png", type: "image/png", size: 1024, _dataUrl: "data:image/png;base64,T05F" }];
await input.dispatchEvent({ type: "change" });
await flush();
const countAfterAdd = strip.querySelectorAll(".attachment-chip").length;
strip.querySelector(".attachment-remove").click();
const countAfterRemove = strip.querySelectorAll(".attachment-chip").length;

// Add JPEG and send with text
input.files = [{ name: "cat.jpg", type: "image/jpeg", size: 2048, _dataUrl: "data:image/jpeg;base64,Q0FU" }];
await input.dispatchEvent({ type: "change" });
await flush();
byId.get("prompt-input").value = "what is this?";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();
const countAfterSend = strip.querySelectorAll(".attachment-chip").length;

// Image-only send
input.files = [{ name: "only.webp", type: "image/webp", size: 512, _dataUrl: "data:image/webp;base64,V0VC" }];
await input.dispatchEvent({ type: "change" });
await flush();
byId.get("prompt-input").value = "";
await byId.get("chat-form").dispatchEvent({ type: "submit" });
await flush();

// Lock clears staged images
input.files = [{ name: "secret.png", type: "image/png", size: 512, _dataUrl: "data:image/png;base64,U0VD" }];
await input.dispatchEvent({ type: "change" });
await flush();
byId.get("logout-btn").click();
const countAfterLock = strip.querySelectorAll(".attachment-chip").length;

console.log(JSON.stringify({
  attachHidden,
  svgStatus,
  countAfterSvg,
  countAfterSpoof,
  sizeStatus,
  countAfterSize,
  countAfterAdd,
  countAfterRemove,
  countAfterSend,
  countAfterLock,
  firstMsg: fetchCalls[0].messages[0],
  secondMsg: fetchCalls[1].messages[2],
}));
"""
    )
    res = _run_chat_js_harness(html_text, harness, tmp_path)
    assert res["attachHidden"] is False
    assert res["countAfterSvg"] == 0
    assert res["countAfterSpoof"] == 0
    assert res["svgStatus"] != ""
    assert res["countAfterSize"] == 0
    assert (
        "4" in res["sizeStatus"]
        or "mb" in res["sizeStatus"].lower()
        or "mib" in res["sizeStatus"].lower()
    )
    assert res["countAfterAdd"] == 1
    assert res["countAfterRemove"] == 0
    assert res["countAfterSend"] == 0
    assert res["countAfterLock"] == 0
    assert res["firstMsg"] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Q0FU"}},
        ],
    }
    assert res["secondMsg"] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/webp;base64,V0VC"}},
        ],
    }
