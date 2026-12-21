"""Zero-dependency single-file browser chat UI served by KeepaliveProxyServer."""

from __future__ import annotations

import html
import json

from colab_llm.meta import AUTHOR_NAME, AUTHOR_URL, REPO_URL


def render_chat_html(
    *,
    model_id: str,
    title: str = "colab-run-llm",
    supports_vision: bool = False,
    default_system_prompt: str = "",
) -> bytes:
    """Return a self-contained UTF-8 HTML page for temporary authenticated chat.

    Contains zero secrets and loads zero external resources. All requests stream
    to same-origin ``POST /v1/chat/completions`` with ``Authorization: Bearer``.
    """
    safe_title = html.escape(title, quote=True)
    safe_model = html.escape(model_id, quote=True)
    config_json = json.dumps(
        {
            "model": model_id,
            "supportsVision": supports_vision,
            "defaultSystemPrompt": default_system_prompt,
        }
    ).replace("</", "<\\/")

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>{safe_title}</title>
<script>
(() => {{
  let pref = "system";
  try {{
    const saved = localStorage.getItem("theme");
    if (saved === "light" || saved === "dark" || saved === "system") pref = saved;
  }} catch (_) {{}}
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const dark = pref === "dark" || (pref === "system" && prefersDark);
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.setAttribute("data-theme-preference", pref);
}})();
</script>
<style>
:root {{
  color-scheme: light;
  --bg: #ffffff;
  --surface: #f5f5f5;
  --border: #e5e5e5;
  --primary: #000000;
  --on-primary: #ffffff;
  --heading: #171717;
  --prose: #333333;
  --muted: #666666;
  --error: #dc2626;
  --font-sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
:root.dark {{
  color-scheme: dark;
  --bg: #000000;
  --surface: #1a1a1a;
  --border: #1f1f1f;
  --primary: #ffffff;
  --on-primary: #000000;
  --heading: #ededed;
  --prose: #a1a1a1;
  --muted: #888888;
  --error: #f87171;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  height: 100%;
  background: var(--bg);
  color: var(--prose);
  font: 400 15px/1.6 var(--font-sans);
}}
body {{
  transition: background-color 300ms ease-out, color 300ms ease-out;
}}
.hidden {{ display: none !important; }}
:focus-visible {{
  outline: 2px solid var(--primary);
  outline-offset: 2px;
}}
@keyframes cursor-blink {{
  0%, 50% {{ opacity: 1; }}
  51%, 100% {{ opacity: 0; }}
}}
.cursor {{
  display: inline-block;
  margin-left: 2px;
  color: var(--primary);
  animation: cursor-blink 1s infinite;
}}
.shell {{
  min-height: 100%;
  height: 100%;
  max-width: 680px;
  margin-inline: auto;
  padding: 24px 20px 20px;
  display: flex;
  flex-direction: column;
}}
@media (min-width: 640px) {{
  .shell {{ padding: 48px 0 24px; }}
}}
.identity {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
}}
.identity-left {{ min-width: 0; }}
h1 {{
  margin: 0;
  font: 700 16px/1.5 var(--font-mono);
  letter-spacing: -0.01em;
  color: var(--primary);
}}
.model-meta {{
  margin: 2px 0 0;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
.nav-actions {{
  display: flex;
  gap: 14px;
  flex-shrink: 0;
}}
.text-btn {{
  background: none;
  border: none;
  padding: 0;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
  cursor: pointer;
  transition: color 150ms ease-out;
}}
.text-btn:hover {{ color: var(--primary); }}
.gate {{
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  max-width: 65ch;
  padding: 32px 0;
}}
h2 {{
  margin: 0 0 8px;
  font: 600 14px/1.43 var(--font-mono);
  color: var(--heading);
}}
.lead {{
  margin: 0 0 24px;
  color: var(--prose);
  max-width: 65ch;
}}
label {{
  display: block;
  margin-bottom: 8px;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
}}
input[type="password"], textarea {{
  width: 100%;
  padding: 10px 12px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--heading);
  font: 400 13px/1.5 var(--font-mono);
}}
textarea {{
  font: 400 15px/1.6 var(--font-sans);
  resize: none;
  min-height: 44px;
  max-height: 180px;
}}
.btn-primary {{
  margin-top: 12px;
  padding: 8px 14px;
  border: 1px solid var(--primary);
  border-radius: 6px;
  background: var(--primary);
  color: var(--on-primary);
  font: 500 13px/1.5 var(--font-mono);
  cursor: pointer;
  transition: color 150ms ease-out, background-color 150ms ease-out;
}}
.btn-primary:disabled {{ opacity: 0.45; cursor: not-allowed; }}
.btn-secondary {{
  padding: 8px 14px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--heading);
  font: 400 13px/1.5 var(--font-mono);
  cursor: pointer;
  transition: color 150ms ease-out;
}}
.btn-secondary:hover {{ color: var(--primary); }}
.error {{
  margin-top: 10px;
  min-height: 20px;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--error);
}}
main {{
  flex: 1;
  overflow-y: auto;
  padding: 24px 0;
  display: flex;
  flex-direction: column;
  gap: 20px;
}}
.empty {{
  padding: 16px 0;
  max-width: 65ch;
}}
.dash-list {{
  list-style: none;
  margin: 16px 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.dash-item {{
  display: flex;
  align-items: baseline;
  gap: 8px;
}}
.dash-marker {{
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
  user-select: none;
}}
.prompt-btn {{
  background: none;
  border: none;
  padding: 0;
  text-align: left;
  font: 500 15px/1.6 var(--font-sans);
  color: var(--heading);
  text-decoration: underline;
  text-decoration-color: var(--muted);
  text-underline-offset: 3px;
  cursor: pointer;
  transition: color 150ms ease-out;
}}
.prompt-btn:hover {{ color: var(--primary); }}
.msg {{
  display: grid;
  grid-template-columns: 1fr;
  gap: 4px;
}}
@media (min-width: 640px) {{
  .msg {{
    grid-template-columns: 120px 1fr;
    gap: 24px;
  }}
}}
.msg-role {{
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}}
.msg-body {{
  max-width: 65ch;
  white-space: pre-wrap;
  word-wrap: break-word;
  font: 400 15px/1.6 var(--font-sans);
}}
.msg.user .msg-body {{ color: var(--heading); font-weight: 500; }}
.msg.assistant .msg-body {{ color: var(--prose); }}
.composer-area {{
  border-top: 1px solid var(--border);
  padding-top: 16px;
}}
.composer {{
  display: flex;
  gap: 8px;
  align-items: flex-end;
}}
.composer .btn-primary {{ margin-top: 0; flex-shrink: 0; }}
.composer .btn-secondary {{ flex-shrink: 0; }}
.status {{
  margin-top: 8px;
  min-height: 20px;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
}}
footer {{
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  font: 400 13px/1.5 var(--font-mono);
  color: var(--muted);
}}
.footer-meta {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}}
.footer-link {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--muted);
  text-decoration: underline;
  text-decoration-color: var(--border);
  text-underline-offset: 3px;
  transition: color 150ms ease-out;
}}
.footer-link:hover {{ color: var(--primary); }}
.theme-switcher {{
  display: flex;
  gap: 4px;
  align-items: center;
}}
.theme-btn {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 6px;
  border: none;
  border-radius: 4px;
  background: transparent;
  color: var(--muted);
  opacity: 0.6;
  cursor: pointer;
  transition: color 150ms ease-out, background-color 150ms ease-out, opacity 150ms ease-out;
}}
.theme-btn:hover {{
  color: var(--primary);
  opacity: 1;
}}
.theme-btn[aria-pressed="true"] {{
  background: var(--surface);
  color: var(--primary);
  opacity: 1;
}}
@media (prefers-reduced-motion: reduce) {{
  body, .text-btn, .btn-primary, .btn-secondary, .prompt-btn, .theme-btn {{
    transition: none;
  }}
  .cursor {{ animation: none; }}
}}
</style>
</head>
<body>
<div class="shell">
  <header class="identity">
    <div class="identity-left">
      <h1>{safe_title}<span class="cursor" aria-hidden="true">&#9608;</span></h1>
      <p class="model-meta">{safe_model} &middot; temporary session</p>
    </div>
    <nav id="chat-nav" class="nav-actions hidden" aria-label="session actions">
      <button id="clear-btn" class="text-btn" type="button">clear</button>
      <button id="logout-btn" class="text-btn" type="button">lock</button>
    </nav>
  </header>

  <section id="gate" class="gate">
    <h2>authenticate</h2>
    <p class="lead">Enter the session API key printed in Colab Cell 4. Messages stay only in this browser tab and are cleared on close or lock.</p>
    <form id="login-form">
      <label for="api-key-input">session api key</label>
      <input id="api-key-input" type="password" autocomplete="off" placeholder="paste key from cell 4" required>
      <button class="btn-primary" type="submit">open chat</button>
      <div id="gate-error" class="error" role="alert"></div>
    </form>
  </section>

  <main id="messages" class="hidden">
    <div id="empty" class="empty">
      <h2>start</h2>
      <p class="lead">First reply may take around 1 minute while the Colab GPU warms up. Keep the Colab tab open.</p>
      <ul class="dash-list">
        <li class="dash-item"><span class="dash-marker">-</span><button type="button" class="prompt-btn" data-prompt="Explain how cloud tunnels work in 3 short sentences.">Explain how cloud tunnels work in 3 short sentences</button></li>
        <li class="dash-item"><span class="dash-marker">-</span><button type="button" class="prompt-btn" data-prompt="Write a concise Python function to reverse a string.">Write a concise Python function to reverse a string</button></li>
        <li class="dash-item"><span class="dash-marker">-</span><button type="button" class="prompt-btn" data-prompt="Reply with 'ready' and one short tip for staying organized.">Check that the model replies</button></li>
      </ul>
    </div>
  </main>

  <section id="composer-area" class="composer-area hidden">
    <form id="chat-form" class="composer">
      <textarea id="prompt-input" rows="1" placeholder="Write a message. Enter sends, Shift+Enter adds a newline."></textarea>
      <button id="send-btn" class="btn-primary" type="submit">send</button>
      <button id="stop-btn" class="btn-secondary hidden" type="button">stop</button>
    </form>
    <div id="status" class="status"></div>
  </section>

  <footer>
    <div class="footer-meta">
      <span>messages stay in browser memory</span>
      <span aria-hidden="true">&middot;</span>
      <span>by <a class="footer-link" href="{html.escape(AUTHOR_URL, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(AUTHOR_NAME)}</a></span>
      <span aria-hidden="true">&middot;</span>
      <a class="footer-link" href="{html.escape(REPO_URL, quote=True)}" target="_blank" rel="noopener noreferrer"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>star on github</a>
    </div>
    <div class="theme-switcher" role="group" aria-label="theme">
      <button class="theme-btn" type="button" data-theme="light" aria-label="Light" title="Light" aria-pressed="false">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
      </button>
      <button class="theme-btn" type="button" data-theme="dark" aria-label="Dark" title="Dark" aria-pressed="false">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
      </button>
      <button class="theme-btn" type="button" data-theme="system" aria-label="System" title="System" aria-pressed="false">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="20" height="14" x="2" y="3" rx="2"/><path d="M8 21h8m-4-4v4"/></svg>
      </button>
    </div>
  </footer>
</div>

<script id="app-config" type="application/json">{config_json}</script>
<script>
(() => {{
  const cfg = JSON.parse(document.getElementById("app-config").textContent);
  const gate = document.getElementById("gate");
  const chatNav = document.getElementById("chat-nav");
  const messagesEl = document.getElementById("messages");
  const composerArea = document.getElementById("composer-area");
  const emptyEl = document.getElementById("empty");
  const loginForm = document.getElementById("login-form");
  const keyInput = document.getElementById("api-key-input");
  const gateError = document.getElementById("gate-error");
  const chatForm = document.getElementById("chat-form");
  const promptInput = document.getElementById("prompt-input");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");
  const clearBtn = document.getElementById("clear-btn");
  const logoutBtn = document.getElementById("logout-btn");
  const statusEl = document.getElementById("status");
  const themeBtns = Array.from(document.querySelectorAll(".theme-btn"));

  let apiKey = "";
  let history = [];
  let activeController = null;

  function applyTheme(pref) {{
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const dark = pref === "dark" || (pref === "system" && prefersDark);
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.setAttribute("data-theme-preference", pref);
    themeBtns.forEach((btn) => {{
      btn.setAttribute("aria-pressed", String(btn.getAttribute("data-theme") === pref));
    }});
    try {{ localStorage.setItem("theme", pref); }} catch (_) {{}}
  }}

  const initialPref = document.documentElement.getAttribute("data-theme-preference") || "system";
  applyTheme(initialPref);
  themeBtns.forEach((btn) => {{
    btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-theme") || "system"));
  }});
  if (window.matchMedia) {{
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) {{
      mq.addEventListener("change", () => {{
        if ((document.documentElement.getAttribute("data-theme-preference") || "system") === "system") {{
          applyTheme("system");
        }}
      }});
    }}
  }}

  async function probeHealth() {{
    try {{
      const resp = await fetch("/health", {{ cache: "no-store" }});
      if (!resp.ok && !activeController) {{
        statusEl.textContent = "model is still starting up. wait for colab cell 4 to finish.";
      }}
    }} catch (_) {{
      if (!activeController) {{
        statusEl.textContent = "model is still starting up. wait for colab cell 4 to finish.";
      }}
    }}
  }}

  function showApp(key) {{
    apiKey = key.trim();
    if (!apiKey) return;
    gateError.textContent = "";
    gate.classList.add("hidden");
    chatNav.classList.remove("hidden");
    messagesEl.classList.remove("hidden");
    composerArea.classList.remove("hidden");
    promptInput.focus();
    probeHealth();
  }}

  function lockApp(errMsg) {{
    if (activeController) {{
      activeController.abort();
      activeController = null;
    }}
    apiKey = "";
    history = [];
    clearMessagesUI();
    chatNav.classList.add("hidden");
    messagesEl.classList.add("hidden");
    composerArea.classList.add("hidden");
    gate.classList.remove("hidden");
    keyInput.value = "";
    gateError.textContent = errMsg || "";
    keyInput.focus();
  }}

  function clearMessagesUI() {{
    Array.from(messagesEl.querySelectorAll(".msg")).forEach((el) => el.remove());
    emptyEl.classList.remove("hidden");
    statusEl.textContent = "";
  }}

  function appendMessage(role, text) {{
    emptyEl.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg " + role;
    const roleEl = document.createElement("div");
    roleEl.className = "msg-role";
    roleEl.textContent = role === "user" ? "you" : "model";
    const bodyEl = document.createElement("div");
    bodyEl.className = "msg-body";
    bodyEl.textContent = text;
    row.appendChild(roleEl);
    row.appendChild(bodyEl);
    messagesEl.appendChild(row);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return bodyEl;
  }}

  if (window.location.hash && window.location.hash.startsWith("#key=")) {{
    const fragKey = decodeURIComponent(window.location.hash.slice(5));
    window.history.replaceState(null, "", window.location.pathname + window.location.search);
    if (fragKey) showApp(fragKey);
  }}

  loginForm.addEventListener("submit", (e) => {{
    e.preventDefault();
    showApp(keyInput.value);
  }});

  clearBtn.addEventListener("click", () => {{
    if (activeController) activeController.abort();
    history = [];
    clearMessagesUI();
  }});

  logoutBtn.addEventListener("click", () => lockApp(""));

  stopBtn.addEventListener("click", () => {{
    if (activeController) activeController.abort();
  }});

  Array.from(document.querySelectorAll(".prompt-btn")).forEach((btn) => {{
    btn.addEventListener("click", () => {{
      promptInput.value = btn.getAttribute("data-prompt") || "";
      chatForm.dispatchEvent(new Event("submit", {{ cancelable: true }}));
    }});
  }});

  promptInput.addEventListener("keydown", (e) => {{
    if (e.key === "Enter" && !e.shiftKey) {{
      e.preventDefault();
      chatForm.dispatchEvent(new Event("submit", {{ cancelable: true }}));
    }}
  }});

  function setBusy(busy, label) {{
    sendBtn.disabled = busy;
    sendBtn.classList.toggle("hidden", busy);
    stopBtn.classList.toggle("hidden", !busy);
    statusEl.textContent = label || "";
  }}

  chatForm.addEventListener("submit", async (e) => {{
    e.preventDefault();
    const content = promptInput.value.trim();
    if (!content || activeController) return;
    promptInput.value = "";
    appendMessage("user", content);
    history.push({{ role: "user", content }});
    const botEl = appendMessage("assistant", "");
    const payloadMessages = [];
    if (cfg.defaultSystemPrompt) {{
      payloadMessages.push({{ role: "system", content: cfg.defaultSystemPrompt }});
    }}
    payloadMessages.push(...history);

    activeController = new AbortController();
    setBusy(true, "waiting for response");
    let assistantText = "";

    try {{
      const resp = await fetch("/v1/chat/completions", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "Authorization": "Bearer " + apiKey,
        }},
        body: JSON.stringify({{
          model: cfg.model,
          messages: payloadMessages,
          stream: true,
        }}),
        signal: activeController.signal,
      }});

      if (resp.status === 401) {{
        lockApp("invalid api key. paste the key from colab cell 4.");
        return;
      }}
      if (!resp.ok) {{
        const errBody = await resp.text();
        botEl.textContent = "error " + resp.status + ": " + (errBody || resp.statusText);
        history.pop();
        setBusy(false, "request failed");
        return;
      }}

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {{
        const {{ value, done }} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {{ stream: true }});
        const lines = buffer.split(/\\r?\\n/);
        buffer = lines.pop() || "";

        for (const line of lines) {{
          const trimmed = line.trim();
          if (!trimmed || trimmed.startsWith(":")) continue;
          if (!trimmed.startsWith("data:")) continue;
          const data = trimmed.slice(5).trim();
          if (data === "[DONE]") continue;
          try {{
            const obj = JSON.parse(data);
            if (obj.error && obj.error.message) {{
              botEl.textContent = "error: " + obj.error.message;
              history.pop();
              setBusy(false, "upstream error");
              return;
            }}
            const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
            const piece = delta && (delta.content || "");
            if (piece) {{
              assistantText += piece;
              botEl.textContent = assistantText;
              messagesEl.scrollTop = messagesEl.scrollHeight;
              statusEl.textContent = "streaming";
            }}
          }} catch (_) {{}}
        }}
      }}

      if (assistantText) {{
        history.push({{ role: "assistant", content: assistantText }});
        setBusy(false, "");
      }} else {{
        botEl.textContent = "(empty response)";
        history.pop();
        setBusy(false, "model returned no text");
      }}
    }} catch (err) {{
      if (err && err.name === "AbortError") {{
        if (assistantText) {{
          history.push({{ role: "assistant", content: assistantText }});
        }} else {{
          history.pop();
        }}
        setBusy(false, "stopped");
      }} else {{
        botEl.textContent = "connection error. check that the colab tab is still open.";
        history.pop();
        setBusy(false, "connection lost");
      }}
    }} finally {{
      activeController = null;
    }}
  }});
}})();
</script>
</body>
</html>
"""
    return page.encode("utf-8")
