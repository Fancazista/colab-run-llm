"""Pure HTML renderers for Colab notebook Ready Card output (no IPython dependency)."""

from __future__ import annotations

import html
import uuid
from typing import Literal

from colab_llm.meta import AUTHOR_NAME, AUTHOR_URL, REPO_SLUG, REPO_URL


def _copy_button(value: str, label: str = "copy") -> str:
    safe_value = html.escape(value, quote=True)
    safe_label = html.escape(label, quote=True)
    return f'<button type="button" class="cr-copy" data-copy="{safe_value}">{safe_label}</button>'


def _secret_row(
    label: str,
    display: str,
    is_masked: bool,
    secret: str | None,
) -> tuple[str, str]:
    """Return (grid_row_html, copy_value) for a masked/revealable secret."""
    e = html.escape
    can_reveal = bool(is_masked and secret)
    copy_value = secret if can_reveal and secret else display
    shown_text = "••••••••••••" if can_reveal else display
    reveal_btn_html = (
        f'<button type="button" class="cr-copy cr-reveal" '
        f'data-secret="{e(secret or "", quote=True)}" data-revealed="false">reveal</button>'
        if can_reveal
        else ""
    )
    row_html = (
        f'    <span class="cr-label">{e(label)}</span>\n'
        f'    <code class="cr-val cr-key-val">{e(shown_text)}</code>\n'
        f'    <span class="cr-actions">{reveal_btn_html}{_copy_button(copy_value)}</span>'
    )
    return row_html, copy_value


def _build_no_clone_cmds(
    raw_base: str,
    root: str,
    api_key: str,
    config_key: str | None = None,
) -> tuple[str, str]:
    """Return (sh_cmd, ps_cmd) using /v1/colab-config auto-fetch."""
    cfg_flag = f' --config-key "{config_key}"' if config_key else ""
    sh_cmd = (
        f"curl -fsSL {raw_base}/connect.sh | bash -s -- "
        f'--url "{root}" --api-key "{api_key}"{cfg_flag}'
    )
    ps_cmd = (
        f"& ([scriptblock]::Create((irm {raw_base}/connect.ps1))) "
        f'--url "{root}" --api-key "{api_key}"{cfg_flag}'
    )
    return sh_cmd, ps_cmd


def render_ready_card_html(
    *,
    tunnel_url: str,
    api_key_display: str,
    api_key_is_masked: bool,
    model_id: str,
    ctx_per_slot: int,
    engine: str,
    update_clients_cmd: str,
    pi_snippet: str,
    hermes_snippet: str,
    dsh_snippet: str,
    claude_snippet: str,
    chat_url: str | None = None,
    api_key_secret: str | None = None,
    config_key_display: str | None = None,
    config_key_is_masked: bool = False,
    config_key_secret: str | None = None,
    tunnel_mode: Literal["quick", "named"] = "quick",
) -> str:
    """Render a flat dual-theme Ready Card with per-field copy buttons."""
    root = tunnel_url.rstrip("/")
    base_v1 = f"{root}/v1"
    e = html.escape
    effective_chat_url = chat_url or f"{root}/"
    card_id = f"cr-card-{uuid.uuid4().hex[:8]}"
    can_reveal = bool(api_key_is_masked and api_key_secret)
    api_key_row_html, copy_key_value = _secret_row(
        "api key", api_key_display, api_key_is_masked, api_key_secret
    )
    has_separate_config_key = bool(config_key_display or config_key_secret)
    config_key_row_html = ""
    copy_config_key_value: str | None = None
    shown_config_key_flag_val: str | None = None
    if has_separate_config_key:
        cfg_display = config_key_display or "<YOUR_COLAB_CONFIG_KEY>"
        config_key_row_html, copy_config_key_value = _secret_row(
            "config key", cfg_display, config_key_is_masked, config_key_secret
        )
        config_key_row_html = "\n" + config_key_row_html
        shown_config_key_flag_val = cfg_display
    raw_base = f"https://raw.githubusercontent.com/{REPO_SLUG}/main/scripts"
    sh_display_cmd, ps_display_cmd = _build_no_clone_cmds(
        raw_base, root, api_key_display, shown_config_key_flag_val
    )
    sh_copy_cmd, ps_copy_cmd = _build_no_clone_cmds(
        raw_base, root, copy_key_value, copy_config_key_value
    )
    tunnel_badge_html = " &middot; persistent" if tunnel_mode == "named" else ""

    key_note = (
        "Hidden on screen. Click reveal to view, or copy to copy the real key."
        if can_reveal
        else (
            "Using a secret from Colab Secrets (hidden). Paste your own secret into the app."
            if api_key_is_masked
            else "Keep this key private. Anyone with the URL and key can use your GPU."
        )
    )

    return f"""
<style>
#{card_id} {{
  --cr-bg: #ffffff;
  --cr-surface: #f5f5f5;
  --cr-border: #e5e5e5;
  --cr-primary: #000000;
  --cr-on-primary: #ffffff;
  --cr-heading: #171717;
  --cr-prose: #333333;
  --cr-muted: #666666;
  --cr-sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --cr-mono: "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font: 400 15px/1.6 var(--cr-sans);
  background: var(--cr-bg);
  color: var(--cr-prose);
  border: 1px solid var(--cr-border);
  border-radius: 8px;
  padding: 20px;
  max-width: 680px;
}}
@media (prefers-color-scheme: dark) {{
  #{card_id} {{
    --cr-bg: #000000;
    --cr-surface: #1a1a1a;
    --cr-border: #1f1f1f;
    --cr-primary: #ffffff;
    --cr-on-primary: #000000;
    --cr-heading: #ededed;
    --cr-prose: #a1a1a1;
    --cr-muted: #888888;
  }}
}}
#{card_id} * {{ box-sizing: border-box; }}
#{card_id} .cr-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--cr-border);
}}
#{card_id} .cr-title {{
  font: 700 16px/1.5 var(--cr-mono);
  color: var(--cr-primary);
  letter-spacing: -0.01em;
}}
#{card_id} .cr-meta {{
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-muted);
}}
#{card_id} .cr-open {{
  display: inline-block;
  background: var(--cr-primary);
  color: var(--cr-on-primary);
  text-decoration: none;
  font: 500 13px/1.5 var(--cr-mono);
  padding: 8px 14px;
  border-radius: 6px;
}}
#{card_id} .cr-note {{
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-muted);
  margin: 12px 0;
}}
#{card_id} .cr-grid {{
  display: grid;
  grid-template-columns: 140px 1fr auto;
  gap: 10px 12px;
  align-items: center;
  padding: 14px;
  background: var(--cr-surface);
  border: 1px solid var(--cr-border);
  border-radius: 8px;
  font-size: 13px;
}}
#{card_id} .cr-label {{
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-muted);
}}
#{card_id} .cr-val {{
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-heading);
  user-select: all;
  word-break: break-all;
}}
#{card_id} .cr-actions {{
  display: flex;
  gap: 6px;
  align-items: center;
}}
#{card_id} .cr-copy {{
  background: var(--cr-bg);
  color: var(--cr-muted);
  border: 1px solid var(--cr-border);
  border-radius: 4px;
  padding: 4px 8px;
  font: 400 13px/1.3 var(--cr-mono);
  cursor: pointer;
  transition: color 150ms ease-out;
}}
#{card_id} .cr-copy:hover {{ color: var(--cr-primary); }}
#{card_id} .cr-copy:focus-visible,
#{card_id} .cr-open:focus-visible {{
  outline: 2px solid var(--cr-primary);
  outline-offset: 2px;
}}
#{card_id} details {{
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--cr-border);
}}
#{card_id} summary {{
  cursor: pointer;
  font: 600 14px/1.43 var(--cr-mono);
  color: var(--cr-heading);
}}
#{card_id} .cr-snip-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 10px 0 4px;
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-muted);
}}
#{card_id} pre {{
  margin: 0;
  padding: 12px;
  background: var(--cr-surface);
  border: 1px solid var(--cr-border);
  border-radius: 8px;
  color: var(--cr-heading);
  font: 400 13px/1.54 var(--cr-mono);
  overflow: auto;
}}
#{card_id} .cr-p {{
  margin: 8px 0 0;
  font: 400 15px/1.6 var(--cr-sans);
  color: var(--cr-prose);
}}
#{card_id} .cr-footer {{
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--cr-border);
  font: 400 13px/1.5 var(--cr-mono);
  color: var(--cr-muted);
}}
#{card_id} .cr-footer a {{
  color: var(--cr-heading);
  text-decoration: underline;
  text-decoration-color: var(--cr-muted);
  text-underline-offset: 3px;
}}
#{card_id} .cr-footer a:hover {{ color: var(--cr-primary); }}
@media (max-width: 560px) {{
  #{card_id} .cr-grid {{
    grid-template-columns: 1fr auto;
  }}
  #{card_id} .cr-label {{
    grid-column: 1 / -1;
  }}
}}
@media (prefers-reduced-motion: reduce) {{
  #{card_id} .cr-actions {{
  display: flex;
  gap: 6px;
  align-items: center;
}}
#{card_id} .cr-copy {{ transition: none; }}
}}
</style>
<div id="{card_id}">
  <div class="cr-head">
    <div>
      <div class="cr-title">ready to chat</div>
      <div class="cr-meta">{e(model_id)} &middot; {e(engine)} &middot; {ctx_per_slot:,} tokens{tunnel_badge_html}</div>
    </div>
    <a class="cr-open" href="{e(effective_chat_url, quote=True)}" target="_blank" rel="noopener noreferrer">open web chat</a>
  </div>

  <p class="cr-note">Keep this Colab tab open while using the model. Cell 5 keeps the tunnel alive.</p>

  <div class="cr-grid">
    <span class="cr-label">openai base url</span>
    <code class="cr-val">{e(base_v1)}</code>
    {_copy_button(base_v1)}
    <span class="cr-label">anthropic url</span>
    <code class="cr-val">{e(root)}</code>
    {_copy_button(root)}
{api_key_row_html}{config_key_row_html}
    <span class="cr-label">model name</span>
    <code class="cr-val">{e(model_id)}</code>
    {_copy_button(model_id)}
  </div>

  <p class="cr-note">{e(key_note)}</p>

  <details>
    <summary>desktop apps (chatbox, cherry studio, jan, msty)</summary>
    <p class="cr-p">Choose a custom OpenAI-compatible provider and paste <code>openai base url</code>, <code>api key</code>, and <code>model name</code> from above.</p>
  </details>

  <details>
    <summary>no-clone quick setup (claude code, pi, hermes, dsh)</summary>
    <div class="cr-snip-head"><span>macos / linux (no clone needed)</span>{_copy_button(sh_copy_cmd)}</div>
    <pre>{e(sh_display_cmd)}</pre>
    <div class="cr-snip-head"><span>windows powershell (no clone needed)</span>{_copy_button(ps_copy_cmd)}</div>
    <pre>{e(ps_display_cmd)}</pre>
    <p class="cr-p">Model, context, vision, and reasoning auto-fetch from <code>/v1/colab-config</code>. Append <code>--client claude</code> (or <code>pi</code>, <code>hermes</code>, <code>dsh</code>) to update one client.</p>
  </details>

  <details>
    <summary>cli and config snippets (claude code, pi, hermes, dsh)</summary>
    <div class="cr-snip-head"><span>one-liner</span>{_copy_button(update_clients_cmd)}</div>
    <pre>{e(update_clients_cmd)}</pre>
    <div class="cr-snip-head"><span>claude code (~/.claude/settings.json)</span>{_copy_button(claude_snippet)}</div>
    <pre>{e(claude_snippet)}</pre>
    <div class="cr-snip-head"><span>pi (~/.pi/agent/models.json)</span>{_copy_button(pi_snippet)}</div>
    <pre>{e(pi_snippet)}</pre>
    <div class="cr-snip-head"><span>hermes (~/.hermes/config.yaml)</span>{_copy_button(hermes_snippet)}</div>
    <pre>{e(hermes_snippet)}</pre>
    <div class="cr-snip-head"><span>deepseek harness (~/.dsh/profiles/{{web,desktop}}/cordis.patch.yml)</span>{_copy_button(dsh_snippet)}</div>
    <pre>{e(dsh_snippet)}</pre>
  </details>

  <div class="cr-footer">
    built by <a href="{e(AUTHOR_URL, quote=True)}" target="_blank" rel="noopener noreferrer">{e(AUTHOR_NAME)}</a>
    &middot; <a href="{e(AUTHOR_URL, quote=True)}" target="_blank" rel="noopener noreferrer">samuele.lol</a>
    &middot; if useful, <a href="{e(REPO_URL, quote=True)}" target="_blank" rel="noopener noreferrer">star {e(REPO_SLUG)} on GitHub</a>
  </div>
</div>
<script>
(() => {{
  const root = document.getElementById("{card_id}");
  if (!root) return;
  root.querySelectorAll(".cr-reveal").forEach((revealBtn) => {{
    const actions = revealBtn.closest(".cr-actions");
    const keyVal = actions ? actions.previousElementSibling : null;
    if (!keyVal) return;
    revealBtn.addEventListener("click", () => {{
      const isShown = revealBtn.getAttribute("data-revealed") === "true";
      if (isShown) {{
        keyVal.textContent = "••••••••••••";
        revealBtn.textContent = "reveal";
        revealBtn.setAttribute("data-revealed", "false");
      }} else {{
        keyVal.textContent = revealBtn.getAttribute("data-secret") || "";
        revealBtn.textContent = "hide";
        revealBtn.setAttribute("data-revealed", "true");
      }}
    }});
  }});
  root.querySelectorAll(".cr-copy:not(.cr-reveal)").forEach((btn) => {{
    btn.addEventListener("click", async () => {{
      const val = btn.getAttribute("data-copy") || "";
      const prev = btn.textContent;
      try {{
        await navigator.clipboard.writeText(val);
        btn.textContent = "copied";
      }} catch (_) {{
        btn.textContent = "select";
      }}
      window.setTimeout(() => {{ btn.textContent = prev; }}, 1400);
    }});
  }});
}})();
</script>
""".strip()
