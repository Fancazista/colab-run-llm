"""Regression tests that check colab_llm.* calls in colab_serve.ipynb match real signatures."""

import ast
import importlib
import inspect
import json
import re
from pathlib import Path

from colab_llm.hardware import GpuInfo
from colab_llm.notebook_ui import render_ready_card_html
from colab_llm.profiles import resolve_engine

NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "colab_serve.ipynb"


def _strip_notebook_magics(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def _collect_colab_llm_imports(tree: ast.AST) -> dict[str, object]:
    imported: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("colab_llm"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported[local_name] = getattr(mod, alias.name)
    return imported


def test_notebook_colab_llm_call_signatures() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    imported: dict[str, object] = {}
    checked = 0

    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell.get("source", []))
        clean_src = _strip_notebook_magics(raw_src)
        tree = ast.parse(clean_src, filename=f"colab_serve.ipynb:cell_{cell_idx}")
        imported.update(_collect_colab_llm_imports(tree))

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name):
                continue
            name = node.func.id
            if name not in imported:
                continue
            target = imported[name]
            if not callable(target):
                continue

            sig = inspect.signature(target)
            pos_args = [object() for a in node.args if not isinstance(a, ast.Starred)]
            kw_args = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
            has_starred = any(isinstance(a, ast.Starred) for a in node.args)
            has_kw_starred = any(kw.arg is None for kw in node.keywords)
            if has_starred or has_kw_starred:
                continue

            try:
                sig.bind(*pos_args, **kw_args)
            except TypeError as exc:
                raise AssertionError(
                    f"Cell {cell_idx} line {node.lineno}: call to {name}{sig} failed signature bind: {exc}"
                ) from exc
            checked += 1

    assert checked > 0, "Expected at least one colab_llm.* call in colab_serve.ipynb"


def test_notebook_has_no_undefined_names_across_cells() -> None:
    import builtins
    import symtable

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    parts: list[str] = []
    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell.get("source", []))
        parts.append(f"# --- cell {cell_idx} ---\n{_strip_notebook_magics(raw_src)}")

    combined = "\n\n".join(parts)
    root = symtable.symtable(combined, "colab_serve.ipynb", "exec")
    allowed = set(dir(builtins)) | {"get_ipython", "display", "__file__", "__name__"}

    defined_globals = {
        sym.get_name()
        for sym in root.get_symbols()
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
    }

    undefined: set[str] = set()

    def _walk(table: symtable.SymbolTable) -> None:
        for sym in table.get_symbols():
            name = sym.get_name()
            if not sym.is_referenced():
                continue
            if sym.is_local() or sym.is_parameter() or sym.is_free():
                continue
            if name in defined_globals or name in allowed:
                continue
            undefined.add(name)
        for child in table.get_children():
            _walk(child)

    _walk(root)
    assert not undefined, f"Undefined names in colab_serve.ipynb: {sorted(undefined)}"


def _cell_source_containing(marker: str) -> str:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    sources = ["".join(c.get("source", [])) for c in nb.get("cells", [])]
    return next(src for src in sources if marker in src)


def test_notebook_engine_param_defaults_to_auto_and_safe_ux_defaults() -> None:
    src = _cell_source_containing("#@title Cell 1")
    assert 'ENGINE = "auto"  #@param ["auto", "llama.cpp", "strata"]' in src
    assert 'STRATA_VERSION = "latest"  #@param {type:"string"}' in src
    assert 'LOG_STORAGE = "none"  #@param ["drive", "none"]' in src
    assert 'ENABLE_CHAT_UI = True  #@param {type:"boolean"}' in src


def test_ready_card_html_escapes_untrusted_values() -> None:
    rendered = render_ready_card_html(
        tunnel_url="https://demo.trycloudflare.com",
        api_key_display="k<1>",
        api_key_is_masked=False,
        model_id="owner/model",
        ctx_per_slot=131072,
        engine="strata",
        update_clients_cmd="uv run scripts/update_clients.py",
        pi_snippet="{}",
        hermes_snippet="model: {}",
        dsh_snippet="[]",
        claude_snippet="{}",
    )
    assert "https://demo.trycloudflare.com/" in rendered
    assert "k&lt;1&gt;" in rendered
    assert 'data-copy="k&lt;1&gt;"' in rendered
    assert "k<1>" not in rendered
    assert "131,072 tokens" in rendered
    assert (
        "--url &quot;https://demo.trycloudflare.com&quot; --api-key &quot;k&lt;1&gt;&quot;"
        in rendered
    )
    assert "--model " not in rendered
    assert "--ctx " not in rendered
    assert "--client all" not in rendered
    assert "--config-key " not in rendered
    assert "config key" not in rendered
    assert "--client claude" in rendered
    assert "Samuele Lucariello" in rendered
    assert "https://samuele.lol" in rendered
    assert "https://github.com/Fancazista/colab-run-llm" in rendered
    assert "img.shields.io" not in rendered
    assert "/writing/" not in rendered


def test_notebook_cell4_hides_tunnel_url_until_server_ready() -> None:
    cell4 = _cell_source_containing("#@title Cell 4")
    assert 'print(f"Reusing pre-started Cloudflare Quick Tunnel: {tunnel_url}")' not in cell4
    assert "on_progress=" in cell4


def test_ready_card_reveal_and_copy_real_key() -> None:
    rendered = render_ready_card_html(
        tunnel_url="https://demo.trycloudflare.com",
        api_key_display="<YOUR_SESSION_API_KEY>",
        api_key_is_masked=True,
        api_key_secret='real"key<1>',
        model_id="owner/model",
        ctx_per_slot=131072,
        engine="strata",
        update_clients_cmd="uv run scripts/update_clients.py",
        pi_snippet="{}",
        hermes_snippet="model: {}",
        dsh_snippet="[]",
        claude_snippet="{}",
    )
    assert "••••••••••••" in rendered
    assert "cr-reveal" in rendered
    assert 'data-secret="real&quot;key&lt;1&gt;"' in rendered
    assert 'data-copy="real&quot;key&lt;1&gt;"' in rendered
    assert ">reveal</button>" in rendered


def test_ready_card_separate_config_key_reveal_and_copy() -> None:
    rendered = render_ready_card_html(
        tunnel_url="https://llm.example.com",
        api_key_display="<YOUR_SESSION_API_KEY>",
        api_key_is_masked=True,
        api_key_secret="sk-api-real",
        config_key_display="<YOUR_COLAB_CONFIG_KEY>",
        config_key_is_masked=True,
        config_key_secret='cfg"key<1>',
        model_id="owner/model",
        ctx_per_slot=131072,
        engine="strata",
        update_clients_cmd="uv run scripts/update_clients.py",
        pi_snippet="{}",
        hermes_snippet="model: {}",
        dsh_snippet="[]",
        claude_snippet="{}",
    )
    assert "config key" in rendered
    assert rendered.count('class="cr-copy cr-reveal"') == 2
    assert 'querySelectorAll(".cr-reveal")' in rendered
    assert 'data-secret="cfg&quot;key&lt;1&gt;"' in rendered
    assert 'data-copy="cfg&quot;key&lt;1&gt;"' in rendered
    assert (
        "--api-key &quot;&lt;YOUR_SESSION_API_KEY&gt;&quot; --config-key &quot;&lt;YOUR_COLAB_CONFIG_KEY&gt;&quot;"
        in rendered
    )
    assert (
        "--api-key &quot;sk-api-real&quot; --config-key &quot;cfg&quot;key&lt;1&gt;&quot;"
        in rendered
    )


def test_notebook_log_mgr_methods_exist() -> None:
    from colab_llm.logging_mgr import SessionLogManager

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    missing = set()
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        tree = ast.parse(_strip_notebook_magics("".join(cell.get("source", []))))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "log_mgr"
                and not hasattr(SessionLogManager, node.attr)
            ):
                missing.add(node.attr)
    assert not missing, f"Notebook calls unknown SessionLogManager members: {sorted(missing)}"


def test_notebook_bootstrap_clones_selected_branch() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    src = next(
        "".join(c["source"]) for c in nb["cells"] if "#@title Cell 0" in "".join(c["source"])
    )
    assert 'REPO_BRANCH = "main"  #@param {type:"string"}' in src
    assert '"--branch", repo_branch' in src
    assert "_sync_repo(REPO_URL, REPO_BRANCH, REPO_DIR)" in src


def test_notebook_bootstrap_forgets_imported_colab_llm() -> None:
    src = _cell_source_containing("#@title Cell 0")
    assert 'if _mod == "colab_llm" or _mod.startswith("colab_llm."):' in src


def test_notebook_rerun_stops_earlier_tunnel_proxy_and_server() -> None:
    cell3 = _cell_source_containing("#@title Cell 3")
    cell4 = _cell_source_containing("#@title Cell 4")
    assert 'globals().get("tunnel_proc")' in cell3
    assert 'globals().get("proxy")' in cell4
    assert 'globals().get("server_proc")' in cell4


def test_notebook_waits_for_the_old_server_before_reusing_its_port() -> None:
    cell4 = _cell_source_containing("#@title Cell 4")
    cell7 = _cell_source_containing("#@title Cell 7")
    assert 'stop_server(globals().get("server_proc"))' in cell4
    assert "stop_server(server_proc)" in cell7


def test_notebook_keeps_the_watchdog_restarted_processes() -> None:
    cell5 = _cell_source_containing("#@title Cell 5")
    assert "server_proc, tunnel_proc = watchdog.server_proc, watchdog.tunnel_proc" in cell5


def test_notebook_names_the_fallback_server_log_after_the_engine() -> None:
    cell4 = _cell_source_containing("#@title Cell 4")
    cell5 = _cell_source_containing("#@title Cell 5")
    assert 'Path("/content/llama-server.log")' not in cell4 + cell5
    assert "FALLBACK_SERVER_LOG" in cell4 and "FALLBACK_SERVER_LOG" in cell5


def _extract_cell0_sync_repo():
    import base64
    import os
    import subprocess

    src = _cell_source_containing("#@title Cell 0")
    tree = ast.parse(_strip_notebook_magics(src))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sync_repo"
    )
    ns = {"base64": base64, "os": os, "subprocess": subprocess, "Path": Path}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "cell0", "exec"), ns)
    return ns["_sync_repo"]


def test_notebook_cell0_sync_repo_public_skips_userdata(tmp_path, monkeypatch) -> None:
    import subprocess
    import sys
    import types

    calls = []
    userdata_called = False

    def _fake_userdata_get(key):
        nonlocal userdata_called
        userdata_called = True
        return "tok"

    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.ModuleType("google.colab.userdata")
    fake_userdata.get = _fake_userdata_get
    fake_colab.userdata = fake_userdata
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", fake_userdata)

    def _fake_run(cmd, **kw):
        calls.append((cmd, kw.get("env", {})))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    sync_repo = _extract_cell0_sync_repo()
    sync_repo("https://github.com/example/pub.git", "main", tmp_path / "missing")

    assert len(calls) == 1
    assert calls[0][1].get("GIT_TERMINAL_PROMPT") == "0"
    assert not userdata_called


def test_notebook_cell0_sync_repo_falls_back_to_github_token_on_failure(
    tmp_path, monkeypatch
) -> None:
    import subprocess
    import sys
    import types

    calls = []
    userdata_keys = []

    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.ModuleType("google.colab.userdata")
    fake_userdata.get = lambda key: (userdata_keys.append(key), "secret-tok")[1]
    fake_colab.userdata = fake_userdata
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", fake_userdata)

    def _fake_run(cmd, **kw):
        calls.append((cmd, kw.get("env", {})))
        if len(calls) == 1:
            raise subprocess.CalledProcessError(128, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    sync_repo = _extract_cell0_sync_repo()
    sync_repo("https://github.com/example/priv.git", "main", tmp_path / "missing")

    assert len(calls) == 2
    assert userdata_keys == ["GITHUB_TOKEN"]
    assert calls[0][1].get("GIT_TERMINAL_PROMPT") == "0"
    assert calls[1][1].get("GIT_TERMINAL_PROMPT") == "0"
    assert any("http.extraheader=AUTHORIZATION: basic " in arg for arg in calls[1][0])


def test_notebook_cell_cleanups_and_empty_outputs() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code":
            assert cell.get("outputs") == [], f"Cell {idx} has non-empty outputs"

    cell2 = _cell_source_containing("#@title Cell 2")
    cell3 = _cell_source_containing("#@title Cell 3")
    cell4 = _cell_source_containing("#@title Cell 4")

    assert "detect_gpu_and_metrics()" in cell2
    assert "collect_hardware_profile(gpu_info=_gpu_hw)" in cell2
    assert "collect_resource_snapshot(gpu_snap=_gpu_snap)" in cell2
    assert "ensure_strata_tokenizer" in cell3
    assert "fut_tok =" in cell3
    assert "ensure_strata_tokenizer" not in cell4
    assert "prewarm_ple_page_cache" not in cell4
    assert "compute_autotune_decision" not in cell4
    assert '_use_warmup = "--no-warmup" not in server_cmd' in cell4


def test_notebook_wires_tunnel_config_and_redaction() -> None:
    cell2 = _cell_source_containing("#@title Cell 2")
    cell3 = _cell_source_containing("#@title Cell 3")
    cell4 = _cell_source_containing("#@title Cell 4")
    cell5 = _cell_source_containing("#@title Cell 5")

    assert "secrets.all_redacted()" in cell2
    assert "Tunnel mode: named" in cell2
    assert "Tunnel mode: quick" in cell2
    for cell in (cell3, cell4, cell5):
        assert "start_tunnel(" in cell
        assert "start_quick_tunnel" not in cell
    assert "verify_or_restart_tunnel(" in cell4
    assert "config_api_key=secrets.config_api_key" in cell4
    assert "tunnel_mode=secrets.tunnel.mode" in cell4
    assert "proxy.set_runtime_config(" in cell4
    assert "has_separate_config_key" in cell4
    assert "config_key_secret=secrets.config_api_key" in cell4
    assert "proxy.set_runtime_config(" in cell5
    assert "on_tunnel_restart=_on_tunnel_restart" in cell5


def test_ready_card_persistent_badge() -> None:
    common = {
        "tunnel_url": "https://llm.example.com",
        "api_key_display": "sk-test",
        "api_key_is_masked": False,
        "model_id": "owner/model",
        "ctx_per_slot": 65536,
        "engine": "llama.cpp",
        "update_clients_cmd": "uv run scripts/update_clients.py",
        "pi_snippet": "{}",
        "hermes_snippet": "model: {}",
        "dsh_snippet": "providers: {}",
        "claude_snippet": "{}",
    }
    assert "persistent" not in render_ready_card_html(**common, tunnel_mode="quick")
    assert "persistent" in render_ready_card_html(**common, tunnel_mode="named")


def test_notebook_cell2_keeps_engine_immutable_and_respects_cvec() -> None:
    cell2 = _cell_source_containing("#@title Cell 2")
    cell3 = _cell_source_containing("#@title Cell 3")
    cell4 = _cell_source_containing("#@title Cell 4")
    cell5 = _cell_source_containing("#@title Cell 5")
    cell7 = _cell_source_containing("#@title Cell 7")

    tree2 = ast.parse(_strip_notebook_magics(cell2))
    assigned_engine = [
        node
        for node in ast.walk(tree2)
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "ENGINE" for t in node.targets)
        )
        or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "ENGINE"
        )
    ]
    assert not assigned_engine, "Cell 2 must not mutate ENGINE"
    assert "enable_control_vector=ENABLE_CONTROL_VECTOR" in cell2
    assert "resolved_engine = resolve_engine(" in cell2

    for label, src in [("Cell 3", cell3), ("Cell 4", cell4), ("Cell 5", cell5), ("Cell 7", cell7)]:
        tree = ast.parse(_strip_notebook_magics(src))
        engine_refs = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == "ENGINE"
        ]
        assert not engine_refs, f"{label} should use resolved_engine, found ENGINE at {engine_refs}"

    assert "Strata does not use control vectors" not in cell3

    resolve_stmt = next(
        n
        for n in tree2.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "resolved_engine" for t in n.targets)
    )
    resolve_code = compile(ast.Module(body=[resolve_stmt], type_ignores=[]), "cell2", "exec")
    profiles_dir = Path(__file__).resolve().parent.parent / "profiles"
    t4 = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    ns: dict[str, object] = {
        "resolve_engine": resolve_engine,
        "Path": lambda _p: profiles_dir,
        "gpu": t4,
        "ENGINE": "auto",
        "MODE": "single",
        "MODEL_SLUG": "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
        "ENABLE_CONTROL_VECTOR": True,
    }
    exec(resolve_code, ns)
    assert ns["ENGINE"] == "auto"
    assert ns["resolved_engine"] == "llama.cpp"

    ns["ENABLE_CONTROL_VECTOR"] = False
    exec(resolve_code, ns)
    assert ns["ENGINE"] == "auto"
    assert ns["resolved_engine"] == "strata"

    ns["ENABLE_CONTROL_VECTOR"] = True
    ns["MODEL_SLUG"] = "ista-daslab/qwen4-35b-a3b-gsq-rco"
    exec(resolve_code, ns)
    assert ns["ENGINE"] == "auto"
    assert ns["resolved_engine"] == "strata"


def test_ready_card_reduced_motion_css_has_no_duplicate_actions_rule() -> None:
    rendered = render_ready_card_html(
        tunnel_url="https://llm.example.com",
        api_key_display="sk-test",
        api_key_is_masked=False,
        model_id="owner/model",
        ctx_per_slot=65536,
        engine="strata",
        update_clients_cmd="uv run scripts/update_clients.py",
        pi_snippet="{}",
        hermes_snippet="model: {}",
        dsh_snippet="providers: {}",
        claude_snippet="{}",
    )
    style_match = re.search(r"<style>(.*?)</style>", rendered, flags=re.S)
    assert style_match is not None
    css = style_match.group(1)

    assert css.count("{") == css.count("}")

    card_match = re.search(r"#(cr-card-[0-9a-f]+)", css)
    assert card_match is not None
    card_id = card_match.group(1)
    assert css.count(f"#{card_id} .cr-actions") == 1

    rm_match = re.search(
        r"@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{(.*?)\n\}",
        css,
        flags=re.S,
    )
    assert rm_match is not None
    rm_body = rm_match.group(1)
    assert ".cr-actions" not in rm_body
    assert ".cr-copy { transition: none; }" in rm_body


def test_cell4_looks_up_strata_engine_log_via_strata_log_sources() -> None:
    src = _cell_source_containing("extract_engine_start_ts")
    assert 'latest_strata_log_path("engine")' not in src
    assert "strata_log_sources()" in src
    assert "*.engine.log" in src
