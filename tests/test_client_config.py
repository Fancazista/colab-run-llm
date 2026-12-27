import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from colab_llm.client_config import (
    HERMES_MIN_CONTEXT,
    build_dsh_provider_entry,
    build_pi_provider_entry,
    derive_dsh_api_key_env,
    normalize_anthropic_base_url,
    resolve_dsh_home,
    update_claude_code_settings_json,
    update_dsh_config,
    update_dsh_credentials_yaml,
    update_dsh_profile_patch,
    update_hermes_config_yaml,
    update_pi_models_json,
)
from colab_llm.client_config_cli import main as cli_main


def test_update_pi_preserves_existing_providers_and_creates_backup(tmp_path):
    cfg = tmp_path / "models.json"
    cfg.write_text(json.dumps({"providers": {"other": {"baseUrl": "http://x"}}}), encoding="utf-8")

    out = update_pi_models_json(
        cfg,
        base_url="https://abc.trycloudflare.com/v1",
        api_key="k1",
        model_id="qwen4-35b-a3b",
        context_window=65536,
    )
    assert out == cfg
    assert cfg.with_suffix(".json.bak").exists()

    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "other" in data["providers"]
    provider = data["providers"]["colab-llm"]
    assert provider["baseUrl"] == "https://abc.trycloudflare.com/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == "k1"
    assert provider["authHeader"] is True
    assert provider["compat"]["supportsStore"] is False
    assert provider["compat"]["supportsDeveloperRole"] is False
    assert provider["compat"]["supportsReasoningEffort"] is True
    assert provider["compat"]["supportsUsageInStreaming"] is True
    assert provider["compat"]["maxTokensField"] == "max_tokens"
    assert provider["compat"]["thinkingFormat"] == "openai"
    assert provider["compat"]["thinkingTokenBudgetField"] == "thinking_budget_tokens"
    model = provider["models"][0]
    assert model["id"] == "qwen4-35b-a3b"
    assert model["contextWindow"] == 65536
    assert model["maxTokens"] == 32768
    assert model["reasoning"] is True
    assert model["input"] == ["text"]
    assert model["thinkingLevelMap"] == {"off": "none", "minimal": None}


def test_update_hermes_warns_below_64k_and_preserves_other_keys(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("telemetry: false\nmodel:\n  default: old\n", encoding="utf-8")

    out, warnings = update_hermes_config_yaml(
        cfg,
        base_url="https://abc.trycloudflare.com/v1",
        api_key="k1",
        model_id="qwen3.8-27b-coder-mtp",
        context_length=32768,
    )
    assert out == cfg
    assert cfg.with_suffix(".yaml.bak").exists()
    assert any(str(HERMES_MIN_CONTEXT) in w for w in warnings)

    text = cfg.read_text(encoding="utf-8")
    assert "telemetry: false" in text
    assert "provider: custom" in text
    assert "default: qwen3.8-27b-coder-mtp" in text


def test_update_clients_cli_updates_both_configs_in_custom_home(tmp_path, monkeypatch):
    env = dict(**__import__("os").environ)
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "secret-key",
            "--model",
            "qwen4-35b-a3b",
            "--ctx",
            "65536",
            "--client",
            "all",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    pi_cfg = tmp_path / ".pi" / "agent" / "models.json"
    hermes_cfg = tmp_path / ".hermes" / "config.yaml"
    assert pi_cfg.exists()
    assert hermes_cfg.exists()
    assert "https://demo.trycloudflare.com/v1" in pi_cfg.read_text(encoding="utf-8")
    assert "https://demo.trycloudflare.com/v1" in hermes_cfg.read_text(encoding="utf-8")


def test_build_pi_provider_entry_vision_and_non_thinking():
    vision_entry = build_pi_provider_entry(
        base_url="https://abc.trycloudflare.com",
        api_key="k1",
        model_id="openuncensored/qwen4-35b-a3b",
        context_window=131072,
        vision=True,
        reasoning=True,
        sampling_by_thinking_level={"off": {"temperature": 0.7, "top_p": 0.8}},
    )
    v_model = vision_entry["models"][0]
    assert v_model["input"] == ["text", "image"]
    assert v_model["reasoning"] is True
    assert v_model["samplingParamsByThinkingLevel"] == {"off": {"temperature": 0.7, "top_p": 0.8}}

    plain_entry = build_pi_provider_entry(
        base_url="https://abc.trycloudflare.com",
        api_key="k1",
        model_id="plain/chat-model",
        context_window=16384,
        vision=False,
        reasoning=False,
    )
    assert plain_entry["compat"]["supportsReasoningEffort"] is False
    assert "thinkingTokenBudgetField" not in plain_entry["compat"]
    p_model = plain_entry["models"][0]
    assert p_model["reasoning"] is False
    assert p_model["maxTokens"] == 8192
    assert "thinkingLevelMap" not in p_model


def test_update_clients_cli_profile_loads_vision_and_reasoning(tmp_path):
    env = dict(**__import__("os").environ)
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "secret-key",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "131072",
            "--profile",
            "openuncensored/qwen4-35b-a3b",
            "--client",
            "pi",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    pi_cfg = tmp_path / ".pi" / "agent" / "models.json"
    data = json.loads(pi_cfg.read_text(encoding="utf-8"))
    model = data["providers"]["colab-llm"]["models"][0]
    assert model["input"] == ["text", "image"]
    assert model["reasoning"] is True
    assert model["maxTokens"] == 32768


def test_derive_dsh_api_key_env():
    assert derive_dsh_api_key_env("colab-llm") == "COLAB_LLM_API_KEY"
    assert derive_dsh_api_key_env("my.custom/gw") == "MY_CUSTOM_GW_API_KEY"


def test_resolve_dsh_home(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit-dsh"
    env_home = tmp_path / "env-dsh"
    monkeypatch.setenv("DSH_HOME", str(env_home))
    assert resolve_dsh_home(explicit) == explicit
    assert resolve_dsh_home(None) == env_home
    monkeypatch.delenv("DSH_HOME", raising=False)
    assert resolve_dsh_home(None) == __import__("pathlib").Path.home() / ".dsh"


def test_build_dsh_provider_entry_vision_and_reasoning():
    entry = build_dsh_provider_entry(
        base_url="https://abc.trycloudflare.com",
        api_key_env="COLAB_LLM_API_KEY",
        model_id="openuncensored/qwen4-35b-a3b",
        context_window=131072,
        vision=True,
        reasoning=True,
    )
    assert entry["displayName"] == "Colab LLM"
    assert entry["api"] == "openai-completions"
    assert entry["baseURL"] == "https://abc.trycloudflare.com/v1"
    assert entry["apiKeyEnv"] == "COLAB_LLM_API_KEY"
    assert entry["streamIdleTimeoutMs"] == 900_000
    assert entry["compat"] == {
        "maxTokensField": "max_tokens",
        "supportsDeveloperRole": False,
        "thinkingFormat": "openai",
        "thinkingTokenBudgetField": "thinking_budget_tokens",
    }
    model = entry["models"][0]
    assert model["id"] == "openuncensored/qwen4-35b-a3b"
    assert model["name"] == "openuncensored/qwen4-35b-a3b (Colab)"
    assert model["contextWindow"] == 131072
    assert model["maxTokens"] == 32768
    assert model["input"] == ["text", "image"]
    assert model["reasoningEfforts"] == {
        "off": None,
        "low": "low",
        "medium": "medium",
        "high": "high",
    }


def test_build_dsh_provider_entry_plain_non_reasoning():
    entry = build_dsh_provider_entry(
        base_url="https://abc.trycloudflare.com/v1",
        api_key_env="COLAB_LLM_API_KEY",
        model_id="plain/chat-model",
        context_window=16384,
        vision=False,
        reasoning=False,
    )
    assert entry["compat"] == {
        "maxTokensField": "max_tokens",
        "supportsDeveloperRole": False,
    }
    model = entry["models"][0]
    assert model["input"] == ["text"]
    assert model["maxTokens"] == 8192
    assert "reasoningEfforts" not in model


def test_update_dsh_credentials_yaml_preserves_records_and_refs(tmp_path):
    creds = tmp_path / ".credentials.yaml"
    creds.write_text(
        "version: 1\n"
        "refs:\n"
        "  DEEPSEEK_API_KEY: ds-1\n"
        "records:\n"
        "  llm-pi-ai/openai-codex:\n"
        "    kind: grant\n"
        "    payload:\n"
        "      type: oauth\n",
        encoding="utf-8",
    )

    out = update_dsh_credentials_yaml(creds, "COLAB_LLM_API_KEY", "sk-session-123")
    assert out == creds
    assert creds.with_suffix(".yaml.bak").exists()

    data = yaml.safe_load(creds.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["refs"]["DEEPSEEK_API_KEY"] == "ds-1"
    assert data["refs"]["COLAB_LLM_API_KEY"] == "sk-session-123"
    assert data["records"]["llm-pi-ai/openai-codex"]["payload"]["type"] == "oauth"


def test_update_dsh_credentials_yaml_rejects_empty_key(tmp_path):
    creds = tmp_path / ".credentials.yaml"
    with pytest.raises(ValueError):
        update_dsh_credentials_yaml(creds, "COLAB_LLM_API_KEY", "")
    with pytest.raises(ValueError):
        update_dsh_credentials_yaml(creds, "COLAB_LLM_API_KEY", "   ")
    assert not creds.exists()


def test_update_dsh_profile_patch_preserves_other_entries_providers_and_js_tags(tmp_path):
    patch = tmp_path / "cordis.patch.yml"
    patch.write_text(
        "- id: plugin-manager\n"
        "  disabled: !!js \"!ctx.get('profileContext')\"\n"
        "- id: llm-pi-ai\n"
        "  config:\n"
        "    providers:\n"
        "      openai:\n"
        "        apiKeyEnv: OPENAI_API_KEY\n",
        encoding="utf-8",
    )

    out = update_dsh_profile_patch(
        patch,
        base_url="https://abc.trycloudflare.com",
        api_key_env="COLAB_LLM_API_KEY",
        model_id="openuncensored/qwen4-35b-a3b",
        context_window=131072,
        vision=True,
        reasoning=True,
    )
    assert out == patch
    assert patch.with_suffix(".yml.bak").exists()

    raw = patch.read_text(encoding="utf-8")
    assert "!!js" in raw
    assert "!ctx.get('profileContext')" in raw
    assert "OPENAI_API_KEY" in raw
    assert "https://abc.trycloudflare.com/v1" in raw
    assert "COLAB_LLM_API_KEY" in raw


def test_update_dsh_config_creates_web_desktop_and_credentials(tmp_path):
    dsh_home = tmp_path / ".dsh"
    creds_path, patch_paths = update_dsh_config(
        dsh_home=dsh_home,
        base_url="https://demo.trycloudflare.com",
        api_key="secret-key",
        model_id="openuncensored/qwen4-35b-a3b",
        context_window=131072,
        vision=True,
        reasoning=True,
    )
    assert creds_path == dsh_home / ".credentials.yaml"
    assert creds_path.exists()
    assert patch_paths == [
        dsh_home / "profiles" / "web" / "cordis.patch.yml",
        dsh_home / "profiles" / "desktop" / "cordis.patch.yml",
    ]
    for p in patch_paths:
        assert p.exists()
        assert "https://demo.trycloudflare.com/v1" in p.read_text(encoding="utf-8")


def test_update_clients_cli_updates_dsh_on_all_and_dsh_only(tmp_path):
    env = dict(**__import__("os").environ)
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)
    env.pop("DSH_HOME", None)

    proc_all = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "secret-key",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "131072",
            "--client",
            "all",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc_all.returncode == 0, proc_all.stderr
    assert (tmp_path / ".dsh" / ".credentials.yaml").exists()
    assert (tmp_path / ".dsh" / "profiles" / "web" / "cordis.patch.yml").exists()
    assert (tmp_path / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml").exists()

    custom_dsh = tmp_path / "custom-dsh"
    proc_dsh = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://other.trycloudflare.com",
            "--api-key",
            "other-key",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "65536",
            "--client",
            "dsh",
            "--dsh-home",
            str(custom_dsh),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc_dsh.returncode == 0, proc_dsh.stderr
    assert (custom_dsh / ".credentials.yaml").exists()
    assert "https://other.trycloudflare.com/v1" in (
        custom_dsh / "profiles" / "web" / "cordis.patch.yml"
    ).read_text(encoding="utf-8")


def test_normalize_anthropic_base_url_strips_v1_and_trailing_slash() -> None:
    assert (
        normalize_anthropic_base_url("https://demo.trycloudflare.com/v1/")
        == "https://demo.trycloudflare.com"
    )
    assert (
        normalize_anthropic_base_url("https://demo.trycloudflare.com/v1")
        == "https://demo.trycloudflare.com"
    )
    assert (
        normalize_anthropic_base_url("https://demo.trycloudflare.com/")
        == "https://demo.trycloudflare.com"
    )


def test_update_claude_code_settings_preserves_existing_keys_and_creates_backup(tmp_path) -> None:
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps({"permissions": {"allow": ["Bash"]}, "env": {"FOO": "bar"}}),
        encoding="utf-8",
    )

    update_claude_code_settings_json(
        config_path=settings,
        base_url="https://demo.trycloudflare.com/v1",
        api_key="tok-123",
        model_id="ista-daslab/qwen4-35b-a3b-gsq-rco",
    )
    backup = settings.with_suffix(".json.bak")
    assert backup.exists()
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["permissions"] == {"allow": ["Bash"]}
    assert data["env"]["FOO"] == "bar"
    assert data["env"]["ANTHROPIC_BASE_URL"] == "https://demo.trycloudflare.com"
    assert data["env"]["ANTHROPIC_AUTH_TOKEN"] == "tok-123"
    assert data["env"]["ANTHROPIC_MODEL"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"
    assert data["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"
    assert data["env"]["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"
    assert data["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "ista-daslab/qwen4-35b-a3b-gsq-rco"


def test_update_clients_cli_updates_claude_on_all_and_claude_only(tmp_path) -> None:
    env = dict(**__import__("os").environ)
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)
    env.pop("DSH_HOME", None)

    proc_all = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://demo.trycloudflare.com/v1",
            "--api-key",
            "secret-key",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "131072",
            "--client",
            "all",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc_all.returncode == 0, proc_all.stderr
    default_claude = tmp_path / ".claude" / "settings.json"
    assert default_claude.exists()
    data_all = json.loads(default_claude.read_text(encoding="utf-8"))
    assert data_all["env"]["ANTHROPIC_BASE_URL"] == "https://demo.trycloudflare.com"

    custom_claude = tmp_path / "custom-claude" / "settings.json"
    proc_claude = subprocess.run(
        [
            sys.executable,
            "scripts/update_clients.py",
            "--url",
            "https://other.trycloudflare.com/v1",
            "--api-key",
            "other-key",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "65536",
            "--client",
            "claude",
            "--claude-settings",
            str(custom_claude),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc_claude.returncode == 0, proc_claude.stderr
    assert custom_claude.exists()
    data_custom = json.loads(custom_claude.read_text(encoding="utf-8"))
    assert data_custom["env"]["ANTHROPIC_BASE_URL"] == "https://other.trycloudflare.com"
    assert data_custom["env"]["ANTHROPIC_AUTH_TOKEN"] == "other-key"


def test_client_config_cli_and_connect_scripts_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    rc = cli_main(
        [
            "--url",
            "https://demo.trycloudflare.com/v1/",
            "--api-key",
            "sk-test-123",
            "--model",
            "owner/model",
            "--ctx",
            "131072",
            "--client",
            "all",
        ]
    )
    assert rc == 0
    assert (tmp_path / ".claude" / "settings.json").exists()
    assert (tmp_path / ".pi" / "agent" / "models.json").exists()
    assert (tmp_path / ".hermes" / "config.yaml").exists()
    assert (tmp_path / ".dsh" / ".credentials.yaml").exists()

    sh_text = Path("scripts/connect.sh").read_text(encoding="utf-8")
    ps_text = Path("scripts/connect.ps1").read_text(encoding="utf-8")
    for text in (sh_text, ps_text):
        assert "archive/refs/heads/main.tar.gz" in text
        assert "colab-llm-connect" in text
        assert "astral.sh/uv/install" in text


def test_connect_cli_autofetches_runtime_config_and_allows_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    from colab_llm.client_config_cli import main as cli_main

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    seen_auth: list[str] = []

    def fake_fetch(base_url: str, bearer_token: str, timeout_s: float = 15.0):
        seen_auth.append(bearer_token)
        return {
            "schema_version": 1,
            "model": "qwen/qwen3-32b",
            "context_window": 98304,
            "max_tokens": 16384,
            "vision": True,
            "reasoning": {
                "supported": True,
                "thinking_format": "openai",
                "level_map": {"off": "none", "low": "low"},
                "budget_field": "thinking_budget_tokens",
                "sampling_by_thinking_level": {"low": {"temperature": 0.4}},
            },
        }

    monkeypatch.setattr("colab_llm.client_config_cli._fetch_remote_runtime_config", fake_fetch)

    rc = cli_main(
        [
            "--url",
            "https://llm.example.com",
            "--api-key",
            "sk-main",
            "--config-key",
            "sk-cfg",
            "--client",
            "pi",
        ]
    )
    assert rc == 0
    assert seen_auth == ["sk-cfg"]
    pi_data = json.loads((tmp_path / ".pi" / "agent" / "models.json").read_text(encoding="utf-8"))
    model = pi_data["providers"]["colab-llm"]["models"][0]
    assert model["id"] == "qwen/qwen3-32b"
    assert model["contextWindow"] == 98304
    assert model["maxTokens"] == 16384
    assert model["input"] == ["text", "image"]
    assert model["thinkingLevelMap"] == {"off": "none", "low": "low"}
    assert model["samplingParamsByThinkingLevel"] == {"low": {"temperature": 0.4}}

    rc2 = cli_main(
        [
            "--url",
            "https://llm.example.com",
            "--api-key",
            "sk-main",
            "--model",
            "override/model",
            "--client",
            "pi",
        ]
    )
    assert rc2 == 0
    assert seen_auth == ["sk-cfg", "sk-main"]
    pi_data2 = json.loads((tmp_path / ".pi" / "agent" / "models.json").read_text(encoding="utf-8"))
    assert pi_data2["providers"]["colab-llm"]["models"][0]["id"] == "override/model"
    assert pi_data2["providers"]["colab-llm"]["models"][0]["contextWindow"] == 98304


def test_fetch_remote_runtime_config_sends_user_agent_and_bearer(monkeypatch) -> None:
    from colab_llm.client_config_cli import _fetch_remote_runtime_config

    seen: dict[str, object] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self) -> bytes:
            return json.dumps({"schema_version": 1, "model": "demo/model"}).encode("utf-8")

    def fake_urlopen(req, timeout=15.0):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return _FakeResp()

    monkeypatch.setattr("colab_llm.client_config_cli.urllib.request.urlopen", fake_urlopen)
    data = _fetch_remote_runtime_config("https://llm.example.com/v1/", "sk-cfg-123")
    assert data == {"schema_version": 1, "model": "demo/model"}
    assert seen["url"] == "https://llm.example.com/v1/colab-config"
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer sk-cfg-123"
    assert headers["accept"] == "application/json"
    assert headers["user-agent"] == "colab-run-llm/1.0"


def test_client_config_cli_engine_profile_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    rc = cli_main(
        [
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "sk-test",
            "--model",
            "openuncensored/qwen4-35b-a3b",
            "--ctx",
            "65536",
            "--profile",
            "openuncensored/qwen4-35b-a3b",
            "--engine",
            "strata",
            "--client",
            "pi",
        ]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "no runnable 'strata' section" in err

    rc_cvec = cli_main(
        [
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "sk-test",
            "--model",
            "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
            "--ctx",
            "65536",
            "--profile",
            "alesha-pro/inkling-2-mini-gsq-rco-uncensored",
            "--engine",
            "strata",
            "--client",
            "pi",
        ]
    )
    assert rc_cvec == 0
    assert "which Strata ignores" in capsys.readouterr().err

    rc_llama_on_strata_only = cli_main(
        [
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "sk-test",
            "--model",
            "sc117/qwen4-35b-a3b-abliterated-strata",
            "--ctx",
            "131072",
            "--profile",
            "sc117/qwen4-35b-a3b-abliterated-strata",
            "--engine",
            "llama.cpp",
            "--client",
            "pi",
        ]
    )
    assert rc_llama_on_strata_only == 0
    assert "no supported 'llama.cpp' tiers" in capsys.readouterr().err

    rc_clean = cli_main(
        [
            "--url",
            "https://demo.trycloudflare.com",
            "--api-key",
            "sk-test",
            "--model",
            "sc117/qwen4-35b-a3b-abliterated-strata",
            "--ctx",
            "131072",
            "--profile",
            "sc117/qwen4-35b-a3b-abliterated-strata",
            "--engine",
            "strata",
            "--client",
            "pi",
        ]
    )
    assert rc_clean == 0
    assert capsys.readouterr().err == ""


def test_client_config_cli_respects_strata_vision_false_and_remote_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import colab_llm.client_config_cli as cli

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    caps_strata = cli._load_profile_capabilities(
        "sc117/qwen4-35b-a3b-abliterated-ud",
        cli._default_profiles_dir(),
        engine="strata",
    )
    assert caps_strata["vision"] is False

    caps_llama = cli._load_profile_capabilities(
        "sc117/qwen4-35b-a3b-abliterated-ud",
        cli._default_profiles_dir(),
        engine="llama.cpp",
    )
    assert caps_llama["vision"] is True

    monkeypatch.setattr(
        cli,
        "_fetch_remote_runtime_config",
        lambda *_args, **_kwargs: {
            "model": "sc117/qwen4-35b-a3b-abliterated-ud",
            "context_window": 131072,
            "engine": "strata",
            "vision": False,
        },
    )
    rc = cli.main(
        [
            "--url",
            "https://example.trycloudflare.com",
            "--api-key",
            "test-key",
            "--profile",
            "sc117/qwen4-35b-a3b-abliterated-ud",
            "--vision",
            "--client",
            "pi",
        ]
    )
    assert rc == 0
    assert "vision=false" in capsys.readouterr().err
