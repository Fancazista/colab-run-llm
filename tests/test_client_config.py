import json
import subprocess
import sys

from colab_llm.client_config import (
    HERMES_MIN_CONTEXT,
    build_pi_provider_entry,
    update_hermes_config_yaml,
    update_pi_models_json,
)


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
    assert model["maxTokens"] == 16384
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
    assert model["maxTokens"] == 16384
