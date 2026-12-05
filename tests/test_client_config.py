import json
import subprocess
import sys

from colab_llm.client_config import (
    HERMES_MIN_CONTEXT,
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
    assert provider["compat"]["supportsDeveloperRole"] is False
    assert provider["compat"]["supportsReasoningEffort"] is False
    assert provider["models"][0]["id"] == "qwen4-35b-a3b"
    assert provider["models"][0]["contextWindow"] == 65536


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
