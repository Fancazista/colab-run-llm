"""Config generators and atomic updaters for pi (~/.pi/agent/models.json) and Hermes Agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import yaml

HERMES_MIN_CONTEXT = 64000


def normalize_v1_base_url(url: str) -> str:
    """Ensure the base URL ends with /v1 without duplicate trailing slashes."""
    clean = url.strip().rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


def _restrict_file_permissions(path: Path) -> None:
    if os.name == "posix":
        os.chmod(path, 0o600)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, backup)
        _restrict_file_permissions(backup)

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        _restrict_file_permissions(tmp_path)
        os.replace(tmp_path, path)
        _restrict_file_permissions(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_pi_provider_entry(
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Build a pi custom provider entry compatible with llama-server."""
    return {
        "baseUrl": normalize_v1_base_url(base_url),
        "api": "openai-completions",
        "apiKey": api_key,
        "authHeader": True,
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
        },
        "models": [
            {
                "id": model_id,
                "name": f"{model_id} (Colab)",
                "contextWindow": int(context_window),
                "maxTokens": int(max_tokens),
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
        ],
    }


def update_pi_models_json(
    config_path: Path,
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int,
    provider_name: str = "colab-llm",
) -> Path:
    """Atomically update only the target provider in ~/.pi/agent/models.json."""
    if config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    else:
        data = {}

    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        data["providers"] = providers

    providers[provider_name] = build_pi_provider_entry(
        base_url=base_url,
        api_key=api_key,
        model_id=model_id,
        context_window=context_window,
    )
    _atomic_write_text(config_path, json.dumps(data, indent=2) + "\n")
    return config_path


def update_hermes_config_yaml(
    config_path: Path,
    base_url: str,
    api_key: str,
    model_id: str,
    context_length: int,
) -> tuple[Path, list[str]]:
    """Atomically update the 5 managed keys under model: in ~/.hermes/config.yaml."""
    warnings: list[str] = []
    if context_length < HERMES_MIN_CONTEXT:
        warnings.append(
            f"Hermes Agent requires context_length >= {HERMES_MIN_CONTEXT} tokens "
            f"(got {context_length}). Use single mode or a larger GPU."
        )

    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data = loaded if isinstance(loaded, dict) else {}
    else:
        data = {}

    model_block = data.get("model")
    if not isinstance(model_block, dict):
        model_block = {}
    model_block.update(
        {
            "default": model_id,
            "provider": "custom",
            "base_url": normalize_v1_base_url(base_url),
            "api_key": api_key,
            "context_length": int(context_length),
        }
    )
    data["model"] = model_block

    rendered = yaml.safe_dump(data, sort_keys=False)
    _atomic_write_text(config_path, rendered)
    return config_path, warnings
