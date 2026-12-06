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


DEFAULT_THINKING_LEVEL_MAP: dict[str, str | None] = {"off": "none", "minimal": None}


def build_pi_provider_entry(
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int,
    max_tokens: int | None = None,
    *,
    vision: bool = False,
    reasoning: bool = True,
    thinking_format: str = "openai",
    thinking_level_map: dict[str, str | None] | None = None,
    thinking_budget_field: str | None = "thinking_budget_tokens",
    sampling_by_thinking_level: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Build a pi custom provider entry compatible with llama-server."""
    ctx_int = int(context_window)
    effective_max_tokens = (
        int(max_tokens)
        if max_tokens is not None
        else min(16384, max(1024, ctx_int // 2))
    )
    compat: dict[str, Any] = {
        "supportsStore": False,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": bool(reasoning),
        "supportsUsageInStreaming": True,
        "maxTokensField": "max_tokens",
    }
    if reasoning:
        compat["thinkingFormat"] = thinking_format
        if thinking_budget_field:
            compat["thinkingTokenBudgetField"] = thinking_budget_field

    model_entry: dict[str, Any] = {
        "id": model_id,
        "name": f"{model_id} (Colab)",
        "reasoning": bool(reasoning),
        "input": ["text", "image"] if vision else ["text"],
        "contextWindow": ctx_int,
        "maxTokens": effective_max_tokens,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }
    if reasoning:
        effective_level_map = (
            dict(thinking_level_map)
            if thinking_level_map is not None
            else dict(DEFAULT_THINKING_LEVEL_MAP)
        )
        if effective_level_map:
            model_entry["thinkingLevelMap"] = effective_level_map
    if sampling_by_thinking_level:
        model_entry["samplingParamsByThinkingLevel"] = {
            str(level): dict(params)
            for level, params in sampling_by_thinking_level.items()
        }

    return {
        "baseUrl": normalize_v1_base_url(base_url),
        "api": "openai-completions",
        "apiKey": api_key,
        "authHeader": True,
        "compat": compat,
        "models": [model_entry],
    }


def update_pi_models_json(
    config_path: Path,
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int,
    provider_name: str = "colab-llm",
    max_tokens: int | None = None,
    *,
    vision: bool = False,
    reasoning: bool = True,
    thinking_format: str = "openai",
    thinking_level_map: dict[str, str | None] | None = None,
    thinking_budget_field: str | None = "thinking_budget_tokens",
    sampling_by_thinking_level: dict[str, dict[str, float]] | None = None,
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
        max_tokens=max_tokens,
        vision=vision,
        reasoning=reasoning,
        thinking_format=thinking_format,
        thinking_level_map=thinking_level_map,
        thinking_budget_field=thinking_budget_field,
        sampling_by_thinking_level=sampling_by_thinking_level,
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
