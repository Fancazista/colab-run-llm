"""Configuration generators and atomic updaters for pi, Hermes Agent, DeepSeek Harness, and Claude Code."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

HERMES_MIN_CONTEXT = 64000
DSH_DEFAULT_PROFILES: tuple[str, ...] = ("web", "desktop")
DSH_DEFAULT_STREAM_IDLE_TIMEOUT_MS = 900_000
_CORDIS_JS_TAG = "tag:yaml.org,2002:js"


class _JsExpr(str):
    """String subclass that preserves Cordis !!js YAML scalar tags during round-tripping."""


class _CordisSafeLoader(yaml.SafeLoader):
    pass


class _CordisSafeDumper(yaml.SafeDumper):
    pass


_CordisSafeLoader.add_constructor(
    _CORDIS_JS_TAG,
    lambda loader, node: _JsExpr(loader.construct_scalar(node)),
)
_CordisSafeDumper.add_representer(
    _JsExpr,
    lambda dumper, data: dumper.represent_scalar(
        _CORDIS_JS_TAG, str(data), style='"' if "'" in str(data) else None
    ),
)


def normalize_v1_base_url(url: str) -> str:
    """Ensure the base URL ends with /v1 without duplicate trailing slashes."""
    clean = url.strip().rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


def normalize_anthropic_base_url(url: str) -> str:
    """Strip trailing slashes and /v1 so the Anthropic SDK appends /v1/messages without duplication."""
    clean = url.strip().rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3].rstrip("/")
    return clean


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
        int(max_tokens) if max_tokens is not None else min(32768, max(1024, ctx_int // 2))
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
            str(level): dict(params) for level, params in sampling_by_thinking_level.items()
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


def resolve_dsh_home(dsh_home: Path | str | None = None) -> Path:
    """Resolve the DeepSeek Harness home directory from dsh_home, then DSH_HOME, then ~/.dsh."""
    if dsh_home is not None:
        return Path(dsh_home).expanduser()
    env_home = os.environ.get("DSH_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".dsh"


def derive_dsh_api_key_env(provider_name: str) -> str:
    """Derive an uppercase credential reference name from a provider slug."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", provider_name).strip("_").upper()
    return f"{cleaned or 'COLAB_LLM'}_API_KEY"


def build_dsh_provider_entry(
    base_url: str,
    api_key_env: str,
    model_id: str,
    context_window: int,
    max_tokens: int | None = None,
    *,
    display_name: str = "Colab LLM",
    vision: bool = False,
    reasoning: bool = True,
    thinking_format: str = "openai",
    thinking_budget_field: str | None = "thinking_budget_tokens",
    stream_idle_timeout_ms: int = DSH_DEFAULT_STREAM_IDLE_TIMEOUT_MS,
) -> dict[str, Any]:
    """Build a DeepSeek Harness dsh-llm-pi-ai provider entry compatible with llama-server."""
    ctx_int = int(context_window)
    effective_max_tokens = (
        int(max_tokens) if max_tokens is not None else min(32768, max(1024, ctx_int // 2))
    )
    compat: dict[str, Any] = {
        "maxTokensField": "max_tokens",
        "supportsDeveloperRole": False,
    }
    if reasoning:
        compat["thinkingFormat"] = thinking_format
        if thinking_budget_field:
            compat["thinkingTokenBudgetField"] = thinking_budget_field

    model_entry: dict[str, Any] = {
        "id": model_id,
        "name": f"{model_id} (Colab)",
        "contextWindow": ctx_int,
        "maxTokens": effective_max_tokens,
        "input": ["text", "image"] if vision else ["text"],
    }
    if reasoning:
        model_entry["reasoningEfforts"] = {
            "off": None,
            "low": "low",
            "medium": "medium",
            "high": "high",
        }

    return {
        "displayName": display_name,
        "apiKeyEnv": api_key_env,
        "api": "openai-completions",
        "baseURL": normalize_v1_base_url(base_url),
        "streamIdleTimeoutMs": int(stream_idle_timeout_ms),
        "compat": compat,
        "models": [model_entry],
    }


def update_dsh_credentials_yaml(
    credentials_path: Path,
    api_key_env: str,
    api_key: str,
) -> Path:
    """Atomically insert or update a credential reference in $DSH_HOME/.credentials.yaml."""
    if not api_key or not api_key.strip():
        raise ValueError("DSH .credentials.yaml does not accept an empty api_key.")

    if credentials_path.exists():
        loaded = yaml.safe_load(credentials_path.read_text(encoding="utf-8"))
        data = loaded if isinstance(loaded, dict) else {}
    else:
        data = {}

    data.setdefault("version", 1)
    refs = data.get("refs")
    if not isinstance(refs, dict):
        refs = {}
        data["refs"] = refs
    refs[api_key_env] = api_key

    rendered = yaml.safe_dump(data, sort_keys=False)
    _atomic_write_text(credentials_path, rendered)
    return credentials_path


def update_dsh_profile_patch(
    patch_path: Path,
    base_url: str,
    api_key_env: str,
    model_id: str,
    context_window: int,
    provider_name: str = "colab-llm",
    max_tokens: int | None = None,
    *,
    display_name: str = "Colab LLM",
    vision: bool = False,
    reasoning: bool = True,
    thinking_format: str = "openai",
    thinking_budget_field: str | None = "thinking_budget_tokens",
) -> Path:
    """Atomically insert or update providers.<provider_name> under llm-pi-ai in a DeepSeek Harness profile patch."""
    if patch_path.exists():
        loaded = yaml.load(patch_path.read_text(encoding="utf-8"), Loader=_CordisSafeLoader)
        entries = loaded if isinstance(loaded, list) else []
    else:
        entries = []

    target_entry: dict[str, Any] | None = None
    for item in entries:
        if isinstance(item, dict) and item.get("id") == "llm-pi-ai":
            target_entry = item
            break

    if target_entry is None:
        target_entry = {"id": "llm-pi-ai", "config": {"providers": {}}}
        entries.append(target_entry)

    cfg = target_entry.get("config")
    if not isinstance(cfg, dict):
        cfg = {}
        target_entry["config"] = cfg

    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers

    providers[provider_name] = build_dsh_provider_entry(
        base_url=base_url,
        api_key_env=api_key_env,
        model_id=model_id,
        context_window=context_window,
        max_tokens=max_tokens,
        display_name=display_name,
        vision=vision,
        reasoning=reasoning,
        thinking_format=thinking_format,
        thinking_budget_field=thinking_budget_field,
    )

    rendered = yaml.dump(entries, Dumper=_CordisSafeDumper, sort_keys=False)
    _atomic_write_text(patch_path, rendered)
    return patch_path


def update_dsh_config(
    dsh_home: Path | str | None,
    base_url: str,
    api_key: str,
    model_id: str,
    context_window: int,
    provider_name: str = "colab-llm",
    max_tokens: int | None = None,
    *,
    profiles: tuple[str, ...] = DSH_DEFAULT_PROFILES,
    display_name: str = "Colab LLM",
    vision: bool = False,
    reasoning: bool = True,
    thinking_format: str = "openai",
    thinking_budget_field: str | None = "thinking_budget_tokens",
) -> tuple[Path, list[Path]]:
    """Atomically update DeepSeek Harness .credentials.yaml and profile cordis.patch.yml files."""
    home_dir = resolve_dsh_home(dsh_home)
    api_key_env = derive_dsh_api_key_env(provider_name)
    creds_path = update_dsh_credentials_yaml(home_dir / ".credentials.yaml", api_key_env, api_key)
    patch_paths: list[Path] = []
    for profile_name in profiles:
        patch_path = home_dir / "profiles" / profile_name / "cordis.patch.yml"
        update_dsh_profile_patch(
            patch_path=patch_path,
            base_url=base_url,
            api_key_env=api_key_env,
            model_id=model_id,
            context_window=context_window,
            provider_name=provider_name,
            max_tokens=max_tokens,
            display_name=display_name,
            vision=vision,
            reasoning=reasoning,
            thinking_format=thinking_format,
            thinking_budget_field=thinking_budget_field,
        )
        patch_paths.append(patch_path)
    return creds_path, patch_paths


def update_claude_code_settings_json(
    config_path: Path,
    base_url: str,
    api_key: str,
    model_id: str,
) -> Path:
    """Atomically update the managed ANTHROPIC_* keys in ~/.claude/settings.json."""
    if config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {config_path}")
    else:
        data = {}

    env_block = data.get("env")
    if env_block is None:
        env_block = {}
    elif not isinstance(env_block, dict):
        raise ValueError(f"Expected 'env' object in {config_path}")

    env_block["ANTHROPIC_BASE_URL"] = normalize_anthropic_base_url(base_url)
    env_block["ANTHROPIC_AUTH_TOKEN"] = api_key
    env_block["ANTHROPIC_MODEL"] = model_id
    env_block["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_id
    env_block["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_id
    env_block["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model_id
    data["env"] = env_block

    _atomic_write_text(config_path, json.dumps(data, indent=2) + "\n")
    return config_path
