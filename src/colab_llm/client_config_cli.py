from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from colab_llm.client_config import (
    DEFAULT_THINKING_LEVEL_MAP,
    normalize_anthropic_base_url,
    update_claude_code_settings_json,
    update_dsh_config,
    update_hermes_config_yaml,
    update_pi_models_json,
)
from colab_llm.meta import AUTHOR_NAME, REPO_URL
from colab_llm.profiles import resolve_effective_vision


def _fetch_remote_runtime_config(
    base_url: str,
    bearer_token: str,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    root = normalize_anthropic_base_url(base_url)
    url = f"{root}/v1/colab-config"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {bearer_token}",
            "Accept": "application/json",
            "User-Agent": "colab-run-llm/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"Failed to fetch {url}: HTTP {exc.code}. "
            "Check --api-key and --config-key, and verify that the Colab tunnel is running."
        ) from exc
    except (OSError, urllib.error.URLError) as exc:
        raise SystemExit(f"Failed to fetch {url}: {exc}") from exc
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise SystemExit(f"Invalid JSON payload from {url}: expected an object.")
    return data


def _strata_block_runnable(data: dict[str, Any]) -> bool:
    strata_cfg = data.get("strata")
    if not isinstance(strata_cfg, dict) or not strata_cfg:
        return False
    if strata_cfg.get("family") == "qwen4-35b-a3b":
        return "build_prefix" in strata_cfg
    return True


def _has_supported_tiers(tiers: Any) -> bool:
    if not isinstance(tiers, dict):
        return False
    return any(
        isinstance(modes, dict)
        and (
            (isinstance(modes.get("single"), dict) and modes["single"].get("supported"))
            or (isinstance(modes.get("parallel"), dict) and modes["parallel"].get("supported"))
        )
        for modes in tiers.values()
    )


def _load_profile_capabilities(
    profile_slug: str | None,
    profiles_dir: Path | None,
    *,
    engine: str | None = None,
) -> dict[str, Any]:
    if not profile_slug or profiles_dir is None:
        return {}
    profile_path = profiles_dir / f"{profile_slug}.yaml"
    if not profile_path.is_file():
        print(
            f"WARNING: Profile YAML not found at {profile_path}; using CLI flags/defaults.",
            file=sys.stderr,
        )
        return {}
    data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    if engine == "strata":
        if not _strata_block_runnable(data):
            print(
                f"WARNING: Profile {profile_slug!r} has no runnable 'strata' section; "
                "check --engine and --ctx.",
                file=sys.stderr,
            )
        if data.get("control_vector_filename"):
            print(
                f"WARNING: Profile {profile_slug!r} uses a control vector, which Strata ignores.",
                file=sys.stderr,
            )
    elif engine == "llama.cpp" and not _has_supported_tiers(data.get("tiers")):
        print(
            f"WARNING: Profile {profile_slug!r} has no supported 'llama.cpp' tiers; "
            "use --engine strata.",
            file=sys.stderr,
        )
    strata_cfg = data.get("strata") if isinstance(data.get("strata"), dict) else {}
    effective_engine = "strata" if engine == "strata" else "llama.cpp"
    effective_vision = resolve_effective_vision(
        has_mmproj=data.get("mmproj_filename") is not None,
        engine=effective_engine,
        strata_vision=strata_cfg.get("vision")
        if isinstance(strata_cfg.get("vision"), bool)
        else None,
    )
    reasoning_cfg = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
    raw_level_map = reasoning_cfg.get("level_map")
    raw_sbtl = data.get("sampling_by_thinking_level")
    return {
        "vision": effective_vision,
        "reasoning": bool(reasoning_cfg.get("supported", True)),
        "thinking_format": str(reasoning_cfg.get("thinking_format", "openai")),
        "thinking_level_map": dict(raw_level_map)
        if isinstance(raw_level_map, dict)
        else dict(DEFAULT_THINKING_LEVEL_MAP),
        "thinking_budget_field": reasoning_cfg.get("budget_field", "thinking_budget_tokens"),
        "sampling_by_thinking_level": (
            {
                str(lvl): {str(k): float(v) for k, v in p.items()}
                for lvl, p in raw_sbtl.items()
                if isinstance(p, dict)
            }
            if isinstance(raw_sbtl, dict)
            else None
        ),
    }


def _default_profiles_dir() -> Path | None:
    candidate = Path.cwd() / "profiles"
    if candidate.is_dir():
        return candidate
    repo_candidate = Path(__file__).resolve().parents[2] / "profiles"
    return repo_candidate if repo_candidate.is_dir() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Update local pi (~/.pi/agent/models.json), Hermes (~/.hermes/config.yaml), "
            "DeepSeek Harness (~/.dsh/), and Claude Code (~/.claude/settings.json)."
        )
    )
    parser.add_argument("--url", required=True, help="Cloudflare Tunnel URL (with or without /v1)")
    parser.add_argument("--api-key", required=True, help="Session API key for the proxy and engine")
    parser.add_argument(
        "--config-key",
        default=None,
        help="Dedicated Bearer key for /v1/colab-config. Defaults to --api-key.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model alias returned by /v1/models. Fetched from /v1/colab-config when omitted.",
    )
    parser.add_argument(
        "--ctx",
        default=None,
        type=int,
        help="Per-slot context window in tokens. Fetched from /v1/colab-config when omitted.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile slug (<owner>/<model>) used to load vision and reasoning capabilities",
    )
    parser.add_argument(
        "--engine",
        choices=("llama.cpp", "strata"),
        default=None,
        help=(
            "Backend engine ('llama.cpp' or 'strata') for --profile checks "
            "when /v1/colab-config is skipped"
        ),
    )
    parser.add_argument(
        "--vision", action="store_true", help="Enable image input in pi models.json"
    )
    parser.add_argument(
        "--no-reasoning", action="store_true", help="Disable reasoning support in pi models.json"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Maximum output tokens for pi models.json"
    )
    parser.add_argument(
        "--client",
        choices=("pi", "hermes", "dsh", "claude", "all"),
        default="all",
        help="Target client configuration to update (default: all)",
    )
    parser.add_argument(
        "--provider-name",
        default="colab-llm",
        help="Provider slug inside pi models.json and DSH cordis.patch.yml (default: colab-llm)",
    )
    parser.add_argument(
        "--dsh-home",
        default=None,
        help="Override DeepSeek Harness home directory (default: $DSH_HOME or ~/.dsh)",
    )
    parser.add_argument(
        "--claude-settings",
        default=None,
        help="Override Claude Code settings.json path (default: ~/.claude/settings.json)",
    )
    args = parser.parse_args(argv)

    remote_cfg: dict[str, Any] = {}
    if args.model is None or args.ctx is None:
        remote_cfg = _fetch_remote_runtime_config(args.url, args.config_key or args.api_key)

    model_id = args.model or remote_cfg.get("model")
    raw_ctx = args.ctx if args.ctx is not None else remote_cfg.get("context_window")
    if not isinstance(model_id, str) or not model_id.strip():
        raise SystemExit("Could not determine --model from CLI or /v1/colab-config.")
    if not isinstance(raw_ctx, int) or raw_ctx <= 0:
        raise SystemExit("Could not determine --ctx from CLI or /v1/colab-config.")
    ctx_window = int(raw_ctx)

    remote_reasoning = (
        remote_cfg.get("reasoning") if isinstance(remote_cfg.get("reasoning"), dict) else {}
    )
    caps = _load_profile_capabilities(
        args.profile,
        _default_profiles_dir(),
        engine=args.engine or remote_cfg.get("engine"),
    )
    remote_vision = remote_cfg.get("vision") if isinstance(remote_cfg.get("vision"), bool) else None
    if args.vision:
        if remote_vision is False:
            print(
                "WARNING: --vision was passed, but the running server reports vision=false; "
                "image requests will fail with HTTP 400.",
                file=sys.stderr,
            )
        vision = True
    elif remote_vision is not None:
        vision = remote_vision
    else:
        vision = bool(caps.get("vision", False))
    reasoning = (
        False
        if args.no_reasoning
        else bool(caps.get("reasoning", remote_reasoning.get("supported", True)))
    )
    thinking_format = str(
        caps.get("thinking_format", remote_reasoning.get("thinking_format", "openai"))
    )
    thinking_level_map = caps.get("thinking_level_map", remote_reasoning.get("level_map"))
    thinking_budget_field = caps.get(
        "thinking_budget_field",
        remote_reasoning.get("budget_field", "thinking_budget_tokens"),
    )
    sampling_by_thinking_level = caps.get(
        "sampling_by_thinking_level",
        remote_reasoning.get("sampling_by_thinking_level"),
    )
    max_tokens = (
        args.max_tokens
        if args.max_tokens is not None
        else (
            int(remote_cfg["max_tokens"]) if isinstance(remote_cfg.get("max_tokens"), int) else None
        )
    )

    home = Path.home()
    if args.client in ("pi", "all"):
        pi_path = home / ".pi" / "agent" / "models.json"
        update_pi_models_json(
            config_path=pi_path,
            base_url=args.url,
            api_key=args.api_key,
            model_id=model_id,
            context_window=ctx_window,
            provider_name=args.provider_name,
            max_tokens=max_tokens,
            vision=vision,
            reasoning=reasoning,
            thinking_format=thinking_format,
            thinking_level_map=thinking_level_map,
            thinking_budget_field=thinking_budget_field,
            sampling_by_thinking_level=sampling_by_thinking_level,
        )
        print(f"Updated pi config: {pi_path}")

    if args.client in ("hermes", "all"):
        hermes_path = home / ".hermes" / "config.yaml"
        _, warnings = update_hermes_config_yaml(
            config_path=hermes_path,
            base_url=args.url,
            api_key=args.api_key,
            model_id=model_id,
            context_length=ctx_window,
        )
        print(f"Updated Hermes config: {hermes_path}")
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)

    if args.client in ("dsh", "all"):
        creds_path, patch_paths = update_dsh_config(
            dsh_home=args.dsh_home,
            base_url=args.url,
            api_key=args.api_key,
            model_id=model_id,
            context_window=ctx_window,
            provider_name=args.provider_name,
            max_tokens=max_tokens,
            vision=vision,
            reasoning=reasoning,
            thinking_format=thinking_format,
            thinking_budget_field=thinking_budget_field,
        )
        print(f"Updated DeepSeek Harness credentials: {creds_path}")
        for patch_path in patch_paths:
            print(f"Updated DeepSeek Harness profile patch: {patch_path}")

    if args.client in ("claude", "all"):
        claude_path = (
            Path(args.claude_settings)
            if args.claude_settings
            else home / ".claude" / "settings.json"
        )
        update_claude_code_settings_json(
            config_path=claude_path,
            base_url=args.url,
            api_key=args.api_key,
            model_id=model_id,
        )
        print(f"Updated Claude Code settings: {claude_path}")

    print(f"Built by {AUTHOR_NAME}. If colab-run-llm helped, star {REPO_URL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
