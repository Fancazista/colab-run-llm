#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pyyaml",
# ]
# ///
"""Cross-platform CLI to update local pi, Hermes Agent, and DeepSeek Harness configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from colab_llm.client_config import (  # noqa: E402
    DEFAULT_THINKING_LEVEL_MAP,
    update_claude_code_settings_json,
    update_dsh_config,
    update_hermes_config_yaml,
    update_pi_models_json,
)


def _load_profile_capabilities(profile_slug: str | None) -> dict[str, Any]:
    """Load optional vision, reasoning, and sampling metadata from a local YAML profile."""
    if not profile_slug:
        return {}
    profile_path = _REPO_ROOT / "profiles" / f"{profile_slug}.yaml"
    if not profile_path.is_file():
        print(
            f"WARNING: Profile YAML not found at {profile_path}; using CLI flags/defaults.",
            file=sys.stderr,
        )
        return {}
    data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    reasoning_cfg = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
    raw_level_map = reasoning_cfg.get("level_map")
    raw_sbtl = data.get("sampling_by_thinking_level")
    return {
        "vision": data.get("mmproj_filename") is not None,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Update local pi (~/.pi/agent/models.json), Hermes (~/.hermes/config.yaml), "
            "DeepSeek Harness (~/.dsh/), and Claude Code (~/.claude/settings.json)."
        )
    )
    parser.add_argument(
        "--url", required=True, help="Cloudflare Quick Tunnel URL (with or without /v1)"
    )
    parser.add_argument("--api-key", required=True, help="Session API key for llama-server")
    parser.add_argument("--model", required=True, help="Model alias exposed by /v1/models")
    parser.add_argument("--ctx", required=True, type=int, help="Per-slot context window in tokens")
    parser.add_argument(
        "--profile",
        default=None,
        help="Optional <owner>/<model> profile slug to auto-load vision/reasoning capabilities",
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
        help="Target client config to update (default: all)",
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

    caps = _load_profile_capabilities(args.profile)
    vision = True if args.vision else bool(caps.get("vision", False))
    reasoning = False if args.no_reasoning else bool(caps.get("reasoning", True))
    thinking_format = str(caps.get("thinking_format", "openai"))
    thinking_level_map = caps.get("thinking_level_map")
    thinking_budget_field = caps.get("thinking_budget_field", "thinking_budget_tokens")
    sampling_by_thinking_level = caps.get("sampling_by_thinking_level")

    home = Path.home()
    if args.client in ("pi", "all"):
        pi_path = home / ".pi" / "agent" / "models.json"
        update_pi_models_json(
            config_path=pi_path,
            base_url=args.url,
            api_key=args.api_key,
            model_id=args.model,
            context_window=args.ctx,
            provider_name=args.provider_name,
            max_tokens=args.max_tokens,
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
            model_id=args.model,
            context_length=args.ctx,
        )
        print(f"Updated Hermes config: {hermes_path}")
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)

    if args.client in ("dsh", "all"):
        creds_path, patch_paths = update_dsh_config(
            dsh_home=args.dsh_home,
            base_url=args.url,
            api_key=args.api_key,
            model_id=args.model,
            context_window=args.ctx,
            provider_name=args.provider_name,
            max_tokens=args.max_tokens,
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
            model_id=args.model,
        )
        print(f"Updated Claude Code settings: {claude_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
