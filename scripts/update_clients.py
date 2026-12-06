#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pyyaml",
# ]
# ///
"""Cross-platform CLI to update local pi and Hermes Agent configs with a new tunnel URL."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow running directly from repository root without editable install.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from colab_llm.client_config import update_hermes_config_yaml, update_pi_models_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Update local pi (~/.pi/agent/models.json) and Hermes (~/.hermes/config.yaml)."
    )
    parser.add_argument("--url", required=True, help="Cloudflare Quick Tunnel URL (with or without /v1)")
    parser.add_argument("--api-key", required=True, help="Session API key for llama-server")
    parser.add_argument("--model", required=True, help="Model alias exposed by /v1/models")
    parser.add_argument("--ctx", required=True, type=int, help="Per-slot context window in tokens")
    parser.add_argument(
        "--client",
        choices=("pi", "hermes", "all"),
        default="all",
        help="Target client config to update (default: all)",
    )
    parser.add_argument(
        "--provider-name",
        default="colab-llm",
        help="Provider slug inside pi models.json (default: colab-llm)",
    )
    args = parser.parse_args(argv)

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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
