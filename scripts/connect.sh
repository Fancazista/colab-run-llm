#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

exec uvx --from "https://github.com/Fancazista/colab-run-llm/archive/refs/heads/main.tar.gz" colab-llm-connect "$@"
