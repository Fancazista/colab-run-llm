$ErrorActionPreference = "Stop"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$HOME\.local\bin;$HOME\.cargo\bin;$env:Path"
}

& uvx --from "https://github.com/Fancazista/colab-run-llm/archive/refs/heads/main.tar.gz" colab-llm-connect @args
exit $LASTEXITCODE
