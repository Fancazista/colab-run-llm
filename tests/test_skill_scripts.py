"""Unit tests for hf-gguf-colab-audit skill scripts."""

from __future__ import annotations

import importlib.util
import io
import struct
import urllib.error
from pathlib import Path

import pytest

SCRIPTS_DIR = (
    Path(__file__).resolve().parents[1] / ".agents" / "skills" / "hf-gguf-colab-audit" / "scripts"
)


def _load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GGUF_TYPE_STRING = 8


def _make_minimal_gguf(kv_padding_bytes: int = 0) -> bytes:
    """Build a valid minimal GGUF v3 binary header with 2 key-value entries."""
    parts = [b"GGUF", struct.pack("<IQQ", 3, 0, 2)]
    pad_key = b"tokenizer.ggml.padding"
    parts.append(struct.pack("<Q", len(pad_key)) + pad_key)
    parts.append(struct.pack("<I", GGUF_TYPE_STRING))
    pad_val = b"x" * kv_padding_bytes
    parts.append(struct.pack("<Q", len(pad_val)) + pad_val)
    key = b"general.architecture"
    parts.append(struct.pack("<Q", len(key)) + key)
    parts.append(struct.pack("<I", GGUF_TYPE_STRING))
    val = b"qwen3moe"
    parts.append(struct.pack("<Q", len(val)) + val)
    return b"".join(parts)


def test_resolve_hf_token_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script("inspect_gguf_header")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    (tmp_path / ".env").write_text(
        "# comment\n\nHF_TOKEN='hf_from_dotenv'\n",
        encoding="utf-8",
    )
    cache_token = tmp_path / "hf_cache_token"
    cache_token.write_text("hf_from_cache\n", encoding="utf-8")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.chdir(nested)

    assert mod.resolve_hf_token(cache_token_path=cache_token) == "hf_from_dotenv"

    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    assert mod.resolve_hf_token(cache_token_path=cache_token) == "hf_from_env"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / ".env").unlink()
    assert mod.resolve_hf_token(cache_token_path=cache_token) == "hf_from_cache"


def test_progressive_header_fetch_expands_on_truncated_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script("inspect_gguf_header")
    full_header = _make_minimal_gguf(kv_padding_bytes=5 * 1024 * 1024)
    requested_sizes: list[int] = []

    def fake_fetch_range(url: str, max_bytes: int, token: str | None = None) -> bytes:
        del url, token
        requested_sizes.append(max_bytes)
        return full_header[:max_bytes]

    monkeypatch.setattr(mod, "fetch_range", fake_fetch_range)
    ver, tc, meta, tensors, _ = mod.fetch_and_parse_gguf_header(
        "https://huggingface.co/org/repo/resolve/main/model.gguf"
    )
    assert ver == 3
    assert tc == 0
    assert meta["general.architecture"].startswith("qwen3moe")
    assert tensors == []
    assert requested_sizes == [4 * 1024 * 1024, 16 * 1024 * 1024]


def test_http_401_diagnostic_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script("inspect_gguf_header")

    def fake_fetch_range(url: str, max_bytes: int, token: str | None = None) -> bytes:
        del max_bytes, token
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(mod, "resolve_hf_token", lambda **_: None)
    monkeypatch.setattr(mod, "fetch_range", fake_fetch_range)

    rc = mod.main(
        [
            "inspect_gguf_header.py",
            "--check-compat",
            "mtp",
            "org/private",
            "a.gguf",
            "org/aux",
            "b.gguf",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "401" in err
    assert "HF_TOKEN" in err
    assert ".env" in err
