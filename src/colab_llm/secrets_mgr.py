"""Secret loading from Google Colab Secrets with CSPRNG fallback and log redaction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
import secrets
from typing import Literal


@dataclass(frozen=True)
class SessionSecrets:
    """Resolved session credentials (never print raw values)."""

    hf_token: str | None
    api_key: str
    api_key_source: Literal["colab_secret", "env", "generated"]

    def __repr__(self) -> str:
        hf_repr = "'***REDACTED***'" if self.hf_token else "None"
        return (
            f"SessionSecrets(hf_token={hf_repr}, "
            f"api_key='***REDACTED***', "
            f"api_key_source={self.api_key_source!r})"
        )


def _default_colab_getter(name: str) -> str | None:
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        value = userdata.get(name)
    except Exception:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def load_session_secrets(
    colab_userdata_getter: Callable[[str], str | None] | None = None,
) -> SessionSecrets:
    """Load HF_TOKEN and LLM_API_KEY from Colab Secrets, with CSPRNG fallback for API key."""
    getter = colab_userdata_getter if colab_userdata_getter is not None else _default_colab_getter

    hf_token = _clean_secret(getter("HF_TOKEN"))
    colab_api_key = _clean_secret(getter("LLM_API_KEY"))
    if colab_api_key is not None:
        return SessionSecrets(
            hf_token=hf_token,
            api_key=colab_api_key,
            api_key_source="colab_secret",
        )

    env_api_key = _clean_secret(os.environ.get("LLM_API_KEY"))
    if env_api_key is not None:
        return SessionSecrets(
            hf_token=hf_token,
            api_key=env_api_key,
            api_key_source="env",
        )

    return SessionSecrets(
        hf_token=hf_token,
        api_key=secrets.token_urlsafe(32),
        api_key_source="generated",
    )


def redact(text: str, secrets_list: Sequence[str | None]) -> str:
    """Replace all non-empty secret values in text with ***REDACTED***."""
    result = text
    for secret in secrets_list:
        if secret:
            result = result.replace(secret, "***REDACTED***")
    return result
