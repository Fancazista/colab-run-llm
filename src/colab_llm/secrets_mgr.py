"""Secret loading from Google Colab Secrets with CSPRNG fallback and log redaction."""

from __future__ import annotations

import logging
import os
import secrets
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

TunnelMode = Literal["quick", "named"]
_EXPECTED_COLAB_SECRET_ERRORS = frozenset(
    {"SecretNotFoundError", "NotebookAccessError", "TimeoutException"}
)
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TunnelConfig:
    """Resolved Cloudflare tunnel configuration. The token is redacted in repr."""

    mode: TunnelMode = "quick"
    url: str | None = None
    token: str | None = None

    def __repr__(self) -> str:
        tok_repr = "'***REDACTED***'" if self.token else "None"
        return f"TunnelConfig(mode={self.mode!r}, url={self.url!r}, token={tok_repr})"


@dataclass(frozen=True)
class SessionSecrets:
    """Resolved session credentials. Do not print raw values."""

    hf_token: str | None
    api_key: str
    api_key_source: Literal["colab_secret", "env", "generated"]
    tunnel: TunnelConfig = field(default_factory=TunnelConfig)
    config_api_key: str | None = None

    @property
    def effective_config_api_key(self) -> str:
        return self.config_api_key or self.api_key

    def all_redacted(self) -> tuple[str | None, ...]:
        return (self.hf_token, self.api_key, self.tunnel.token, self.config_api_key)

    def __repr__(self) -> str:
        hf_repr = "'***REDACTED***'" if self.hf_token else "None"
        cfg_repr = "'***REDACTED***'" if self.config_api_key else "None"
        return (
            f"SessionSecrets(hf_token={hf_repr}, "
            f"api_key='***REDACTED***', "
            f"api_key_source={self.api_key_source!r}, "
            f"tunnel={self.tunnel!r}, "
            f"config_api_key={cfg_repr})"
        )


def _default_colab_getter(name: str) -> str | None:
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        value = userdata.get(name)
    except Exception as exc:
        if type(exc).__name__ not in _EXPECTED_COLAB_SECRET_ERRORS:
            _logger.warning("Colab userdata.get(%s) failed: %s", name, type(exc).__name__)
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _get_secret_with_env_fallback(getter: Callable[[str], str | None], name: str) -> str | None:
    value = _clean_secret(getter(name))
    if value is not None:
        return value
    return _clean_secret(os.environ.get(name))


def _normalize_tunnel_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(
            f"Invalid CF_TUNNEL_URL {raw_url!r}: expected an https:// URL with a hostname"
        )
    return cleaned


def _resolve_tunnel_config(getter: Callable[[str], str | None]) -> TunnelConfig:
    token = _get_secret_with_env_fallback(getter, "CF_TUNNEL_TOKEN")
    raw_url = _get_secret_with_env_fallback(getter, "CF_TUNNEL_URL")
    if token is None and raw_url is None:
        return TunnelConfig(mode="quick")
    if token is None:
        raise ValueError("CF_TUNNEL_URL is set, but CF_TUNNEL_TOKEN is missing.")
    if raw_url is None:
        raise ValueError("CF_TUNNEL_TOKEN is set, but CF_TUNNEL_URL is missing.")
    return TunnelConfig(mode="named", url=_normalize_tunnel_url(raw_url), token=token)


def load_session_secrets(
    colab_userdata_getter: Callable[[str], str | None] | None = None,
) -> SessionSecrets:
    """Load session secrets from Colab Secrets, with environment variable and CSPRNG fallbacks."""
    getter = colab_userdata_getter if colab_userdata_getter is not None else _default_colab_getter

    hf_token = _clean_secret(getter("HF_TOKEN"))
    tunnel = _resolve_tunnel_config(getter)
    config_api_key = _get_secret_with_env_fallback(getter, "COLAB_CONFIG_KEY")

    colab_api_key = _clean_secret(getter("LLM_API_KEY"))
    if colab_api_key is not None:
        return SessionSecrets(
            hf_token=hf_token,
            api_key=colab_api_key,
            api_key_source="colab_secret",
            tunnel=tunnel,
            config_api_key=config_api_key,
        )

    env_api_key = _clean_secret(os.environ.get("LLM_API_KEY"))
    if env_api_key is not None:
        return SessionSecrets(
            hf_token=hf_token,
            api_key=env_api_key,
            api_key_source="env",
            tunnel=tunnel,
            config_api_key=config_api_key,
        )

    return SessionSecrets(
        hf_token=hf_token,
        api_key=secrets.token_urlsafe(32),
        api_key_source="generated",
        tunnel=tunnel,
        config_api_key=config_api_key,
    )


def redact(text: str, secrets_list: Sequence[str | None]) -> str:
    """Replace all non-empty secret values in text with ***REDACTED***."""
    result = text
    for secret in secrets_list:
        if secret:
            result = result.replace(secret, "***REDACTED***")
    return result
