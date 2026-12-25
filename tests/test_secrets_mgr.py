import sys
import types

import pytest

from colab_llm.secrets_mgr import (
    SessionSecrets,
    TunnelConfig,
    _default_colab_getter,
    load_session_secrets,
    redact,
)


def test_fallback_generates_strong_api_key_when_missing(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    sec = load_session_secrets(colab_userdata_getter=lambda k: None)
    assert isinstance(sec, SessionSecrets)
    assert sec.hf_token is None
    assert sec.api_key_source == "generated"
    assert len(sec.api_key) >= 40


def test_colab_secrets_take_precedence(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "env_should_not_win")
    store = {"HF_TOKEN": "hf_secret_123", "LLM_API_KEY": "my_fixed_key"}
    sec = load_session_secrets(colab_userdata_getter=store.get)
    assert sec.hf_token == "hf_secret_123"
    assert sec.api_key == "my_fixed_key"
    assert sec.api_key_source == "colab_secret"


def test_redact_masks_all_secrets_in_logs():
    out = redact("Bearer my_fixed_key hf_secret_123", ["my_fixed_key", "hf_secret_123", None, ""])
    assert "my_fixed_key" not in out
    assert "hf_secret_123" not in out
    assert "***REDACTED***" in out


def test_session_secrets_repr_and_str_redact_values():
    sec_with_hf = SessionSecrets(
        hf_token="hf_super_secret_token",
        api_key="sk_super_secret_api_key",
        api_key_source="colab_secret",
    )
    for rendered in (repr(sec_with_hf), str(sec_with_hf)):
        assert "hf_super_secret_token" not in rendered
        assert "sk_super_secret_api_key" not in rendered
        assert "hf_token='***REDACTED***'" in rendered
        assert "api_key='***REDACTED***'" in rendered
        assert "api_key_source='colab_secret'" in rendered

    sec_without_hf = SessionSecrets(
        hf_token=None,
        api_key="sk_generated_secret_key",
        api_key_source="generated",
    )
    for rendered in (repr(sec_without_hf), str(sec_without_hf)):
        assert "sk_generated_secret_key" not in rendered
        assert "hf_token=None" in rendered
        assert "api_key='***REDACTED***'" in rendered
        assert "api_key_source='generated'" in rendered


def test_default_tunnel_config_is_quick_when_no_cf_secrets(monkeypatch):
    monkeypatch.delenv("CF_TUNNEL_TOKEN", raising=False)
    monkeypatch.delenv("CF_TUNNEL_URL", raising=False)
    monkeypatch.delenv("COLAB_CONFIG_KEY", raising=False)
    sec = load_session_secrets(colab_userdata_getter=lambda k: None)
    assert sec.tunnel == TunnelConfig(mode="quick", url=None, token=None)
    assert sec.config_api_key is None
    assert sec.effective_config_api_key == sec.api_key


def test_named_tunnel_config_loads_and_normalizes_url(monkeypatch):
    monkeypatch.delenv("CF_TUNNEL_TOKEN", raising=False)
    monkeypatch.delenv("CF_TUNNEL_URL", raising=False)
    store = {
        "CF_TUNNEL_TOKEN": "cf_tok_secret_value",
        "CF_TUNNEL_URL": "https://llm.example.com/",
        "COLAB_CONFIG_KEY": "cfg_secret_value",
        "LLM_API_KEY": "api_secret_value",
    }
    sec = load_session_secrets(colab_userdata_getter=store.get)
    assert sec.tunnel.mode == "named"
    assert sec.tunnel.url == "https://llm.example.com"
    assert sec.tunnel.token == "cf_tok_secret_value"
    assert sec.config_api_key == "cfg_secret_value"
    assert sec.effective_config_api_key == "cfg_secret_value"
    assert sec.all_redacted() == (
        None,
        "api_secret_value",
        "cf_tok_secret_value",
        "cfg_secret_value",
    )
    rendered = repr(sec)
    assert "cf_tok_secret_value" not in rendered
    assert "cfg_secret_value" not in rendered
    assert "api_secret_value" not in rendered
    assert "mode='named'" in rendered


@pytest.mark.parametrize(
    ("store", "match"),
    [
        ({"CF_TUNNEL_TOKEN": "tok_only"}, "CF_TUNNEL_URL is missing"),
        ({"CF_TUNNEL_URL": "https://llm.example.com"}, "CF_TUNNEL_TOKEN is missing"),
        (
            {"CF_TUNNEL_TOKEN": "tok", "CF_TUNNEL_URL": "http://llm.example.com"},
            "https://",
        ),
    ],
)
def test_partial_or_invalid_named_tunnel_secrets_fail_fast(monkeypatch, store, match):
    monkeypatch.delenv("CF_TUNNEL_TOKEN", raising=False)
    monkeypatch.delenv("CF_TUNNEL_URL", raising=False)
    with pytest.raises(ValueError, match=match):
        load_session_secrets(colab_userdata_getter=store.get)


def test_default_colab_getter_logs_unexpected_error_type(monkeypatch, caplog):
    fake_userdata = types.SimpleNamespace()

    def boom(name: str) -> str:
        raise RuntimeError("secret-value-must-not-leak")

    fake_userdata.get = boom
    fake_colab = types.SimpleNamespace(userdata=fake_userdata)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    with caplog.at_level("WARNING"):
        assert _default_colab_getter("HF_TOKEN") is None
    assert "RuntimeError" in caplog.text
    assert "secret-value-must-not-leak" not in caplog.text
