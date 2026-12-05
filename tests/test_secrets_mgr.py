from colab_llm.secrets_mgr import SessionSecrets, load_session_secrets, redact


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
