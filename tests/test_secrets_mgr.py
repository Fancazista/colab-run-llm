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
