import pytest

from mygpr.infrastructure.agents import kimi_code_subscription as subscription


VALID_PROFILE = '''
[providers."managed:kimi-code"]
type = "kimi"
base_url = "https://api.kimi.com/coding/v1"
api_key = ""
oauth = { storage = "file", key = "oauth/kimi-code" }

[models."kimi-code/kimi-for-coding"]
provider = "managed:kimi-code"
model = "kimi-for-coding"

[models."kimi-code/k3"]
provider = "managed:kimi-code"
model = "k3"
'''


@pytest.fixture(autouse=True)
def isolated_executable_lookup(monkeypatch):
    monkeypatch.setattr(subscription, "find_kimi_code_cli", lambda _source=None: "kimi")


def test_environment_is_pinned_to_mygpr_profile_and_drops_routes_and_keys(tmp_path):
    home = tmp_path / "mygpr-kimi"
    environment = subscription.build_kimi_code_environment(
        {
            "PATH": "runtime-path",
            "HTTP_PROXY": "http://proxy.invalid",
            "KIMI_CODE_HOME": str(tmp_path / "global-kimi"),
            "KIMI_API_KEY": "must-not-be-forwarded",
            "KIMI_MODEL_API_KEY": "must-not-be-forwarded",
            "KIMI_CODE_BASE_URL": "https://route.invalid",
            "KIMI_CODE_OAUTH_HOST": "https://oauth.invalid",
            "CUSTOM_API_SECRET": "must-not-be-forwarded",
        },
        home=home,
    )

    assert environment["PATH"] == "runtime-path"
    assert environment["HTTP_PROXY"] == "http://proxy.invalid"
    assert environment["KIMI_CODE_HOME"] == str(home.resolve())
    assert environment["KIMI_DISABLE_TELEMETRY"] == "1"
    assert environment["KIMI_CODE_NO_AUTO_UPDATE"] == "1"
    assert environment["NO_COLOR"] == "1"
    assert not any("KEY" in key or "SECRET" in key for key in environment)
    assert "KIMI_CODE_BASE_URL" not in environment
    assert "KIMI_CODE_OAUTH_HOST" not in environment


def test_absent_profile_is_signed_out_without_an_error(tmp_path):
    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is False
    assert status.configuration_error is False
    assert status.models == ()


def test_official_managed_oauth_profile_exposes_only_nonsecret_model_aliases(tmp_path):
    (tmp_path / "config.toml").write_text(VALID_PROFILE, encoding="utf-8")
    (tmp_path / "credentials").mkdir()
    (tmp_path / "credentials" / "kimi-code.json").write_text("not read", encoding="utf-8")

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is True
    assert status.configuration_error is False
    assert status.models == ("kimi-code/k3", "kimi-code/kimi-for-coding")
    assert subscription.is_kimi_code_logged_in(tmp_path) is True


def test_managed_config_without_local_credential_is_signed_out(tmp_path):
    (tmp_path / "config.toml").write_text(VALID_PROFILE, encoding="utf-8")

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is False
    assert status.configuration_error is False
    assert status.models == ("kimi-code/k3", "kimi-code/kimi-for-coding")


def test_logout_deletes_only_the_mygpr_oauth_credential(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(VALID_PROFILE, encoding="utf-8")
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    credential = credentials / "kimi-code.json"
    credential.write_text("secret", encoding="utf-8")
    unrelated = credentials / "other.json"
    unrelated.write_text("keep", encoding="utf-8")

    subscription.clear_kimi_code_subscription(tmp_path)
    subscription.clear_kimi_code_subscription(tmp_path)

    assert not credential.exists()
    assert config.read_text(encoding="utf-8") == VALID_PROFILE
    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert subscription.is_kimi_code_logged_in(tmp_path) is False


def test_unrelated_custom_kimi_oauth_is_not_the_managed_subscription(tmp_path):
    (tmp_path / "config.toml").write_text(
        '''
[providers.custom]
type = "kimi"
oauth = { storage = "file", key = "custom-oauth" }
''',
        encoding="utf-8",
    )

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is False
    assert status.configuration_error is False


@pytest.mark.parametrize(
    "provider_block",
    [
        '''
[providers."managed:kimi-code"]
type = "kimi"
base_url = "https://route.invalid/coding/v1"
oauth = { storage = "file", key = "oauth/kimi-code" }
''',
        '''
[providers."managed:kimi-code"]
type = "kimi"
api_key = "not-a-subscription"
oauth = { storage = "file", key = "oauth/kimi-code" }
''',
        '''
[providers."managed:kimi-code"]
type = "kimi"
oauth = { storage = "file" }
''',
    ],
)
def test_non_subscription_or_unofficial_managed_config_fails_closed(tmp_path, provider_block):
    (tmp_path / "config.toml").write_text(provider_block, encoding="utf-8")

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is False
    assert status.configuration_error is True


def test_invalid_toml_is_reported_as_a_configuration_error(tmp_path):
    (tmp_path / "config.toml").write_text("not = [valid", encoding="utf-8")

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.oauth_configured is False
    assert status.configuration_error is True


def test_missing_runtime_is_independent_of_saved_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(subscription, "find_kimi_code_cli", lambda _source=None: None)

    status = subscription.inspect_kimi_code_subscription(tmp_path)

    assert status.executable is None
    assert status.oauth_configured is False
