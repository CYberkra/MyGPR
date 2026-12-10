"""Shared MyGPR-owned Kimi Code subscription profile and runtime policy."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tomllib
from typing import Mapping


_MANAGED_PROVIDER = "managed:kimi-code"
_CREDENTIAL_FILE = Path("credentials") / "kimi-code.json"
_OFFICIAL_BASE_URLS = frozenset(
    {
        "https://api.kimi.com/coding/v1",
        "https://api.kimi.ai/coding/v1",
    }
)
_ENV_ALLOWLIST = frozenset(
    {
        "all_proxy",
        "appdata",
        "comspec",
        "curl_ca_bundle",
        "home",
        "homedrive",
        "homepath",
        "http_proxy",
        "https_proxy",
        "lang",
        "lc_all",
        "lc_ctype",
        "localappdata",
        "no_proxy",
        "path",
        "pathext",
        "programdata",
        "requests_ca_bundle",
        "ssl_cert_file",
        "systemdrive",
        "systemroot",
        "temp",
        "tmp",
        "tmpdir",
        "userprofile",
        "windir",
        "xdg_cache_home",
        "xdg_config_home",
        "xdg_data_home",
    }
)


@dataclass(frozen=True, slots=True)
class KimiCodeSubscriptionStatus:
    """Non-secret local state; it does not prove token validity or reachability."""

    executable: str | None = None
    oauth_configured: bool = False
    configuration_error: bool = False
    models: tuple[str, ...] = ()


def get_kimi_code_home() -> Path:
    """Return the isolated Kimi Code data root owned by MyGPR."""
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    return base / "MyGPR" / "agents" / "kimi-code"


def ensure_kimi_code_home(home: str | os.PathLike[str] | None = None) -> Path:
    """Create the app-owned Kimi profile with user-only POSIX permissions."""
    profile = Path(home) if home is not None else get_kimi_code_home()
    profile.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        profile.chmod(0o700)
    return profile


def build_kimi_code_environment(
    source: Mapping[str, str] | None = None,
    *,
    home: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Build a restricted environment pinned to MyGPR's official OAuth profile."""
    source = os.environ if source is None else source
    environment = {
        key: str(value)
        for key, value in source.items()
        if key.casefold() in _ENV_ALLOWLIST
    }
    profile = Path(home) if home is not None else get_kimi_code_home()
    environment["KIMI_CODE_HOME"] = str(profile.resolve())
    environment["KIMI_DISABLE_TELEMETRY"] = "1"
    environment["KIMI_CODE_NO_AUTO_UPDATE"] = "1"
    environment["NO_COLOR"] = "1"
    return environment


def find_kimi_code_cli(source: Mapping[str, str] | None = None) -> str | None:
    """Resolve the official Kimi Code CLI without opening its default profile."""
    environment = os.environ if source is None else source
    executable = shutil.which("kimi", path=environment.get("PATH"))
    if executable:
        return executable

    default_cli_bin = Path.home() / ".kimi-code" / "bin"
    for name in ("kimi.exe", "kimi"):
        candidate = default_cli_bin / name
        if candidate.is_file():
            return str(candidate)
    return None


def inspect_kimi_code_subscription(
    home: str | os.PathLike[str] | None = None,
    *,
    source: Mapping[str, str] | None = None,
) -> KimiCodeSubscriptionStatus:
    """Inspect MyGPR's config and credential existence without reading secrets."""
    executable = find_kimi_code_cli(source)
    profile = Path(home) if home is not None else get_kimi_code_home()
    config_path = profile / "config.toml"
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return KimiCodeSubscriptionStatus(executable=executable)
    except (OSError, ValueError):
        return KimiCodeSubscriptionStatus(executable=executable, configuration_error=True)

    providers = config.get("providers", {})
    if not isinstance(providers, dict):
        return KimiCodeSubscriptionStatus(executable=executable, configuration_error=True)
    provider = providers.get(_MANAGED_PROVIDER)
    if provider is None:
        return KimiCodeSubscriptionStatus(executable=executable)
    if not isinstance(provider, dict):
        return KimiCodeSubscriptionStatus(executable=executable, configuration_error=True)

    oauth = provider.get("oauth")
    base_url = provider.get("base_url")
    valid_oauth = (
        provider.get("type") == "kimi"
        and isinstance(oauth, dict)
        and oauth.get("storage") == "file"
        and oauth.get("key") == "oauth/kimi-code"
        and bool(oauth.get("key"))
        and not provider.get("api_key")
        and not provider.get("api_key_env")
    )
    valid_route = base_url is None or (
        isinstance(base_url, str) and base_url.rstrip("/") in _OFFICIAL_BASE_URLS
    )
    if not valid_oauth or not valid_route:
        return KimiCodeSubscriptionStatus(executable=executable, configuration_error=True)

    raw_models = config.get("models", {})
    if not isinstance(raw_models, dict):
        return KimiCodeSubscriptionStatus(executable=executable, configuration_error=True)
    models = tuple(
        sorted(
            str(alias)
            for alias, model in raw_models.items()
            if isinstance(model, dict)
            and model.get("provider") == _MANAGED_PROVIDER
            and isinstance(model.get("model"), str)
            and bool(model.get("model"))
        )
    )
    return KimiCodeSubscriptionStatus(
        executable=executable,
        oauth_configured=(profile / _CREDENTIAL_FILE).is_file(),
        models=models,
    )


def clear_kimi_code_subscription(home: str | os.PathLike[str] | None = None) -> None:
    """Match official /logout: delete only MyGPR's local OAuth token file."""
    profile = Path(home) if home is not None else get_kimi_code_home()
    (profile / _CREDENTIAL_FILE).unlink(missing_ok=True)


def is_kimi_code_logged_in(
    home: str | os.PathLike[str] | None = None,
) -> bool:
    """Compatibility wrapper for callers that only need local OAuth presence."""
    return inspect_kimi_code_subscription(home).oauth_configured


__all__ = [
    "KimiCodeSubscriptionStatus",
    "build_kimi_code_environment",
    "clear_kimi_code_subscription",
    "ensure_kimi_code_home",
    "find_kimi_code_cli",
    "get_kimi_code_home",
    "inspect_kimi_code_subscription",
    "is_kimi_code_logged_in",
]
