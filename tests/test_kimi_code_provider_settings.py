import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("qfluentwidgets")

from PyQt6.QtCore import QProcess

from mygpr.infrastructure.agents.kimi_code_subscription import KimiCodeSubscriptionStatus
from ui.widgets import kimi_code_provider_settings as provider_settings


def _status(*, executable="kimi", connected=False, error=False):
    return KimiCodeSubscriptionStatus(
        executable=executable,
        oauth_configured=connected,
        configuration_error=error,
    )


def _widget(qapp, monkeypatch, snapshot):
    monkeypatch.setattr(
        provider_settings,
        "kimi_code_subscription_status",
        lambda: snapshot,
    )
    widget = provider_settings.KimiCodeProviderSettings()
    qapp.processEvents()
    return widget


def test_missing_runtime_disables_login_and_shows_official_guide(qapp, monkeypatch):
    widget = _widget(qapp, monkeypatch, _status(executable=None))
    try:
        assert widget._status.text() == "未找到 Kimi Code CLI"
        assert widget.action_button.isEnabled() is False
        assert "安装指南" in widget._detail.text()
        assert widget._detail.isVisibleTo(widget)
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_local_login_and_configuration_error_are_not_conflated(qapp, monkeypatch):
    connected = _widget(qapp, monkeypatch, _status(connected=True))
    invalid = _widget(qapp, monkeypatch, _status(error=True))
    try:
        assert connected._status.text() == "本地已登录"
        assert connected.action_button.text() == "退出登录"
        assert "首次请求" in connected._status.toolTip()
        assert invalid._status.text() == "配置异常"
        assert invalid.action_button.text() == "重新登录"
    finally:
        connected.shutdown()
        invalid.shutdown()
        connected.deleteLater()
        invalid.deleteLater()


def test_device_authorization_url_and_code_are_rendered_as_escaped_rich_text(qapp, monkeypatch):
    widget = _widget(qapp, monkeypatch, _status())
    try:
        widget._capture_device_code("Verification URL: https://kimi.com/device?from=mygpr")
        widget._capture_device_code("User code: ABCD-1234")
        widget._render_login_instructions()

        assert widget._auth_url == "https://kimi.com/device?from=mygpr"
        assert widget._auth_code == "ABCD-1234"
        assert "打开 Kimi 授权页" in widget._detail.text()
        assert "ABCD-1234" in widget._detail.text()
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_official_login_expiry_message_does_not_replace_user_code(qapp, monkeypatch):
    widget = _widget(qapp, monkeypatch, _status())
    try:
        widget._capture_device_code(
            "Opening browser for Kimi device login: https://kimi.com/device?code=ABCD-1234"
        )
        widget._capture_device_code(
            "If the browser did not open, paste the URL above and enter code: ABCD-1234"
        )
        widget._capture_device_code("Code expires in 900s.")

        assert widget._auth_code == "ABCD-1234"
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_successful_process_completion_refreshes_final_connection_state(qapp, monkeypatch):
    states = {"current": _status()}
    monkeypatch.setattr(
        provider_settings,
        "kimi_code_subscription_status",
        lambda: states["current"],
    )
    widget = provider_settings.KimiCodeProviderSettings()
    changes = []
    widget.connection_changed.connect(lambda: changes.append(True))
    try:
        widget._operation = "login"
        states["current"] = _status(connected=True)

        widget._process.finished.emit(0, QProcess.ExitStatus.NormalExit)

        assert changes == [True]
        assert widget._operation is None
        assert widget._connected is True
        assert widget._status.text() == "本地已登录"
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_logout_clears_only_local_credential_and_notifies_agent(qapp, monkeypatch):
    states = {"current": _status(connected=True)}
    monkeypatch.setattr(
        provider_settings,
        "kimi_code_subscription_status",
        lambda: states["current"],
    )

    def clear_local_credential():
        states["current"] = _status()

    monkeypatch.setattr(
        provider_settings,
        "clear_kimi_code_subscription",
        clear_local_credential,
    )
    widget = provider_settings.KimiCodeProviderSettings()
    changes = []
    widget.connection_changed.connect(lambda: changes.append(True))
    try:
        widget._on_action_clicked()

        assert changes == [True]
        assert widget._connected is False
        assert widget._status.text() == "未连接"
        assert "已退出" in widget._detail.text()
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_failed_local_logout_keeps_connected_state_and_allows_retry(qapp, monkeypatch):
    monkeypatch.setattr(
        provider_settings,
        "clear_kimi_code_subscription",
        lambda: (_ for _ in ()).throw(OSError("locked")),
    )
    widget = _widget(qapp, monkeypatch, _status(connected=True))
    try:
        widget._on_action_clicked()

        assert widget._connected is True
        assert widget._status.text() == "本地已登录"
        assert widget.action_button.isEnabled() is True
        assert "无法删除" in widget._detail.text()
        assert "locked" not in widget._detail.text()
    finally:
        widget.shutdown()
        widget.deleteLater()


def test_failed_login_surfaces_network_recovery_without_raw_diagnostics(qapp, monkeypatch):
    widget = _widget(qapp, monkeypatch, _status())
    try:
        widget._operation = "login"
        widget._diagnostic_tail = "OAuth request failed: fetch failed; token=not-for-display"

        widget._process.finished.emit(1, QProcess.ExitStatus.NormalExit)

        assert widget._status.text() == "未连接"
        assert "检查网络或代理" in widget._detail.text()
        assert "not-for-display" not in widget._detail.text()
    finally:
        widget.shutdown()
        widget.deleteLater()
