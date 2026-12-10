"""Settings controls for the isolated Kimi Code subscription login."""

from __future__ import annotations

import html
import re

from PyQt6.QtCore import QProcess, QProcessEnvironment, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import PushButton

from ui.desktop_backend_facade import (
    clear_kimi_code_subscription,
    kimi_code_subscription_status,
    prepare_kimi_code_subscription_process,
)
from ui.widgets.settings_controls import settings_label


_LOGIN_GUIDE_URL = "https://moonshotai.github.io/kimi-code/en/guides/getting-started.html"
_URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_CODE_PATTERN = re.compile(
    r"\b(?:verification\s+|user\s+|device\s+)?code\s*(?:is\s+|[:=]\s*)"
    r"([A-Z0-9][A-Z0-9-]{3,})\b",
    re.IGNORECASE,
)
_ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LOGIN_TIMEOUT_MS = 16 * 60 * 1000


class KimiCodeProviderSettings(QWidget):
    """Start and manage official Kimi Code OAuth in a MyGPR-owned CLI home."""

    connection_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("agentKimiProvider")
        self.setProperty("settingsRole", "row")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._operation: str | None = None
        self._cancel_requested = False
        self._timed_out = False
        self._closing = False
        self._connected = False
        self._configuration_error = False
        self._cli: str | None = None
        self._auth_url = ""
        self._auth_code = ""
        self._output_tail = ""
        self._diagnostic_tail = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        title = settings_label("Kimi Code", "label")
        self._status = settings_label("未连接", "hint")
        self._status.setObjectName("agentKimiStatus")
        row.addWidget(title)
        row.addWidget(self._status)
        row.addStretch(1)

        self._action = PushButton("登录 Kimi Code")
        self._action.setObjectName("agentKimiAction")
        self._action.setAccessibleName("连接或退出 Kimi Code 订阅")
        self._action.clicked.connect(self._on_action_clicked)
        row.addWidget(self._action)
        layout.addLayout(row)

        self._detail = QLabel(self)
        self._detail.setObjectName("agentKimiLoginInstructions")
        self._detail.setWordWrap(True)
        self._detail.setTextFormat(Qt.TextFormat.RichText)
        self._detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self._detail.setOpenExternalLinks(True)
        self._detail.hide()
        layout.addWidget(self._detail)

        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self._process.readyReadStandardError.connect(self._read_login_output)
        self._process.readyReadStandardOutput.connect(self._read_login_output)
        self._process.finished.connect(self._on_process_finished)
        self._process.errorOccurred.connect(self._on_process_error)

        self._operation_timeout = QTimer(self)
        self._operation_timeout.setSingleShot(True)
        self._operation_timeout.timeout.connect(self._on_operation_timeout)
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill_unresponsive_process)
        self.refresh_status()

    @property
    def action_button(self) -> PushButton:
        """Stable focus target used by SettingsPage search."""
        return self._action

    def refresh_status(self) -> None:
        if self._operation is not None or self._closing:
            return
        snapshot = kimi_code_subscription_status()
        self._cli = snapshot.executable
        self._connected = snapshot.oauth_configured
        self._configuration_error = snapshot.configuration_error
        self._detail.hide()
        self._detail.clear()
        self._status.setToolTip("")

        if self._cli is None:
            self._status.setText("未找到 Kimi Code CLI")
            self._action.setText("登录 Kimi Code")
            self._action.setEnabled(False)
            self._set_detail(
                "安装 Kimi Code CLI 后再连接。"
                f'<a href="{_LOGIN_GUIDE_URL}">安装指南</a>'
            )
        elif self._configuration_error:
            self._status.setText("配置异常")
            self._action.setText("重新登录")
            self._action.setEnabled(True)
            self._set_detail("独立 Kimi 配置无效或不是官方订阅路由，请重新登录。")
        elif self._connected:
            self._status.setText("本地已登录")
            self._status.setToolTip("仅表示本地 OAuth 配置存在；首次请求时才会验证订阅、凭据和网络。")
            self._action.setText("退出登录")
            self._action.setEnabled(True)
        else:
            self._status.setText("未连接")
            self._action.setText("登录 Kimi Code")
            self._action.setEnabled(True)

    def _on_action_clicked(self) -> None:
        if self._closing:
            return
        if self._operation == "login":
            self._cancel_login()
            return
        if self._operation is not None:
            return
        if self._cli is None:
            self.refresh_status()
            return
        if self._connected:
            self._logout()
        else:
            self._start_cli()

    def _logout(self) -> None:
        self._action.setEnabled(False)
        try:
            clear_kimi_code_subscription()
        except OSError:
            self.refresh_status()
            self._set_detail("无法删除本地 OAuth 凭据，请检查文件占用或写入权限后重试。")
            return
        self.refresh_status()
        self.connection_changed.emit()
        if not self._connected and not self._configuration_error:
            self._set_detail("已退出 Kimi Code 登录。")

    def _start_cli(self) -> None:
        try:
            home, environment = prepare_kimi_code_subscription_process()
        except OSError:
            self._status.setText("无法创建 Kimi 登录目录")
            self._set_detail("检查 MyGPR 本地应用数据目录的写入权限后重试。")
            return

        self._operation = "login"
        self._cancel_requested = False
        self._timed_out = False
        self._auth_url = ""
        self._auth_code = ""
        self._output_tail = ""
        self._diagnostic_tail = ""
        process_environment = QProcessEnvironment()
        for key, value in environment.items():
            process_environment.insert(str(key), str(value))
        self._process.setProcessEnvironment(process_environment)
        self._process.setWorkingDirectory(str(home))
        self._status.setText("等待设备授权")
        self._action.setText("取消登录")
        self._action.setEnabled(True)
        self._set_detail("授权链接和设备码会显示在这里。")
        self._operation_timeout.start(_LOGIN_TIMEOUT_MS)
        self._process.start(self._cli, ["login"])

    def _read_login_output(self) -> None:
        if self._closing:
            return
        chunks = []
        for data in (
            self._process.readAllStandardError(),
            self._process.readAllStandardOutput(),
        ):
            if data:
                chunks.append(bytes(data).decode("utf-8", errors="replace"))
        if not chunks or self._operation != "login":
            return

        text = _ANSI_PATTERN.sub("", "".join(chunks))
        self._diagnostic_tail = (self._diagnostic_tail + text)[-4000:]
        pending = self._output_tail + text
        lines = pending.splitlines()
        self._output_tail = lines.pop() if lines and not pending.endswith(("\n", "\r")) else ""
        for line in lines:
            self._capture_device_code(line)
        if self._output_tail:
            self._capture_device_code(self._output_tail)
            self._output_tail = self._output_tail[-4096:]
        if self._auth_url or self._auth_code:
            self._render_login_instructions()

    def _flush_login_output(self) -> None:
        self._read_login_output()
        if self._output_tail:
            self._capture_device_code(self._output_tail)
            self._output_tail = ""
            if self._auth_url or self._auth_code:
                self._render_login_instructions()

    def _capture_device_code(self, line: str) -> None:
        urls = _URL_PATTERN.findall(line)
        if urls:
            self._auth_url = urls[-1].rstrip(".,);]")
        without_urls = _URL_PATTERN.sub("", line)
        match = _CODE_PATTERN.search(without_urls)
        if match:
            self._auth_code = match.group(1)

    def _render_login_instructions(self) -> None:
        parts = ["请在浏览器完成 Kimi Code 登录。"]
        if self._auth_url:
            safe_url = html.escape(self._auth_url, quote=True)
            parts.append(f'<a href="{safe_url}">打开 Kimi 授权页</a>')
        if self._auth_code:
            parts.append(f"设备码：<b>{html.escape(self._auth_code)}</b>")
        self._set_detail("<br>".join(parts))

    def _cancel_login(self) -> None:
        self._cancel_requested = True
        self._operation_timeout.stop()
        self._action.setText("正在取消…")
        self._action.setEnabled(False)
        self._process.terminate()
        self._kill_timer.start(1500)

    def _on_operation_timeout(self) -> None:
        if self._operation is None or self._closing:
            return
        self._timed_out = True
        self._status.setText("操作超时")
        self._action.setEnabled(False)
        self._process.terminate()
        self._kill_timer.start(1500)

    def _kill_unresponsive_process(self) -> None:
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()

    def _on_process_finished(self, exit_code: int, exit_status) -> None:
        if self._closing:
            return
        if self._operation == "login":
            self._flush_login_output()
        operation = self._operation
        if operation is None:
            return
        cancelled = self._cancel_requested
        timed_out = self._timed_out
        normal_exit = exit_status == QProcess.ExitStatus.NormalExit
        self._operation_timeout.stop()
        self._kill_timer.stop()
        self._operation = None
        self._cancel_requested = False
        self._timed_out = False
        self.refresh_status()
        self.connection_changed.emit()

        if cancelled:
            self._set_detail("登录已取消。")
            return
        if timed_out:
            self._set_detail("Kimi CLI 未及时结束，请检查网络后重试。")
            return
        if operation == "login":
            if normal_exit and exit_code == 0 and self._connected:
                self._status.setText("本地已登录")
            else:
                self._status.setText("配置异常" if self._configuration_error else "未连接")
                self._set_detail(self._failure_detail())

    def _on_process_error(self, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart or self._operation is None:
            return
        self._operation_timeout.stop()
        self._kill_timer.stop()
        self._operation = None
        self._cancel_requested = False
        self._timed_out = False
        self.refresh_status()
        self._status.setText("无法启动 Kimi Code CLI")
        self._set_detail("请确认 Kimi Code CLI 已安装并可从 MyGPR 启动。")

    def _failure_detail(self) -> str:
        diagnostic = self._diagnostic_tail.casefold()
        if any(word in diagnostic for word in ("fetch failed", "network", "enotfound", "econn")):
            return "无法连接 Kimi 服务，请检查网络或代理后重试。"
        if "denied" in diagnostic or "拒绝" in diagnostic:
            return "授权被拒绝，请重新登录并在浏览器中确认授权。"
        if "timed out" in diagnostic or "timeout" in diagnostic or "超时" in diagnostic:
            return "授权已超时，请重新登录并完成浏览器确认。"
        return "登录未完成，请检查 Kimi Code CLI、网络和订阅账号后重试。"

    def shutdown(self) -> None:
        """Stop an in-flight official CLI before its Qt owner is destroyed."""
        if self._closing:
            return
        self._closing = True
        self._operation_timeout.stop()
        self._kill_timer.stop()
        self._operation = None
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.terminate()
            if not self._process.waitForFinished(300):
                self._process.kill()
                self._process.waitForFinished(1000)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.shutdown()
        super().closeEvent(event)

    def _set_detail(self, text: str) -> None:
        if self._closing:
            return
        self._detail.setText(text)
        self._detail.show()
