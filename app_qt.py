# -*- coding: utf-8 -*-
"""MyGPR Qt 前端入口（SPEC §0/§8）。

启动流程：QApplication → apply_theme(设置主题，树空时零成本) → MyGPRMainWindow

``--smoke``：3 秒后开始依次截取主窗口、五个导航页和 Agent 抽屉，保存到
系统临时目录下的 ``mygpr_shots/``（可由 ``MYGPR_SMOKE_SHOTS_DIR`` 覆盖），
截图和检查全部成功后以退出码 0 退出。
"""
import argparse
from pathlib import Path
import logging
import os
import platform
import sys
import tempfile
import time

# Python <3.11 没有 enum.StrEnum；给全局 enum 模块补一个最低限度兼容实现，
# 让 core / domain 各模块的 `from enum import StrEnum` 能直接工作。
try:
    from enum import StrEnum
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import enum

    class StrEnum(str, enum.Enum):
        def __str__(self) -> str:
            return self.value

    enum.StrEnum = StrEnum

# 禁用 Qt6 的 Windows 系统深色模式自动接管：否则在系统深色模式下 Qt 会
# 反复用系统深色 palette 覆盖应用 palette，浅色主题下原生控件（表格/列表/
# 下拉框）仍是深色。禁用后由 theme_helpers.apply_theme 显式 setPalette，
# 深浅主题完全由应用内设置决定，跨机器表现一致。
if sys.platform == "win32":
    os.environ.setdefault('QT_QPA_PLATFORM', 'windows:darkmode=0')

from PyQt6.QtCore import QtMsgType, QTimer, qInstallMessageHandler
from PyQt6.QtWidgets import QApplication
from core.observability import (configure_structured_logging,
                                install_global_exception_hooks)
from ui import constants
from ui.main_window import MyGPRMainWindow, PlaceholderPage
from ui.settings_manager import SettingsManager
from ui.theme_helpers import apply_theme, ui_font

# Keep smoke artifacts outside the installation directory and avoid the
# POSIX-only /tmp path when validating Windows packages.  CI can override it.
SMOKE_SHOTS_DIR = os.environ.get(
    'MYGPR_SMOKE_SHOTS_DIR', os.path.join(tempfile.gettempdir(), 'mygpr_shots'))
SMOKE_DELAY_MS = 3000
SMOKE_BACKEND_TIMEOUT_MS = 5000


def _setup_diagnostics() -> None:
    """接入 core.observability：崩溃捕获 + 结构化事件日志 + Qt 消息转发。

    产物（均写入 ``core.app_paths`` 决定的 MyGPR 日志目录）：
    - ``crash-*.json``      未捕获 Python 异常报告（含 traceback）；
    - ``native-crash.log``  faulthandler 捕获的原生崩溃堆栈（段错误等）；
    - ``mygpr-events.jsonl`` 结构化事件（启动/退出/Qt 警告/各模块日志）。

    日志里出现 ``app start`` 而无 ``app exit`` 即上次运行是崩溃退出。
    """
    install_global_exception_hooks(constants.LOG_DIR)
    configure_structured_logging(constants.LOG_DIR)

    # 各模块 logger（ui.widgets.* 等）默认 propagate 到 root——把 mygpr
    # 的文件 handler 挂到 root，让所有模块日志都落进同一个 jsonl；
    # mygpr 自身关掉 propagate 防双写。
    mygpr_logger = logging.getLogger('mygpr')
    root_logger = logging.getLogger()
    for handler in mygpr_logger.handlers:
        if handler not in root_logger.handlers:
            root_logger.addHandler(handler)
    mygpr_logger.propagate = False
    if root_logger.level in (logging.NOTSET,) or root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)

    def _qt_message_handler(mode, context, message) -> None:
        qt_logger = logging.getLogger('mygpr.qt')
        location = f'{context.file}:{context.line}' if context.file else ''
        if mode in (QtMsgType.QtDebugMsg, QtMsgType.QtInfoMsg):
            qt_logger.debug('qt %s %s', message, location)
        elif mode == QtMsgType.QtWarningMsg:
            qt_logger.warning('qt %s %s', message, location)
        else:
            qt_logger.error('qt %s %s', message, location)

    qInstallMessageHandler(_qt_message_handler)

    logging.getLogger('mygpr.app').info(
        'app start python=%s platform=%s pid=%s',
        sys.version.split()[0], platform.platform(), os.getpid())


def _load_offscreen_fonts() -> None:
    """The Windows offscreen platform can start with an empty font database."""
    from PyQt6.QtCore import QStandardPaths
    from PyQt6.QtGui import QFontDatabase

    if QFontDatabase.families(QFontDatabase.WritingSystem.SimplifiedChinese):
        return
    for directory in QStandardPaths.standardLocations(QStandardPaths.StandardLocation.FontsLocation):
        for name in ('msyh.ttc', 'msyhbd.ttc', 'simsun.ttc', 'segoeui.ttf', 'seguisb.ttf', 'consola.ttf'):
            font = Path(directory) / name
            if font.is_file():
                QFontDatabase.addApplicationFont(str(font))


def _run_smoke(window: MyGPRMainWindow) -> None:
    """截图全部导航页、Agent 抽屉和整体窗口，并做结构性断言。

    断言内容：
    - 页面数量与命名符合预期；
    - 没有页面降级为 PlaceholderPage；
    - ProjectController / ProcessingController 已成功加载；
    - 后端在超时前进入 ready 状态。

    任一断言失败均以非 0 退出码终止，避免“页面建设中”也被判定为成功。
    """
    from ui.motion import MAX_DURATION_MS

    app = QApplication.instance()
    saved = []
    errors = []

    def finish():
        for path in saved:
            print(f'[smoke] saved: {path}')
        for err in errors:
            print(f'[smoke] FAIL: {err}', file=sys.stderr)
        if not errors:
            print(f'[smoke] OK, {len(saved)} screenshots -> {SMOKE_SHOTS_DIR}')
        window.close()
        app.exit(1 if errors else 0)

    try:
        os.makedirs(SMOKE_SHOTS_DIR, exist_ok=True)
    except OSError as exc:
        errors.append(str(exc))
        finish()
        return

    window.ensure_pages_ready()
    expected_names = [
        'projectInterface', 'processingInterface',
        'interpretationInterface', 'spatialInterface', 'settingsInterface',
    ]

    # 1) 页面数量与命名（集合比较：非首屏页为空闲预热构造，插入顺序不等于页签顺序）
    actual_names = list(window.pages.keys())
    if sorted(actual_names) != sorted(expected_names):
        errors.append(
            f'页面列表不匹配: expected={expected_names}, actual={actual_names}')

    # 2) 没有占位页
    placeholder_names = [
        name for name, page in window.pages.items()
        if isinstance(page, PlaceholderPage)
    ]
    if placeholder_names:
        errors.append(f'以下页面降级为占位页: {placeholder_names}')

    if window._agent_drawer is None or isinstance(window._agent_drawer, PlaceholderPage):
        errors.append('Agent 抽屉未加载')

    # 3) 核心 Controller 已加载
    if window.project_controller is None:
        errors.append('ProjectController 未加载')
    if window.processing_controller is None:
        errors.append('ProcessingController 未加载')
    if window._agent_drawer is None:
        errors.append('Agent 抽屉未加载')

    if errors:
        finish()
        return

    # Keep the installer image names while exercising the real drawer. Do not
    # save a temporary open/closed state as the user's workspace preference.
    scenes = [(f'page_{key}', key, False) for key in expected_names]
    scenes.extend([('page_agentInterface', 'projectInterface', True),
                   ('window_overall', 'projectInterface', False)])

    def advance():
        if not scenes:
            finish()
            return
        name, key, show_agent = scenes.pop(0)
        page = window.pages[key]
        window.switchTo(page)
        window._set_agent_drawer_open(show_agent, remember=False, animate=False)

        def capture():
            path = os.path.join(SMOKE_SHOTS_DIR, name + '.png')
            if (window.stackedWidget.currentWidget() is not page
                    or window._top_nav.currentRouteKey() != key
                    or window._agent_drawer.isVisible() != show_agent):
                errors.append(f'截图时页面或抽屉未就绪：{name}')
            elif window.grab().save(path):
                saved.append(path)
            else:
                errors.append(f'截图写入失败：{path}')
            advance()

        # Give the active marker and empty-state artwork their full timeline
        # without sleeping on the GUI thread or processing nested input events.
        QTimer.singleShot(MAX_DURATION_MS + 60, capture)

    # Keep Qt processing the real backend's startup signals until ready.
    deadline = time.monotonic() + SMOKE_BACKEND_TIMEOUT_MS / 1000

    def begin_when_ready():
        if window._backend_ready:
            advance()
        elif time.monotonic() >= deadline:
            errors.append(f'后端未在 {SMOKE_BACKEND_TIMEOUT_MS}ms 内就绪')
            finish()
        else:
            QTimer.singleShot(100, begin_when_ready)

    begin_when_ready()


def main() -> int:
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QGuiApplication
        from PyQt6.QtWidgets import QApplication
        import qfluentwidgets  # noqa: F401 — 依赖在位检测（依赖缺失给出安装提示）
    except ImportError as exc:
        print(
            "ERROR: MyGPR GUI dependencies are not installed.\n"
            "Install them with: pip install -e '.[gui]'",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    _setup_diagnostics()

    parser = argparse.ArgumentParser(description=constants.APP_NAME)
    parser.add_argument('--smoke', action='store_true',
                        help='3s 后开始截图五个页面、Agent 抽屉和整体窗口（目录可由 MYGPR_SMOKE_SHOTS_DIR 覆盖）并退出')
    parser.add_argument('--live-session', type=Path, help='打开当前 CDUT 采集的临时实时会话')
    args, _ = parser.parse_known_args()
    if args.smoke and args.live_session is not None:
        parser.error('--smoke 与 --live-session 不能同时使用')

    # 高 DPI 自适应：125%/150% 等系统缩放下按真实比例换算逻辑像素，
    # 避免默认取整策略（150%→200%）把可用逻辑空间减半、按钮被挤出屏幕。
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)
    app.setApplicationName('MyGPR')
    if args.smoke and sys.platform == 'win32' and app.platformName() == 'offscreen':
        _load_offscreen_fonts()
    # 强制 Fusion 样式：windowsvista 样式在 Win11 系统深色模式下会无视
    # QApplication.setPalette 自行绘制深色原生控件（表格/列表/下拉框），
    # 导致浅色应用主题里控件仍然深色。Fusion 完全遵循 palette，
    # 配合 theme_helpers.apply_theme 的显式 palette，深浅主题在所有
    # Windows 机器上表现一致。
    app.setStyle('fusion')
    app.setFont(ui_font(constants.FONT_SIZE_BODY))
    # 主题一次性提前应用：在窗口树尚空时 setTheme+palette+QSS 几乎零成本，
    # 页面控件直接在最终主题下创建。旧链是 main 先 setTheme(LIGHT)、
    # MyGPRMainWindow._init_state 再全量回放——两遍全局样式重算，其中
    # app.setStyleSheet 要对已建好的几百个控件 re-polish（实测 ~1.1s）。
    # 回放侧经 theme_helpers.apply_theme 的幂等短路自动跳过重复。
    settings = SettingsManager()
    apply_theme(settings.get('theme', constants.THEME_LIGHT))

    if args.live_session is None:
        window = MyGPRMainWindow(settings=settings)
    else:
        from ui import motion
        from ui.live_acquisition_window import LiveAcquisitionWindow

        motion.set_effects_mode(settings.get('effects_mode', constants.EFFECTS_FULL))
        window = LiveAcquisitionWindow(args.live_session)
    # Pages/signals can retain a closed window beyond main's local reference.
    # Qt must destroy an accepted close while QApplication/styles still live;
    # an ignored close keeps the window and backend intact.
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    window.show()

    if args.smoke:
        QTimer.singleShot(SMOKE_DELAY_MS, lambda: _run_smoke(window))

    exit_code = app.exec()
    # 与 'app start' 配对：日志里有 start 无 exit 即上次运行崩溃退出
    logging.getLogger('mygpr.app').info('app exit code=%s', exit_code)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
