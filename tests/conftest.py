#!/usr/bin/env python3
"""Backend-only pytest configuration and isolated runtime roots.

含一个 session 级 ``qapp`` fixture：跨测试模块共享同一 QApplication，避免
qfluentwidgets 的全局 QConfig 单例在模块间被 GC 后悬垂（``wrapped object deleted``）。
GUI 测试文件不再各自定义模块级 qapp，统一引用本 fixture；后端 CI（无 PyQt6）
下相关用例自动 skip。
"""
from __future__ import annotations

import enum
import os
from pathlib import Path
import shutil
import sys
import tempfile

import pytest

# Python 3.10 compatibility: provide a StrEnum that behaves like the 3.11+ builtin.
# core/domain modules import `from enum import StrEnum`; without this patch the
# fallback str() representation is the enum name, breaking severity comparisons.
try:
    from enum import StrEnum  # noqa: F401
except ImportError:
    class StrEnum(str, enum.Enum):
        def __str__(self) -> str:
            return self.value

    enum.StrEnum = StrEnum

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_RUNTIME_ROOT: Path | None = None
_SETTINGS_OVERRIDE: str | None = None


def pytest_configure(config) -> None:
    marker_docs = {
        "industrial": "industrial acceptance/regression evidence",
        "acceptance": "end-to-end user workflow acceptance",
        "reliability": "fault recovery and long-run reliability",
        "performance": "resource and throughput verification",
        "scientific_validation": "field-data and scientific-result validation",
        "property": "property/fuzz-oriented input contract tests",
        "static_contract": "source/configuration architecture contract",
        "requirement(ids)": "requirement identifiers covered by a test",
        "risk(ids)": "risk identifiers mitigated by a test",
        "level(name)": "test level",
        "external_data": "requires external immutable acceptance data",
        "hardware": "requires physical hardware",
        "windows": "requires Windows target environment",
        "large_data": "large-data acceptance test",
        "release_only": "release evidence lane only",
    }
    for marker, description in marker_docs.items():
        config.addinivalue_line("markers", f"{marker}: {description}")
    global _RUNTIME_ROOT, _SETTINGS_OVERRIDE
    if not os.environ.get("MYGPR_RUNTIME_ROOT"):
        _RUNTIME_ROOT = Path(tempfile.mkdtemp(prefix="mygpr-backend-test-runtime-"))
        os.environ["MYGPR_RUNTIME_ROOT"] = str(_RUNTIME_ROOT)
    os.environ.setdefault("MYGPR_LOG_DIR", str(Path(os.environ["MYGPR_RUNTIME_ROOT"]) / "logs"))
    # GUI tests must never write recent-project/session state to the user's file.
    if not os.environ.get("MYGPR_SETTINGS_FILE"):
        _SETTINGS_OVERRIDE = str(Path(os.environ["MYGPR_RUNTIME_ROOT"]) / "settings.json")
        os.environ["MYGPR_SETTINGS_FILE"] = _SETTINGS_OVERRIDE


def pytest_unconfigure(config) -> None:
    global _RUNTIME_ROOT, _SETTINGS_OVERRIDE
    if _SETTINGS_OVERRIDE is not None:
        if os.environ.get("MYGPR_SETTINGS_FILE") == _SETTINGS_OVERRIDE:
            os.environ.pop("MYGPR_SETTINGS_FILE", None)
        _SETTINGS_OVERRIDE = None
    if _RUNTIME_ROOT is not None:
        runtime_text = str(_RUNTIME_ROOT)
        shutil.rmtree(_RUNTIME_ROOT, ignore_errors=True)
        if os.environ.get("MYGPR_RUNTIME_ROOT") == runtime_text:
            os.environ.pop("MYGPR_RUNTIME_ROOT", None)
        log_root = str(_RUNTIME_ROOT / "logs")
        if os.environ.get("MYGPR_LOG_DIR") == log_root:
            os.environ.pop("MYGPR_LOG_DIR", None)
        _RUNTIME_ROOT = None
    # Return to pytest so Python/Qt can release objects and run atexit callbacks.
    # The previous os._exit path logged native window access violations on
    # Windows while still reporting exit 0.


@pytest.fixture(scope="session")
def qapp():
    """Session 级 QApplication：整个会话共享同一实例。

    各 GUI 测试文件统一引用本 fixture（不再各自定义模块级 qapp），避免
    qfluentwidgets 全局 QConfig 单例在模块间 QApplication 被 GC 后悬垂。
    后端 CI（未装 PyQt6）下相关用例自动 skip。
    """
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:  # noqa: BLE001 - 依赖缺失时跳过 GUI 用例
        pytest.skip("PyQt6 未安装，跳过 GUI 测试")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    # Match app_qt.main: choose Fusion and initialize global palette/QSS before
    # building any widget tree. Targeted test order must not defer first global
    # repolish until persistent Fluent tree widgets already exist.
    app.setStyle('Fusion')
    from ui import constants
    from ui.theme_helpers import apply_theme
    apply_theme(constants.THEME_LIGHT)
    yield app
    from PyQt6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def close_main_window(qapp):
    """Match app_qt's accepted close even in tests without an outer app.exec()."""
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent, Qt
    from qfluentwidgets import qrouter

    def close(window):
        if sip.isdeleted(window):
            return
        stacked = window.stackedWidget
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        assert window.close()
        # Fluent's process-global router has no unregister method. Only drop
        # this stack, leaving other live windows and their history intact.
        qrouter.stackHistories.pop(stacked, None)
        qrouter.history[:] = [item for item in qrouter.history if item.stacked is not stacked]
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(window)
        qapp.processEvents()

    return close


@pytest.fixture(autouse=True)
def offline_spatial_downloads(request, monkeypatch):
    """Ordinary GUI tests never depend on public basemap/terrain servers.

    Showing a spatial page can schedule downloads without an explicit fetch.
    A later garbage collection may then wait for DNS/socket work inside a Qt
    pool. Keep the real queue, rendering and shutdown paths while replacing
    only their external-service workers. Worker cancellation/HTTP tests do not
    use qapp and retain the real worker with their own controlled transports.
    Module-local worker doubles can still override these defaults.
    """
    if 'qapp' not in request.fixturenames:
        return
    from PyQt6.QtCore import QRunnable
    from ui.widgets import map_view, trajectory_3d_view

    class OfflineWorker(QRunnable):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

        def run(self):
            pass

    monkeypatch.setattr(map_view, '_TileWorker', OfflineWorker)
    monkeypatch.setattr(trajectory_3d_view, '_TerrainWorker', OfflineWorker)
