# -*- coding: utf-8 -*-
"""Compact 40px IDE left Activity Bar synced with workspace routes and drawers."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QToolButton, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon as FIF, isDarkTheme

from ui.icons import WorkbenchIcon


_TOP_ITEMS = (
    ('projectInterface', FIF.FOLDER, '项目 (Ctrl+1)'),
    ('processingInterface', FIF.DEVELOPER_TOOLS, '处理 (Ctrl+3)'),
    ('interpretationInterface', FIF.EDIT, '解释 (Ctrl+4)'),
    ('spatialInterface', FIF.GLOBE, '空间信息 (Ctrl+5)'),
)


class ActivityBar(QWidget):
    """Vertical 40px IDE rail for primary pages and bottom/right panel toggles."""

    page_requested = pyqtSignal(str)
    output_toggle_requested = pyqtSignal()
    agent_toggle_requested = pyqtSignal()

    WIDTH = 40

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ideActivityBar')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(self.WIDTH)

        self._dark = isDarkTheme()
        self._page_buttons: dict[str, QToolButton] = {}
        self._page_icons: dict[str, object] = {}
        self._page_group = QButtonGroup(self)
        self._page_group.setExclusive(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 8, 4, 8)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        for key, icon, tip in _TOP_ITEMS:
            btn = self._make_button(icon, tip, key)
            self._page_buttons[key] = btn
            self._page_icons[key] = icon
            self._page_group.addButton(btn)
            btn.clicked.connect(lambda _checked=False, k=key: self.page_requested.emit(k))
            layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)

        layout.addStretch(1)

        self._output_btn = self._make_button(
            WorkbenchIcon.TASK_LIST, '输出面板：日志 / 任务 (Ctrl+J)', 'output_toggle')
        self._output_btn.clicked.connect(lambda _checked=False: self.output_toggle_requested.emit())
        layout.addWidget(self._output_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self._agent_btn = self._make_button(
            FIF.ROBOT, 'Agent 副驾驶 (Ctrl+Shift+A)', 'agent_toggle')
        self._agent_btn.clicked.connect(lambda _checked=False: self.agent_toggle_requested.emit())
        layout.addWidget(self._agent_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        settings_btn = self._make_button(FIF.SETTING, '设置 (Ctrl+8)', 'settingsInterface')
        self._page_buttons['settingsInterface'] = settings_btn
        self._page_icons['settingsInterface'] = FIF.SETTING
        self._page_group.addButton(settings_btn)
        settings_btn.clicked.connect(
            lambda _checked=False: self.page_requested.emit('settingsInterface'))
        layout.addWidget(settings_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self.apply_theme(self._dark)

    def _make_button(self, icon_enum, tooltip: str, accessible_name: str) -> QToolButton:
        btn = QToolButton(self)
        btn.setProperty('uiRole', 'activity-btn')
        btn.setCheckable(True)
        btn.setAutoRaise(True)
        btn.setFixedSize(32, 32)
        btn.setIconSize(QSize(16, 16))
        btn.setToolTip(tooltip)
        btn.setAccessibleName(accessible_name)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setIcon(self._resolve_icon(icon_enum))
        return btn

    def _resolve_icon(self, icon_enum):
        try:
            from qfluentwidgets import Theme
            theme = Theme.DARK if self._dark else Theme.LIGHT
            return icon_enum.icon(theme=theme)
        except Exception:
            return icon_enum.icon()

    def apply_theme(self, dark: bool) -> None:
        self._dark = bool(dark)
        for key, icon_enum in self._page_icons.items():
            btn = self._page_buttons.get(key)
            if btn is not None:
                btn.setIcon(self._resolve_icon(icon_enum))
        self._output_btn.setIcon(self._resolve_icon(WorkbenchIcon.TASK_LIST))
        self._agent_btn.setIcon(self._resolve_icon(FIF.ROBOT))
        self.update()

    def set_active_page(self, route_key: str) -> None:
        btn = self._page_buttons.get(str(route_key))
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def set_page_visible(self, route_key: str, visible: bool) -> None:
        btn = self._page_buttons.get(str(route_key))
        if btn is not None:
            btn.setVisible(bool(visible))

    def set_page_enabled(self, route_key: str, enabled: bool, tooltip: str = '') -> None:
        btn = self._page_buttons.get(str(route_key))
        if btn is not None:
            btn.setEnabled(bool(enabled))
            if tooltip:
                btn.setToolTip(tooltip)
            else:
                for key, _icon, default_tip in _TOP_ITEMS:
                    if key == route_key:
                        btn.setToolTip(default_tip)
                        break

    def set_output_checked(self, checked: bool) -> None:
        self._output_btn.setChecked(bool(checked))

    def set_agent_checked(self, checked: bool) -> None:
        self._agent_btn.setChecked(bool(checked))


__all__ = ['ActivityBar']
