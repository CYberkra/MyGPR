"""Reusable B-scan tab group and its view controls."""
from PyQt6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, QSize, Qt
from PyQt6.QtWidgets import QGraphicsOpacityEffect, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon as FIF, ToolButton, TransparentPushButton, TransparentToolButton

from ui import constants, motion
from ui.widgets.bscan_preview_status import _PreviewStatus
from ui.widgets.bscan_source_tabs import _SourceTabBar
from ui.widgets.bscan_view import BScanView


class _ViewGroup(QWidget):
    def __init__(self, workspace, group_id):
        super().__init__(workspace)
        self.workspace, self.group_id = workspace, group_id
        self.setObjectName('bscanWorkspaceGroup')
        self.setMinimumSize(140, 150)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.pinned: set[str] = set()
        self.states: dict[str, dict] = {}
        self.instances: dict[str, str] = {}
        self.rendered_key = ''
        self.rendered_bundle = None
        self.tabs = _SourceTabBar(self)
        self.more = ToolButton(FIF.MORE, self)
        self.more.setToolTip('视图组操作')
        self.more.setAccessibleName('视图组操作')
        self.display_settings = TransparentToolButton(FIF.SETTING, self)
        self.display_settings.setToolTip('当前视图显示设置')
        self.display_settings.setAccessibleName('当前视图显示设置')
        self.fit_view = TransparentToolButton(FIF.FIT_PAGE, self)
        for button in (self.display_settings, self.fit_view, self.more):
            button.setFixedSize(*constants.TOOL_BTN_COMPACT)
            button.setIconSize(QSize(*constants.TOOL_BTN_ICON))
        self.fit_view.setToolTip('适应全图')
        self.fit_view.setAccessibleName('适应全图')
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        header.setSpacing(2)
        header.addWidget(self.tabs, 1)
        self.marker_menu = TransparentPushButton('标记 ▾', self)
        self.marker_menu.setFixedHeight(constants.TOOL_BTN_SIZE[1])
        self.marker_menu.clicked.connect(lambda: workspace.marker_tools.menu(self.view, self.marker_menu.mapToGlobal(QPoint(0, self.marker_menu.height()))))
        header.addWidget(self.marker_menu)
        header.addWidget(self.display_settings)
        header.addWidget(self.fit_view)
        self.view = BScanView(self)
        self.fullscreen = self.view.create_fullscreen_button(self)
        header.addWidget(self.fullscreen)
        header.addWidget(self.more)
        self.view.set_title_visible(False)
        self.display_settings.clicked.connect(lambda: self.view.show_display_menu(
            self.display_settings.mapToGlobal(self.display_settings.rect().bottomLeft())))
        self.fit_view.clicked.connect(lambda: self.view.fit_all())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.view, 1)
        self.status = _PreviewStatus(self)
        self.hint = QLabel(self)
        self.hint.setObjectName('bscanDropHint')
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hint_effect = QGraphicsOpacityEffect(self.hint)
        self.hint_effect.setOpacity(0.0)
        self.hint.setGraphicsEffect(self.hint_effect)
        self.hint_animation = QPropertyAnimation(self.hint_effect, b'opacity', self)
        self.hint_animation.setDuration(100)
        self.hint_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.hint_animation.finished.connect(self._finish_hint_fade)
        self.set_hint_visible(False)
        self.setFocusProxy(self.tabs)
        self.tabs.currentChanged.connect(
            lambda _index: workspace._current_changed(self) if self.tabs._press is None else None)
        self.tabs.confirmed_click.connect(lambda index: workspace._tab_clicked(self, index))
        self.tabs.tabMoved.connect(workspace._tab_moved)
        self.tabs.tabCloseRequested.connect(
            lambda index: workspace._user_close_tab(self.tabs.tabData(index), self.group_id))
        self.more.clicked.connect(lambda: workspace.show_group_menu(
            self, self.more.mapToGlobal(self.more.rect().bottomLeft())))
        for child in [self, *self.findChildren(QWidget)]:
            child.setAcceptDrops(True)
            child.installEventFilter(workspace)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().width() < 280
        self.display_settings.setVisible(not compact)
        self.fit_view.setVisible(not compact)
        wide = event.size().width() >= 340
        self.fullscreen.setVisible(wide)
        self.view.set_fullscreen_in_toolbar(wide)

    def set_hint_visible(self, visible):
        self.hint_animation.stop()
        target = 1.0 if visible else 0.0
        if not motion.animations_enabled():
            self.hint_effect.setOpacity(target)
            self.hint.setVisible(visible)
            return
        if visible:
            self.hint.show()
            self.hint.raise_()
        self.hint_animation.setStartValue(self.hint_effect.opacity())
        self.hint_animation.setEndValue(target)
        self.hint_animation.start()

    def _finish_hint_fade(self):
        if self.hint_effect.opacity() <= 0.0:
            self.hint.hide()

    def keys(self):
        return [str(self.tabs.tabData(i)) for i in range(self.tabs.count())]

    def index_of(self, key):
        keys = self.keys()
        return keys.index(key) if key in keys else -1

    def current_key(self):
        return str(self.tabs.tabData(self.tabs.currentIndex()) or '')

    def capture(self):
        if self.rendered_key:
            self.states[self.rendered_key] = self.view.export_display_state()
