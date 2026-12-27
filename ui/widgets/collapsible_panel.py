# -*- coding: utf-8 -*-
"""CollapsiblePanel — 可折叠侧栏容器。

把任意内容 QWidget 包裹成可横向折叠/展开的侧栏。
折叠按钮为沿面板边缘的纵向长条（chevron 图标 + 悬停高亮），
展开/折叠时都容易发现；折叠后按钮铺满整个窄条。

收展使用 220ms OutCubic，随系统动画偏好调整。
"""

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QTransform
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon as FIF, ToolButton, setCustomStyleSheet

from ui import motion
from ui.design_tokens import color, radius, rgba

_EXPAND_BUTTON_WIDTH = 20


def chevron_left_icon() -> QIcon:
    """CHEVRON_RIGHT_MED 水平翻转得到向左 chevron。"""
    pm = FIF.CHEVRON_RIGHT_MED.icon().pixmap(16, 16)
    return QIcon(pm.transformed(QTransform().scale(-1, 1)))


def collapse_button_qss(dark: bool | None = None) -> str:
    return (
        'ToolButton {'
        f' background-color: {rgba("text_primary", .045, dark)};'
        f' border: 1px solid transparent; border-radius: {radius("lg")}px; padding: 0; }}'
        'ToolButton:hover {'
        f' background-color: {rgba("primary", .10, dark)};'
        f' border-color: {rgba("primary", .35, dark)}; }}'
        f'ToolButton:pressed {{ background-color: {rgba("primary", .18, dark)}; }}'
        f'ToolButton:focus {{ border-color: {color("border_focus", dark)}; }}')


class CollapsiblePanel(QWidget):
    """可折叠侧栏面板。

    参数:
        side: 'left' 或 'right'，决定折叠按钮放置侧。
        expand_width: 展开时的最大宽度。
        collapse_width: 折叠后的最小宽度。
    """

    sig_collapsed = pyqtSignal(bool)
    expanding = pyqtSignal()

    def __init__(self, side: str = 'right', expand_width: int = 400,
                 collapse_width: int = 32, parent=None):
        super().__init__(parent)
        self._side = side if side in ('left', 'right') else 'right'
        self._expand_width = int(expand_width)
        self._collapse_width = int(collapse_width)
        self._collapsed = False
        self._animating = False
        self._animation_minimum_width = None

        # 内容容器
        self._content = QWidget(self)
        self._content_policy = self._content.sizePolicy()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(0)

        # 保留整条命中范围，悬停或键盘聚焦时才加强调色。
        self._collapse_btn = ToolButton(self)
        self._collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._collapse_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._collapse_btn.setFixedWidth(_EXPAND_BUTTON_WIDTH)
        # ToolButton 默认垂直 sizePolicy 为 Fixed，需显式放开才能纵向铺满
        self._collapse_btn.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self._apply_button_style()
        self._collapse_btn.setAccessibleName('收起面板')
        self._collapse_btn.clicked.connect(self.toggle)
        self._update_button_icon()

        # 布局：按钮 + 内容（或 内容 + 按钮），按钮纵向铺满
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        if self._side == 'left':
            layout.addWidget(self._collapse_btn, 0)
            layout.addWidget(self._content, 1)
        else:
            layout.addWidget(self._content, 1)
            layout.addWidget(self._collapse_btn, 0)

        # 动画
        self._animation = QPropertyAnimation(self, b'maximumWidth', self)
        self._animation.setDuration(220)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._on_width_changed)
        self._animation.finished.connect(self._on_animation_finished)

        self.setMaximumWidth(self._expand_width)

    # ------------------------------------------------------------ 内容
    def set_content_widget(self, widget: QWidget) -> None:
        """设置面板内容部件（面板接管其生命周期）。"""
        self._content_layout.addWidget(widget, 1)

    def content_widget(self) -> QWidget:
        """返回内容容器，便于外部直接 addLayout。"""
        return self._content

    # ------------------------------------------------------------ 状态
    def is_collapsed(self) -> bool:
        return self._collapsed

    def expand_width(self) -> int:
        """展开态目标栏宽（窄窗自动折叠策略计算用）。"""
        return self._expand_width

    def footprint_width(self) -> int:
        """当前状态占用的栏宽：折叠 = collapse_width，展开 = expand_width。

        解析式布局计算用（不读几何，避免 resizeEvent 里子控件几何滞后一帧）。
        """
        return self._collapse_width if self._collapsed else self._expand_width

    def set_collapsed(self, collapsed: bool, animate: bool = True) -> None:
        """折叠或展开面板。

        动画进行中再次点击**不丢弃**：旧实现 `if self._animating: return`
        会把用户的第二次点击静默吃掉（快速连点只有第一次生效）。改为停止
        当前动画、以「当前实际最大宽度」为新起点续跑到目标，视觉上是平滑
        换向而非跳变。
        """
        collapsed = bool(collapsed)
        if self._collapsed == collapsed and not self._animating:
            return

        self._animating = True
        self._collapsed = collapsed
        if not collapsed:
            self.expanding.emit()

        target = self._collapse_width if collapsed else self._expand_width
        # Stop does not emit finished. Resume from the width actually on screen.
        self._animation.stop()
        current = self.width()
        self._animation.setStartValue(current)
        self._animation.setEndValue(target)

        # 折叠后按钮铺满窄条，作为唯一的展开入口
        self._collapse_btn.setFixedWidth(
            self._collapse_width - 4 if collapsed else _EXPAND_BUTTON_WIDTH)

        self._update_button_icon()

        if animate and motion.effects_enabled() and self.isVisible() and current != target:
            if self._animation_minimum_width is None:
                self._animation_minimum_width = self.minimumWidth()
            self._content.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        self._content_policy.verticalPolicy())
            self._content.setVisible(True)
            self.setMinimumWidth(current)
            motion.start_effect(self._animation)
        else:
            self.setMaximumWidth(target)
            self._on_animation_finished()

    def toggle(self) -> None:
        """切换折叠/展开。"""
        self.set_collapsed(not self._collapsed)

    # ------------------------------------------------------------ 内部
    def _on_width_changed(self, value) -> None:
        if self._animation_minimum_width is not None:
            # Ignored content must not make the parent layout shrink this panel
            # straight to the button's sizeHint instead of following the tween.
            self.setMinimumWidth(int(value))

    def _on_animation_finished(self) -> None:
        target = (self._collapse_width if self._collapsed
                  else self._expand_width)
        if self.maximumWidth() != target:
            return
        self._animating = False
        self._content.setVisible(not self._collapsed)
        self._content.setSizePolicy(self._content_policy)
        if self._animation_minimum_width is not None:
            minimum = self._animation_minimum_width
            self._animation_minimum_width = None
            self.setMinimumWidth(minimum)
        self._update_button_icon()
        self.sig_collapsed.emit(self._collapsed)

    def hideEvent(self, event) -> None:
        if getattr(self, '_animating', False):
            self._animation.stop()
            self.setMaximumWidth(self._collapse_width if self._collapsed else self._expand_width)
            self._on_animation_finished()
        super().hideEvent(event)

    def apply_theme(self, dark: bool) -> None:
        # 主题切换会重置按钮样式，镜像箭头也需要从新主题重新取色。
        self._apply_button_style()
        self._update_button_icon()

    def _apply_button_style(self) -> None:
        setCustomStyleSheet(self._collapse_btn, collapse_button_qss(False), collapse_button_qss(True))

    def _update_button_icon(self) -> None:
        if self._side == 'left':
            # 左栏：展开时点击向左收起（chevron ←），折叠后向右展开（chevron →）
            icon = FIF.CHEVRON_RIGHT_MED.icon() if self._collapsed \
                else chevron_left_icon()
        else:
            icon = chevron_left_icon() if self._collapsed \
                else FIF.CHEVRON_RIGHT_MED.icon()
        self._collapse_btn.setIcon(icon)
        self._collapse_btn.setToolTip('展开面板' if self._collapsed else '收起面板')
        self._collapse_btn.setAccessibleName('展开面板' if self._collapsed else '收起面板')
