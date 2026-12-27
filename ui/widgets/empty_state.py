# -*- coding: utf-8 -*-
"""EmptyStateOverlay — 画布空态引导浮层（评审 P0-1 统一组件）。

数据类视图（B-Scan / 地图 / 成果表）零数据时原本只剩空画布或孤立表头，
无任何引导。本组件以浮层覆盖在宿主控件之上：图标 + 主句 + 副句，随宿主
resize 自动铺满，主题切换自刷新（主窗口遍历的鸭子类型 ``apply_theme``）。

用法::

    self._empty = EmptyStateOverlay(
        self._canvas, icon=FIF.PHOTO, title='暂无数据',
        hint='导入测线后此处显示剖面')
    # 数据到达时隐藏：
    self._empty.setVisible(False)

浮层跟随宿主生命周期。纯提示保持鼠标事件穿透。
"""
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, CaptionLabel
from qfluentwidgets import FluentIconBase
from qfluentwidgets import isDarkTheme

from ui.theme_helpers import control_palette, hint_qss, status_color
from ui.widgets.survey_art import SurveyStack

__all__ = ['EmptyStateOverlay']

_ICON_SIZE = 40


class EmptyStateOverlay(QWidget):
    """画布空态浮层：图标 + 主句 + 副句。

    :param host: 被覆盖的宿主控件（画布/表格），浮层随其 resize 铺满；
    :param icon: FluentIconBase（以 secondary 色着色）或 None；
    :param title: 主句（一句话说清「什么数据会出现在这里」）；
    :param hint: 副句（可选，说明前置条件）。

    :param action: 可选操作控件，由宿主负责接线。
    """

    def __init__(self, host: QWidget, *, icon: FluentIconBase | None,
                 title: str, hint: str = '', action: QWidget | None = None,
                 illustration: str = ''):
        super().__init__(host)
        self._icon_base = icon

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)
        layout.addStretch(1)

        self._illustration = SurveyStack(self, kind=illustration) if illustration else None
        if self._illustration is not None:
            layout.addWidget(self._illustration, 0, Qt.AlignmentFlag.AlignHCenter)
        self._icon_label = QLabel(self)
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._icon_label)

        self._title_label = BodyLabel(str(title), self)
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title_label)

        self._hint_label = None
        if hint:
            self._hint_label = CaptionLabel(str(hint), self)
            self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._hint_label.setWordWrap(True)
            layout.addWidget(self._hint_label)

        if action is not None:
            layout.addWidget(action, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, action is None)

        host.installEventFilter(self)
        self.setGeometry(host.rect())
        self.apply_theme(isDarkTheme())

    # ------------------------------------------------------------ 事件
    def set_title(self, text: str) -> None:
        self._title_label.setText(text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Retain the title, warning and optional action when split views get small.
        compact = self.height() < 160
        large = self.height() >= 290 and self.width() >= 300
        if self._illustration is not None:
            self._illustration.setVisible(large)
        self._icon_label.setVisible(self._icon_base is not None and not compact
                                    and not (large and self._illustration is not None))
        margin = 4 if compact else 16
        self.layout().setContentsMargins(margin, margin, margin, margin)

    def eventFilter(self, obj, event) -> bool:
        """宿主 resize → 浮层同步铺满宿主客户区。"""
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parent().rect())
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:
        """显示瞬间对齐宿主当前尺寸（首次显示前可能错过 resize）。"""
        self.setGeometry(self.parent().rect())
        super().showEvent(event)

    # ------------------------------------------------------------ 主题
    def apply_theme(self, dark: bool) -> None:
        """图标与文字随主题（主窗口全量遍历鸭子类型调用）。"""
        palette = control_palette(dark)
        self._title_label.setStyleSheet(f'color: {palette["text"]}; font-weight: 600;')
        if self._hint_label is not None:
            self._hint_label.setStyleSheet(hint_qss('secondary'))
        if self._icon_base is not None:
            icon_color = QColor(status_color('secondary'))
            self._icon_label.setPixmap(
                self._icon_base.icon(color=icon_color).pixmap(
                    _ICON_SIZE, _ICON_SIZE))
