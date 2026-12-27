# -*- coding: utf-8 -*-
"""SlimSegment — 工作台主导航和卡片内子标签。

库版 SegmentedWidget 按页面级导航设计（14px 字、10px 纵向 padding、底部
主题色指示条），三件叠加在卡片头部过重。本控件差异：

- 字号跟随全局正文（``FONT_SIZE_BODY`` 10pt ≈ 13px，库版固定 14px）；
- 纵向 padding 收紧到 4px；
- 主导航和子页签共用变宽的滑块，主导航以强调色区分层级。

轨道和滑块随主题切换。主导航、输出面板和空间视图共用此控件。
"""

from math import pi, sin

from PyQt6.QtCore import QEasingCurve, QRectF
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget
from qfluentwidgets import SegmentedWidget, isDarkTheme, setCustomStyleSheet

from ui import constants, motion
from ui.design_tokens import color, radius, rgba

__all__ = ['SlimSegment']

# 页签字号：全局正文 10pt ≈ 13px（96 DPI），库版 SegmentedItem 固定 14px
_TAB_FONT_PX = round(constants.FONT_SIZE_BODY * 4 / 3)


class SlimSegment(SegmentedWidget):
    """库版 SegmentedWidget 的瘦身版，适配卡片头部行（~30px）。"""

    def __init__(self, parent=None, *, navigation=False):
        self._navigation = navigation
        self._from_width = 0.
        super().__init__(parent)
        self.slideAni.setDuration(250 if navigation else 200)
        self.slideAni.setEasingCurve(QEasingCurve.Type.InOutCubic)
        track = 'SlimSegment { background: transparent; border: none; }'
        setCustomStyleSheet(self, track, track)

    def _item_style(self, dark: bool) -> str:
        padding = '6px 18px' if self._navigation else '4px 12px'
        return (
            f'SegmentedItem, SegmentedItem[isSelected] {{ padding: {padding};'
            f' margin: 0; background: transparent; color: {color("text_secondary", dark)};'
            f' border: 1px solid transparent; border-radius: {radius("lg")}px; }}'
            f'SegmentedItem[isSelected=false]:hover {{ background: {rgba("text_primary", .05, dark)}; }}'
            f'SegmentedItem[isSelected=true] {{ color: {color("text_accent", dark)}; font-weight: 600; }}'
            f'SegmentedItem:focus {{ border-color: {color("border_focus", dark)}; }}'
            f'SegmentedItem:disabled {{ color: {color("disabled", dark)}; }}')

    def addItem(self, routeKey, text, onClick=None, icon=None):
        item = super().addItem(routeKey, text, onClick, icon)
        if item is not None:
            setCustomStyleSheet(item, self._item_style(False), self._item_style(True))
            self.setItemFontSize(_TAB_FONT_PX)
        return item

    def setCurrentItem(self, routeKey):
        previous_key = self.currentRouteKey()
        previous_position = self.slideAni.value()
        width = self.indicator_width()
        self.slideAni.setDuration(105 if motion.is_lightweight() else (250 if self._navigation else 200))
        super().setCurrentItem(routeKey)
        if self.currentItem() is None:
            return
        if (not width or self.currentItem().isHidden() or not self.isVisible()
                or not motion.selection_animations_enabled()):
            self._adjustIndicatorPos()
        elif previous_key != self.currentRouteKey():
            # Pivot first snaps to the previous item's logical x. Overwrite
            # from the on-screen position when selection interrupts a slide.
            self._from_width = width
            self.slideAni.startAnimation(self.currentIndicatorGeometry(), previous_position)

    def hideEvent(self, event):
        # QApplication may be tearing down the Python wrapper at this point.
        # Pivot realigns to the current item on show.
        if animation := getattr(self, 'slideAni', None):
            animation.stop()
        super().hideEvent(event)

    def _progress(self) -> float:
        if self.slideAni.state() == self.slideAni.State.Stopped:
            return 1.
        return self.slideAni.easingCurve().valueForProgress(
            self.slideAni.currentTime() / self.slideAni.duration())

    def indicator_width(self) -> float:
        item = self.currentItem()
        # A programmatic route can be selected before a project is open.
        # Its hidden button still has geometry over a neighbouring tab.
        if item is None or item.isHidden():
            return 0.
        return self._from_width + (item.width() - self._from_width) * self._progress()

    def paintEvent(self, e):
        QWidget.paintEvent(self, e)   # 跳过库版的指示条/滑块绘制，下面只画滑块
        width = self.indicator_width()
        if not width:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing)
        x = float(self.slideAni.value())
        dark = isDarkTheme()
        ink = QColor(color('primary', dark))
        border = QColor(ink)
        border.setAlphaF(.26 if self._navigation else .17)
        selected_opacity = .16 if dark else .12
        ink.setAlphaF(selected_opacity if self._navigation else .10)
        painter.setPen(QPen(border, 1))
        painter.setBrush(ink)
        rect = QRectF(x, 0., width, self.height()).adjusted(1, 1, -1, -1)
        if not rect.isValid():
            return
        r = min(rect.height() * .5, rect.width() * .5,
                11. if self._navigation else float(radius()))
        path = QPainterPath()
        path.addRoundedRect(rect, r, r)
        progress = self._progress()
        if 0 < progress < 1 and not motion.is_lightweight():
            # The rear drop stretches into a neck, then merges into the pill.
            # Mirror its local coordinates for a leftward move.
            distance = self.slideAni.endValue() - self.slideAni.startValue()
            stretch = min(abs(distance) * .39, 28.) * sin(pi * progress)
            if stretch > 2.:
                path = path.united(_liquid_tail(rect, stretch, distance > 0))
        painter.drawPath(path)


def _liquid_tail(rect: QRectF, stretch: float, rightward: bool) -> QPainterPath:
    from PyQt6.QtGui import QTransform
    drop = QPainterPath()
    h = min(rect.height() * .40, stretch * .43)
    drop.moveTo(7, -h)
    drop.cubicTo(-5, -.22 * h, -stretch * .5, -h, -stretch, -h)
    drop.cubicTo(-stretch - h * 1.32, -h, -stretch - h * 1.32, h, -stretch, h)
    drop.cubicTo(-stretch * .5, h, -5, .22 * h, 7, h)
    drop.closeSubpath()
    transform = QTransform()
    transform.translate(rect.left() if rightward else rect.right(), rect.center().y())
    transform.scale(1. if rightward else -1., 1.)
    return transform.map(drop)
