# -*- coding: utf-8 -*-
"""SlimSegment — 卡片内子标签（瘦版 SegmentedWidget）。

库版 SegmentedWidget 按页面级导航设计（14px 字、10px 纵向 padding、底部
主题色指示条），三件叠加在卡片头部过重。本控件差异：

- 字号跟随全局正文（``FONT_SIZE_BODY`` 10pt ≈ 13px，库版固定 14px）；
- 纵向 padding 收紧到 3px；
- ``paintEvent`` 默认绘制胶囊滑块；主导航使用底部短线，避免与子标签混淆。

轨道与滑块样式沿用库版并随主题切换。全 app 三处子标签统一用本控件：
输出面板（日志/任务）、处理页「数据预览」卡、空间页「空间视图」卡。
"""

from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QWidget
from qfluentwidgets import SegmentedWidget, isDarkTheme, setCustomStyleSheet

from ui import constants, motion
from ui.design_tokens import color

__all__ = ['SlimSegment']

# 页签字号：全局正文 10pt ≈ 13px（96 DPI），库版 SegmentedItem 固定 14px
_TAB_FONT_PX = round(constants.FONT_SIZE_BODY * 4 / 3)


class SlimSegment(SegmentedWidget):
    """库版 SegmentedWidget 的瘦身版，适配卡片头部行（~30px）。"""

    _QSS = (
        'SegmentedItem { padding: 3px 12px; }'
        'SegmentedItem[isSelected=false] { padding: 3px 12px; margin: 2px 0px; }'
        'SegmentedItem[isSelected=true] { padding-top: 3px; padding-bottom: 3px; }'
    )

    def __init__(self, parent=None, *, navigation=False):
        self._navigation = navigation
        super().__init__(parent)
        if navigation:
            def style(dark):
                return (
                    'SlimSegment {background: transparent; border: none;}'
                    'SegmentedItem {padding: 5px 14px; margin: 0; border: none;}'
                    f'SegmentedItem[isSelected=true] {{color: {color("primary", dark)};}}'
                    f'SegmentedItem:disabled {{color: {color("disabled", dark)};}}')
            setCustomStyleSheet(self, style(False), style(True))
        else:
            setCustomStyleSheet(self, self._QSS, self._QSS)

    def addItem(self, routeKey, text, onClick=None, icon=None):
        item = super().addItem(routeKey, text, onClick, icon)
        if item is not None:
            self.setItemFontSize(_TAB_FONT_PX)
        return item

    def setCurrentItem(self, routeKey):
        previous_key = self.currentRouteKey()
        previous_position = self.slideAni.value()
        super().setCurrentItem(routeKey)
        if self.currentItem() is None:
            return
        if not motion.animations_enabled():
            self._adjustIndicatorPos()
        elif previous_key != self.currentRouteKey():
            # Pivot first snaps to the previous item's logical x. Overwrite
            # from the on-screen position when selection interrupts a slide.
            self.slideAni.startAnimation(self.currentIndicatorGeometry(), previous_position)

    def paintEvent(self, e):
        QWidget.paintEvent(self, e)   # 跳过库版的指示条/滑块绘制，下面只画滑块
        item = self.currentItem()
        if item is None:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing)
        if self._navigation:
            x = int(self.slideAni.value())
            painter.setPen(QColor(color('primary')))
            painter.setBrush(QColor(color('primary')))
            painter.drawRoundedRect(x + (item.width() - 20) // 2, self.height() - 3, 20, 2, 1, 1)
            return
        if isDarkTheme():
            painter.setPen(QColor(255, 255, 255, 14))
            painter.setBrush(QColor(255, 255, 255, 15))
        else:
            painter.setPen(QColor(0, 0, 0, 19))
            painter.setBrush(QColor(255, 255, 255, 179))
        rect = item.rect().adjusted(1, 1, -1, -1).translated(
            int(self.slideAni.value()), 0)
        painter.drawRoundedRect(rect, 5, 5)
