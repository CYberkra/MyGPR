"""Bounded Fluent selectors keep full item text, values and accessible names."""
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QSizePolicy, QToolTip
from qfluentwidgets import ComboBox


class ElidedComboBox(ComboBox):
    """Elide only the closed button's paint option, never the popup model."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        size = super().sizeHint()
        size.setWidth(156)
        return size

    def minimumSizeHint(self):
        size = self.sizeHint()
        size.setWidth(68)
        return size

    def initStyleOption(self, option):
        super().initStyleOption(option)
        option.text = option.fontMetrics.elidedText(
            option.text, Qt.TextElideMode.ElideMiddle, max(0, self.width() - 44))

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip and self.fontMetrics().horizontalAdvance(self.text()) > self.width() - 44:
            from html import escape
            tip = escape(self.text())
            if self.toolTip():
                tip += '<br>' + escape(self.toolTip())
            QToolTip.showText(event.globalPos(), '<qt>' + tip + '</qt>', self)
            return True
        return super().event(event)
