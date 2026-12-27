"""A transient, bounded mirror wipe over non-scientific workspace chrome."""
from PyQt6.QtCore import QEvent, QEasingCurve, QPropertyAnimation, QRect, Qt
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

from ui import motion
from ui.design_tokens import color


class ThemeReveal(QWidget):
    """One old-theme frame, no second render tree, no motion on the live page."""

    _CANCEL_INPUT = {QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress,
                     QEvent.Type.TouchBegin, QEvent.Type.Wheel, QEvent.Type.Shortcut}

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.hide()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.frame = QPixmap()
        self._region = QRect()
        self._dark = False
        self.animation = QPropertyAnimation(self, b'geometry', self)
        self.animation.setDuration(320)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.finished.connect(self.dismiss)

    def fits(self, region: QRect) -> bool:
        # 4M physical pixels = ~15.3 MiB for a 32-bit raster, including DPI.
        return region.isValid() and region.width() * region.height() * self.devicePixelRatioF() ** 2 <= 4_000_000

    def capture(self, region: QRect, dark: bool) -> None:
        self.dismiss()
        host = self.parentWidget()
        if not (host.isVisible() and motion.effects_enabled() and self.fits(region)):
            return
        self._region = region.intersected(host.rect())
        if self._region.isValid():
            self._dark = dark
            self._prime_edge()
            self.frame = host.grab(self._region)

    def _prime_edge(self) -> None:
        """Show the crease before even the first grab has to resolve layout.

        Exclude it from the old frame. No event pumping, nested input or
        elapsed animation time during the synchronous palette change.
        """
        strip = QRect(self._region)
        strip.setWidth(min(8, strip.width()))
        if self._dark:
            strip.moveRight(self._region.right())
        self.setGeometry(strip)
        self.raise_()
        self.show()
        self.repaint()
        self.hide()

    def play(self) -> None:
        if self.frame.isNull():
            return
        host = self.parentWidget()
        if (not motion.effects_enabled() or not host.isVisible()
                or not host.rect().contains(self._region)):
            self.dismiss()
            return
        end = QRect(self._region)
        end.setWidth(0)
        if not self._dark:
            end.moveLeft(self._region.right() + 1)
        self.animation.setStartValue(self._region)
        self.animation.setEndValue(end)
        self.setGeometry(self._region)
        self.raise_()
        self.show()
        QApplication.instance().installEventFilter(self)
        motion.start_effect(self.animation)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in self._CANCEL_INPUT or (obj is self.parentWidget() and kind in (
                QEvent.Type.Resize, QEvent.Type.Hide, QEvent.Type.DevicePixelRatioChange)):
            self.dismiss()
        return False

    def dismiss(self) -> None:
        if self.frame.isNull():
            return
        QApplication.instance().removeEventFilter(self)
        self.animation.stop()
        self.hide()
        self.frame = QPixmap()

    def paintEvent(self, event):
        p = QPainter(self)
        if self.frame.isNull():
            start, edge = (0, self.width()) if self._dark else (self.width(), 0)
            light = QLinearGradient(start, 0, edge, 0)
            light.setColorAt(0, QColor(color('bg_surface', not self._dark)))
            light.setColorAt(.84, QColor(color('primary', self._dark)))
            light.setColorAt(1., QColor(color('text_inverse', False)))
            p.fillRect(self.rect(), light)
            return
        offset = self._region.x() - self.x()
        p.drawPixmap(offset, 0, self.frame)
        # Reflect a narrow strip around the travelling crease, not the whole UI.
        band = min(36, self.width() // 2)
        if band < 1:
            return
        crease = self.width() - band if self._dark else band
        edge = self.width() if self._dark else 0
        strip = QRect(min(crease, edge), 0, band, self.height())
        p.save()
        p.setClipRect(strip)
        p.translate(2 * crease, 0)
        p.scale(-1, 1)
        p.drawPixmap(offset, 0, self.frame)
        p.restore()
        light = QLinearGradient(crease, 0, edge, 0)
        base = QColor(color('bg_surface', not self._dark))
        rim = QColor(color('primary', self._dark))
        base.setAlphaF(.48)
        light.setColorAt(0, base)
        base.setAlphaF(.90)
        light.setColorAt(.7, base)
        rim.setAlphaF(.48)
        light.setColorAt(.96, rim)
        light.setColorAt(1, QColor(color('text_inverse', False)))
        p.fillRect(strip, light)
