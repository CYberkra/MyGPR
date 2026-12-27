"""Small, resolution-independent survey illustrations. Never paint over data."""
from __future__ import annotations

from math import cos, pi, sin

from PyQt6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QApplication, QSizePolicy, QWidget
from qfluentwidgets import SplashScreen, isDarkTheme

from ui import constants, motion
from ui.design_tokens import tokens
from ui.theme_helpers import ui_font


def _ink(value: str, opacity: float) -> QColor:
    ink = QColor(value)
    ink.setAlphaF(opacity)
    return ink


def _plane(p: QPainter, t: dict, index: int, kind: str) -> None:
    """Draw a survey sheet in local coordinates before projecting it."""
    rect = QRectF(-64, -48, 128, 96)
    edge = t['primary'] if index == 0 else t['border_strong']
    p.setPen(QPen(_ink(edge, .70 if index == 0 else .4), 1.5))
    p.setBrush(QColor(t['surface_card']))
    p.drawRoundedRect(rect, 8, 8)
    p.setBrush(_ink(edge, (.07, .12, .19)[index]))
    p.drawRoundedRect(rect, 8, 8)
    if index:
        return
    outline = QPainterPath()
    outline.addRoundedRect(rect, 8, 8)
    p.setClipPath(outline)
    p.setPen(QPen(_ink(t['text_muted'], .20), .9))
    for x in range(-48, 64, 16):
        p.drawLine(x, -48, x, 48)
    for y in range(-32, 48, 16):
        p.drawLine(-64, y, 64, y)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(_ink(t['primary'], .48), 1.3))
    for i in range(8):
        path = QPainterPath(QPointF(-69, 15 + 7 * i))
        path.cubicTo(-8, 24 + 8 * i, -37 + 4 * i, -66 + 3 * i, 68, -26 + 9 * i)
        p.drawPath(path)
    if kind == 'map':
        points = [(-40, 30), (-40, -28), (-10, -28), (-10, 26), (22, 26), (22, -28)]
    else:
        points = [(-46, 0), (46, 0)]
    p.setPen(QPen(QColor(t['primary']), 2.5, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
    p.setBrush(QColor(t['surface_card']))
    for x, y in (points[0], points[-1]):
        p.drawEllipse(QPointF(x, y), 4.5, 4.5)


class SurveyRail(QWidget):
    """A quiet continuation of the startup contour lines below the project actions."""

    def paintEvent(self, event):
        super().paintEvent(event)
        height = min(194, self.height() - 306)
        if height < 64 or self.width() > 250:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QPainterPath()
        bounds.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 11, 11)
        p.setClipPath(bounds)
        p.translate(0, self.height() - height)
        p.scale(self.width() / 208, height / 194)
        t = tokens(isDarkTheme())
        for i in range(18):
            line = QPainterPath(QPointF(-8, 84 + 9 * i))
            line.cubicTo(70, 110 + 7 * i, 80 - i * 2, 14 + 12 * i,
                         216, 41 + i * 8)
            accent = i == 6
            ink = _ink(t['primary'] if accent else t['text_muted'],
                       .48 if accent else .05 + .09 * min(i, 18 - i) / 8)
            p.setPen(QPen(ink, 1.6 if accent else 1.))
            p.drawPath(line)
            if accent:
                center = line.pointAtPercent(.59)
                p.setBrush(QColor(t['surface_card']))
                p.drawEllipse(center, 4.5, 4.5)
                p.setBrush(Qt.BrushStyle.NoBrush)


class PlanTrace(QWidget):
    """Small signal-to-steps illustration for a plan with no results yet."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(212, 78)

    def paintEvent(self, event):
        t = tokens(isDarkTheme())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(self.width() / 2, self.height() / 2)
        p.setPen(QPen(_ink(t['text_muted'], .16), 1.))
        for x in range(-96, 97, 8):
            for y in range(-24, 25, 8):
                p.drawPoint(x, y)
        trace = QPainterPath(QPointF(-96, 0))
        trace.lineTo(-62, 0)
        for x, y in ((-56, -7), (-50, 10), (-43, -21), (-36, 16), (-30, -9), (-24, 0)):
            trace.lineTo(x, y)
        trace.lineTo(0, 0)
        trace.cubicTo(14, 0, 18, -15, 35, -15)
        trace.lineTo(57, -15)
        trace.cubicTo(74, -15, 78, 0, 96, 0)
        gradient = QLinearGradient(-96, 0, 96, 0)
        for at, alpha in ((0., .03), (.25, .90), (.70, .85), (1., .03)):
            gradient.setColorAt(at, _ink(t['primary'], alpha))
        p.setPen(QPen(gradient, 1.6, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(trace)
        p.setPen(QPen(_ink(t['primary'], .75), 1.4))
        p.setBrush(QColor(t['surface_card']))
        for x, y in ((0, 0), (35, -15), (57, -15)):
            p.drawEllipse(QPointF(x, y), 4., 4.)


class SurveyStack(QWidget):
    """Three stacked sheets, aligned with the flight path or section below."""

    def __init__(self, parent=None, *, kind='project', large=False):
        super().__init__(parent)
        self.kind = kind
        self._size = QSize(300, 196) if large else QSize(188, 124)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setMaximumSize(self._size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.reveal = motion.PaintAnimation(self, 360)

    def sizeHint(self) -> QSize:
        return self._size

    def showEvent(self, event):
        super().showEvent(event)
        self.reveal.play()
        splash = getattr(self.window(), 'splashScreen', None)
        if (isinstance(splash, SurveySplash) and not splash.isHidden()
                and self.reveal.state() == self.reveal.State.Running):
            # Don't spend the entire welcome animation behind the splash.
            self.reveal.pause()
            splash.dismissed.connect(self._after_splash, Qt.ConnectionType.SingleShotConnection)

    def _after_splash(self):
        if self.reveal.state() == self.reveal.State.Paused:
            self.reveal.play()

    def hideEvent(self, event):
        if animation := getattr(self, 'reveal', None):
            animation.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        t = tokens(isDarkTheme())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(self.width() / 2, self.height() / 2)
        scale = min(self.width() / 230, self.height() / 154)
        p.scale(scale, scale)
        p.setPen(QPen(_ink(t['text_muted'], .24), 1))
        for x in (-98, 98):
            for y in (-28, 42):
                p.drawLine(x - 3, y, x + 3, y)
                p.drawLine(x, y - 3, x, y + 3)
        for i in (2, 1, 0):
            progress = max(0., min(1., (self.reveal.progress - .13 * (2 - i)) / .74))
            p.save()
            p.setOpacity(min(1., .24 + 1.6 * progress))
            p.translate(0, 14 * i - 10 + 22 * (1 - progress) ** 3)
            p.scale(1, .48)
            p.rotate(-32)
            _plane(p, t, i, self.kind)
            p.restore()
        if self.kind == 'profile':
            # A short, vertical section hanging from the highlighted transect.
            p.setPen(QPen(QColor(t['primary']), 1.3))
            p.setBrush(QColor(t['surface_card']))
            p.shear(0, -.30)
            p.drawRoundedRect(QRectF(-39, -10, 78, 30), 2, 2)
            p.setPen(QPen(_ink(t['primary'], .78), 1.4))
            for y in (-4, 2, 8):
                path = QPainterPath(QPointF(-39, y))
                path.cubicTo(-9, y - 5, 5, y + 12, 39, y + 4)
                p.drawPath(path)
        else:
            p.setPen(QPen(_ink(t['primary'], .7), 1.4, Qt.PenStyle.DashLine))
            p.drawLine(0, -52, 0, -10)
            p.setBrush(_ink(t['primary'], .12))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(0, -52), 11, 11)
            p.setBrush(QColor(t['primary']))
            p.drawEllipse(QPointF(0, -52), 5, 5)


class SurveySplash(SplashScreen):
    """A single radar sweep breaks into small echoes inside the existing splash."""

    dismissed = pyqtSignal()

    def __init__(self, icon, parent):
        super().__init__(icon, parent, enableShadow=False)
        self.iconWidget.hide()
        self.titleBar.hide()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.reveal = motion.PaintAnimation(self, constants.SPLASH_DURATION_MS)
        self.reveal.finished.connect(self.close)
        self._deadline = QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(self.close)

    def showEvent(self, event):
        super().showEvent(event)
        # Building the rest of the window can take longer than the entire
        # startup sequence. Count only time when a frame can actually be seen.
        QApplication.instance().installEventFilter(self)
        self.reveal.play()
        animated = self.reveal.state() == self.reveal.State.Running
        self._deadline.start(constants.SPLASH_DURATION_MS if animated else 0)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress,
                            QEvent.Type.TouchBegin, QEvent.Type.Wheel):
            if isinstance(obj, QWidget) and obj.window() is self.window():
                self.close()
        return super().eventFilter(obj, event)

    def hideEvent(self, event):
        if animation := getattr(self, 'reveal', None):
            QApplication.instance().removeEventFilter(self)
            self._deadline.stop()
            animation.stop()
            self.dismissed.emit()
        super().hideEvent(event)

    def paintEvent(self, event):
        t = tokens(isDarkTheme())
        p = QPainter(self)
        progress = self.reveal.progress
        if 0.72 < progress < 1.:
            p.setOpacity((1. - progress) / .28)
        p.fillRect(self.rect(), QColor(t['bg_surface']))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(self.width() / 2, self.height() / 2)
        # Static contour lines leave a quiet area around the app mark.
        width = min(560., self.width() * .48)
        for side in (-1, 1):
            p.save()
            p.scale(side, 1)
            gradient = QLinearGradient(72, 0, width, 0)
            for at, opacity in ((0., 0.), (.40, .28), (1., 0.)):
                gradient.setColorAt(at, _ink(t['primary'], opacity))
            p.setPen(QPen(gradient, 1.1))
            for i in range(11):
                y = (i - 5) * 8
                line = QPainterPath(QPointF(66, y * .5))
                line.cubicTo(width * .5, y + side * 85, width * .45 + i * 6,
                             1.4 * y - side * 125, width, 1.5 * y - side * 30)
                p.drawPath(line)
            p.restore()
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(64):
            angle = i * (2 * pi / 64)
            if sin(angle) > .83:
                continue  # Leave the wordmark clear even as the ring disperses.
            life = min(1., max(0., (progress - .22 - .14 * (i % 5) / 5) / .62))
            if life >= 1:
                continue
            distance = 67 + (36 + i * 17 % 50) * life
            p.setBrush(_ink(t['primary'], (1 - life) * .8))
            radius = (1.4 + .5 * (i % 3)) * (1 - life)
            p.drawEllipse(QPointF(cos(angle) * distance, sin(angle) * distance - 14),
                          radius, radius)
        icon_side = round(88 - 6 * (1 - progress) ** 3)
        self.icon().paint(p, -icon_side // 2, -icon_side // 2 - 14, icon_side, icon_side)
        p.setPen(QColor(t['text_primary']))
        font = ui_font(constants.FONT_SIZE_TITLE)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(-105, 40, 210, 42), Qt.AlignmentFlag.AlignCenter, 'MyGPR')
