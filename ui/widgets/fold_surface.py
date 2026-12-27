"""Transient concertina projection for the controls inside a folding card."""
from math import sqrt

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPixmap, QPolygonF, QTransform
from PyQt6.QtWidgets import QLineEdit, QWidget

from ui.design_tokens import color


class FoldSurface(QWidget):
    """Use a single small raster for the duration of the host's height tween."""

    def __init__(self, viewport):
        super().__init__(viewport)
        self.hide()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.frame = QPixmap()

    def begin(self, content: QWidget) -> None:
        if not self.frame.isNull():
            return  # direction reversal
        pixels = content.width() * content.height() * content.devicePixelRatioF() ** 2
        if content.height() < 36 or pixels > 1_250_000 or content.width() < 64:
            return
        for widget in content.findChildren(QWidget):
            if widget.inherits('QOpenGLWidget') or (
                    isinstance(widget, QLineEdit) and widget.echoMode() != QLineEdit.EchoMode.Normal):
                return
        self.frame = content.grab()
        if self.frame.isNull():
            return
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()

    def finish(self) -> None:
        self.hide()
        self.frame = QPixmap()

    def paintEvent(self, event):
        if self.frame.isNull():
            return
        width, height = self.width(), self.height()
        full_height = self.frame.deviceIndependentSize().height()
        if height >= full_height or height < 1:
            return
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(color('surface_card')))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # A sheet seen end-on loses projected height as its creases recede.
        # sin(angle) gives the apparent depth when height / full = cos(angle).
        depth = sqrt(1 - (height / full_height) ** 2)
        inset = min(18., width * .075) * depth
        faces = 4 if full_height >= 150 else 2
        step = height / faces
        source_step = self.frame.height() / faces
        for i in range(faces):
            top, bottom = (inset, 0.) if i % 2 else (0., inset)
            y = step * i
            target = QPolygonF([QPointF(top, y), QPointF(width - top, y),
                                QPointF(width - bottom, y + step), QPointF(bottom, y + step)])
            face = QRectF(0., y, width, step)
            matrix = QTransform()
            source = QPolygonF([face.topLeft(), face.topRight(), face.bottomRight(), face.bottomLeft()])
            if not QTransform.quadToQuad(source, target, matrix):
                continue
            p.save()
            p.setTransform(matrix, True)
            p.drawPixmap(face, self.frame, QRectF(0., i * source_step, self.frame.width(), source_step))
            p.restore()
            shade = QLinearGradient(0, y, 0, y + step)
            dark = QColor(12, 17, 23, round((75 if i % 2 else 42) * depth))
            sheen = QColor(255, 255, 255, round(21 * depth))
            shade.setColorAt(0, dark if i % 2 else sheen)
            shade.setColorAt(1, sheen if i % 2 else dark)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shade)
            p.drawPolygon(target)
