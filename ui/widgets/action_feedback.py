"""Short, local feedback for deliberate actions. Input and layout stay native."""
from PyQt6.QtCore import QEvent, QPoint, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QTextCursor
from PyQt6.QtWidgets import QAbstractButton, QGraphicsEffect, QTextEdit, QWidget

from ui import motion
from ui.design_tokens import color, radius


class _Rebound(QGraphicsEffect):
    """Deform only the button paint surface, never its hit area or its layout."""

    def __init__(self, button: QAbstractButton):
        super().__init__(button)
        self.setEnabled(False)
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(240)
        self.animation.setKeyValues([(0., 1.), (.34, -.38), (.6, .15), (.82, -.04), (1., 0.)])
        self.animation.valueChanged.connect(self.update)
        self.animation.finished.connect(self.reset)
        button.installEventFilter(self)
        button.pressed.connect(self.press)
        button.released.connect(self.release)

    def press(self):
        self.animation.stop()
        self.animation.setCurrentTime(0)
        self.setEnabled(self.parent().isVisible() and motion.effects_enabled())

    def release(self):
        if self.isEnabled() and motion.effects_enabled():
            motion.start_effect(self.animation)
        else:
            self.reset()

    def reset(self):
        self.animation.stop()
        self.setEnabled(False)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Hide, QEvent.Type.EnabledChange) and hasattr(self, 'animation'):
            self.reset()
        return False

    def boundingRectFor(self, rect):
        return rect.adjusted(-2., -2., 2., 2.)

    def draw(self, painter):
        # QWidget's direct drawSource path can ignore the painter transform.
        # A local, unpadded button pixmap also preserves its native DPI.
        pixmap, offset = self.sourcePixmap(mode=self.PixmapPadMode.NoPad)
        if pixmap.isNull() or offset is None:
            self.drawSource(painter)
            return
        rect = self.sourceBoundingRect()
        center = rect.center()
        amount = float(self.animation.currentValue())
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.translate(center)
        painter.scale(1 - min(.035, 7 / max(1., rect.width())) * amount, 1 - .09 * amount)
        painter.translate(-center)
        painter.drawPixmap(offset, pixmap)
        painter.restore()


def bind_rebound(*buttons: QAbstractButton) -> None:
    """Opt in small, frequently used actions without replacing existing effects."""
    for button in buttons:
        if button.graphicsEffect() is None:
            button.setGraphicsEffect(_Rebound(button))


def draw_glint(p: QPainter, rect: QRectF, corner: float, progress: float) -> None:
    """Move one tapered highlight at constant arc speed along a rounded border."""
    if not 0. < progress < 1. or not rect.isValid():
        return
    path = QPainterPath()
    path.addRoundedRect(rect, corner, corner)
    path.setCachingEnabled(True)
    ink = QColor(color('primary'))
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    for index in range(10):
        start = progress * 1.22 - .22 + index * .022
        if not -.022 < start < 1:
            continue
        ink.setAlphaF((index + 1) * .094)
        p.setPen(QPen(ink, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(path.trimmed(max(0., start), min(1., start + .022)))
    p.restore()


class _Pulse(QWidget):
    """One transparent surface, reused and stopped as soon as its host hides."""

    def __init__(self, parent, duration):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.animation = motion.PaintAnimation(self, duration)
        self.animation.finished.connect(self.hide)
        parent.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and self.isVisible():
            self.setGeometry(obj.rect())
        elif event.type() == QEvent.Type.Hide:
            self.hide()
        return False

    def play(self):
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.animation.play()

    def hideEvent(self, event):
        if animation := getattr(self, 'animation', None):
            animation.stop()
        super().hideEvent(event)


class _BorderFlash(_Pulse):
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_glint(p, QRectF(self.rect()).adjusted(1, 1, -1, -1),
                   radius('lg'), self.animation.progress)


def flash_border(widget: QWidget) -> QWidget | None:
    """Emphasize a changed input once. Nothing runs between changes."""
    layer = getattr(widget, '_border_flash', None)
    if not widget.isVisible() or not motion.effects_enabled():
        if layer is not None:
            layer.hide()
        return None
    if layer is None:
        layer = widget._border_flash = _BorderFlash(widget, 390)
    layer.play()
    return layer


class _LogDissolve(_Pulse):
    """Only line rectangles survive clear. No pixmap or text is retained."""

    def paintEvent(self, event):
        p = QPainter(self)
        accent, ink = QColor(color('primary')), QColor(color('text_secondary'))
        for row, rect in enumerate(self.lines):
            count = min(48, rect.width() // 5)
            for i in range(count):
                seed = 31 * i + 19 * row
                t = max(0., min(1., self.animation.progress * 1.3 - (seed % 7) / 20))
                if t >= 1.:
                    continue
                x = rect.x() + i * rect.width() / count + (seed % 23 + 14) * t
                y = rect.center().y() + seed % 9 - 4 - t * (seed % 13 + 5)
                tint = accent if seed % 4 == 0 else ink
                tint.setAlphaF(.58 * (1 - t))
                side = 1. + (seed % 3) * (1 - t)
                p.fillRect(QRectF(x, y, side, side), tint)


def dissolve_log(editor: QTextEdit) -> None:
    viewport = editor.viewport()
    if not viewport.isVisible() or editor.document().isEmpty() or not motion.effects_enabled():
        return
    layer = getattr(viewport, '_dissolve', None)
    if layer is None:
        layer = viewport._dissolve = _LogDissolve(viewport, 320)
    layer.lines = []
    # Stepping through visual lines works for both appended paragraphs and
    # wrapped HTML. The pixel below a cursor may still hit the previous line.
    cursor = editor.cursorForPosition(QPoint(0, 0))
    for _ in range(8):
        cursor.movePosition(QTextCursor.MoveOperation.StartOfLine)
        line = editor.cursorRect(cursor)
        if line.top() >= viewport.height():
            break
        end = QTextCursor(cursor)
        end.movePosition(QTextCursor.MoveOperation.EndOfLine)
        line.setRight(editor.cursorRect(end).x())
        if line.intersects(viewport.rect()):
            layer.lines.append(line.intersected(viewport.rect()))
        if not cursor.movePosition(QTextCursor.MoveOperation.Down):
            break
    if layer.lines:
        layer.play()
