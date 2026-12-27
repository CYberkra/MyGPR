"""A compact, keyboard-operable view of the foreground task in the output bar."""

from PyQt6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QAbstractButton, QSizePolicy
from qfluentwidgets import isDarkTheme

from ui import motion
from ui.design_tokens import color

from .action_feedback import draw_glint


class ActivityIsland(QAbstractButton):
    """One timeline for the silhouette. Progress never restarts the transition."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMaximumWidth(256)
        self._job_id = self._title = self._status = ''
        self._percent = -1
        self.extent = 0.
        self.morph = QVariantAnimation(self)
        self.morph.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.morph.valueChanged.connect(self._set_extent)
        self.morph.finished.connect(self._settle)
        self.hide()

    def sizeHint(self):
        return QSize(256, 28)

    def minimumSizeHint(self):
        return QSize(44, 28)

    def set_activity(self, job_id: str, title: str, status: str, percent: int):
        previous = bool(self._job_id)
        self._job_id = job_id
        if job_id:
            self._title, self._status, self._percent = title, status, percent
            self._describe()
        if previous == bool(job_id):
            return
        self.morph.stop()
        self.setEnabled(bool(job_id))
        if job_id:
            self.show()
        target = float(bool(job_id))
        if not self.isVisible() or not motion.effects_enabled() or target == self.extent:
            self._settle()
            return
        # setDuration may emit a value at the previous currentTime.
        origin = self.extent
        self.morph.setDuration(320 if job_id else 180)
        self.morph.setStartValue(origin)
        self.morph.setEndValue(target)
        motion.start_effect(self.morph)

    def set_progress(self, job_id: str, percent: int):
        if self._job_id == job_id and self._percent != percent:
            self._percent = percent
            self._describe()

    def _set_extent(self, value):
        self.extent = value
        self.update()

    def _settle(self):
        self._set_extent(float(bool(self._job_id)))
        if not self._job_id:
            self.hide()

    def hideEvent(self, event):
        if animation := getattr(self, 'morph', None):
            animation.stop()
            self._set_extent(float(bool(self._job_id)))
            if not self._job_id:
                self.hide()
        super().hideEvent(event)

    def _label(self):
        if self._status == 'queued':
            return '排队'
        return f'{self._percent}%' if self._percent >= 0 else '运行中'

    def _describe(self):
        label = f'查看任务 · {self._title} · {self._label()}'
        self.setAccessibleName(label)
        self.setToolTip(label)
        self.update()

    def paintEvent(self, event):
        if not self.extent:
            return
        dark = isDarkTheme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = QColor(color('text_inverse', dark))
        accent = QColor(color('primary_hover', not dark))
        bg = QColor(color('text_primary', dark))
        if self.underMouse():
            bg = bg.darker(106) if dark else bg.lighter(120)
        width = 24. + (self.width() - 28.) * self.extent
        pill = QRectF(self.width() - width - 2, 2, width, 24.)
        if self.isDown():
            pill.adjust(1, 1, -1, -1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(pill, 12, 12)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(color('border_focus', dark)), 1.5))
            p.drawRoundedRect(pill.adjusted(-1, -1, 1, 1), 13, 13)
        if self._job_id:
            draw_glint(p, pill, 12, self.extent)
        center = QPointF(pill.left() + 12 + 4 * self.extent, pill.center().y())
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(accent, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if self._status == 'queued':
            p.drawEllipse(center, 6., 6.)
            p.drawLine(center, center + QPointF(0, -3))
            p.drawLine(center, center + QPointF(2, 1))
        elif self._percent >= 0:
            arc = QRectF(center.x() - 6, center.y() - 6, 12., 12.)
            track = QColor(ink)
            track.setAlpha(74)
            p.setPen(QPen(track, 1.6))
            p.drawEllipse(arc)
            p.setPen(QPen(accent, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc, 90 * 16, -round(360 * 16 * self._percent / 100))
        else:
            for dx, h in ((-4, 2), (0, 5), (4, 3)):
                p.drawLine(center + QPointF(dx, -h), center + QPointF(dx, h))

        # Elide a long file name without squeezing the status or percentage.
        p.setOpacity(max(0., (self.extent - .6) / .4))
        label = self._label()
        area = pill.adjusted(29, 0, -11, 0)
        length = p.fontMetrics().horizontalAdvance(label)
        if area.width() >= length:
            p.setPen(accent)
            p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)
            area.adjust(0, 0, -length - 10, 0)
            if area.width() > 8:
                p.setPen(ink)
                text = p.fontMetrics().elidedText(
                    self._title, Qt.TextElideMode.ElideMiddle, int(area.width()))
                p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
