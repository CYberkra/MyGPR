"""Present the existing task/log stack without continuously resizing live plots."""

from PyQt6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QShortcut
from PyQt6.QtWidgets import QApplication, QLayout, QVBoxLayout, QWidget

from ui import motion
from ui.design_tokens import color, radius


class _Expansion(QWidget):
    """Carry the initiating pill to the new surface, keeping real controls live."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.animation = motion.PaintAnimation(self, 240)
        self.animation.finished.connect(self.hide)
        self.hide()

    def play(self, origin: QRect, target: QRect):
        if not target.isValid() or not origin.isValid() or not motion.effects_enabled():
            return
        self.setGeometry(origin.united(target).adjusted(-2, -2, 2, 2))
        self._start = QRectF(origin.translated(-self.pos()))
        self._end = QRectF(target.translated(-self.pos()))
        self.raise_()
        self.show()
        self.animation.play()

    def hideEvent(self, event):
        if animation := getattr(self, 'animation', None):
            animation.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        t = self.animation.progress
        if t >= 1.:
            return
        # The short axis leads so the island first lifts, then unfurls.
        a, b = self._start, self._end
        x = 1 - (1 - t) ** 3
        y = 1 - (1 - t) ** 4
        rect = QRectF(a.x() + (b.x() - a.x()) * x, a.y() + (b.y() - a.y()) * y,
                      a.width() + (b.width() - a.width()) * x,
                      a.height() + (b.height() - a.height()) * y)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        corner = 14 - 6 * x
        # The growing silhouette reveals the live table, without a screenshot
        # of log contents or a mask that would redirect clicks to the plot.
        p.save()
        p.setClipRect(b)
        outside = QPainterPath()
        outside.addRect(b)
        outside.addRoundedRect(rect, corner, corner)
        paper = QColor(color('bg_surface'))
        paper.setAlphaF(.97 * (1 - t ** 2))
        p.fillPath(outside, paper)
        p.restore()
        ink = QColor(color('primary'))
        ink.setAlphaF(.54 * (1 - t ** 2))
        p.setPen(QPen(ink, 1.4))
        wash = QLinearGradient(rect.topRight(), rect.bottomLeft())
        ink.setAlphaF(.14 * (1 - t))
        wash.setColorAt(0, ink)
        ink.setAlphaF(.04 * (1 - t))
        wash.setColorAt(1, ink)
        p.setBrush(wash)
        p.drawRoundedRect(rect, corner, corner)


class OutputSurface(QWidget):
    """Use a bottom flyout on short screens and the draggable dock elsewhere.

    Only the QStackedWidget changes parent when crossing the height threshold.
    The output header, job table, selection and log document stay alive.
    """

    mode_changed = pyqtSignal()
    # Leave 350 logical pixels for the plot and tools plus a usable dock.
    _DOCK_HEIGHT = 500

    def __init__(self, host, splitter, panel):
        super().__init__(host)
        self.hide()
        self._splitter = splitter
        self._panel = panel
        self.compact = False
        self._expansion = _Expansion(host)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(2, 6, 2, 2)
        self._escapes = []
        for parent in (self, panel):
            shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), parent)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setEnabled(False)
            shortcut.activated.connect(self._dismiss)
            self._escapes.append(shortcut)
        splitter.installEventFilter(self)

    def _dismiss(self):
        self._panel.set_open(False)
        self._panel._tabs.currentItem().setFocus(Qt.FocusReason.ShortcutFocusReason)

    def showEvent(self, event):
        super().showEvent(event)
        QApplication.instance().installEventFilter(self)

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        super().hideEvent(event)

    def eventFilter(self, obj, event):
        if obj is self._splitter and event.type() in (QEvent.Type.Show, QEvent.Type.Resize):
            self._expansion.hide()
            self._adapt()
        elif (event.type() == QEvent.Type.MouseButtonPress and self.isVisible()
              and isinstance(obj, QWidget) and obj.window() is self.window()):
            pos = event.globalPosition().toPoint()
            if not any(w.rect().contains(w.mapFromGlobal(pos)) for w in (self, self._panel)):
                self._panel.set_open(False)
        return False

    def _adapt(self):
        compact = self._splitter.height() < self._DOCK_HEIGHT
        if compact != self.compact:
            self.compact = compact
            panel = self._panel
            current = QApplication.focusWidget()
            refocus = current is not None and panel._content.isAncestorOf(current)
            (self if compact else panel).layout().addWidget(panel._content)
            panel.job_table().context_table().horizontalHeader().setVisible(not compact)
            panel.setMaximumHeight(panel.minimumSizeHint().height() if compact else 16777215)
            self._splitter.handle(1).setEnabled(not compact)
            panel._content.setVisible(panel.is_open())
            self.mode_changed.emit()
            self.sync()
            if refocus:
                current.setFocus(Qt.FocusReason.OtherFocusReason)
        elif compact:
            self.sync()

    def sync(self):
        panel = self._panel
        floating = self.compact and panel.is_open()
        for shortcut in self._escapes:
            shortcut.setEnabled(floating)
        self._expansion.hide()
        if not floating:
            self.hide()
            return
        # On the shortest screens leave a complete row and the in-place
        # action visible. More jobs remain scrollable in the same table.
        available = self._splitter.height()
        if panel._current_tab == 'jobs':
            rows = 2 if available >= 440 else 1
            row_height = panel.job_table().context_table().verticalHeader().defaultSectionSize()
            height = row_height * rows + 22
        else:
            height = max(84, min(144, available // 4))
        bottom = self._splitter.geometry().bottom() + 1 - panel.minimumSizeHint().height()
        self.setGeometry(6, bottom - height, self.parentWidget().width() - 12, height)
        self.show()
        self.raise_()

    def anchor(self, button):
        return QRect(button.mapTo(self.parentWidget(), QPoint()), button.size())

    def expand(self, origin):
        panel = self._panel
        if self.compact:
            target = self.geometry().adjusted(1, 1, -1, -1)
        else:
            target = self.anchor(panel).adjusted(4, 2, -4, -3)
        self._expansion.play(origin, target)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        shade = QColor('#000000')
        for width in (7, 4):
            shade.setAlpha(16)
            p.setPen(QPen(shade, width))
            p.drawRoundedRect(frame, radius('lg'), radius('lg'))
        p.setPen(QPen(QColor(color('border_default')), 1))
        p.setBrush(QColor(color('bg_surface')))
        p.drawRoundedRect(frame, radius('lg'), radius('lg'))
