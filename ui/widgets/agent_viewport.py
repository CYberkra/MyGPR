"""Reserve a side column when it fits, otherwise float over the workspace."""

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import QAbstractButton, QHBoxLayout, QLayout, QWidget

from ui.design_tokens import color


class _DismissArea(QAbstractButton):
    def __init__(self, parent):
        super().__init__(parent)
        self.opacity = 0.
        self.setAccessibleName('收起 Agent 抽屉')
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        ink = QColor(color('plot_background', True))
        ink.setAlphaF(self.opacity)
        painter.fillRect(self.rect(), ink)


class AgentViewport(QWidget):
    """Clip the sliding editor without resizing its controls or the file tree."""

    dismissed = pyqtSignal()
    _WIDTH = 360
    # Leave room for the processing tools, the plot and both sets of axes.
    _WORKSPACE = 740

    def __init__(self, host, tree, editor):
        super().__init__(host)
        self._tree = tree
        self.shade = _DismissArea(host)
        self.shade.clicked.connect(self.dismissed)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._escape.activated.connect(self.dismissed)
        slide = QHBoxLayout(self)
        slide.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        slide.setContentsMargins(0, 0, 0, 0)
        editor.setFixedWidth(self._WIDTH)
        slide.addWidget(editor, 0, Qt.AlignmentFlag.AlignLeft)
        host.installEventFilter(self)
        tree.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide):
            if self.isVisible():
                if obj is self.parentWidget():
                    self.setFixedHeight(obj.height())
                self._position()
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        super().showEvent(event)
        self.setFixedHeight(self.parentWidget().height())
        self._position()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position()

    def _position(self):
        host = self.parentWidget()
        tree_width = self._tree.width() if not self._tree.isHidden() else 0
        floating = host.width() - tree_width < self._WORKSPACE + self._WIDTH
        inset = 0 if floating else self.width()
        layout = host.layout()
        if layout.contentsMargins().right() != inset:
            layout.setContentsMargins(0, 0, inset, 0)
        self.move(host.width() - self.width(), 0)
        if floating and self.width() > 0:
            self.shade.setGeometry(0, 0, self.x(), host.height())
            self.shade.opacity = .28 * min(1., self.width() / self._WIDTH)
            self.shade.update()
            if self.shade.isHidden():
                self.shade.show()
                self.shade.raise_()
                self.raise_()
                if not self.isAncestorOf(self.window().focusWidget()):
                    self.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self.shade.hide()
