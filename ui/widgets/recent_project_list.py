"""Recent project rows with real keyboard-accessible pin controls."""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QStyledItemDelegate, QVBoxLayout, QWidget
from qfluentwidgets import TransparentToolButton, isDarkTheme
from qfluentwidgets import FluentIcon as FIF

from ui import constants
from ui.design_tokens import color, radius
from ui.widgets.elided_caption import ElidedCaptionLabel


class RecentRowDelegate(QStyledItemDelegate):
    """Keep DisplayRole for search/accessibility. The row widget paints the text."""

    def paint(self, painter, option, index):
        # A second native label would show through the translucent selection.
        return


class RecentProjectRow(QWidget):
    selected = pyqtSignal(str)
    activated = pyqtSignal(str)
    pin_requested = pyqtSignal(str)

    def __init__(self, path: str, name: str, pinned: bool, parent=None, *, dark=None):
        super().__init__(parent)
        self.path = path
        self._selected = False
        self._dark = isDarkTheme() if dark is None else dark
        self.setObjectName('recentProjectRow')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(0)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 10, 10)
        row.setSpacing(12)
        self.badge = QLabel((name[:1] or 'P').upper(), self)
        self.badge.setObjectName('recentBadge')
        self.badge.setFixedSize(40, 40)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.badge)
        text = QVBoxLayout()
        text.setSpacing(3)
        self.name_label = ElidedCaptionLabel(self)
        self.name_label.setObjectName('recentName')
        self.path_label = ElidedCaptionLabel(self)
        self.path_label.setObjectName('recentPath')
        for label, value in ((self.name_label, name), (self.path_label, path)):
            label.setText(value)
            label.setAccessibleName(value)
            text.addWidget(label)
        row.addLayout(text, 1)
        self.status = QLabel('不可用', self)
        self.status.setObjectName('recentStatus')
        self.status.hide()
        row.addWidget(self.status)
        self.pin_button = TransparentToolButton(FIF.PIN, self)
        self.pin_button.setFixedSize(32, 32)
        self.pin_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pin_button.setCheckable(True)
        self.pin_button.setChecked(pinned)
        self.pin_button.setToolTip('取消固定' if pinned else '固定项目')
        self.pin_button.setAccessibleName(f'{self.pin_button.toolTip()}：{name}')
        self.pin_button.clicked.connect(lambda: self.pin_requested.emit(path))
        row.addWidget(self.pin_button)
        for label in (self.badge, self.name_label, self.path_label, self.status):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.apply_theme(self._dark)

    def set_selected(self, selected: bool) -> None:
        if self._selected == selected:
            return
        self._selected = selected
        self.apply_theme(self._dark)

    def set_error(self, error: str) -> None:
        self.status.setVisible(bool(error))
        self.setToolTip(f'{self.path}\n{error}' if error else self.path)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.path)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self.path)
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def apply_theme(self, dark: bool) -> None:
        self._dark = dark
        from ui.design_tokens import rgba
        from ui.theme_helpers import mono_font_families_qss
        # Fluent labels install their own QSS, which wins over ancestor QSS.
        for label, token, size, bold in (
                (self.name_label, 'text_primary', 15, True),
                (self.path_label, 'text_muted', 12, False)):
            label.setTextColor(color(token, False), color(token, True))
            font = label.font()
            font.setPixelSize(size)
            font.setBold(bold)
            label.setFont(font)
        bg = rgba('primary', 0.12 if dark else 0.07, dark) if self._selected else color('surface_card', dark)
        border = rgba('primary', 0.68 if dark else 0.54, dark) if self._selected else color('border_default', dark)
        badge_bg = rgba('primary', 0.22 if dark else 0.12, dark) if self._selected else color('bg_muted', dark)
        badge_fg = color('text_accent' if self._selected else 'text_secondary', dark)
        self.setStyleSheet(
            f'QWidget#recentProjectRow {{ background: {bg}; border: 1px solid {border};'
            f' border-radius: {radius("xl")}px; }}'
            f'QWidget#recentProjectRow:hover {{ border-color: {color("primary", dark)}; }}'
            f'#recentProjectRow TransparentToolButton:checked {{ background: {rgba("primary", .16, dark)}; }}'
            f'QLabel {{ background: transparent; border: none; }}'
            f'#recentBadge {{ background: {badge_bg};'
            f' color: {badge_fg}; border-radius: {radius("lg")}px; font-size: {constants.FONT_SIZE_SECTION}pt; font-weight: 700; }}'
            f'#recentName {{ color: {color("text_primary", dark)}; font-size: {constants.FONT_SIZE_BODY}pt; font-weight: 600; }}'
            f'#recentPath {{ color: {color("text_muted", dark)}; font-size: {constants.FONT_SIZE_SECONDARY}pt;'
            f' font-family: {mono_font_families_qss()}; }}'
            f'#recentStatus {{ color: {color("warning", dark)}; font-size: {constants.FONT_SIZE_SECONDARY}pt; }}')
