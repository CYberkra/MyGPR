"""Small, settings-local controls and palette for the desktop preferences page."""
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ui import constants, motion
from ui.design_tokens import color, rgba, tokens
from ui.widgets.survey_art import SurveyRail
from qfluentwidgets import FluentIcon as FIF


def _theme_swatch(dark: bool) -> QIcon:
    """A miniature workbench, drawn once from the actual light or dark tokens."""
    t = tokens(dark)
    pix = QPixmap(132, 80)
    pix.setDevicePixelRatio(2.)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(t['border_default']), 1))
    p.setBrush(QColor(t['bg_surface']))
    p.drawRoundedRect(QRectF(.5, .5, 65, 39), 5, 5)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(t['surface_card']))
    p.drawRoundedRect(QRectF(4, 10, 14, 26), 2, 2)
    p.setBrush(QColor(t['bg_muted']))
    p.drawRoundedRect(QRectF(21, 10, 41, 26), 2, 2)
    p.setBrush(QColor(t['primary']))
    p.drawRoundedRect(QRectF(25, 4, 16, 3), 1.5, 1.5)
    p.drawRoundedRect(QRectF(6, 14, 10, 4), 1, 1)
    p.setPen(QPen(QColor(t['text_secondary']), 1.2))
    for y in (15, 19, 23):
        p.drawLine(24, y, 59, y + (y - 12) // 2)
    p.end()
    return QIcon(pix)


class SettingsSurface(QWidget):
    """Paint the common paper without cascading QSS through hidden forms."""

    def paintEvent(self, event):
        QPainter(self).fillRect(event.rect(), QColor(color('bg_surface')))


class SettingsRail(SurveyRail):
    """A small travelling marker. Selection and focus stay on real buttons."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName('settingsSidebar')
        self._current = None
        self._from_y = 0.
        self.slide = motion.PaintAnimation(self, 185)

    def _position(self):
        target = self._current.geometry().center().y()
        return target + (self._from_y - target) * (1 - self.slide.progress) ** 3

    def select(self, button):
        if button is self._current:
            return
        if self._current is not None:
            self._from_y = self._position()
            self.slide.play()
        self._current = button
        self.update()

    def hideEvent(self, event):
        self.slide.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._current is None:
            return
        mark = QPainter(self)
        mark.setRenderHint(QPainter.RenderHint.Antialiasing)
        mark.setPen(Qt.PenStyle.NoPen)
        mark.setBrush(QColor(color('primary')))
        progress = self.slide.progress
        half = 10 + 26 * progress * (1 - progress)
        mark.drawRoundedRect(QRectF(4, self._position() - half, 3, 2 * half), 1.5, 1.5)


class _ChoiceButton(QRadioButton):
    """Include the segment's padded ends in the native radio hit area."""

    def hitButton(self, pos):
        return self.rect().contains(pos)


class SettingsChoice(QWidget):
    """An exclusive set of visible buttons whose stored values match the preference."""

    currentIndexChanged = pyqtSignal(int)
    currentTextChanged = pyqtSignal(str)

    def __init__(self, choices: tuple[tuple[str, str, str], ...], parent=None):
        super().__init__(parent)
        self._choices = choices
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        for index, (label, _value, name) in enumerate(choices):
            button = _ChoiceButton(label, self)
            button.setObjectName(name)
            button.setAccessibleName(label)
            button.setProperty('settingsRole', 'segment')
            self._group.addButton(button, index)
            layout.addWidget(button)
        self._group.button(0).setChecked(True)
        self.setFocusProxy(self._group.button(0))
        self._group.idToggled.connect(self._selection_changed)

    def _selection_changed(self, index: int, checked: bool) -> None:
        if checked:
            self.setFocusProxy(self._group.button(index))
            self.currentIndexChanged.emit(index)
            self.currentTextChanged.emit(self.currentText())

    def currentData(self) -> str:
        return self._choices[self._group.checkedId()][1]

    def currentText(self) -> str:
        return self.currentData()

    def findData(self, value: str) -> int:
        return next((i for i, option in enumerate(self._choices) if option[1] == value), -1)

    def setCurrentIndex(self, index: int) -> None:
        button = self._group.button(index)
        if button is not None:
            keep_focus = any(option.hasFocus() for option in self._group.buttons())
            button.setChecked(True)
            if keep_focus:
                self._group.checkedButton().setFocus(Qt.FocusReason.OtherFocusReason)

    def setCurrentText(self, value: str) -> None:
        self.setCurrentIndex(self.findData(value))

    def show_theme_swatches(self) -> None:
        for button in self._group.buttons():
            value = self._choices[self._group.id(button)][1]
            button.setIcon(_theme_swatch(value == constants.THEME_DARK))
            button.setIconSize(QSize(66, 40))
            button.setMinimumHeight(56)

    def show_effects_swatches(self, dark: bool) -> None:
        """Show one, two or three traces for the three motion levels."""
        for button in self._group.buttons():
            mode = self._choices[self._group.id(button)][1]
            layers = constants.EFFECTS_MODES.index(mode) + 1
            pix = QPixmap(132, 60)
            pix.setDevicePixelRatio(2.)
            pix.fill(Qt.GlobalColor.transparent)
            p = QPainter(pix)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            ink = QColor(color('text_accent', dark))
            for i in range(layers):
                ink.setAlphaF(1. - i * .32)
                p.setPen(QPen(ink, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                path = QPainterPath(QPointF(6, 19 + i * 3))
                path.cubicTo(25, 19 + i * 3, 28, 8 + i * 6, 51, 8 + i * 6)
                p.drawPath(path)
                p.setBrush(ink)
                p.drawEllipse(QPointF(52, 8 + i * 6), 1.8 - i * .4, 1.8 - i * .4)
                p.setBrush(Qt.BrushStyle.NoBrush)
            p.end()
            button.setIcon(QIcon(pix))
            button.setIconSize(QSize(66, 30))


class SettingsDisclosure(QWidget):
    """A keyboard-accessible expandable row with a visible current value."""

    def __init__(self, label: str, body: QWidget, parent=None):
        super().__init__(parent)
        self._label = label
        self.body = body
        self.toggle = QPushButton(self)
        self.toggle.setProperty('settingsRole', 'disclosure')
        self.toggle.setCheckable(True)
        self.toggle.setAccessibleName(label)
        self.summary = QLabel(self)
        self.summary.setProperty('settingsRole', 'hint')
        self.summary.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.summary.setContentsMargins(0, 0, 8, 0)

        header = QWidget(self)
        header.setProperty('settingsRole', 'disclosureHeader')
        row = QGridLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.toggle, 0, 0)
        row.addWidget(self.summary, 0, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(body)
        self.toggle.toggled.connect(self._show_body)
        self._show_body(False)

    def set_expanded(self, expanded: bool) -> None:
        self.toggle.setChecked(expanded)

    def _show_body(self, expanded: bool) -> None:
        self.toggle.setText(self._label)
        self.toggle.setIcon((FIF.ARROW_DOWN if expanded else FIF.CHEVRON_RIGHT_MED).qicon())
        self.toggle.setIconSize(QSize(10, 10))
        self.body.setVisible(expanded)


def settings_stylesheet(dark: bool) -> str:
    theme = tokens(dark)
    paper, rail = theme['bg_surface'], theme['bg_subtle']
    text, muted = theme['text_primary'], theme['text_secondary']
    edge, focus = theme['border_default'], theme['border_focus']
    accent, selected = theme['primary'], theme['primary_subtle']
    selected_text = theme['text_accent']
    hover, error = theme['bg_muted'], theme['error']
    return f"""
        QWidget#settingsPanel {{ background: {paper}; }}
        QWidget#settingsSidebar {{ background: {rail}; border-right: 1px solid {edge}; }}
        QLabel[settingsRole="title"] {{ color: {text}; font-size: {constants.FONT_SIZE_TITLE}pt; font-weight: 600; }}
        QLabel[settingsRole="label"] {{ color: {text}; font-weight: 600; }}
        QLabel[settingsRole="hint"] {{ color: {muted}; }}
        QLabel[settingsRole="error"] {{ color: {error}; }}
        QLineEdit#settingsSearch {{
            color: {text}; background: {theme['surface_card']}; border: 1px solid {edge};
            border-radius: 8px; padding: 5px 10px; min-height: 21px;
        }}
        QLineEdit#settingsSearch:focus {{ border-color: {focus}; }}
        QListView#settingsSearchResults {{
            color: {text}; background: {paper}; border: 1px solid {edge};
            selection-color: {text}; selection-background-color: {selected};
            outline: none;
        }}
        QListView#settingsSearchResults::item {{ min-height: 27px; padding: 2px 8px; }}
        QSlider[settingsRole="displaySlider"]::groove:horizontal {{
            height: 4px; background: {edge}; border-radius: 2px;
        }}
        QSlider[settingsRole="displaySlider"]::sub-page:horizontal {{ background: {accent}; }}
        QSlider[settingsRole="displaySlider"]::handle:horizontal {{
            background: {accent}; border: 2px solid {paper}; border-radius: 7px;
            width: 14px; margin: -5px 0;
        }}
        QSlider[settingsRole="displaySlider"]:focus::handle:horizontal {{ border-color: {text}; }}
        QWidget[settingsRole="row"], QWidget[settingsRole="disclosureHeader"] {{
            border-bottom: 1px solid {edge};
        }}
        QPushButton[settingsRole="nav"], QPushButton[settingsRole="disclosure"],
        QRadioButton[settingsRole="segment"] {{
            color: {text}; background: transparent; border: 1px solid transparent;
            border-radius: 6px; padding: 5px 10px; min-height: 22px;
        }}
        QPushButton[settingsRole="nav"], QPushButton[settingsRole="disclosure"] {{
            text-align: left; font-weight: 500;
        }}
        QRadioButton[settingsRole="segment"] {{ border: 1px solid {edge}; spacing: 0; }}
        QRadioButton[settingsRole="segment"]::indicator {{ width: 0; height: 0; }}
        QPushButton[settingsRole="nav"]:hover, QPushButton[settingsRole="disclosure"]:hover,
        QRadioButton[settingsRole="segment"]:hover {{ background: {hover}; }}
        QPushButton[settingsRole="nav"]:checked, QRadioButton[settingsRole="segment"]:checked {{
            color: {selected_text}; background: {selected}; border-color: {edge}; font-weight: 700;
        }}
        QPushButton[settingsRole="nav"] {{ padding: 8px 12px; }}
        QPushButton[settingsRole="nav"]:checked {{ border-color: {selected}; }}
        QPushButton[settingsRole]:focus, QRadioButton[settingsRole="segment"]:focus {{
            border: 1px solid {focus};
        }}
        QWidget[settingsFocus="true"] {{
            background: {rgba('primary', .045, dark)}; border: 1px solid {focus}; border-radius: 8px;
        }}
    """


def settings_label(text: str, role: str, *, wrap: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setProperty('settingsRole', role)
    label.setWordWrap(wrap)
    return label
