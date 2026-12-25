"""Display-gain slider controls shared by the settings page."""

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import QHBoxLayout, QSlider, QStackedWidget, QWidget
from qfluentwidgets import DoubleSpinBox

from ui.widgets.settings_controls import settings_label


class SettingsGainControls:
    """Build gain editors using the settings page's preview and preference state."""

    def _gain_slider_editor(self, spin: DoubleSpinBox, key: str, steps: tuple[float, ...]) -> QWidget:
        editor = QWidget()
        layout = QHBoxLayout(editor)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setObjectName(spin.objectName() + 'Slider')
        slider.setAccessibleName(spin.accessibleName() + '滑条')
        slider.setProperty('settingsRole', 'displaySlider')
        self._protect_scroll_input(slider)
        slider.setFixedWidth(144)
        slider.setRange(0, len(steps) - 1)
        slider.setTracking(False)
        if key == 'bscan_gain_alpha':
            slider.setToolTip('0–1 段可细调。可在数字框输入精确值。')
        layout.addWidget(slider)

        value_stack = QStackedWidget()
        live_value = settings_label('', 'label')
        live_value.setObjectName(slider.objectName() + 'Draft')
        live_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_stack.addWidget(spin)
        value_stack.addWidget(live_value)
        layout.addWidget(value_stack)
        editor.setFocusProxy(spin)

        def format_value(value: float) -> str:
            return f'{value:.{spin.decimals()}f}{spin.suffix()}'

        def preview_position(position: int) -> None:
            value = steps[position]
            live_value.setText(format_value(value))
            value_stack.setCurrentWidget(live_value)
            self._preview.set_preferences(self.bscan_view_settings() | {key: value})

        def finish_drag() -> None:
            value_stack.setCurrentWidget(spin)
            self._refresh_preview()

        def sync_position() -> None:
            if slider.isSliderDown():
                return
            value = spin.value()
            position = min(range(len(steps)), key=lambda index: abs(steps[index] - value))
            with QSignalBlocker(slider):
                slider.setValue(position)
            slider.setAccessibleDescription(f'当前值 {format_value(value)}')

        slider.sliderMoved.connect(preview_position)
        slider.sliderReleased.connect(finish_drag)
        slider.valueChanged.connect(lambda position: spin.setValue(steps[position]))
        self._sync_gain_slider_positions.append(sync_position)
        return editor
