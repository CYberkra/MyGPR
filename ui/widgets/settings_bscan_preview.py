"""Current-line or ideal layered B-scan for comparing display settings."""

from dataclasses import replace

import numpy as np
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ui.constants import BSCAN_AGC_KEYS, BSCAN_GAIN_KEYS, BSCAN_TVG_NODES
from ui.desktop_backend_facade import build_preview_bundle, compute_display_levels
from ui.design_tokens import tokens
from ui.settings_manager import DEFAULT_SETTINGS
from ui.widgets.bscan_view import BScanView


_LEVEL_KEYS = ('bscan_p_low', 'bscan_p_high')
_DISPLAY_KEYS = ('bscan_colormap', 'bscan_contrast', 'bscan_colorbar_visible', *_LEVEL_KEYS, *BSCAN_GAIN_KEYS)
_BASELINE = {'bscan_gain_mode': 'off', 'bscan_contrast': 1.0, 'bscan_p_low': 2.0, 'bscan_p_high': 98.0}
_MAX_PREVIEW_SAMPLES = 450
_MAX_PREVIEW_TRACES = 600


def _slice_axis(values, step: int):
    if values is None:
        return None
    return np.ascontiguousarray(np.asarray(values)[::step])


def _bounded_preview_bundle(bundle):
    """Detach a small settings preview from the full-resolution file mapping."""
    matrix = np.asanyarray(bundle.matrix)
    rows, columns = matrix.shape
    row_step = max(1, (rows + _MAX_PREVIEW_SAMPLES - 1) // _MAX_PREVIEW_SAMPLES)
    col_step = max(1, (columns + _MAX_PREVIEW_TRACES - 1) // _MAX_PREVIEW_TRACES)
    preview = np.array(
        matrix[::row_step, ::col_step], dtype=np.float32, order='C', copy=True,
    )
    preview.setflags(write=False)
    vmin, vmax = compute_display_levels(preview)
    return replace(
        bundle,
        matrix=preview,
        vmin=vmin,
        vmax=vmax,
        sample_axis=_slice_axis(bundle.sample_axis, row_step),
        depth_axis_m=_slice_axis(bundle.depth_axis_m, row_step),
        sample_indices=_slice_axis(bundle.sample_indices, row_step),
        trace_axis_m=_slice_axis(bundle.trace_axis_m, col_step),
        trace_elevation_m=_slice_axis(bundle.trace_elevation_m, col_step),
        trace_indices=_slice_axis(bundle.trace_indices, col_step),
        source_trace_ids=_slice_axis(bundle.source_trace_ids, col_step),
        trace_qc_bad_mask=_slice_axis(bundle.trace_qc_bad_mask, col_step),
        trace_qc_local_mask=_slice_axis(bundle.trace_qc_local_mask, col_step),
    )


def _preview_ratio(indices, original_count: int, displayed_count: int) -> str:
    if indices is not None and np.asarray(indices).size >= 2:
        ratio = abs(float(np.asarray(indices)[1]) - float(np.asarray(indices)[0]))
    else:
        ratio = max(1.0, float(original_count) / max(1, displayed_count))
    if np.isclose(ratio, round(ratio)):
        return str(max(1, int(round(ratio))))
    return f'{max(1.0, ratio):.1f}'


def _ideal_bundle():
    """Three separated Ricker echoes with successively weaker amplitudes."""
    time_window_ns = 120.0
    sample_axis = np.linspace(0.0, time_window_ns, 241)
    position = np.linspace(-1.0, 1.0, 180)
    time = sample_axis[:, None]
    matrix = np.zeros((sample_axis.size, position.size), dtype=np.float64)
    for arrival_ns, width_ns, amplitude in (
        (18.0, 2.2, 0.70),
        (52.0 + 5.0 * position, 2.5, 0.20),
        (91.0 + 5.0 * position**2, 3.0, 0.036),
    ):
        offset = (time - arrival_ns) / width_ns
        squared = offset**2
        matrix += amplitude * (1.0 - 2.0 * squared) * np.exp(-squared)
    matrix = matrix.astype(np.float32)
    matrix.setflags(write=False)
    bundle = build_preview_bundle(
        'settings-ideal-bscan', matrix, time_axis_ns=sample_axis, time_window_ns=time_window_ns,
    )
    return replace(
        bundle, x_label='道号', y_label='双程走时 (ns)', sample_axis_label='双程走时 (ns)',
    )


class _PreviewBScanView(BScanView):
    """Allow viewport navigation without exposing data editing or plot actions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('settingsBscanView')
        self.setAccessibleName('理想雷达剖面')
        self.setMinimumHeight(230)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for widget in self.findChildren(QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fullscreen_shortcut.setEnabled(False)
        self.set_levels_follow_view(False)
        self.set_title_visible(False)
        self._crosshair_on = False
        self.setToolTip('滚轮缩放 · 左键拖动平移 · 左键双击复位')
        self._glw.setToolTip(self.toolTip())
        self._glw.viewport().installEventFilter(self)

    def eventFilter(self, watched, event):
        if (watched is self._glw.viewport()
                and event.type() == QEvent.Type.MouseButtonDblClick
                and event.button() == Qt.MouseButton.LeftButton):
            self.fit_all()
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _on_mouse_clicked(self, _event) -> None:
        """Keep clicks from opening menus, picking data, or selecting markers."""

    def _on_mouse_moved(self, _pos) -> None:
        """Navigation only: no crosshair readout or marker hover."""

    def _layout_fullscreen_controls(self):
        self._fullscreen_btn.hide()


_CURRENT_HINT = '打开设置增益，且与处理界面所选图像保持一致。'
_BASELINE_HINT = '关闭设置增益，使用默认对比度和百分位，且与处理界面所选图像保持一致。'
_ORIGINAL_HINT = '关闭设置增益，未处理的原始图像。'


class SettingsBScanPreview(QFrame):
    """Compare display settings on the current line, its raw input, or an ideal fallback."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('settingsBscanPreview')
        self.setAccessibleName('理想剖面 B-scan 显示预览')
        self.setMinimumWidth(270)
        self._view = None
        self._view_bundle = None
        self._bundle = None
        self._original_bundle = None
        self._ideal = None
        self._preferences = {key: DEFAULT_SETTINGS[key] for key in _DISPLAY_KEYS}
        self._rendered = {}
        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(45)
        self._redraw.timeout.connect(self._refresh)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(12, 12, 12, 9)
        self._layout.setSpacing(7)
        header = QHBoxLayout()
        self._title = QLabel('理想剖面', self)
        self._title.setObjectName('settingsBscanTitle')
        header.addWidget(self._title)
        header.addStretch(1)
        self._current = QPushButton('当前显示', self)
        self._current.setObjectName('settingsBscanCurrent')
        self._current.setToolTip(_CURRENT_HINT)
        self._baseline = QPushButton('基准', self)
        self._baseline.setObjectName('settingsBscanBaseline')
        self._baseline.setToolTip(_BASELINE_HINT)
        self._original = QPushButton('原始输入', self)
        self._original.setObjectName('settingsBscanOriginal')
        self._original.setToolTip(_ORIGINAL_HINT)
        self._original.setEnabled(False)
        self._modes = QButtonGroup(self)
        self._modes.setExclusive(True)
        for button in (self._current, self._baseline, self._original):
            button.setCheckable(True)
            self._modes.addButton(button)
            header.addWidget(button)
        self._current.setChecked(True)
        self._modes.buttonClicked.connect(self._compare)
        self._layout.addLayout(header)

        self._caption = QLabel(self)
        self._caption.setObjectName('settingsBscanCaption')
        self._caption.setTextFormat(Qt.TextFormat.PlainText)
        self._caption.setWordWrap(True)
        self._caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # All three modes reserve the same five-line area; short hints never steal plot height.
        self._caption.setMinimumHeight(self._caption.fontMetrics().lineSpacing() * 5 + 8)
        self._caption.setMaximumHeight(self._caption.minimumHeight())
        self._layout.addWidget(self._caption)
        self._update_caption()
        self.apply_theme(False)

    def apply_theme(self, dark: bool) -> None:
        self._dark = dark
        palette = tokens(dark)
        self.setStyleSheet(f'''
            QFrame#settingsBscanPreview {{
                background: {palette['plot_background']};
                border: 1px solid {palette['border_default']}; border-radius: 6px;
            }}
            QLabel#settingsBscanTitle {{ color: {palette['text_primary']}; font-weight: 600; }}
            QLabel#settingsBscanCaption {{ color: {palette['plot_foreground']}; padding: 2px; }}
            QPushButton#settingsBscanCurrent, QPushButton#settingsBscanBaseline,
            QPushButton#settingsBscanOriginal {{
                background: {palette['surface_card']}; color: {palette['text_primary']};
                border: 1px solid {palette['border_default']};
                border-radius: 4px; padding: 3px 8px; min-height: 20px;
            }}
            QPushButton#settingsBscanCurrent:checked, QPushButton#settingsBscanBaseline:checked,
            QPushButton#settingsBscanOriginal:checked {{
                background: {palette['primary_subtle']}; color: {palette['primary_active']};
            }}
            QPushButton#settingsBscanCurrent:hover, QPushButton#settingsBscanBaseline:hover,
            QPushButton#settingsBscanOriginal:hover {{
                border-color: {palette['primary_border']};
            }}
            QPushButton#settingsBscanCurrent:focus, QPushButton#settingsBscanBaseline:focus,
            QPushButton#settingsBscanOriginal:focus {{
                border-color: {palette['border_focus']};
            }}
        ''')

    def set_preview_bundle(self, bundle) -> None:
        """Use a bounded copy of the processing page's current input."""
        self._redraw.stop()
        self._bundle = _bounded_preview_bundle(bundle) if bundle is not None else None
        self._rendered = {}
        self._update_caption()
        self._sync_view_bundle()
        self._refresh()

    def set_original_preview_bundle(self, bundle) -> None:
        """Cache the bounded raw input independently of the processing selection."""
        self._redraw.stop()
        self._original_bundle = _bounded_preview_bundle(bundle) if bundle is not None else None
        self._original.setEnabled(self._original_bundle is not None)
        if self._original_bundle is None and self._original.isChecked():
            self._current.setChecked(True)
        self._rendered = {}
        self._update_caption()
        self._sync_view_bundle()
        self._refresh()

    def set_preferences(self, values: dict) -> None:
        """Receive committed appearance settings without emitting any write-back."""
        previous = self._display_values(baseline=False)
        self._preferences.update({key: values[key] for key in _DISPLAY_KEYS if key in values})
        if self._display_values(baseline=False) == previous:
            return
        if self._baseline.isChecked():
            self._current.setChecked(True)
        self._update_caption()
        if self.isVisible() and not self._redraw.isActive():
            self._redraw.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._view is None:
            self._view = _PreviewBScanView(self)
            self._view.apply_theme(self._dark)
            self._layout.insertWidget(1, self._view, 1)
        self._sync_view_bundle()
        self._refresh()

    def _display_bundle(self):
        if self._original.isChecked() and self._original_bundle is not None:
            return self._original_bundle
        if self._bundle is not None:
            return self._bundle
        if self._ideal is None:
            self._ideal = _ideal_bundle()
        return self._ideal

    def _sync_view_bundle(self) -> None:
        if self._view is None:
            return
        bundle = self._display_bundle()
        if bundle is not self._view_bundle:
            self._view.set_bundle(bundle)
            self._view_bundle = bundle

    def _display_values(self, *, baseline: bool, original: bool = False) -> dict:
        settings = self._preferences | _BASELINE if baseline else self._preferences.copy()
        if original and self._original_bundle is not None:
            settings['bscan_gain_mode'] = 'off'
        if settings['bscan_gain_mode'] != 'sec':
            settings.pop('bscan_gain_alpha')
        if settings['bscan_gain_mode'] != 'tvg':
            settings.pop('bscan_tvg_db')
            settings.pop('bscan_tvg_power')
        if settings['bscan_gain_mode'] != 'piecewise_tvg':
            for _, key, _ in BSCAN_TVG_NODES:
                settings.pop(key)
        if settings['bscan_gain_mode'] != 'agc':
            for key in BSCAN_AGC_KEYS:
                settings.pop(key)
        return settings

    def _compare(self, _button) -> None:
        self._update_caption()
        self._redraw.stop()
        self._sync_view_bundle()
        self._refresh()

    def _update_caption(self) -> None:
        original = self._original.isChecked() and self._original_bundle is not None
        bundle = self._original_bundle if original else self._bundle
        current = bundle is not None
        self._title.setText('当前剖面' if current else '理想剖面')
        self.setAccessibleName(f'{self._title.text()} B-scan 显示预览')
        if not current:
            text = _BASELINE_HINT if self._baseline.isChecked() else '三条反射的原始幅值由浅到深递减。'
            self._caption.setToolTip('')
            self._caption.setText(text)
            return
        rows = int(bundle.sample_count or bundle.matrix.shape[0])
        columns = int(bundle.trace_count or bundle.matrix.shape[1])
        preview_rows, preview_columns = bundle.matrix.shape
        sample_ratio = _preview_ratio(bundle.sample_indices, rows, preview_rows)
        trace_ratio = _preview_ratio(bundle.trace_indices, columns, preview_columns)
        title = bundle.title or "当前测线"
        self._caption.setToolTip(title)
        text = (
            f'{title} · 原始 {rows} × {columns} → '
            f'预览 {preview_rows} × {preview_columns}（采样点 × 道）\n'
            f'采样约 1:{sample_ratio} · 道约 1:{trace_ratio}'
        )
        if original:
            text += f'\n{_ORIGINAL_HINT}'
        elif self._baseline.isChecked():
            text += f'\n{_BASELINE_HINT}'
        else:
            text += f'\n{_CURRENT_HINT}'
        self._caption.setText(text)

    def _refresh(self) -> None:
        if self._view is None or not self.isVisible():
            return
        state = self._display_values(
            baseline=self._baseline.isChecked(), original=self._original.isChecked())
        changed = {key for key, value in state.items() if value != self._rendered.get(key)}
        if 'bscan_colormap' in changed:
            self._view.set_colormap(state['bscan_colormap'])
        if 'bscan_colorbar_visible' in changed:
            self._view.set_colorbar_visible(state['bscan_colorbar_visible'])
        if 'bscan_contrast' in changed:
            self._view.set_contrast(state['bscan_contrast'])
        if changed.intersection(_LEVEL_KEYS):
            self._view.set_display_levels(state['bscan_p_low'], state['bscan_p_high'])
        if changed.intersection(BSCAN_GAIN_KEYS):
            segment_db = None
            if state['bscan_gain_mode'] == 'piecewise_tvg':
                segment_db = [state[key] for _, key, _ in BSCAN_TVG_NODES]
            self._view.set_gain(
                state['bscan_gain_mode'],
                alpha=state.get('bscan_gain_alpha'),
                db=state.get('bscan_tvg_db'),
                power=state.get('bscan_tvg_power'),
                segment_db=segment_db,
                agc_window=state.get('bscan_agc_window'),
                agc_max_db=state.get('bscan_agc_max_db'),
            )
        self._rendered = state
