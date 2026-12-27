# -*- coding: utf-8 -*-
"""C-Scan presentation controls and source-matrix reference plots.

The two reference panes display existing source arrays, not reconstructed
orthogonal sections. Only sample-index selection and display state are shared.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QSplitter, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, CheckBox, ComboBox, FluentIcon, PushButton, ToolButton, isDarkTheme

from ui import constants, design_tokens
from ui.widgets.action_feedback import bind_rebound
from ui.widgets.elided_combo import ElidedComboBox
from ui.widgets.pg_view_base import style_plot_item


class CScanBrowseControls(QWidget):
    """Owner of the bounded, non-looping browse timer."""

    lock_requested = pyqtSignal()
    references_toggled = pyqtSignal(bool)
    playing_changed = pyqtSignal(bool)

    def __init__(self, slider, parent=None):
        super().__init__(parent)
        self._slider = slider
        self._available = False
        self._timer = QTimer(self)
        self._timer.setInterval(600)
        self._timer.timeout.connect(self._tick)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.previous_button = ToolButton(FluentIcon.LEFT_ARROW, self)
        self.previous_button.setAccessibleName('上一层')
        self.play_button = PushButton('播放', self)
        self.next_button = ToolButton(FluentIcon.RIGHT_ARROW, self)
        self.next_button.setAccessibleName('下一层')
        for button in (self.previous_button, self.next_button):
            button.setFixedSize(32, 32)
        bind_rebound(self.previous_button, self.play_button, self.next_button)
        self.position = CaptionLabel('', self)
        self.position.setMinimumWidth(40)
        self.step = ComboBox(self)
        self.step.setAccessibleName('浏览步长')
        self.step.setMinimumWidth(82)
        for value in (1, 5, 10):
            self.step.addItem(f'{value}%', userData=value)
        self.step.setCurrentIndex(1)
        self.step.setToolTip('每次浏览推进的相对层位步长；与采样点数无关')
        self.play_button.setToolTip('从当前层位连续浏览，末端自动暂停；播放时保持当前色标')
        self.previous_button.setToolTip('按所选步长回退一层')
        self.next_button.setToolTip('按所选步长前进一层')
        self.references = CheckBox('联动参考视图', self)
        self.references.setToolTip('显示 C 扫和两条独立源测线的索引参考剖面，不是正交三维切片')
        for widget in (self.previous_button, self.play_button, self.next_button,
                       self.position, CaptionLabel('步长', self), self.step):
            layout.addWidget(widget)
        layout.addStretch(1)
        layout.addWidget(self.references)

        self.previous_button.clicked.connect(lambda: self._manual_step(-1))
        self.next_button.clicked.connect(lambda: self._manual_step(1))
        self.play_button.clicked.connect(self.toggle_play)
        self.references.toggled.connect(self.references_toggled)
        slider.valueChanged.connect(self._refresh_buttons)
        self._refresh_buttons()

    def set_available(self, available: bool) -> None:
        self._available = bool(available)
        if not self._available:
            self.stop()
        self._refresh_buttons()

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def stop(self) -> None:
        was_playing = self.playing
        self._timer.stop()
        self.play_button.setText('播放')
        self._refresh_buttons()
        if was_playing:
            self.playing_changed.emit(False)

    def seek(self, value: int) -> None:
        """A reference click seeks the same slider, stopping playback first."""
        if not self._available:
            return
        self.stop()
        self.lock_requested.emit()
        self._slider.setValue(int(value))

    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
        elif self._available:
            self.lock_requested.emit()
            if self._slider.value() >= self._slider.maximum():
                self._slider.setValue(self._slider.minimum())
            self.play_button.setText('暂停')
            self._timer.start()
            self.playing_changed.emit(True)
            self._refresh_buttons()

    def _manual_step(self, direction: int) -> None:
        if self._available:
            self.stop()
            self.lock_requested.emit()
            self._advance(direction)

    def _advance(self, direction: int) -> None:
        step = int(self.step.currentData() or 5)
        value = self._slider.value() + direction * step
        self._slider.setValue(max(self._slider.minimum(), min(self._slider.maximum(), value)))
        if self.playing and self._slider.value() >= self._slider.maximum():
            self.stop()

    def _tick(self) -> None:
        if not self._available or not self.isVisible():
            self.stop()
        else:
            self._advance(1)

    def hideEvent(self, event) -> None:
        self.stop()
        super().hideEvent(event)

    def _refresh_buttons(self, _value=None) -> None:
        value = self._slider.value()
        self.position.setText(f'{value}%')
        self.previous_button.setEnabled(self._available and value > self._slider.minimum())
        self.next_button.setEnabled(self._available and value < self._slider.maximum())
        self.play_button.setEnabled(self._available)
        self.step.setEnabled(self._available)


class SourceReference(QWidget):
    """Lightweight display-only source matrix, bounded to a preview stride."""

    seek_fraction = pyqtSignal(float)

    def __init__(self, heading: str, parent=None):
        super().__init__(parent)
        self._matrix = None
        self._shape = None
        self._active_row = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        head = QHBoxLayout()
        head.setSpacing(4)
        head.addWidget(CaptionLabel(heading, self))
        self.selector = ElidedComboBox(self)
        self.selector.setMinimumWidth(80)
        self.selector.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        head.addWidget(self.selector, 1)
        layout.addLayout(head)

        self.plot = pg.PlotWidget(self)
        self.plot.setMinimumHeight(70)
        self._item = self.plot.getPlotItem()
        self._item.setLabel('bottom', '道索引')
        # The row index is already shown in the status below this short plot.
        self._item.getAxis('left').setStyle(tickTextOffset=3)
        self._item.vb.invertY(True)
        self._item.vb.setMenuEnabled(False)
        self._item.hideButtons()
        self.image = pg.ImageItem(axisOrder='row-major')
        gray = np.arange(256, dtype=np.uint8)
        self.image.setLookupTable(np.column_stack((gray, gray, gray)))
        self._item.addItem(self.image)
        self.cursor = pg.InfiniteLine(angle=0, movable=False)
        self.cursor.setZValue(5)
        self._item.addItem(self.cursor)
        self.cursor.hide()
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.setToolTip('点击采样位置可联动 C 扫层位；参考剖面色阶独立、仅用于显示。')
        layout.addWidget(self.plot, 1)
        self.status = CaptionLabel('未选测线', self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.apply_theme(isDarkTheme())

    def apply_theme(self, dark: bool) -> None:
        self.plot.setBackground(design_tokens.color('plot_background', dark))
        style_plot_item(self._item, dark)
        self.cursor.setPen(pg.mkPen(design_tokens.color('primary', dark), width=2))

    def clear(self, message: str = '未选测线') -> None:
        self._matrix = None
        self._shape = None
        self._active_row = None
        self.image.clear()
        self.cursor.hide()
        self.status.setText(message)

    def set_matrix(self, matrix) -> bool:
        # Reuse the same rendered preview on slider/timer changes.
        if self._matrix is matrix and self._shape is not None:
            return True
        arr = np.asarray(matrix)
        if arr.ndim != 2 or arr.size == 0:
            self.clear('参考剖面暂无数据')
            return False
        rows, cols = arr.shape
        rs, cs = max(1, math.ceil(rows / 512)), max(1, math.ceil(cols / 768))
        preview = arr[::rs, ::cs]
        finite = preview[np.isfinite(preview)]
        if finite.size == 0:
            self.clear('参考剖面无有效数据')
            return False
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + max(abs(lo) * 0.001, 1e-6)
        self.image.setImage(preview, autoLevels=False, levels=(lo, hi))
        self.image.setRect(QRectF(-cs / 2, -rs / 2, preview.shape[1] * cs, preview.shape[0] * rs))
        self._matrix, self._shape = matrix, (rows, cols)
        self._item.vb.setRange(xRange=(-0.5, cols - 0.5), yRange=(-0.5, rows - 0.5), padding=0)
        self.status.setText('索引参考')
        return True

    def set_position(self, fraction: float | None, message: str = '') -> None:
        if self._shape is None:
            return
        if fraction is None or not 0.0 <= fraction <= 1.0:
            self._active_row = None
            self.cursor.hide()
            self.status.setText(message or '当前层位不适用')
            return
        self._active_row = fraction * (self._shape[0] - 1)
        self.cursor.setValue(self._active_row)
        self.cursor.show()
        self.status.setText(f'采样索引 {self._active_row:.1f} / {self._shape[0] - 1}')

    def _on_click(self, event) -> None:
        # A valid source can be clicked back into range even if the current
        # shared layer has no marker in that reference.
        if self._shape is None or event.button() != Qt.MouseButton.LeftButton:
            return
        point = self._item.vb.mapSceneToView(event.scenePos())
        rows, cols = self._shape
        if (-0.5 <= point.x() <= cols - 0.5 and -0.5 <= point.y() <= rows - 0.5):
            self.seek_fraction.emit(float(np.clip(point.y() / max(rows - 1, 1), 0.0, 1.0)))


class CScanWorkspace(QWidget):
    """Primary C-Scan and two selectable source-reference panes."""

    _theme_refresh_children = True
    seek_requested = pyqtSignal(int)

    def __init__(self, primary, parent=None):
        super().__init__(parent)
        self.primary = primary
        self._sources: dict = {}
        self._meta: dict = {}
        self._fraction = 0.5
        self._common_window_ns = 0.0
        self._compatible = True
        self._references_enabled = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        self._splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._splitter.setChildrenCollapsible(False)
        primary.setMinimumHeight(140)
        self._splitter.addWidget(primary)
        self._reference_panel = QWidget(self._splitter)
        panel_layout = QVBoxLayout(self._reference_panel)
        panel_layout.setContentsMargins(0, 3, 0, 0)
        panel_layout.setSpacing(3)
        caption = CaptionLabel('参考源剖面（索引联动，并非正交体切片）', self._reference_panel)
        caption.setWordWrap(True)
        panel_layout.addWidget(caption)
        columns = QHBoxLayout()
        columns.setSpacing(6)
        self.reference_a = SourceReference('参考 A', self._reference_panel)
        self.reference_b = SourceReference('参考 B', self._reference_panel)
        self._references = (self.reference_a, self.reference_b)
        for reference in self._references:
            columns.addWidget(reference, 1)
            reference.selector.currentIndexChanged.connect(lambda _idx, ref=reference: self._update_reference(ref))
            reference.seek_fraction.connect(lambda fraction, ref=reference: self._seek_reference(ref, fraction))
        panel_layout.addLayout(columns, 1)
        self._reference_panel.setMinimumHeight(164)
        self._splitter.addWidget(self._reference_panel)
        self._splitter.setStretchFactor(0, 3)
        self._splitter.setStretchFactor(1, 2)
        layout.addWidget(self._splitter, 1)
        self._reference_panel.hide()
        self.set_sources({}, {})

    def set_tracks(self, tracks, colors) -> None:
        self.primary.set_tracks(tracks, colors)

    def apply_theme(self, dark: bool, *, refresh_views=True) -> None:
        if refresh_views:
            self.primary.apply_theme(dark)
            for ref in self._references:
                ref.apply_theme(dark)

    def set_sources(self, matrices, meta, names=None) -> None:
        self._sources = dict(matrices or {})
        self._meta = dict(meta or {})
        names = names or {}
        keys = list(self._sources)
        selections = [ref.selector.currentData() for ref in self._references]
        for index, ref in enumerate(self._references):
            ref.clear()
            ref.selector.blockSignals(True)
            ref.selector.clear()
            ref.selector.addItem('未选择', userData='')
            for line_id in keys:
                source = self._meta.get(line_id, {}).get('source_label', '记录源')
                name = str(names.get(line_id) or line_id)
                ref.selector.addItem(f'{name} · {source}', userData=line_id)
            selected = selections[index]
            if selected not in keys:
                selected = keys[index] if index < len(keys) else ''
            if index == 1 and len(keys) < 2:
                selected = ''
            for row in range(ref.selector.count()):
                if ref.selector.itemData(row) == selected:
                    ref.selector.setCurrentIndex(row)
                    break
            ref.selector.setEnabled(bool(keys) and (index == 0 or len(keys) > 1))
            ref.selector.blockSignals(False)
            self._update_reference(ref)

    def set_references_visible(self, visible: bool) -> None:
        self._references_enabled = bool(visible)
        self._reference_panel.setVisible(self._references_enabled)
        if self._references_enabled:
            height = max(self.height(), 300)
            self._splitter.setSizes([int(height * 0.6), int(height * 0.4)])
            for ref in self._references:
                self._update_reference(ref)
        else:
            for ref in self._references:
                ref.clear()

    def set_position(self, fraction: float, common_window_ns: float, compatible: bool) -> None:
        self._fraction = float(np.clip(fraction, 0.0, 1.0))
        self._common_window_ns = float(common_window_ns)
        self._compatible = bool(compatible)
        if self._references_enabled:
            for ref in self._references:
                self._update_reference(ref)

    def _update_reference(self, ref: SourceReference) -> None:
        if not self._references_enabled:
            return
        line_id = ref.selector.currentData()
        if line_id not in self._sources:
            ref.clear('没有第二条参考测线' if ref is self.reference_b and len(self._sources) == 1 else '未选测线')
            return
        if not ref.set_matrix(self._sources[line_id]):
            return
        if not self._compatible:
            ref.set_position(None, '测线轴不一致，未联动')
            return
        fraction = self._fraction
        meta = self._meta.get(line_id, {})
        if self._common_window_ns > 0.0 and meta.get('axis_kind') == 'time':
            line_window = float(meta.get('time_window_ns') or 0.0)
            fraction = fraction * self._common_window_ns / line_window if line_window > 0 else None
        ref.set_position(fraction, '当前层位超出参考采样范围')

    def _seek_reference(self, ref: SourceReference, fraction: float) -> None:
        if not self._references_enabled or not self._compatible:
            return
        line_id = ref.selector.currentData()
        if line_id not in self._sources:
            return
        meta = self._meta.get(line_id, {})
        if self._common_window_ns > 0.0 and meta.get('axis_kind') == 'time':
            line_window = float(meta.get('time_window_ns') or 0.0)
            if line_window <= 0:
                return
            fraction *= line_window / self._common_window_ns
        self.seek_requested.emit(int(round(float(np.clip(fraction, 0.0, 1.0)) * 100)))
