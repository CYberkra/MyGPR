#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SpatialCScanMixin — 空间页「C 扫预览」分段的 UI 与预览控制。

C 扫 = B-scan 在指定深度薄片内的幅值俯视平面图：每道取 RMS 能量或峰值
绝对值，按轨迹 ``trace_index``→(x, y) 网格化，复用 :class:`DepthSliceView`
渲染。控制栏用薄片「中心深度 ± 半厚」指定（如 2.00 ± 0.25 → 1.75–2.25 m），
中心深度用与原版 MyGPR 一致的 Fluent 滑条拖动，也可在右侧
数值框直接输入；输入时滑块同步移动，完成输入后自动刷新预览，标题显示实际
深度范围，底部显示时间窗与参数来源。

薄片半厚、网格尺寸、离地高度与 εr 用 qfluentwidgets ``DoubleSpinBox``
（圆角边框、右侧上下箭头、单位写进后缀），与原版 MyGPR 外观一致；滑条
范围取自后端返回的数据最大有效深度，避免拖到记录之外。

拆成独立模块是为了让 ``spatial_page.py`` 的模块行数留在债务棘轮 1000 行
以内（与 ``spatial_view_sync.py`` / ``settings_preview_bridge.py`` 同一做法）。
"""
from __future__ import annotations

import math

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, ComboBox, DoubleSpinBox, PushButton, Slider

from ui import constants
from ui.widgets.depth_slice_view import DepthSliceView

_CSCAN_METRICS = (('rms', 'RMS 能量'), ('peak', '峰值绝对值'))
_CSCAN_VALUE_WIDTH = 162
_CSCAN_DEPTH_WIDTH = 140
_CSCAN_HEIGHT_WIDTH = 150
_CSCAN_EPS_WIDTH = 132
_CSCAN_SLIDER_SCALE = 100.0
_CSCAN_PREVIEW_DEBOUNCE_MS = 220

__all__ = ["SpatialCScanMixin"]


class SpatialCScanMixin:
    """空间页 C 扫控制行与预览状态（宿主提供 ``cscan_preview_requested``）。"""

    def _init_cscan_state(self) -> None:
        self._cscan_payload_line_ids: list[str] = []
        self._cscan_auto_depth_pending = True
        self._cscan_syncing_params = False
        self._cscan_depth_limit_m = 0.0
        self._cscan_depth_center_m = 2.0
        self._cscan_depth_dragging = False
        self._cscan_depth_input_dirty = False
        self._cscan_depth_timer = QTimer(self)
        self._cscan_depth_timer.setSingleShot(True)
        self._cscan_depth_timer.setInterval(_CSCAN_PREVIEW_DEBOUNCE_MS)
        self._cscan_depth_timer.timeout.connect(self._request_cscan_preview)

    def _build_cscan_view(self, parent) -> DepthSliceView:
        """创建 C 扫视图（与深度切片同组件，数据源不同）。"""
        view = DepthSliceView(parent)
        view.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        return view

    def _build_cscan_row(self, parent) -> QWidget:
        """C 扫控制行（三行）：薄片/网格 · 指标/离地/εr · 刷新/时间。"""
        row_widget = QWidget(parent)
        row_widget.setObjectName('cscanRow')
        row_widget.setStyleSheet(
            'QWidget#cscanRow { background-color: transparent; }')
        outer = QVBoxLayout(row_widget)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.addLayout(self._cscan_row_depth_line(row_widget))
        outer.addLayout(self._cscan_row_param_line(row_widget))
        outer.addLayout(self._cscan_row_action_line(row_widget))
        self._cscan_refresh_btn.clicked.connect(self._request_cscan_preview)
        row_widget.setVisible(False)
        return row_widget

    def _cscan_row_depth_line(self, parent) -> QHBoxLayout:
        """第一行：深度滑条 + 当前深度 + 半厚 + 网格尺寸。"""
        line = QHBoxLayout()
        line.setSpacing(constants.CARD_SPACING)
        line.addWidget(CaptionLabel('深度', parent))
        self._cscan_depth_slider = Slider(Qt.Orientation.Horizontal, parent)
        self._cscan_depth_slider.setRange(0, 0)
        self._cscan_depth_slider.setSingleStep(5)
        self._cscan_depth_slider.setPageStep(25)
        self._cscan_depth_slider.setMinimumWidth(90)
        self._cscan_depth_slider.setEnabled(False)
        self._cscan_depth_slider.setToolTip(
            '拖动选择薄片中心深度；松开后自动刷新 C 扫')
        self._cscan_depth_slider.valueChanged.connect(
            self._on_cscan_depth_slider_changed)
        self._cscan_depth_slider.sliderPressed.connect(
            self._on_cscan_depth_slider_pressed)
        self._cscan_depth_slider.sliderReleased.connect(
            self._on_cscan_depth_slider_released)
        line.addWidget(self._cscan_depth_slider, 1)
        self._cscan_depth_spin = self._cscan_spin(
            parent, 0.0, 0.0, 2, 0.05, 0.0, _CSCAN_DEPTH_WIDTH)
        self._cscan_depth_spin.setSuffix(' m')
        self._cscan_depth_spin.setSpecialValueText('--')
        self._cscan_depth_spin.setEnabled(False)
        self._cscan_depth_spin.setToolTip(
            '可直接输入中心深度（m，地表为 0）；输入时滑块实时同步，完成后刷新预览')
        self._cscan_depth_spin.valueChanged.connect(
            self._on_cscan_depth_spin_changed)
        self._cscan_depth_spin.editingFinished.connect(
            self._on_cscan_depth_spin_edited)
        line.addWidget(self._cscan_depth_spin)

        self._cscan_thickness_spin = self._cscan_spin(
            parent, 0.01, 500.0, 2, 0.05, 0.25, _CSCAN_VALUE_WIDTH)
        self._cscan_thickness_spin.setSuffix(' m')
        self._cscan_thickness_spin.setToolTip(
            '薄片半厚（± m）：窗口 = 深度 − 半厚 … 深度 + 半厚\n'
            '例如 深度 2.00、± 0.25 → 1.75–2.25 m')
        self._cscan_thickness_spin.valueChanged.connect(self._mark_cscan_depth_edited)
        line.addWidget(CaptionLabel('±', parent))
        line.addWidget(self._cscan_thickness_spin)
        self._cscan_cell_spin = self._cscan_spin(
            parent, 0.05, 1000.0, 2, 0.25, 1.0, _CSCAN_VALUE_WIDTH)
        self._cscan_cell_spin.setSuffix(' m')
        self._cscan_cell_spin.setToolTip('每个网格单元的边长；多条平行测线成面时可调大')
        self._cscan_cell_spin.valueChanged.connect(self._on_cscan_param_changed)
        line.addSpacing(constants.CARD_SPACING)
        line.addWidget(CaptionLabel('网格尺寸', parent))
        line.addWidget(self._cscan_cell_spin)
        return line

    def _cscan_row_param_line(self, parent) -> QHBoxLayout:
        """第二行：幅值指标 + 天线离地高度 + 地下 εr。"""
        line = QHBoxLayout()
        line.setSpacing(constants.CARD_SPACING)
        self._cscan_metric_combo = ComboBox(parent)
        for key, label in _CSCAN_METRICS:
            self._cscan_metric_combo.addItem(label, userData=key)
        self._cscan_metric_combo.setFixedWidth(118)
        self._cscan_metric_combo.setToolTip('每道在时间窗内的幅值指标')
        self._cscan_metric_combo.currentIndexChanged.connect(
            self._on_cscan_metric_changed)
        line.addWidget(CaptionLabel('指标', parent))
        line.addWidget(self._cscan_metric_combo)

        self._cscan_height_spin = self._cscan_spin(
            parent, 0.0, 100.0, 2, 0.05, 0.0, _CSCAN_HEIGHT_WIDTH)
        self._cscan_height_spin.setSuffix(' m')
        self._cscan_height_spin.setSpecialValueText('自动')
        self._cscan_height_spin.setToolTip(
            '天线离地高度（m）：自动 = 优先读 gprMax .in 几何，读不到按贴地；\n'
            '填 >0 手工覆盖，用来扣除空气层双程时间')
        self._cscan_height_spin.valueChanged.connect(self._on_cscan_param_changed)
        line.addSpacing(constants.CARD_SPACING)
        line.addWidget(CaptionLabel('离地', parent))
        line.addWidget(self._cscan_height_spin)

        self._cscan_eps_spin = self._cscan_spin(
            parent, 0.0, 81.0, 1, 0.5, 0.0, _CSCAN_EPS_WIDTH)
        self._cscan_eps_spin.setSpecialValueText('自动')
        self._cscan_eps_spin.setToolTip(
            '地下层相对介电常数（空气固定 εr=1）：\n'
            '自动 = 优先 .in 地下介质 εr，其次数据集设置，最后默认 9；\n'
            '填值 = 手工覆盖全部所选测线')
        self._cscan_eps_spin.valueChanged.connect(self._on_cscan_param_changed)
        line.addSpacing(constants.CARD_SPACING)
        line.addWidget(CaptionLabel('地下 εr', parent))
        line.addWidget(self._cscan_eps_spin)
        line.addStretch(1)
        return line

    def _cscan_row_action_line(self, parent) -> QHBoxLayout:
        """第三行：刷新按钮 + 时间/参数来源摘要。"""
        line = QHBoxLayout()
        line.setSpacing(constants.CARD_SPACING)
        self._cscan_refresh_btn = PushButton('刷新预览', parent)
        self._cscan_refresh_btn.setFixedWidth(96)
        self._cscan_refresh_btn.setToolTip('按当前薄片与参数重新计算 C 扫')
        line.addWidget(self._cscan_refresh_btn)
        self._cscan_depth_label = CaptionLabel('时间: --', parent)
        line.addWidget(self._cscan_depth_label, 1)
        return line

    @staticmethod
    def _cscan_spin(parent, minimum: float, maximum: float, decimals: int,
                    step: float, value: float, width: int) -> DoubleSpinBox:
        """与原版 MyGPR 同款的 Fluent 数值框；宽度预留数值、单位和双箭头。"""
        spin = DoubleSpinBox(parent)
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setFixedWidth(width)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        return spin

    def _configure_cscan_depth_slider(
        self, limit_m: float, center_m: float | None = None,
    ) -> None:
        """按当前有效深度上限与半厚重配滑条；范围保证薄片不越出记录。"""
        limit = float(limit_m)
        if not math.isfinite(limit) or limit <= 0.0:
            self._cscan_depth_limit_m = 0.0
            self._cscan_depth_slider.setEnabled(False)
            return
        half = max(float(self._cscan_thickness_spin.value()), 0.0)
        low = min(half, limit)
        high = max(limit - half, low)
        center = self._cscan_depth_center_m if center_m is None else float(center_m)
        center = max(low, min(center, high))
        blocked_slider = self._cscan_depth_slider.blockSignals(True)
        blocked_spin = self._cscan_depth_spin.blockSignals(True)
        try:
            self._cscan_depth_slider.setRange(
                int(round(low * _CSCAN_SLIDER_SCALE)),
                int(round(high * _CSCAN_SLIDER_SCALE)),
            )
            self._cscan_depth_slider.setValue(
                int(round(center * _CSCAN_SLIDER_SCALE)))
            self._cscan_depth_spin.setRange(low, high)
            self._cscan_depth_spin.setValue(center)
        finally:
            self._cscan_depth_slider.blockSignals(blocked_slider)
            self._cscan_depth_spin.blockSignals(blocked_spin)
        self._cscan_depth_limit_m = limit
        self._cscan_depth_center_m = center
        self._cscan_depth_input_dirty = False
        self._cscan_depth_spin.setToolTip(
            f'直接输入中心深度（{low:.2f}–{high:.2f} m）；'
            '输入时滑块实时同步，完成后刷新预览')
        self._cscan_depth_slider.setToolTip(
            f'拖动选择薄片中心深度（0–{limit:.2f} m 有效范围）；松开自动刷新')
        self._cscan_depth_slider.setEnabled(True)
        self._cscan_depth_spin.setEnabled(True)

    def _on_cscan_depth_slider_pressed(self) -> None:
        """开始拖动：暂停防抖并作废旧深度回包，避免回包把滑条拽回去。"""
        self._cscan_depth_dragging = True
        self._cscan_depth_timer.stop()
        self.cscan_preview_invalidated.emit()

    def _on_cscan_depth_spin_changed(self, value: float) -> None:
        """手动输入/步进：滑块与中心状态立即同步，完成后才刷新预览。"""
        center = float(value)
        self._cscan_depth_center_m = center
        blocked = self._cscan_depth_slider.blockSignals(True)
        try:
            self._cscan_depth_slider.setValue(
                int(round(center * _CSCAN_SLIDER_SCALE)))
        finally:
            self._cscan_depth_slider.blockSignals(blocked)
        if self._cscan_syncing_params:
            return
        self._cscan_depth_input_dirty = True
        self._cscan_auto_depth_pending = False
        if not self._cscan_depth_dragging \
                and self._cscan_row_widget.isVisible() and self._checked_tracks():
            self._cscan_depth_timer.start()

    def _on_cscan_depth_spin_edited(self) -> None:
        """回车/失焦完成输入：立即刷新，不必再等防抖。"""
        if self._cscan_syncing_params or not self._cscan_depth_input_dirty:
            return
        self._cscan_depth_input_dirty = False
        self._cscan_depth_timer.stop()
        if self._cscan_row_widget.isVisible() and self._checked_tracks():
            self._request_cscan_preview()

    def _on_cscan_depth_slider_changed(self, value: int) -> None:
        center = float(value) / _CSCAN_SLIDER_SCALE
        self._cscan_depth_center_m = center
        blocked = self._cscan_depth_spin.blockSignals(True)
        try:
            self._cscan_depth_spin.setValue(center)
        finally:
            self._cscan_depth_spin.blockSignals(blocked)
        if self._cscan_syncing_params:
            return
        self._cscan_auto_depth_pending = False
        if (not self._cscan_depth_dragging
                and self._cscan_row_widget.isVisible() and self._checked_tracks()):
            self._cscan_depth_timer.start()

    def _on_cscan_depth_slider_released(self) -> None:
        self._cscan_depth_dragging = False
        self._cscan_depth_timer.stop()
        if self._cscan_syncing_params:
            return
        if self._cscan_row_widget.isVisible() and self._checked_tracks():
            self._request_cscan_preview()

    def _schedule_cscan_preview(self) -> None:
        """C 扫段内有勾选测线时，合并短时间内的参数改动后刷新。"""
        if self._cscan_row_widget.isVisible() and self._checked_tracks():
            self._cscan_depth_timer.start()

    def _on_cscan_param_changed(self, _value: float) -> None:
        """网格尺寸、离地高度或 εr 改动后防抖刷新。"""
        if not self._cscan_syncing_params:
            self._schedule_cscan_preview()

    def _on_cscan_metric_changed(self, _index: int) -> None:
        """切换幅值指标后，在 C 扫段内直接按新指标刷新预览。"""
        if self._cscan_row_widget.isVisible() and self._checked_tracks():
            self._request_cscan_preview()

    def _mark_cscan_depth_edited(self, _value: float) -> None:
        """半厚改动后重算滑条范围并防抖刷新；程序回写结果时不触发。"""
        if self._cscan_syncing_params:
            return
        self._cscan_auto_depth_pending = False
        if self._cscan_depth_limit_m > 0.0:
            self._configure_cscan_depth_slider(self._cscan_depth_limit_m)
        self._schedule_cscan_preview()

    def _cscan_metric(self) -> str:
        data = self._cscan_metric_combo.currentData()
        return str(data or 'rms')

    def _cscan_ground_eps(self) -> float | None:
        """地下 εr：0/自动 返回 None 交给服务解析，正值手工覆盖。"""
        value = float(self._cscan_eps_spin.value())
        return None if value <= 0.0 else value

    def _cscan_antenna_height(self) -> float | None:
        """离地高度手工值；0 表示自动（None 交给 .in 兜底）。"""
        value = float(self._cscan_height_spin.value())
        return None if value <= 0.0 else value

    def _cscan_slice_window(self) -> tuple[float, float] | None:
        """薄片参数 → 起止深度（m）：窗口 = 中心深度 ± 半厚。"""
        center = float(self._cscan_depth_center_m)
        half = float(self._cscan_thickness_spin.value())
        if not (math.isfinite(center) and math.isfinite(half)) or half <= 0.0:
            return None
        return max(center - half, 0.0), center + half

    def _request_cscan_preview(self) -> None:
        """按当前勾选测线与控制栏参数发起 C 扫预览请求。"""
        self._cscan_depth_timer.stop()
        checked = [str(track.line_id) for track in self._checked_tracks()
                   if str(getattr(track, 'line_id', '') or '')]
        if not checked:
            self.clear_cscan_grid()
            return
        window = self._cscan_slice_window()
        if window is None:
            self._cscan_depth_label.setText('薄片参数无效：半厚须大于 0')
            return
        start, end = window
        self._cscan_payload_line_ids = list(checked)
        self._cscan_refresh_btn.setEnabled(False)
        self._cscan_depth_label.setToolTip('')
        self._cscan_depth_label.setText('计算中…')
        self.cscan_preview_requested.emit(
            checked, float(self._cscan_cell_spin.value()), start, end,
            self._cscan_ground_eps(), self._cscan_metric(),
            self._cscan_antenna_height(), bool(self._cscan_auto_depth_pending))

    def set_cscan_grid(self, payload) -> None:
        """接收 C 扫预览 payload；任一标量不合法就整体拒绝（同深度切片纪律）。"""
        if not isinstance(payload, dict) or payload.get('matrix') is None:
            self.clear_cscan_grid()
            return
        try:
            x_origin = float(payload['x_origin_m'])
            y_origin = float(payload['y_origin_m'])
            cell = float(payload['cell_size_m'])
            depth_min = float(payload['depth_min_m'])
            depth_max = float(payload['depth_max_m'])
            raw_limit = payload.get('depth_limit_m')
            depth_limit = float(depth_max if raw_limit is None else raw_limit)
            time_start = float(payload['time_start_ns'])
            time_end = float(payload['time_end_ns'])
        except (KeyError, TypeError, ValueError):
            self.clear_cscan_grid()
            return
        if not (math.isfinite(x_origin) and math.isfinite(y_origin)
                and math.isfinite(cell) and cell > 0.0
                and math.isfinite(time_start) and math.isfinite(time_end)):
            self.clear_cscan_grid()
            return
        metric = str(payload.get('metric') or 'rms')
        label = 'RMS' if metric == 'rms' else '峰值'
        if math.isfinite(depth_min) and math.isfinite(depth_max):
            caption = f'C 扫 {label} · {depth_min:.2f}–{depth_max:.2f} m'
        else:
            caption = f'C 扫 {label} · {time_start:.0f}–{time_end:.0f} ns'
        # 实际薄片（数据边界收敛后）回写滑条中心与半厚，避免显示与预览不一致
        if math.isfinite(depth_min) and math.isfinite(depth_max) \
                and math.isfinite(depth_limit) and depth_limit > 0.0:
            center = (depth_min + depth_max) / 2.0
            half = (depth_max - depth_min) / 2.0
            self._cscan_syncing_params = True
            try:
                self._cscan_thickness_spin.setValue(half)
                self._configure_cscan_depth_slider(depth_limit, center)
            finally:
                self._cscan_syncing_params = False
            self._cscan_auto_depth_pending = False
        view = getattr(self, '_cscan_view', None)
        if view is None:
            return
        view.set_grid(
            payload['matrix'],
            x_origin_m=x_origin,
            y_origin_m=y_origin,
            cell_size_m=cell,
            attribute=caption,
        )
        info_text = self._cscan_info_text(payload)
        self._cscan_depth_label.setText(info_text)
        self._cscan_depth_label.setToolTip(info_text)
        self._cscan_refresh_btn.setEnabled(True)

    @staticmethod
    def _cscan_info_text(payload) -> str:
        """底部标签：实际时间窗（由深度窗换算）+ 天线高度来源。"""
        try:
            t0 = float(payload['time_start_ns'])
            t1 = float(payload['time_end_ns'])
        except (KeyError, TypeError, ValueError):
            return '时间: --'
        if not (math.isfinite(t0) and math.isfinite(t1)):
            return '时间: --'
        source = str(payload.get('antenna_height_source') or '')
        height = payload.get('antenna_height_m')
        height_text = ''
        if source in {'manual', 'model'} and isinstance(height, (int, float)) \
                and math.isfinite(float(height)):
            suffix = ' 手动' if source == 'manual' else ' .in'
            height_text = f' · h={float(height):.2f} m{suffix}'
        eps_text = ''
        eps = payload.get('ground_relative_permittivity')
        if isinstance(eps, (int, float)) and math.isfinite(float(eps)):
            suffix = {'manual': ' 手动', 'model': ' .in', 'dataset': ' 数据',
                      'mixed': ' 多源', 'default': ' 默认'}.get(
                          str(payload.get('ground_relative_permittivity_source') or ''),
                          ' 默认')
            eps_text = f' · εr={float(eps):.1f}{suffix}'
        return f'时间: {t0:.1f} – {t1:.1f} ns{height_text}{eps_text}'

    def set_cscan_failed(self, message: str) -> None:
        """C 扫失败：清空旧图并保留可操作原因，恢复刷新按钮与可调深度。"""
        auto_pending = self._cscan_auto_depth_pending
        limit = self._cscan_depth_limit_m
        center = self._cscan_depth_center_m
        self.clear_cscan_grid()
        self._cscan_auto_depth_pending = auto_pending
        if limit > 0.0:
            self._configure_cscan_depth_slider(limit, center)
        text = f'失败：{message or "C 扫预览失败"}'
        label = getattr(self, '_cscan_depth_label', None)
        if label is not None:
            label.setText(text)
            label.setToolTip(text)

    def clear_cscan_grid(self) -> None:
        """清空 C 扫视图与控制状态（预览失败/项目或测线切换时）。"""
        self._cscan_payload_line_ids = []
        self._cscan_auto_depth_pending = True
        self._cscan_depth_limit_m = 0.0
        self._cscan_depth_center_m = 2.0
        self._cscan_depth_dragging = False
        self._cscan_depth_input_dirty = False
        self._cscan_depth_timer.stop()
        view = getattr(self, '_cscan_view', None)
        if view is not None:
            view.clear_grid()
        slider = getattr(self, '_cscan_depth_slider', None)
        if slider is not None:
            blocked = slider.blockSignals(True)
            try:
                slider.setRange(0, 0)
                slider.setValue(0)
            finally:
                slider.blockSignals(blocked)
            slider.setEnabled(False)
            slider.setToolTip('先刷新获取当前数据的有效深度范围')
        spin = getattr(self, '_cscan_depth_spin', None)
        if spin is not None:
            blocked = spin.blockSignals(True)
            try:
                spin.setRange(0.0, 0.0)
                spin.setValue(0.0)
            finally:
                spin.blockSignals(blocked)
            spin.setEnabled(False)
            spin.setToolTip('先刷新获取当前数据的有效深度范围')
        label = getattr(self, '_cscan_depth_label', None)
        if label is not None:
            label.setText('时间: --')
            label.setToolTip('')
        button = getattr(self, '_cscan_refresh_btn', None)
        if button is not None:
            button.setEnabled(True)
