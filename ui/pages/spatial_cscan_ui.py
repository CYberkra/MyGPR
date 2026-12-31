"""C-scan browser controls and cached display lifecycle, separate from terrain and export wiring."""
from __future__ import annotations

import logging
import math
from threading import Event

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, Qt, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, CheckBox, ComboBox, CompactDoubleSpinBox, PushButton, Slider

from ui import constants
from ui.spatial_task_guard import isolated_task
from ui.widgets.cscan_browser import CScanBrowseControls

logger = logging.getLogger(__name__)

# 低于此像素规模且无需新算包络的小样本直接同步完成（<0.5 ms），
# 既保持真实大数据全异步流畅，又兼容轻量契约测试与即时联动。
_CSCAN_ASYNC_ELEMENT_THRESHOLD = 4096


class _CScanComputeSignals(QObject):
    """QRunnable 无法自带信号，用独立 QObject 把 C 扫计算结果回传主线程。"""

    # generation, source_generation, payload(dict|None), new_envelopes(dict), error(str)
    finished = pyqtSignal(int, int, object, object, str)


class _CScanComputeWorker(QRunnable):
    """后台线程执行包络计算与 C 扫网格插值，支持快速拖动/切换时代次取消。"""

    def __init__(
        self,
        generation: int,
        source_generation: int,
        tracks: list,
        matrices: dict,
        meta: dict,
        env_cache: dict,
        use_envelope: bool,
        slice_frac: float,
        window_frac: float,
        cell_size_m: float,
        mode: str,
        normalize_lines: bool,
        smooth: bool,
        signals: _CScanComputeSignals,
        cancel_token: Event | None = None,
    ) -> None:
        super().__init__()
        self._generation = int(generation)
        self._source_generation = int(source_generation)
        self._tracks = tracks
        self._matrices = matrices
        self._meta = meta
        self._env_cache = env_cache
        self._use_envelope = bool(use_envelope)
        self._slice_frac = float(slice_frac)
        self._window_frac = float(window_frac)
        self._cell_size_m = float(cell_size_m)
        self._mode = str(mode)
        self._normalize_lines = bool(normalize_lines)
        self._smooth = bool(smooth)
        self._signals = signals
        self._cancel_token = cancel_token if cancel_token is not None else Event()

    def _stale(self) -> bool:
        return self._cancel_token.is_set()

    def _safe_emit(self, payload, new_envelopes: dict, error: str) -> None:
        if self._stale():
            return
        try:
            self._signals.finished.emit(
                self._generation, self._source_generation,
                payload, new_envelopes, error,
            )
        except RuntimeError:
            pass

    def run(self) -> None:
        if self._stale():
            return
        new_envelopes: dict = {}
        def on_error(exc: Exception) -> None:
            logger.exception('C-Scan background compute failed')
            self._safe_emit(None, {}, str(exc) or type(exc).__name__)

        with isolated_task(on_error):
            from ui.pages.spatial_cscan import build_cscan_grid, compute_envelope

            if self._use_envelope:
                source_mats = {}
                for lid, mat in self._matrices.items():
                    if self._stale():
                        return
                    env = self._env_cache.get(lid)
                    if env is None:
                        env = compute_envelope(mat)
                        if self._stale():
                            return
                        new_envelopes[lid] = env
                    source_mats[lid] = env
            else:
                source_mats = self._matrices

            if self._stale():
                return
            payload = build_cscan_grid(
                self._tracks,
                source_mats,
                slice_frac=self._slice_frac,
                window_frac=self._window_frac,
                cell_size_m=self._cell_size_m,
                mode=self._mode,
                meta_by_line=self._meta,
                normalize_lines=self._normalize_lines,
                smooth=self._smooth,
            )
            self._safe_emit(payload, new_envelopes, '')


class SpatialCScanMixin:
    """Own the C-scan controls, source cache and preview state."""

    def _build_cscan_controls(self, view_card, view_layout) -> None:
        # C 扫切片控制行：网格尺寸 + 聚合 + 层位滑条 + 窗厚 + 刷新
        self._cscan_row_widget = QWidget(view_card)
        self._cscan_row_widget.setObjectName('cscanRow')
        self._cscan_row_widget.setStyleSheet(
            'QWidget#cscanRow { background-color: transparent; }')
        cscan_outer = QVBoxLayout(self._cscan_row_widget)
        cscan_outer.setContentsMargins(8, 3, 8, 5)
        cscan_outer.setSpacing(7)
        cscan_row1 = QGridLayout()
        cscan_row1.setHorizontalSpacing(8)
        cscan_row1.setVerticalSpacing(3)
        cscan_row2 = QHBoxLayout()
        cscan_row2.setContentsMargins(0, 0, 0, 0)
        cscan_row2.setSpacing(constants.CARD_SPACING)
        self._cscan_source_combo = ComboBox(self._cscan_row_widget)
        self._cscan_source_combo.addItem('最新产物', userData='latest_artifact')
        self._cscan_source_combo.addItem('原始测线', userData='raw')
        self._cscan_cell_spin = CompactDoubleSpinBox(self._cscan_row_widget)
        self._cscan_cell_spin.setRange(0.1, 100.0)
        self._cscan_cell_spin.setDecimals(2)
        self._cscan_cell_spin.setSingleStep(0.25)
        self._cscan_cell_spin.setValue(1.0)
        self._cscan_cell_spin.setSuffix(' m')
        self._cscan_mode_combo = ComboBox(self._cscan_row_widget)
        for text, key in (('RMS 能量', 'rms'), ('最大振幅', 'max_abs'), ('平均绝对值', 'mean_abs')):
            self._cscan_mode_combo.addItem(text, userData=key)
        self._cscan_window_spin = CompactDoubleSpinBox(self._cscan_row_widget)
        self._cscan_window_spin.setRange(1.0, 20.0)
        self._cscan_window_spin.setDecimals(1)
        self._cscan_window_spin.setSingleStep(1.0)
        self._cscan_window_spin.setValue(4.0)
        self._cscan_window_spin.setSuffix(' %')
        self._cscan_slider = Slider(Qt.Orientation.Horizontal, self._cscan_row_widget)
        self._cscan_slider.setRange(0, 100)
        self._cscan_slider.setValue(50)
        self._cscan_value_label = CaptionLabel('层位: 50%', self._cscan_row_widget)
        self._cscan_value_label.setWordWrap(True)
        self._cscan_value_label.setMinimumWidth(94)
        self._cscan_slider.setAccessibleName('相对层位')
        self._cscan_slider.setMinimumWidth(90)
        self._cscan_refresh_btn = PushButton('生成切片', self._cscan_row_widget)
        self._cscan_env_chk = CheckBox('包络', self._cscan_row_widget)
        self._cscan_norm_chk = CheckBox('线均衡', self._cscan_row_widget)
        self._cscan_smooth_chk = CheckBox('去条带', self._cscan_row_widget)
        self._cscan_smooth_chk.setChecked(True)
        self._cscan_lock_chk = CheckBox('锁定色标', self._cscan_row_widget)
        for column, (text, field, width) in enumerate((
                ('来源', self._cscan_source_combo, 108),
                ('网格尺寸', self._cscan_cell_spin, 118),
                ('聚合方式', self._cscan_mode_combo, 122),
                ('窗厚', self._cscan_window_spin, 98))):
            label = CaptionLabel(text, self._cscan_row_widget)
            label.setBuddy(field)
            field.setMinimumWidth(width)
            field.setAccessibleName(text)
            cscan_row1.addWidget(label, 0, column)
            cscan_row1.addWidget(field, 1, column)
            cscan_row1.setColumnStretch(column, 1)
        cscan_row1.addWidget(self._cscan_refresh_btn, 1, 4)
        cscan_row2.addWidget(self._cscan_value_label)
        cscan_row2.addWidget(self._cscan_slider, 1)
        cscan_row2.addWidget(self._cscan_env_chk)
        cscan_row2.addWidget(self._cscan_norm_chk)
        cscan_row2.addWidget(self._cscan_smooth_chk)
        cscan_row2.addWidget(self._cscan_lock_chk)
        cscan_outer.addLayout(cscan_row1)
        cscan_outer.addLayout(cscan_row2)
        self._cscan_browse_controls = CScanBrowseControls(self._cscan_slider, self._cscan_row_widget)
        cscan_outer.addWidget(self._cscan_browse_controls)
        view_layout.addWidget(self._cscan_row_widget)
        self._cscan_row_widget.setVisible(False)

    def _ensure_cscan_async(self) -> None:
        """惰性初始化 C 扫后台线程池与代次状态（幂等）。"""
        if getattr(self, '_cscan_pool', None) is not None:
            return
        self._cscan_async_shutdown = False
        self._cscan_compute_generation = 0
        self._cscan_source_generation = 0
        self._cscan_cancel_token: Event | None = None
        self._cscan_pool = QThreadPool(self)
        self._cscan_pool.setMaxThreadCount(1)
        self._cscan_signals = _CScanComputeSignals(self)
        self._cscan_signals.finished.connect(self._on_cscan_computed)

    def _invalidate_cscan_compute(self) -> None:
        """作废所有在途和排队的 C 扫切片后台任务。"""
        self._cscan_compute_generation = getattr(self, '_cscan_compute_generation', 0) + 1
        token = getattr(self, '_cscan_cancel_token', None)
        if token is not None:
            token.set()
            self._cscan_cancel_token = None
        pool = getattr(self, '_cscan_pool', None)
        if pool is not None:
            pool.clear()

    def _cancel_cscan_async(self) -> None:
        """第一阶段非阻塞取消：置位标志、触发取消令牌、断开信号并清空待执行队列。"""
        if getattr(self, '_cscan_async_shutdown', False):
            return
        self._cscan_async_shutdown = True
        self._cscan_source_generation = getattr(self, '_cscan_source_generation', 0) + 1
        self._invalidate_cscan_compute()
        signals = getattr(self, '_cscan_signals', None)
        if signals is not None:
            try:
                signals.finished.disconnect(self._on_cscan_computed)
            except (RuntimeError, TypeError):
                pass

    def _shutdown_cscan_async(self) -> None:
        """页面关闭前停止 C 扫后台线程池、断开信号并排空在途任务（幂等）。"""
        self._cancel_cscan_async()
        pool = getattr(self, '_cscan_pool', None)
        if pool is not None:
            pool.clear()
            pool.waitForDone()

    def _should_compute_cscan_async(self) -> bool:
        """决定本次切片计算走后台线程还是同步快路径。"""
        if not isinstance(self, QObject):
            return False
        if getattr(self, '_cscan_force_async', False):
            return True
        if self._cscan_env_chk.isChecked():
            for lid in self._cscan_matrices:
                if lid not in self._cscan_env_cache:
                    return True
        total_elems = 0
        for mat in self._cscan_matrices.values():
            total_elems += int(getattr(mat, 'size', 0))
            if total_elems > _CSCAN_ASYNC_ELEMENT_THRESHOLD:
                return True
        return False

    def set_cscan_matrices(self, matrices_by_line: dict,
                           meta_by_line: dict | None = None) -> None:
        """缓存当前勾选测线的 2D 矩阵与物理轴元数据，并重算 C 扫切片。"""
        self._cscan_pending_key = None
        self._cscan_refresh_btn.setEnabled(True)
        if not matrices_by_line:
            self.clear_cscan_grid()
            return
        self._ensure_cscan_async()
        self._cscan_source_generation += 1
        self._invalidate_cscan_compute()
        self._cscan_pending_slice_frac = None
        self._cscan_last_payload = None
        self._3d_view.clear_scan_layers()
        self._cscan_matrices = dict(matrices_by_line)
        self._cscan_meta = dict(meta_by_line or {})
        self._cscan_env_cache = {}
        names = {str(t.line_id): str(getattr(t, 'name', '') or t.line_id)
                 for t in self._checked_tracks()}
        self._cscan_workspace.set_sources(self._cscan_matrices, self._cscan_meta, names)
        self._cscan_browse_controls.set_available(bool(self._cscan_matrices))
        self._recompute_cscan_slice()

    def set_cscan_grid(self, payload: dict) -> None:
        """将计算好的 C 扫水平切片标量场送入视图渲染。"""
        matrix = payload.get('matrix') if isinstance(payload, dict) else None
        message = '\u5207\u7247\u7ed3\u679c\u65e0\u6548'
        try:
            matrix = np.asarray(matrix, dtype=float)
            x_origin = float(payload['x_origin_m'])
            y_origin = float(payload['y_origin_m'])
            cell = float(payload['cell_size_m'])
            if (matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).any()
                    or not all(map(math.isfinite, (x_origin, y_origin, cell))) or cell <= 0.0):
                raise ValueError('invalid render payload')
        except (KeyError, TypeError, ValueError, OverflowError):
            self._clear_cscan_display(message)
            return
        requested = len(self._checked_tracks())
        loaded = len(self._cscan_matrices)
        position = str(payload.get('position_label') or '\u76f8\u5bf9\u91c7\u6837\u4f4d\u7f6e')
        if requested and loaded < requested:
            position += f' [{loaded}/{requested}]'
        self._cscan_value_label.setText(position)
        self._cscan_value_label.setToolTip(f'\u5df2\u8bfb\u53d6 {loaded}/{requested} \u6761\u6d4b\u7ebf')
        self._cscan_view.set_grid(
            matrix,
            x_origin_m=x_origin,
            y_origin_m=y_origin,
            cell_size_m=cell,
            attribute=str(payload.get('attribute') or 'C 扫切片'))
        if self._cscan_locked_levels is not None:
            self._cscan_view._image.setLevels(self._cscan_locked_levels)
            self._cscan_view._colorbar.setLevels(self._cscan_locked_levels)
        if getattr(self, '_cscan_browse_lock_pending', False):
            self._lock_cscan_browse_levels()
        self._cscan_pending_slice_frac = None
        self._cscan_last_payload = dict(payload)
        self._sync_scan_layers()

    def _clear_cscan_display(self, message: str) -> None:
        # Empty/invalid slice is not a change of source; keep matrices and
        # settings so the user can immediately adjust its position.
        self._cscan_pending_slice_frac = None
        self._cscan_last_payload = None
        self._cscan_value_label.setText(message)
        self._cscan_value_label.setToolTip('')
        self._cscan_view.clear_grid()
        self._3d_view.scan_layers.clear_slice()
        self._sync_scan_layers()

    def clear_cscan_grid(self) -> None:
        """清空 C 扫视图（测线勾选变化或无数据时）。"""
        self._cscan_source_generation = getattr(self, '_cscan_source_generation', 0) + 1
        self._invalidate_cscan_compute()
        self._cscan_pending_slice_frac = None
        self._cscan_pending_key = None
        self._cscan_browse_lock_pending = False
        self._cscan_browse_controls.set_available(False)
        self._cscan_workspace.set_sources({}, {})
        self._cscan_refresh_btn.setEnabled(True)
        self._mirror_scan_position(self._cscan_slider.value())
        self._3d_view.clear_scan_layers()
        self.cscan_preview_invalidated.emit()
        self._cscan_matrices = {}
        self._cscan_meta = {}
        self._cscan_env_cache = {}
        self._cscan_locked_levels = None
        if hasattr(self, '_cscan_lock_chk'):
            self._cscan_lock_chk.blockSignals(True)
            self._cscan_lock_chk.setChecked(False)
            self._cscan_lock_chk.blockSignals(False)
        self._clear_cscan_display(f'层位: {int(self._cscan_slider.value())}%')

    def _lock_cscan_browse_levels(self) -> None:
        # Keep a stable scale while stepping/playing. If the current slice has
        # no grid, capture the first valid one rather than an empty colorbar.
        if self._cscan_locked_levels is not None:
            self._cscan_browse_lock_pending = False
            return
        if self._cscan_view._matrix is None:
            self._cscan_browse_lock_pending = True
            return
        levels = self._cscan_view._image.getLevels()
        if levels is not None and len(levels) == 2 and all(map(math.isfinite, levels)):
            self._cscan_locked_levels = (float(levels[0]), float(levels[1]))
            self._cscan_lock_chk.setChecked(True)
            self._cscan_browse_lock_pending = False

    def _on_cscan_lock_toggled(self, _state=None) -> None:
        self._cscan_browse_lock_pending = False
        if self._cscan_lock_chk.isChecked():
            levels = self._cscan_view._image.getLevels()
            if levels is not None and len(levels) == 2:
                self._cscan_locked_levels = (float(levels[0]), float(levels[1]))
            else:
                self._cscan_locked_levels = None
        else:
            self._cscan_locked_levels = None
            self._recompute_cscan_slice()

    def _on_cscan_slider_changed(self, value: int) -> None:
        val = int(value)
        if self._cscan_pending_key is None:
            self._cscan_value_label.setText(f'层位: {val}%')
        self._recompute_cscan_slice()

    def _request_cscan_preview(self) -> None:
        checked = [str(t.line_id) for t in self._checked_tracks()
                   if str(getattr(t, 'line_id', '') or '')]
        if not checked:
            self.clear_cscan_grid()
            return
        slice_frac = float(self._cscan_slider.value()) / 100.0
        window_frac = float(self._cscan_window_spin.value()) / 100.0
        cell = float(self._cscan_cell_spin.value())
        mode = str(self._cscan_mode_combo.currentData() or 'rms')
        source_mode = str(self._cscan_source_combo.currentData() or 'latest_artifact')
        key = (tuple(checked), source_mode)
        if self._cscan_pending_key == key:
            return
        self.clear_cscan_grid()
        self._cscan_pending_key = key
        self._cscan_refresh_btn.setEnabled(False)
        self._clear_cscan_display('\u6b63\u5728\u8bfb\u53d6\u6d4b\u7ebf\u2026')
        self.cscan_preview_requested.emit(
            checked, slice_frac, window_frac, cell, mode, source_mode)

    def _recompute_cscan_slice_sync(self, slice_frac: float) -> None:
        """同步计算路径（仅用于非 QObject 状态桩或无 Qt 线程池环境）。"""
        from ui.pages.spatial_cscan import build_cscan_grid, compute_envelope
        try:
            if self._cscan_env_chk.isChecked():
                source_mats = {}
                for lid, mat in self._cscan_matrices.items():
                    if lid not in self._cscan_env_cache:
                        self._cscan_env_cache[lid] = compute_envelope(mat)
                    source_mats[lid] = self._cscan_env_cache[lid]
            else:
                source_mats = self._cscan_matrices
            payload = build_cscan_grid(
                self._checked_tracks(),
                source_mats,
                slice_frac=slice_frac,
                window_frac=float(self._cscan_window_spin.value()) / 100.0,
                cell_size_m=float(self._cscan_cell_spin.value()),
                mode=str(self._cscan_mode_combo.currentData() or 'rms'),
                meta_by_line=self._cscan_meta,
                normalize_lines=bool(self._cscan_norm_chk.isChecked()),
                smooth=bool(self._cscan_smooth_chk.isChecked()),
            )
            if payload is not None:
                self.set_cscan_grid(payload)
            else:
                self._clear_cscan_display('\u5f53\u524d\u5207\u7247\u65e0\u6709\u6548\u6570\u636e')
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
            logger.exception('C-Scan view refresh failed')
            self._clear_cscan_display('\u5207\u7247\u5931\u8d25\uff0c\u53ef\u8c03\u6574\u53c2\u6570\u91cd\u8bd5')

    def _recompute_cscan_slice(self) -> None:
        if getattr(self, '_closed', False) or getattr(self, '_cscan_async_shutdown', False):
            return
        if not self._cscan_matrices:
            return
        from ui.pages.spatial_cscan import (
            _common_time_window_ns, cscan_axis_compatible,
        )
        compatible = cscan_axis_compatible(self._cscan_meta)
        slice_frac = float(self._cscan_slider.value()) / 100.0
        workspace = getattr(self, '_cscan_workspace', None)
        if workspace is not None:
            workspace.set_position(slice_frac, _common_time_window_ns(self._cscan_meta), compatible)
        if not compatible:
            if isinstance(self, QObject):
                self._invalidate_cscan_compute()
            self._clear_cscan_display('\u6d4b\u7ebf\u8f74\u7c7b\u578b\u4e0d\u4e00\u81f4\uff0c\u8bf7\u5206\u5f00\u9009\u62e9')
            return
        if not SpatialCScanMixin._should_compute_cscan_async(self):
            if isinstance(self, QObject):
                self._invalidate_cscan_compute()
                self._cscan_pending_slice_frac = None
            SpatialCScanMixin._recompute_cscan_slice_sync(self, slice_frac)
            return
        self._ensure_cscan_async()
        self._invalidate_cscan_compute()
        self._cscan_pending_slice_frac = slice_frac
        # A pending request must not expose the previous slice under the
        # newly selected position (including export and 3D overlay state).
        self._cscan_last_payload = None
        if self._cscan_view._matrix is not None:
            self._cscan_view.clear_grid()
        scene = self._3d_view
        if scene.scan_layers.slice_item is not None:
            scene.scan_layers.clear_slice()
        message = f'正在计算层位 {int(self._cscan_slider.value())}%…'
        self._cscan_value_label.setText(message)
        self._cscan_value_label.setToolTip('')
        if self._3d_slice_switch.isChecked():
            scene.scan_notice(message)
        gen = self._cscan_compute_generation
        src_gen = self._cscan_source_generation
        token = Event()
        self._cscan_cancel_token = token
        worker = _CScanComputeWorker(
            generation=gen,
            source_generation=src_gen,
            tracks=list(self._checked_tracks()),
            matrices=dict(self._cscan_matrices),
            meta={k: dict(v) if isinstance(v, dict) else v for k, v in self._cscan_meta.items()},
            env_cache=dict(self._cscan_env_cache),
            use_envelope=bool(self._cscan_env_chk.isChecked()),
            slice_frac=slice_frac,
            window_frac=float(self._cscan_window_spin.value()) / 100.0,
            cell_size_m=float(self._cscan_cell_spin.value()),
            mode=str(self._cscan_mode_combo.currentData() or 'rms'),
            normalize_lines=bool(self._cscan_norm_chk.isChecked()),
            smooth=bool(self._cscan_smooth_chk.isChecked()),
            signals=self._cscan_signals,
            cancel_token=token,
        )
        self._cscan_pool.start(worker)

    def _on_cscan_computed(self, generation: int, source_generation: int,
                           payload, new_envelopes, error: str) -> None:
        """后台 C 扫切片回包（GUI 线程）：仅应用当前有效代次。"""
        if (getattr(self, '_closed', False)
                or getattr(self, '_cscan_async_shutdown', False)
                or source_generation != self._cscan_source_generation):
            return
        if isinstance(new_envelopes, dict) and new_envelopes:
            for lid, env in new_envelopes.items():
                if lid in self._cscan_matrices and lid not in self._cscan_env_cache:
                    self._cscan_env_cache[lid] = env
        if generation != self._cscan_compute_generation:
            return
        if error:
            self._clear_cscan_display('\u5207\u7247\u5931\u8d25\uff0c\u53ef\u8c03\u6574\u53c2\u6570\u91cd\u8bd5')
            return
        if payload is not None:
            self.set_cscan_grid(payload)
        else:
            self._clear_cscan_display('\u5f53\u524d\u5207\u7247\u65e0\u6709\u6548\u6570\u636e')
