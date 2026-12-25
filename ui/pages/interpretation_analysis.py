# -*- coding: utf-8 -*-
"""定量解译分析工具（双曲线波速标定 / 多属性视图 / 局部 FFT 频谱）。

纯 UI 辅助层，不改动 core/ 与磁盘源文件；直接基于解释页当前加载的
``page._bscan`` 预览矩阵与物理轴做即时交互计算。
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout
from qfluentwidgets import ComboBox, DoubleSpinBox, PushButton, isDarkTheme
from scipy.signal import hilbert

from ui import constants, design_tokens
from ui.theme_helpers import mono_font_families_qss
from ui.widgets.collapsible_card import make_collapsible_card

_C_M_PER_NS = 0.299792458


def _spin(parent, low: float, high: float, value: float,
          decimals: int = 2, step: float = 0.1, prefix: str = '', suffix: str = '') -> DoubleSpinBox:
    spin = DoubleSpinBox(parent)
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    if prefix:
        spin.setPrefix(prefix)
    if suffix:
        spin.setSuffix(suffix)
    return spin


def _infer_dt_ns(bscan) -> float:
    # A numeric axis alone is not a physical time axis (it may be metres).
    if 'ns' not in str(getattr(bscan, '_sample_axis_label', '') or '').lower():
        return 0.0
    axis = getattr(bscan, '_sample_axis', None)
    if axis is not None and len(axis) >= 2:
        diffs = np.diff(np.asarray(axis, dtype=float))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            return float(np.median(diffs))
    return 0.0


def _infer_dx_m(bscan) -> float:
    axis = getattr(bscan, '_trace_axis_m', None)
    if axis is not None and len(axis) >= 2:
        diffs = np.diff(np.asarray(axis, dtype=float))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        if diffs.size:
            return float(np.median(diffs))
    return 0.05


def _compute_attribute(matrix: np.ndarray, mode: str, dt_ns: float) -> tuple[np.ndarray, float, float, str]:
    mat = np.asarray(matrix, dtype=np.float64)
    analytic = hilbert(mat, axis=0)
    if mode == 'envelope':
        out = np.abs(analytic)
        vmax = float(np.nanpercentile(out, 98)) if out.size else 1.0
        return out, 0.0, max(vmax, 1e-6), '瞬时振幅（包络）'
    if mode == 'phase':
        out = np.angle(analytic)
        return out, -float(np.pi), float(np.pi), '瞬时相位 (rad)'
    if mode == 'frequency':
        phase = np.unwrap(np.angle(analytic), axis=0)
        step = dt_ns if dt_ns > 0 else 1.0
        inst_freq = np.gradient(phase, step, axis=0) / (2.0 * np.pi)
        # 单位：ns^-1 → GHz，乘 1000 → MHz；无 dt 时为每采样点周期
        scale = 1000.0 if dt_ns > 0 else 1.0
        out = np.abs(inst_freq) * scale
        vmax = float(np.nanpercentile(out, 95)) if out.size else 1.0
        unit = 'MHz' if dt_ns > 0 else 'cycles/sample'
        return out, 0.0, max(vmax, 1e-6), f'瞬时频率 ({unit})'
    vmax = float(np.nanpercentile(np.abs(mat), 98)) if mat.size else 1.0
    vmax = max(vmax, 1e-6)
    return mat, -vmax, vmax, '原始剖面'


class _SpectrumDialog(QDialog):
    """局部平均幅度谱弹窗（标出主频与 -6 dB 有效带宽）。"""

    def __init__(self, parent, matrix: np.ndarray, trace_start: int,
                 trace_end: int, dt_ns: float) -> None:
        super().__init__(parent)
        self.setWindowTitle('局部 FFT 频谱分析')
        self.resize(620, 400)
        dark = bool(isDarkTheme())
        layout = QVBoxLayout(self)

        sub = np.asarray(matrix[:, trace_start:trace_end + 1], dtype=np.float64)
        n_samp = sub.shape[0]
        window = np.hanning(n_samp)[:, None] if n_samp > 1 else np.ones((n_samp, 1))
        spec = np.abs(np.fft.rfft((sub - np.mean(sub, axis=0, keepdims=True)) * window, axis=0))
        avg_spec = np.mean(spec, axis=1)
        if avg_spec.size > 0 and np.max(avg_spec) > 0:
            avg_spec = avg_spec / np.max(avg_spec)

        if dt_ns > 0:
            freqs = np.fft.rfftfreq(n_samp, d=dt_ns) * 1000.0  # GHz -> MHz
            unit = 'MHz'
        else:
            freqs = np.fft.rfftfreq(n_samp, d=1.0)
            unit = 'cycles/sample'

        peak_idx = int(np.argmax(avg_spec)) if avg_spec.size else 0
        peak_freq = float(freqs[peak_idx]) if freqs.size else 0.0
        half = np.where(avg_spec >= 0.5)[0] if avg_spec.size else np.array([], dtype=int)
        if half.size:
            bw_low = float(freqs[half[0]])
            bw_high = float(freqs[half[-1]])
            bw_text = f'-6 dB 带宽：{bw_low:.1f} – {bw_high:.1f} {unit}'
        else:
            bw_text = '-6 dB 带宽：--'

        summary = QLabel(
            f'道范围：{trace_start} – {trace_end}（共 {trace_end - trace_start + 1} 道）  ·  '
            f'主频：{peak_freq:.1f} {unit}  ·  {bw_text}',
            self,
        )
        summary.setWordWrap(True)
        summary.setStyleSheet(
            f'color: {design_tokens.color("text_primary", dark)};'
            f'font-family: {mono_font_families_qss()};'
            f'font-size: {constants.FONT_SIZE_SECONDARY}pt;'
            'padding: 2px 0 6px 0;'
        )
        layout.addWidget(summary)

        plot = pg.PlotWidget(self)
        plot.setBackground(design_tokens.color('plot_background', dark))
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.setLabel('bottom', '频率', units=unit)
        plot.setLabel('left', '归一化幅度')
        pen = pg.mkPen(design_tokens.color('primary', dark), width=2)
        plot.plot(freqs, avg_spec, pen=pen)
        if freqs.size:
            peak_line = pg.InfiniteLine(
                pos=peak_freq, angle=90,
                pen=pg.mkPen(design_tokens.color('info', dark), width=1.5, style=pg.QtCore.Qt.PenStyle.DashLine))
            plot.addItem(peak_line)
        layout.addWidget(plot, 1)


def _axis_snapshot(bscan) -> dict[str, object]:
    """捕获 B-Scan 物理轴与标签元数据，避免 set_matrix 覆盖后丢失。"""
    keys = (
        '_trace_axis_m',
        '_sample_axis',
        '_sample_axis_label',
        '_trace_count',
        '_sample_count',
        '_trace_indices',
        '_source_trace_ids',
        '_sample_indices',
        '_ground_elevation_m',
        '_depth_axis_m',
        '_elev_axis',
    )
    snap: dict[str, object] = {k: getattr(bscan, k, None) for k in keys}
    plot = getattr(bscan, '_plot', None)
    plot_item = plot.getPlotItem() if plot is not None and hasattr(plot, 'getPlotItem') else None
    if plot_item is not None:
        bottom = plot_item.getAxis('bottom')
        left = plot_item.getAxis('left')
        snap['_x_label'] = str(getattr(bottom, 'labelText', '') or '道数')
        snap['_y_label'] = str(getattr(left, 'labelText', '') or '采样点')
    else:
        snap['_x_label'] = '道数'
        snap['_y_label'] = '采样点'
    return snap


def _restore_axis_snapshot(bscan, snap: dict[str, object]) -> None:
    """将保存的物理轴元数据回填至 B-Scan 控件。"""
    for k, val in snap.items():
        if k.startswith('_x_') or k.startswith('_y_'):
            continue
        if hasattr(bscan, k):
            setattr(bscan, k, val)
    apply_modes = getattr(bscan, '_apply_axis_modes', None)
    if callable(apply_modes):
        apply_modes()


def _restore_bundle_metadata(bscan, bundle) -> None:
    # set_matrix clears these markers and masks even for a display-only swap.
    # Restore them from the same source bundle using its ordinary view API.
    if bundle is None:
        return
    bscan.set_qc_bad_mask(getattr(bundle, 'trace_qc_bad_mask', None))
    bscan.set_qc_local_mask(getattr(bundle, 'trace_qc_local_mask', None))
    bscan.set_acquisition_markers(getattr(bundle, 'acquisition_markers', ()))
    bscan.set_marker_view(getattr(bundle, 'marker_view', None))


def _section_label(text: str, parent, *, top_margin: bool = False) -> QLabel:
    lbl = QLabel(text, parent)
    margin = ' margin-top: 6px;' if top_margin else ''
    lbl.setStyleSheet(f'font-weight: 600;{margin}')
    return lbl


def build_quantitative_analysis_tools(page, layout) -> None:
    """在解释页右侧栏挂载定量分析折叠卡。"""
    card, form = make_collapsible_card('定量分析（波速 / 属性 / 频谱）', collapsed=True)

    # ---------- 1. 双曲线波速标定 ----------
    form.addWidget(_section_label('双曲线波速标定', card))

    page._hyp_x0 = _spin(card, 0.0, 1_000_000.0, 50.0, 1, 1.0, prefix='顶点道 x₀ ')
    page._hyp_t0 = _spin(card, 0.1, 10000.0, 10.0, 2, 0.5, prefix='顶点时间 t₀ ', suffix=' ns')
    page._hyp_v = _spin(card, 0.03, 0.30, 0.10, 3, 0.005, prefix='波速 v ', suffix=' m/ns')
    page._hyp_dx = _spin(card, 0.001, 50.0, 0.05, 3, 0.01, prefix='道间距 dx ', suffix=' m')
    for w in (page._hyp_x0, page._hyp_t0, page._hyp_v, page._hyp_dx):
        form.addWidget(w)

    page._hyp_readout = QLabel('εᵣ = 8.99  ·  顶点深度 = 0.50 m', card)
    page._hyp_readout.setWordWrap(True)
    page._hyp_readout.setStyleSheet(
        f'font-family: {mono_font_families_qss()}; font-size: {constants.FONT_SIZE_SECONDARY}pt;')
    form.addWidget(page._hyp_readout)

    page._hyp_curve = None
    page._hyp_dx_synced_id = None

    def _clear_hyperbola() -> None:
        bscan = getattr(page, '_bscan', None)
        if page._hyp_curve is not None and bscan is not None:
            bscan._plot.removeItem(page._hyp_curve)
        page._hyp_curve = None

    def _update_hyp_readout() -> None:
        v = page._hyp_v.value()
        t0 = page._hyp_t0.value()
        eps_r = (_C_M_PER_NS / v) ** 2
        depth = v * t0 * 0.5
        page._hyp_readout.setText(f'εᵣ = {eps_r:.2f}  ·  顶点深度 = {depth:.2f} m')

    def _draw_hyperbola(*, auto_sync_dx: bool = False) -> None:
        bscan = getattr(page, '_bscan', None)
        mat = getattr(bscan, '_matrix', None)
        if bscan is None or mat is None or mat.size == 0:
            _update_hyp_readout()
            return
        dt = _infer_dt_ns(bscan)
        if dt <= 0:
            _clear_hyperbola()
            page._hyp_readout.setText('⚠ 缺少物理时间轴（dt），无法按 ns/m 标定双曲线')
            return
        if auto_sync_dx:
            mat_key = id(mat)
            if page._hyp_dx_synced_id != mat_key:
                page._hyp_dx.setValue(_infer_dx_m(bscan))
                page._hyp_dx_synced_id = mat_key
        _update_hyp_readout()
        n_samp, n_trace = mat.shape
        x0 = page._hyp_x0.value()
        t0 = page._hyp_t0.value()
        v = page._hyp_v.value()
        dx = page._hyp_dx.value()
        xs = np.arange(0, n_trace, dtype=np.float64)
        t_ns = np.sqrt(t0 ** 2 + (2.0 * (xs - x0) * dx / v) ** 2)
        ys = t_ns / dt
        mask = (ys >= 0) & (ys <= n_samp - 1)
        if not np.any(mask):
            return
        dark = bool(isDarkTheme())
        pen = pg.mkPen(design_tokens.color('primary', dark), width=2.2,
                       style=pg.QtCore.Qt.PenStyle.DashLine)
        if page._hyp_curve is None:
            page._hyp_curve = pg.PlotCurveItem(xs[mask], ys[mask], pen=pen)
            bscan._plot.addItem(page._hyp_curve)
        else:
            page._hyp_curve.setData(xs[mask], ys[mask], pen=pen)

    for w in (page._hyp_x0, page._hyp_t0, page._hyp_v, page._hyp_dx):
        w.valueChanged.connect(lambda _val: _draw_hyperbola() if page._hyp_curve is not None else _update_hyp_readout())

    hyp_btns = QHBoxLayout()
    draw_btn = PushButton('叠加双曲线', card)
    draw_btn.clicked.connect(lambda: _draw_hyperbola(auto_sync_dx=True))
    clear_btn = PushButton('清除', card)
    clear_btn.clicked.connect(_clear_hyperbola)
    hyp_btns.addWidget(draw_btn, 1)
    hyp_btns.addWidget(clear_btn)
    form.addLayout(hyp_btns)

    # ---------- 2. 多属性视图切换 ----------
    form.addWidget(_section_label('多属性视图', card, top_margin=True))

    page._attr_combo = ComboBox(card)
    for label, key in (
        ('原始剖面', 'raw'),
        ('瞬时振幅（包络）', 'envelope'),
        ('瞬时相位', 'phase'),
        ('瞬时频率', 'frequency'),
    ):
        page._attr_combo.addItem(label, userData=key)
    form.addWidget(page._attr_combo)

    page._attr_backup = None

    def _apply_attribute() -> None:
        bscan = getattr(page, '_bscan', None)
        if bscan is None or getattr(bscan, '_matrix', None) is None:
            return
        mode = str(page._attr_combo.currentData() or 'raw')
        cur_mat = bscan._matrix
        backup = page._attr_backup
        same_target = (
            backup is not None
            and backup['bscan_id'] == id(bscan)
            # A new dataset can reuse the widget and exactly the same shape.
            # Only the matrix installed by this attribute view is ours to undo.
            and backup['view_matrix'] is cur_mat
        )
        if mode == 'raw':
            if same_target:
                bscan.set_matrix(
                    backup['raw'],
                    backup['vmin'],
                    backup['vmax'],
                    title=backup['title'],
                    x_label=backup['snap']['_x_label'],
                    y_label=backup['snap']['_y_label'],
                )
                _restore_axis_snapshot(bscan, backup['snap'])
                _restore_bundle_metadata(bscan, backup['bundle'])
            # Discard obsolete state even when a new dataset is already raw.
            page._attr_backup = None
            return
        if not same_target:
            base = np.array(cur_mat, copy=True)
            vmax = float(np.nanpercentile(np.abs(base), 98)) if base.size else 1.0
            vmax = max(vmax, 1e-6)
            bundle = getattr(page, '_bundle', None)
            backup = {
                'bscan_id': id(bscan),
                'view_matrix': cur_mat,
                'bundle': bundle if getattr(bundle, 'matrix', None) is cur_mat else None,
                'title': str(getattr(bscan, '_export_title', '') or ''),
                'raw': base,
                'vmin': -vmax,
                'vmax': vmax,
                'dt_ns': _infer_dt_ns(bscan),
                'snap': _axis_snapshot(bscan),
            }
            page._attr_backup = backup
        attr_mat, vmin, vmax, label = _compute_attribute(backup['raw'], mode, backup['dt_ns'])
        bscan.set_matrix(
            attr_mat,
            vmin,
            vmax,
            title=backup['title'],
            x_label=backup['snap']['_x_label'],
            y_label=label,
        )
        _restore_axis_snapshot(bscan, backup['snap'])
        _restore_bundle_metadata(bscan, backup['bundle'])
        backup['view_matrix'] = bscan._matrix

    attr_btn = PushButton('应用属性视图', card)
    attr_btn.clicked.connect(_apply_attribute)
    form.addWidget(attr_btn)

    # ---------- 3. 局部 FFT 频谱 ----------
    form.addWidget(_section_label('局部 FFT 频谱', card, top_margin=True))

    page._fft_start = _spin(card, 0.0, 1_000_000.0, 0.0, 0, 1.0, prefix='起道 ')
    page._fft_end = _spin(card, 0.0, 1_000_000.0, 100.0, 0, 1.0, prefix='止道 ')
    form.addWidget(page._fft_start)
    form.addWidget(page._fft_end)

    def _open_spectrum() -> None:
        bscan = getattr(page, '_bscan', None)
        mat = getattr(bscan, '_matrix', None)
        if bscan is None or mat is None or mat.size == 0:
            return
        n_trace = mat.shape[1]
        t0 = max(0, min(n_trace - 1, int(page._fft_start.value())))
        t1 = max(t0, min(n_trace - 1, int(page._fft_end.value())))
        dlg = _SpectrumDialog(page, mat, t0, t1, _infer_dt_ns(bscan))
        dlg.exec()

    fft_btn = PushButton('查看局部频谱', card)
    fft_btn.clicked.connect(_open_spectrum)
    form.addWidget(fft_btn)

    layout.addWidget(card)
