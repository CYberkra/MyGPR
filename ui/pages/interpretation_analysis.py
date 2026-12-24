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


def build_quantitative_analysis_tools(page, layout) -> None:
    """在解释页右侧栏挂载定量分析折叠卡。"""
    card, form = make_collapsible_card('定量分析（波速 / 属性 / 频谱）', collapsed=True)

    # ---------- 1. 双曲线波速标定 ----------
    hyp_title = QLabel('双曲线波速标定', card)
    hyp_title.setStyleSheet('font-weight: 600;')
    form.addWidget(hyp_title)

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

    def _update_hyp_readout() -> None:
        v = page._hyp_v.value()
        t0 = page._hyp_t0.value()
        eps_r = (_C_M_PER_NS / v) ** 2
        depth = v * t0 * 0.5
        page._hyp_readout.setText(f'εᵣ = {eps_r:.2f}  ·  顶点深度 = {depth:.2f} m')

    def _draw_hyperbola() -> None:
        _update_hyp_readout()
        bscan = getattr(page, '_bscan', None)
        mat = getattr(bscan, '_matrix', None)
        if bscan is None or mat is None or mat.size == 0:
            return
        n_samp, n_trace = mat.shape
        dt = _infer_dt_ns(bscan)
        if dt <= 0:
            dt = 40.0 / max(n_samp - 1, 1)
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

    def _clear_hyperbola() -> None:
        bscan = getattr(page, '_bscan', None)
        if page._hyp_curve is not None and bscan is not None:
            bscan._plot.removeItem(page._hyp_curve)
        page._hyp_curve = None

    for w in (page._hyp_x0, page._hyp_t0, page._hyp_v, page._hyp_dx):
        w.valueChanged.connect(lambda _val: _draw_hyperbola() if page._hyp_curve is not None else _update_hyp_readout())

    hyp_btns = QHBoxLayout()
    draw_btn = PushButton('叠加双曲线', card)
    draw_btn.clicked.connect(lambda: (
        page._hyp_dx.setValue(_infer_dx_m(getattr(page, '_bscan', None)))
        if page._hyp_curve is None and getattr(page, '_bscan', None) is not None else None,
        _draw_hyperbola(),
    ))
    clear_btn = PushButton('清除', card)
    clear_btn.clicked.connect(_clear_hyperbola)
    hyp_btns.addWidget(draw_btn, 1)
    hyp_btns.addWidget(clear_btn)
    form.addLayout(hyp_btns)

    # ---------- 2. 多属性视图切换 ----------
    attr_title = QLabel('多属性视图', card)
    attr_title.setStyleSheet('font-weight: 600; margin-top: 6px;')
    form.addWidget(attr_title)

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
        if mode == 'raw':
            if page._attr_backup is not None:
                raw_mat, vmin, vmax, xlabel, ylabel = page._attr_backup
                bscan.set_matrix(raw_mat, vmin, vmax, x_label=xlabel, y_label=ylabel)
                page._attr_backup = None
            return
        if page._attr_backup is None or page._attr_backup[0].shape != cur_mat.shape:
            base = np.array(cur_mat, copy=True)
            vmax = float(np.nanpercentile(np.abs(base), 98)) if base.size else 1.0
            vmax = max(vmax, 1e-6)
            page._attr_backup = (base, -vmax, vmax, '道数', '采样点')
        dt_ns = _infer_dt_ns(bscan)
        attr_mat, vmin, vmax, label = _compute_attribute(page._attr_backup[0], mode, dt_ns)
        bscan.set_matrix(attr_mat, vmin, vmax, x_label='道数', y_label=label)

    attr_btn = PushButton('应用属性视图', card)
    attr_btn.clicked.connect(_apply_attribute)
    form.addWidget(attr_btn)

    # ---------- 3. 局部 FFT 频谱 ----------
    fft_title = QLabel('局部 FFT 频谱', card)
    fft_title.setStyleSheet('font-weight: 600; margin-top: 6px;')
    form.addWidget(fft_title)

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
