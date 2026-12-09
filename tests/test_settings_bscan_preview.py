"""Bounded current-line data for the settings B-scan preview."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip('PyQt6')
pytest.importorskip('qfluentwidgets')
pytest.importorskip('pyqtgraph')

from core.gui_rendering import PreviewBundle
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication
from ui.widgets.settings_bscan_preview import (
    _PreviewBScanView, SettingsBScanPreview, _bounded_preview_bundle,
)


def _large_bundle() -> PreviewBundle:
    rows, columns = 901, 1201
    matrix = np.arange(rows * columns, dtype=np.float32).reshape(rows, columns)
    return PreviewBundle(
        matrix=matrix,
        vmin=0.0,
        vmax=float(matrix[-1, -1]),
        sample_count=1801,
        trace_count=3601,
        title='测线 L01',
        sample_axis=np.arange(rows, dtype=np.float64) * 0.2,
        depth_axis_m=np.arange(rows, dtype=np.float64) * 0.01,
        sample_indices=np.arange(rows, dtype=np.int64) * 2,
        trace_axis_m=np.arange(columns, dtype=np.float64) * 0.3,
        trace_elevation_m=np.arange(columns, dtype=np.float64) + 400.0,
        trace_indices=np.arange(columns, dtype=np.int64) * 3,
        source_trace_ids=np.arange(columns, dtype=np.int64) + 100,
        trace_qc_bad_mask=np.arange(columns) % 2 == 0,
        trace_qc_local_mask=np.arange(columns) % 3 == 0,
    )


def test_settings_bundle_is_bounded_detached_and_aligned():
    source = _large_bundle()

    preview = _bounded_preview_bundle(source)

    assert preview.matrix.shape == (301, 401)
    assert preview.matrix.dtype == np.float32
    assert preview.matrix.flags.c_contiguous
    assert not np.shares_memory(preview.matrix, source.matrix)
    np.testing.assert_array_equal(preview.matrix, source.matrix[::3, ::3])
    assert (preview.sample_count, preview.trace_count) == (1801, 3601)
    assert preview.title == '测线 L01'
    for field in ('sample_axis', 'depth_axis_m', 'sample_indices'):
        np.testing.assert_array_equal(getattr(preview, field), getattr(source, field)[::3])
    for field in (
        'trace_axis_m', 'trace_elevation_m', 'trace_indices', 'source_trace_ids',
        'trace_qc_bad_mask', 'trace_qc_local_mask',
    ):
        np.testing.assert_array_equal(getattr(preview, field), getattr(source, field)[::3])


def test_settings_preview_shows_current_dimensions_and_restores_ideal(qapp):
    widget = SettingsBScanPreview()
    try:
        widget.set_preview_bundle(_large_bundle())

        assert widget._title.text() == '当前剖面'
        assert '测线 L01' in widget._caption.text()
        assert '原始 1801 × 3601' in widget._caption.text()
        assert '预览 301 × 401' in widget._caption.text()
        assert '采样约 1:6 · 道约 1:9' in widget._caption.text()

        widget.set_preview_bundle(None)

        assert widget._bundle is None
        assert widget._title.text() == '理想剖面'
        assert widget._caption.text() == '三条反射的原始幅值由浅到深递减。'
    finally:
        widget.deleteLater()
        qapp.processEvents()


def test_settings_preview_source_modes_and_hints(qapp):
    widget = SettingsBScanPreview()
    try:
        processed = _large_bundle()
        raw = replace(_large_bundle(), title='原始输入 L01')
        widget.set_preferences({'bscan_gain_mode': 'agc', 'bscan_contrast': 1.4})
        widget.set_preview_bundle(processed)
        widget.set_original_preview_bundle(raw)

        assert widget._current.toolTip() == '打开设置增益，且与处理界面所选图像保持一致。'
        baseline_hint = '关闭设置增益，使用默认对比度和百分位，且与处理界面所选图像保持一致。'
        assert widget._baseline.toolTip() == baseline_hint
        assert widget._original.toolTip() == '关闭设置增益，未处理的原始图像。'
        assert [button.text() for button in widget._modes.buttons()] == [
            '当前显示', '基准', '原始输入']
        assert widget._original.isEnabled()

        current_caption = widget._caption.text()
        assert current_caption.endswith(widget._current.toolTip())
        QApplication.sendEvent(widget._baseline, QEvent(QEvent.Type.HoverEnter))
        assert widget._caption.text() == current_caption
        assert widget._current.isChecked()
        assert widget._display_bundle().title == '测线 L01'
        QApplication.sendEvent(widget._baseline, QEvent(QEvent.Type.HoverLeave))
        assert widget._caption.text() == current_caption

        widget._original.click()
        assert widget._original.isChecked()
        assert widget._display_bundle().title == '原始输入 L01'
        assert '关闭设置增益，未处理的原始图像。' in widget._caption.text()
        original_state = widget._display_values(baseline=False, original=True)
        assert original_state['bscan_gain_mode'] == 'off'
        assert original_state['bscan_contrast'] == 1.4

        widget._baseline.click()
        assert widget._display_bundle().title == '测线 L01'
        assert widget._caption.text().endswith(baseline_hint)
        baseline_state = widget._display_values(baseline=True)
        assert baseline_state['bscan_gain_mode'] == 'off'
        assert baseline_state['bscan_contrast'] == 1.0
        assert (baseline_state['bscan_p_low'], baseline_state['bscan_p_high']) == (2.0, 98.0)

        widget._current.click()
        assert widget._caption.text().endswith(widget._current.toolTip())
        current_state = widget._display_values(baseline=False)
        assert current_state['bscan_gain_mode'] == 'agc'
        assert current_state['bscan_contrast'] == 1.4

        widget._original.click()
        widget.set_preferences({'bscan_contrast': 1.6})
        assert widget._original.isChecked()
        widget.set_original_preview_bundle(None)
        assert not widget._original.isEnabled()
        assert widget._current.isChecked()
        assert widget._display_bundle().title == '测线 L01'
    finally:
        widget.deleteLater()
        qapp.processEvents()


def test_caption_reservation_keeps_plot_height_stable(qapp):
    widget = SettingsBScanPreview()
    try:
        widget.set_preview_bundle(_large_bundle())
        widget.set_original_preview_bundle(replace(_large_bundle(), title='原始输入 L01'))
        widget.resize(420, 520)
        widget.show()
        qapp.processEvents()
        assert widget._caption.minimumHeight() >= (
            widget._caption.fontMetrics().lineSpacing() * 4)

        heights = []
        for button in (widget._current, widget._baseline, widget._original):
            button.click()
            qapp.processEvents()
            heights.append(widget._view.height())

        assert heights == [heights[0]] * 3
        assert widget._view.height() >= widget._view.minimumHeight()
    finally:
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def test_settings_preview_recomputes_levels_for_small_copy():
    source = _large_bundle()
    source = replace(
        source,
        matrix=source.matrix[::3, ::3],
        vmin=-1.0,
        vmax=1.0,
        sample_count=301,
        trace_count=401,
        sample_axis=None,
        depth_axis_m=None,
        sample_indices=None,
        trace_axis_m=None,
        trace_elevation_m=None,
        trace_indices=None,
        source_trace_ids=None,
        trace_qc_bad_mask=None,
        trace_qc_local_mask=None,
    )

    preview = _bounded_preview_bundle(source)

    assert preview.vmin >= float(np.nanmin(preview.matrix))
    assert preview.vmax <= float(np.nanmax(preview.matrix))
    assert preview.vmin < preview.vmax


def test_settings_preview_navigation_does_not_enable_data_actions(qapp, monkeypatch):
    view = _PreviewBScanView()
    try:
        bundle = _bounded_preview_bundle(_large_bundle())
        view.set_bundle(bundle)
        original = bundle.matrix.copy()
        fits, menus, picked = [], [], []
        monkeypatch.setattr(view, 'fit_all', lambda: fits.append(True))
        monkeypatch.setattr(view, '_show_context_menu', lambda _event: menus.append(True))
        view.sig_point_picked.connect(lambda *indices: picked.append(indices))

        assert not view.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert view._plot.vb.state['mouseEnabled'] == [True, True]
        assert not view._pick_enabled
        assert not view._ascan_follow
        assert not view._crosshair_on

        viewport = view._glw.viewport()
        position = QPointF(viewport.rect().center())
        double_click = QMouseEvent(
            QEvent.Type.MouseButtonDblClick, position, position,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        assert QApplication.sendEvent(viewport, double_click)
        assert fits == [True]

        right_click = QMouseEvent(
            QEvent.Type.MouseButtonRelease, position, position,
            Qt.MouseButton.RightButton, Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view._on_mouse_clicked(right_click)

        assert menus == []
        assert picked == []
        assert not bundle.matrix.flags.writeable
        assert not view._matrix.flags.writeable
        np.testing.assert_array_equal(bundle.matrix, original)
    finally:
        view.deleteLater()
        qapp.processEvents()

