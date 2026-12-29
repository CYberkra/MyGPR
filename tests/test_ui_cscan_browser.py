# -*- coding: utf-8 -*-
"""C-Scan browse UI and source-reference state, with non-measurement fixtures."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.ui
@pytest.mark.gui
def test_cscan_compact_controls_keep_units_and_values_visible(qapp):
    pytest.importorskip('qfluentwidgets')
    from ui.pages.spatial_page import SpatialPage

    page = SpatialPage()
    page.set_auto_prefetch_enabled(False)
    try:
        page.resize(1080, 660)
        page.show()
        page._switch_view('cscanSlice')
        page._cscan_cell_spin.setValue(100.0)
        page._cscan_window_spin.setValue(20.0)
        page._cscan_mode_combo.setCurrentIndex(2)
        for _ in range(3):
            qapp.processEvents()
        browse = page._cscan_browse_controls
        assert page._cscan_cell_spin.width() >= 112
        assert page._cscan_window_spin.width() >= 96
        assert page._cscan_mode_combo.width() >= 116
        assert browse.step.width() >= 76
        assert browse.step.currentData() == 5
        assert page._cscan_mode_combo.currentData() == 'mean_abs'
        assert page._cscan_cell_spin.value() == 100.0
        assert page._cscan_window_spin.value() == 20.0
        assert page._cscan_refresh_btn.isVisible()
        page._spatial_results_btn.click()
        page._right_panel.set_collapsed(False, animate=False)
        qapp.processEvents()
        assert not page._right_panel.is_collapsed()
        assert page._left_panel.is_collapsed()
        assert page._middle_available_px() >= page._MIDDLE_MIN_WIDTH
        page._left_panel.set_collapsed(False, animate=False)
        assert page._right_panel.is_collapsed()
        page.resize(1520, 800)
        qapp.processEvents()
        assert not page._right_panel.is_collapsed()
    finally:
        page.close()
        page.deleteLater()


@pytest.mark.ui
@pytest.mark.gui
def test_spatial_theme_preserves_units_and_avoids_an_empty_scale(qapp):
    pytest.importorskip('qfluentwidgets')
    from ui.widgets.depth_slice_view import DepthSliceView
    from ui.widgets.elevation_profile_view import ElevationProfileView

    grid = DepthSliceView()
    profile = ElevationProfileView()
    try:
        for dark in (True, False):
            for plot in (profile, grid):
                plot.apply_theme(dark)
                for edge in ('bottom', 'left'):
                    axis = plot.getPlotItem().getAxis(edge)
                    assert axis.labelUnits == 'm'
            assert not grid._colorbar.isVisible()
            grid.set_grid(np.arange(9).reshape(3, 3), x_origin_m=10.0,
                          y_origin_m=30.0, cell_size_m=.5,
                          attribute='C 扫（平均绝对振幅） · 名义走时 52.3 ns（非深度） · 默认/假设 εᵣ=9.00')
            assert grid._colorbar.isVisible()
            grid.apply_theme(not dark)
            assert tuple(grid._image.getLevels()) == (0., 8.)
            grid.clear_grid()
    finally:
        profile.close()
        grid.close()


@pytest.mark.ui
@pytest.mark.gui
def test_cscan_browser_uses_single_source_read_and_stops_with_view(qapp, monkeypatch):
    pytest.importorskip('qfluentwidgets')
    from ui.pages import spatial_cscan
    from ui.pages.spatial_page import SpatialPage

    data = {'A': np.add.outer(np.arange(5), np.arange(6)),
            'B': np.subtract.outer(np.arange(5), np.arange(6))}
    metadata = {key: {'axis_kind': 'time', 'time_window_ns': window, 'source_label': 'fixture'}
                for key, window in [('A', 100), ('B', 50)]}
    reads = []
    def display_fixture(_tracks, matrices, **options):
        assert all(matrices[key] is value for key, value in data.items())
        fraction = options['slice_frac']
        return {'matrix': np.arange(4).reshape(2, 2) * (1 + fraction),
                'x_origin_m': 0.0, 'y_origin_m': 0.0, 'cell_size_m': 1.0,
                'position_label': spatial_cscan._cscan_position_label(fraction, 100*fraction, 100),
                'attribute': 'non-measurement UI fixture'}
    monkeypatch.setattr(spatial_cscan, 'build_cscan_grid', display_fixture)
    page = SpatialPage()
    try:
        tracks = [SimpleNamespace(line_id=key, name=key) for key in data]
        monkeypatch.setattr(page, '_checked_tracks', lambda: tracks)
        page.cscan_preview_requested.connect(lambda *args: reads.append(args))
        page.resize(1450, 900)
        page.show()
        page._switch_view('cscanSlice')
        page.set_cscan_matrices(data, metadata)
        browse = page._cscan_browse_controls
        workspace = page._cscan_workspace
        browse.references.setChecked(True)
        page._cscan_slider.setValue(40)
        qapp.processEvents()
        a, b = workspace.reference_a, workspace.reference_b
        assert page._view_stack.currentWidget() is workspace
        assert workspace._reference_panel.isVisible()
        assert page._cscan_view.getPlotItem().getAxis('left').style['stopAxisAtTick'] == (False, False)
        assert a.selector.currentData() == 'A' and b.selector.currentData() == 'B'
        assert a._active_row == pytest.approx(1.6)
        assert b._active_row == pytest.approx(3.2)
        levels = tuple(page._cscan_view._image.getLevels())
        browse.next_button.click()
        assert page._cscan_slider.value() == 45
        assert tuple(page._cscan_view._image.getLevels()) == levels
        browse.previous_button.click()
        assert page._cscan_slider.value() == 40
        page._cscan_slider.setValue(90)
        assert b._active_row is None
        # Click a valid row on the shorter reference even when the current
        # shared layer is outside its range.
        from PyQt6.QtCore import QPointF, Qt
        scene_point = b._item.vb.mapViewToScene(QPointF(2, 2))
        b._on_click(SimpleNamespace(button=lambda: Qt.MouseButton.LeftButton,
                                    scenePos=lambda: scene_point))
        assert page._cscan_slider.value() == 25
        assert a._active_row == pytest.approx(1.0)
        browse.play_button.click()
        assert browse.playing
        page._cscan_slider.setValue(98)
        browse._tick()
        assert page._cscan_slider.value() == 100 and not browse.playing
        page._cscan_slider.setValue(20)
        browse.play_button.click()
        page._switch_view('planMap')
        assert not browse.playing
        assert len(reads) == 1
        page.clear_cscan_grid()
        assert not workspace._sources and a._matrix is None and b._matrix is None
        assert not browse.play_button.isEnabled()
    finally:
        page.shutdown()
        page.close()


@pytest.mark.ui
@pytest.mark.gui
def test_cscan_reference_controls_keep_second_view_empty_for_one_source(qapp):
    pytest.importorskip('qfluentwidgets')
    from PyQt6.QtWidgets import QWidget
    from ui.widgets.cscan_browser import CScanWorkspace
    from ui.widgets.depth_slice_view import DepthSliceView

    host = QWidget()
    workspace = CScanWorkspace(DepthSliceView(host), host)
    try:
        source = np.arange(24).reshape(4, 6)
        workspace.set_sources({'one': source}, {'one': {'axis_kind': 'index'}})
        workspace.set_references_visible(True)
        workspace.set_position(.5, 0.0, True)
        assert workspace.reference_a._matrix is source
        assert workspace.reference_a._active_row == pytest.approx(1.5)
        assert workspace.reference_b._matrix is None
        assert not workspace.reference_b.selector.isEnabled()
        workspace.set_references_visible(False)
        assert workspace.reference_a._matrix is None and workspace.reference_b._matrix is None
        assert workspace._sources['one'] is source
        workspace.set_sources({}, {})
        assert workspace._sources == {}
    finally:
        workspace.close()
        host.close()


@pytest.mark.ui
@pytest.mark.gui
def test_spatial_navigation_keeps_four_views(qapp):
    pytest.importorskip('qfluentwidgets')
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from ui.pages.spatial_page import SpatialPage

    page = SpatialPage()
    try:
        page.resize(1600, 950)
        page.show()
        qapp.processEvents()
        routes = {
            'planMap': page._map_view,
            'elevationProfile': page._profile_view,
            'trajectory3d': page._3d_view,
            'cscanSlice': page._cscan_workspace,
        }
        assert list(page._view_segment.items) == list(routes)
        assert page._view_stack.count() == len(routes)
        assert page._views() == routes
        for key, view in routes.items():
            QTest.mouseClick(page._view_segment.widget(key), Qt.MouseButton.LeftButton)
            qapp.processEvents()
            assert page._view_stack.currentWidget() is view
            assert page._cscan_row_widget.isVisible() == (key == 'cscanSlice')
        assert page._cscan_refresh_btn.isEnabled()
    finally:
        page.shutdown()
        page.close()
        page.deleteLater()
