# -*- coding: utf-8 -*-
"""C-Scan browse UI and source-reference state, with non-measurement fixtures."""
from types import SimpleNamespace

import numpy as np
import pytest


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
        assert page._depth_view.getPlotItem().getAxis('left').style['stopAxisAtTick'] == (True, True)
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
