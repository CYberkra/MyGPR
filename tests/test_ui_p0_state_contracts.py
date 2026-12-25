# -*- coding: utf-8 -*-
"""P0 UI contracts for native point objects and display-only view state."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.ui
@pytest.mark.compatibility
def test_native_spatial_points_and_legacy_pairs_have_same_view_coordinates():
    from mygpr.domain.spatial.models import SpatialTrack, SpatialTrackPoint
    from ui.pages.spatial_cscan import _track_xy

    native = SpatialTrack('line', 'fixture', (
        SpatialTrackPoint(0, 4.0, -2.0),
        SpatialTrackPoint(1, 6.0, 8.0),
    ))
    legacy = SimpleNamespace(points=[(4.0, -2.0), (6.0, 8.0)])
    for track in (native, legacy):
        x, y = _track_xy(track)
        np.testing.assert_array_equal(x, [4.0, 6.0])
        np.testing.assert_array_equal(y, [-2.0, 8.0])


@pytest.mark.ui
@pytest.mark.gui
def test_non_time_view_axis_is_not_physical_time(qapp):
    pytest.importorskip('qfluentwidgets')
    from ui.pages.interpretation_analysis import _infer_dt_ns

    for label in ('Depth (m)', 'Elevation (m)', ''):
        view = SimpleNamespace(_sample_axis=np.arange(5), _sample_axis_label=label)
        assert _infer_dt_ns(view) == 0


@pytest.mark.ui
@pytest.mark.gui
def test_attribute_view_never_restores_old_same_shape_dataset(qapp, monkeypatch):
    pytest.importorskip('qfluentwidgets')
    from qfluentwidgets import PushButton
    from core.gui_rendering import PreviewBundle
    from ui.pages.interpretation_page import InterpretationPage
    from ui.pages import interpretation_analysis

    # Stub the display attribute: this is a view-state regression, not
    # a test of any signal-processing routine or physical measurement.
    monkeypatch.setattr(interpretation_analysis, '_compute_attribute',
                        lambda mat, _mode, _dt: (np.full_like(mat, 77), 0.0, 77.0, 'fixture'))
    page = InterpretationPage()
    try:
        def bundle(value):
            return PreviewBundle(
                matrix=np.full((4, 5), value, dtype=np.float32),
                vmin=0.0, vmax=100.0, sample_count=4, trace_count=5,
                trace_axis_m=np.arange(5, dtype=float),
                sample_axis=np.arange(4, dtype=float),
                sample_axis_label='Time (ns)',
                trace_qc_bad_mask=np.array([False, True, False, False, False]),
                acquisition_markers=({'trace_no': 2, 'marker_type': 'general', 'label': 'fixture'},),
            )

        button = next(widget for widget in page.findChildren(PushButton)
                      if widget.text() == '\u5e94\u7528\u5c5e\u6027\u89c6\u56fe')
        first, second = bundle(1), bundle(2)
        page.set_bundle(first)
        page._attr_combo.setCurrentIndex(1)
        button.click()
        np.testing.assert_array_equal(page._bscan._matrix, 77)
        np.testing.assert_array_equal(page._bscan._sample_axis, first.sample_axis)
        assert len(page._bscan._qc_marks) == 1
        assert page._bscan.acquisition_marker_count() == 1
        page._attr_combo.setCurrentIndex(0)
        button.click()
        np.testing.assert_array_equal(page._bscan._matrix, first.matrix)

        page._attr_combo.setCurrentIndex(1)
        button.click()
        page.set_bundle(second)
        page._attr_combo.setCurrentIndex(0)
        button.click()
        np.testing.assert_array_equal(page._bscan._matrix, second.matrix)
        assert page._attr_backup is None
    finally:
        page.close()
