"""Pending UI scheduling must never label an old grid as the current result."""
import time
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.ui
@pytest.mark.gui
def test_async_pending_clears_previous_grid_and_keeps_current_label(qapp, monkeypatch):
    pytest.importorskip("qfluentwidgets")
    from ui.pages import spatial_cscan
    from ui.pages.spatial_page import SpatialPage

    page = SpatialPage()
    page.set_auto_prefetch_enabled(False)
    tracks = [SimpleNamespace(line_id="A", name="A")]
    monkeypatch.setattr(page, "_checked_tracks", lambda: tracks)
    data = {"A": np.ones((512, 16), dtype=np.float32)}
    meta = {"A": {"axis_kind": "time", "time_window_ns": 100, "source_label": "fixture"}}
    started, release = Event(), Event()

    def display(_tracks, _matrices, **options):
        fraction = options["slice_frac"]
        if fraction > 0.6:
            started.set()
            release.wait(5)
        return {"matrix": np.full((2, 2), fraction), "x_origin_m": 0.0,
                "y_origin_m": 0.0, "cell_size_m": 1.0, "position_label": str(fraction),
                "attribute": "UI fixture", "slice_frac": fraction}

    def wait_for(pred, timeout=5):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            qapp.processEvents()
            if pred():
                return True
            time.sleep(0.01)
        return False

    monkeypatch.setattr(spatial_cscan, "build_cscan_grid", display)
    try:
        page._cscan_slider.setValue(20)
        page.set_cscan_matrices(data, meta)
        assert wait_for(lambda: page._cscan_last_payload is not None)
        assert page._cscan_last_payload["slice_frac"] == 0.2
        page._cscan_slider.setValue(80)
        assert wait_for(started.is_set)
        assert page._cscan_pending_slice_frac == 0.8
        assert page._cscan_last_payload is None
        assert page._cscan_view._matrix is None
        assert "80%" in page._cscan_value_label.text()
        release.set()
        assert wait_for(lambda: page._cscan_last_payload is not None)
        assert page._cscan_last_payload["slice_frac"] == 0.8
        assert page._cscan_pending_slice_frac is None
    finally:
        release.set()
        page.shutdown()
        page.close()
        page.deleteLater()
        qapp.processEvents()


def test_isolated_spatial_task_reports_error_and_continues():
    from ui.spatial_task_guard import isolated_task

    reported = []
    error = RuntimeError("fixture error")
    with isolated_task(reported.append):
        raise error
    completed = []
    with isolated_task(reported.append):
        completed.append(True)
    assert reported == [error]
    assert completed == [True]


def test_spatial_shutdown_failure_does_not_skip_other_components():
    from unittest.mock import Mock
    from ui.spatial_view_sync import ViewSyncMixin

    page = ViewSyncMixin()
    page._closed = False
    page._dem_load_generation = 0
    page._dem_load_signals = Mock()
    page._on_dem_loaded = Mock()
    page._cancel_cscan_async = Mock(side_effect=RuntimeError("fixture cancel"))
    page._map_view = Mock()
    page._map_view.shutdown.side_effect = RuntimeError("fixture map")
    page._3d_view = Mock()
    page._shutdown_cscan_async = Mock()
    page._dem_pool = Mock()

    page.shutdown()
    assert page._closed
    page._3d_view.shutdown.assert_called_once()
    page._shutdown_cscan_async.assert_called_once()
    page._dem_pool.waitForDone.assert_called_once()
    page.shutdown()
    page._dem_pool.waitForDone.assert_called_once()
