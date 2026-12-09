"""Live workflow stays independent of project storage and updates before capture ends."""
import json
import struct
import time
import zlib

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtTest import QTest  # noqa: E402

from ui.live_acquisition_window import LiveAcquisitionWindow  # noqa: E402


def _commit(root, count):
    pending = root / ".session.tmp"
    pending.write_text(json.dumps({
        "schema": "cdut.mygpr.live.v2", "session_id": "ui-test", "state": "recording",
        "committed_traces": count, "segment_traces": 10, "sample_count": 16, "time_window_ns": 32,
        "time_axis_endpoint": False, "store_component": "real",
    }), encoding="utf-8")
    pending.replace(root / f"session.{count:010d}.json")


def _append(root, start, end):
    with (root / "traces.0.bin").open("ab") as stream:
        for index in range(start, end):
            data = (np.arange(16, dtype="<f4") * (index + 1)).tobytes()
            record = struct.pack("<Q14d", index, *([float("nan")] * 14)) + data
            stream.write(record + struct.pack("<I", zlib.crc32(record)))
    _commit(root, end)


def _until(predicate):
    end = time.monotonic() + 12
    while time.monotonic() < end:
        if predicate():
            return
        QTest.qWait(25)
    pytest.fail("实时窗口未在时限内更新到预期状态")


def test_window_shows_new_data_and_runs_pipeline_before_capture_stops(tmp_path, qapp):
    _append(tmp_path, 0, 3)
    window = LiveAcquisitionWindow(tmp_path)
    window.show()
    try:
        _until(lambda: window._steps._apply.isEnabled() and "已接收 3 道" in window._status.text())
        method = next(i for i, item in enumerate(window._steps._methods) if item.method_id == "sec_gain")
        window._steps._method.setCurrentIndex(method)
        window._steps._add()
        window._steps._apply.click()
        _until(lambda: "已处理第 1–3 道" in window._processing_status.text())
        assert window._tabs.isTabEnabled(1)
        assert window._raw._matrix.shape == (16, 3)
        assert window._result._matrix.shape == (16, 3)
        assert not np.allclose(window._raw._matrix, window._result._matrix)
        _append(tmp_path, 3, 5)
        _until(lambda: "已处理第 1–5 道" in window._processing_status.text())
        assert window._raw._matrix.shape == (16, 5)
        assert window._result._matrix.shape == (16, 5)
        assert "采集中" in window._status.text()
    finally:
        window.close()
        qapp.processEvents()


def test_chained_depth_conversion_uses_live_sampling_interval(tmp_path, qapp):
    _append(tmp_path, 0, 3)
    window = LiveAcquisitionWindow(tmp_path)
    window.show()
    try:
        _until(lambda: window._steps._apply.isEnabled())
        steps = window._steps
        for method_id in ("time_to_depth", "sec_gain"):
            method = next(i for i, entry in enumerate(steps._methods) if entry.method_id == method_id)
            steps._method.setCurrentIndex(method)
            steps._add()

        applied = []
        steps.applied.connect(applied.append)
        steps._apply.click()
        assert applied[0].steps[0].params.get("dt") == pytest.approx(2.0)

        _until(lambda: "已处理第 1–3 道" in window._processing_status.text())
        assert window._result._depth_axis_m[-1] == pytest.approx(1.5)
    finally:
        window.close()
        qapp.processEvents()
