"""Contract examples shared with the DAQ live-session publisher."""
import json
import struct
import zlib

import numpy as np
import pytest

from core.live_acquisition import LiveCaptureReader


def _record(seq, samples):
    payload = struct.pack("<Q14d", seq, *([float("nan")] * 14))
    payload += np.asarray(samples, dtype="<f4").tobytes()
    return payload + struct.pack("<I", zlib.crc32(payload))


def _commit(root, count, *, status="recording", width=10):
    (root / f"session.{count:010d}.json").write_text(json.dumps({
        "schema": "cdut.mygpr.live.v2", "session_id": "recorded-test",
        "state": status, "committed_traces": count, "segment_traces": width, "sample_count": 3,
        "time_window_ns": 40, "time_axis_endpoint": True, "store_component": "real",
    }), encoding="utf-8")


def test_reader_backfills_and_appends_only_committed_records(tmp_path):
    records = _record(4, [1, 2, 3]) + _record(8, [4, 5, 6])
    (tmp_path / "traces.0.bin").write_bytes(records)
    _commit(tmp_path, 1)
    reader = LiveCaptureReader(tmp_path, view_traces=2)

    first = reader.read()
    np.testing.assert_array_equal(first.matrix, [[1], [2], [3]])
    assert first.total_traces == 1

    _commit(tmp_path, 2)
    second = reader.read()
    np.testing.assert_array_equal(second.matrix, [[1, 4], [2, 5], [3, 6]])
    np.testing.assert_array_equal(second.trace_metadata["trace_id"], [4, 8])
    np.testing.assert_array_equal(second.sample_axis, [0, 20, 40])

    with (tmp_path / "traces.0.bin").open("ab") as stream:
        stream.write(_record(10, [7, 8, 9]))
    _commit(tmp_path, 3, status="finished")
    final = reader.read()
    np.testing.assert_array_equal(final.matrix, [[4, 7], [5, 8], [6, 9]])
    assert final.state == "finished" and final.total_traces == 3 and final.first_trace == 2


def test_reader_refuses_committed_corruption(tmp_path):
    invalid = bytearray(_record(4, [1, 2, 3]))
    invalid[-1] ^= 1
    (tmp_path / "traces.0.bin").write_bytes(invalid)
    _commit(tmp_path, 1)

    with pytest.raises(ValueError, match="校验"):
        LiveCaptureReader(tmp_path).read()


def test_reader_backfills_across_a_rotation_after_earlier_files_are_gone(tmp_path):
    (tmp_path / "traces.4.bin").write_bytes(_record(9, [1, 2, 3]) + _record(10, [4, 5, 6]))
    (tmp_path / "traces.5.bin").write_bytes(_record(11, [7, 8, 9]))
    _commit(tmp_path, 11, width=2)

    snapshot = LiveCaptureReader(tmp_path).read()
    assert (snapshot.first_trace, snapshot.total_traces) == (10, 11)
    np.testing.assert_array_equal(snapshot.matrix, [[4, 7], [5, 8], [6, 9]])
