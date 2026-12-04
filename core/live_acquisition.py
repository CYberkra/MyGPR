"""Read the committed portion of a same-machine CDUT live acquisition."""
from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "cdut.mygpr.live.v2"
_FIELDS = ("timestamp_ms", "longitude", "latitude", "altitude_m", "flight_height_m",
           "roll_deg", "pitch_deg", "yaw_deg", "accel_x_g", "accel_y_g", "accel_z_g",
           "angular_rate_x_dps", "angular_rate_y_dps", "angular_rate_z_dps")
_CRC = struct.Struct("<I")


@dataclass(frozen=True, slots=True)
class LiveCaptureSnapshot:
    session_id: str
    state: str
    message: str
    simulation: bool
    total_traces: int
    first_trace: int
    matrix: np.ndarray
    sample_axis: np.ndarray | None
    header: dict
    trace_metadata: dict[str, np.ndarray]


class LiveCaptureReader:
    """Backfill the visible window, then read only its newly committed records."""

    def __init__(self, path: str | Path, *, view_traces: int = 512):
        self._path = Path(path)
        self._view_traces = max(1, min(int(view_traces), 2048))
        self._identity = None
        self._read_count = 0
        self._records = None
        self._definition = None
        self._last = None

    @property
    def is_available(self) -> bool:
        return self._path.is_dir()

    def _read_manifest(self):
        latest = max(self._path.glob("session.*.json"), default=None)
        if latest is None:
            raise FileNotFoundError("实时会话进度尚未发布")
        with latest.open("r", encoding="utf-8") as stream:
            body = stream.read(8193)
        if len(body) > 8192:
            raise ValueError("实时会话描述超过大小限制")
        manifest = json.loads(body)
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
            raise ValueError("未知的采集会话协议")
        session = manifest.get("session_id")
        count = manifest.get("committed_traces")
        samples = manifest.get("sample_count")
        width = manifest.get("segment_traces")
        if not isinstance(session, str) or not session or self._identity not in (None, session):
            raise ValueError("采集会话已变更")
        if type(count) is not int or count < self._read_count or count > 10_000_000:
            raise ValueError("实时采集道数无效")
        if type(samples) is not int or not 0 <= samples <= 100_001 or (count and samples == 0):
            raise ValueError("实时采集采样点数无效")
        if type(width) is not int or width < 0 or (count and not 1 <= width <= 2_097_152):
            raise ValueError("实时采集分段长度无效")
        if manifest.get("state") not in ("recording", "finished", "failed"):
            raise ValueError("实时采集状态无效")
        window = manifest.get("time_window_ns")
        endpoint = manifest.get("time_axis_endpoint")
        if type(window) not in (int, float) or not 0 <= window < math.inf or type(endpoint) is not bool:
            raise ValueError("实时采集时窗无效")
        if manifest.get("store_component") not in ("real", "mag", "fdata"):
            raise ValueError("实时采集分量无效")
        if type(manifest.get("simulation", False)) is not bool:
            raise ValueError("实时采集的模拟来源标记无效")
        self._identity = session
        return manifest

    def _read_records(self, samples: int, count: int, limit: int, width: int) -> np.ndarray:
        dtype = np.dtype([("trace_id", "<u8"), *((name, "<f8") for name in _FIELDS),
                          ("samples", "<f4", (samples,)), ("crc", "<u4")])
        start = max(self._read_count, count - limit)
        if count == self._read_count and self._records is not None:
            return self._records
        blocks = []
        cursor = start
        while cursor < count:
            segment, row = divmod(cursor, width)
            take = min(count - cursor, width - row)
            with (self._path / f"traces.{segment}.bin").open("rb") as stream:
                stream.seek(row * dtype.itemsize)
                data = stream.read(take * dtype.itemsize)
            if len(data) != take * dtype.itemsize:
                raise ValueError("实时流比声明的提交水位短")
            blocks.append(data)
            cursor += take
        data = b"".join(blocks)
        view = memoryview(data)
        for offset in range(0, len(data), dtype.itemsize):
            crc_at = offset + dtype.itemsize - _CRC.size
            if zlib.crc32(view[offset:crc_at]) != _CRC.unpack_from(view, crc_at)[0]:
                raise ValueError("实时采集道校验失败")
        records = np.frombuffer(data, dtype=dtype)
        if not np.isfinite(records["samples"]).all():
            raise ValueError("实时采集道包含无效波形")
        if self._records is not None and start == self._read_count and count - start < limit:
            records = np.concatenate((self._records, records))[-limit:]
        self._records = records
        self._read_count = count
        return records

    def read(self) -> LiveCaptureSnapshot:
        manifest = self._read_manifest()
        count = manifest["committed_traces"]
        samples = manifest["sample_count"]
        state = manifest["state"]
        message = str(manifest.get("message", ""))[:500]
        window = float(manifest["time_window_ns"])
        endpoint = manifest["time_axis_endpoint"]
        width = manifest["segment_traces"]
        simulation = manifest.get("simulation", False)
        descriptor = (samples, window, endpoint, manifest["store_component"], width, simulation)
        if self._definition is not None and self._definition != descriptor:
            raise ValueError("实时会话中的采样轴发生变化")
        if count:
            self._definition = descriptor
        previous = self._last
        if previous and (previous.total_traces, previous.state, previous.message) == (count, state, message):
            return previous

        step = window / max(samples - int(endpoint), 1) if window > 0 else 0.0
        matrix = np.empty((samples, 0), dtype=np.float32)
        metadata = {}
        if count:
            limit = max(1, min(self._view_traces, 2_097_152 // samples, width))
            records = self._read_records(samples, count, limit, width)
            matrix = np.ascontiguousarray(records["samples"].T)
            metadata = {name: records[name].copy() for name in ("trace_id", *_FIELDS)}
            metadata["trace_timestamp_s"] = metadata["timestamp_ms"] / 1000.0
        matrix.setflags(write=False)

        sample_axis = np.arange(samples, dtype=np.float64) * step if step else None
        if sample_axis is not None:
            sample_axis.setflags(write=False)
        header = {
            "a_scan_length": samples, "num_traces": matrix.shape[1],
            "time_axis_status": "known" if step else "unknown",
            "total_time_ns": window, "time_step_s": step * 1e-9,
            "time_axis_endpoint": endpoint, "time_axis_ns": sample_axis,
            "distance_axis_status": "unknown",
            "store_component": manifest["store_component"],
        }
        self._last = LiveCaptureSnapshot(
            manifest["session_id"], state, message, simulation, count,
            count - matrix.shape[1] + 1, matrix, sample_axis, header, metadata,
        )
        return self._last
