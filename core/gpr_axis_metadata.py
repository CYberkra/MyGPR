"""Physical-axis provenance shared by profile readers and project stores."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from core.gpr_data_model import GPRDataSet


_AXIS_METADATA_KEYS = (
    "distance_axis_status", "time_axis_endpoint", "time_cut_offset_ns", "time_step_s",
    "source_trace_offset", "is_depth", "is_elevation", "depth_max_m", "depth_step_m",
    "time_axis_status", "elevation_axis_m", "marker_maps", "marker_source_id", "marker_mapping_kind",
)


def axis_metadata(header: dict[str, Any]) -> dict[str, Any]:
    """Fields promoted from nested metadata to the public dataset header."""
    return {key: header[key] for key in _AXIS_METADATA_KEYS if key in header}


def artifact_axis_metadata(output: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """An incomplete output header must not make uncalibrated axes exportable."""
    fields = axis_metadata(output or source)
    for key in ("distance_axis_status", "time_axis_status"):
        if source.get(key) == "unknown":
            fields.setdefault(key, "unknown")
    return fields


def uniform_axis_step(axis: np.ndarray) -> float:
    """Signed spacing, or zero if the axis cannot be described with one step."""
    if len(axis) < 2:
        return 0.0
    values = np.asarray(axis, dtype=np.float64)
    step = float(values[-1] - values[0]) / (len(values) - 1)
    if not np.isfinite(step) or step == 0:
        return 0.0
    # Compare positions instead of successive float32 differences, which
    # accumulate cancellation error on long lines and nonzero offsets.
    ideal = np.linspace(values[0], values[-1], len(values))
    precision = np.finfo(axis.dtype).eps if axis.dtype.kind == "f" else 0.0
    tol = precision * max(abs(values[0]), abs(values[-1])) * 2
    return step if np.all(np.abs(values - ideal) <= tol) else 0.0


def profile_header(dataset: GPRDataSet) -> dict[str, Any]:
    """Expose persisted axes and calibration consistently to auto_load_data."""
    header = dataset.to_metadata()
    timed = header.get("time_axis_status") != "unknown"
    measured = header.get("distance_axis_status") != "unknown"
    step = header.get("time_step_s")
    if dataset.format_name == "cdut-acquisition-hdf5":
        divisor = max(1, dataset.sample_count - int(header.get("time_axis_endpoint", False)))
        step = dataset.time_window_ns * 1e-9 / divisor
    elif step is None:
        step = uniform_axis_step(dataset.time_axis_ns) * 1e-9
    header.update(
        a_scan_length=dataset.sample_count, num_traces=dataset.trace_count,
        total_time_ns=dataset.time_window_ns if timed else 0.0,
        time_step_s=step if timed else 0.0,
        time_axis_ns=dataset.time_axis_ns,
        depth_axis_m=dataset.depth_axis_m,
        trace_interval_m=abs(uniform_axis_step(dataset.distance_axis_m)) if measured else 0.0,
        distance_axis_m=dataset.distance_axis_m if measured else None,
    )
    return header
