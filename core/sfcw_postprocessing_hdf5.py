"""Reader for UAV-SFCW postprocessing HDF5 B-scans."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

FORMAT_NAME = "uav-sfcw-postprocessing-hdf5"
SOURCE_KIND = "UAV-SFCW 仿真后处理实部 B-scan"
_REPRESENTATION_PREFIX = "uav_sfcw_direct_"

CancelCheck = Callable[[], bool] | None
ProgressCallback = Callable[[str, int, int], None] | None


def _decoded(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _root_attributes(handle: h5py.File) -> dict[str, Any]:
    """Keep small, JSON-safe provenance attributes with the imported line."""
    result: dict[str, Any] = {}
    for key, raw in handle.attrs.items():
        value = np.asarray(raw)
        if value.ndim == 0:
            item = _decoded(value.item())
            if isinstance(item, (str, bool, int)):
                result[str(key)] = item[:1024] if isinstance(item, str) else item
            elif isinstance(item, float) and np.isfinite(item):
                result[str(key)] = item
        elif value.size <= 64:
            items = [_decoded(item) for item in value.reshape(-1)]
            if all(isinstance(item, (str, bool, int)) or
                   isinstance(item, float) and np.isfinite(item) for item in items):
                result[str(key)] = items
    return result


def inspect_sfcw_postprocessing_hdf5(handle: h5py.File) -> dict[str, Any] | None:
    """Recognize this SFCW postprocessing schema and validate its physical axes."""
    representation = _decoded(handle.attrs.get("representation", ""))
    if not isinstance(representation, str) or not representation.startswith(_REPRESENTATION_PREFIX):
        return None

    required = ("real_bandpass", "delay_s", "midpoint_x_m")
    datasets: dict[str, h5py.Dataset] = {}
    for name in required:
        link = handle.get(name, getlink=True)
        if not isinstance(link, h5py.HardLink):
            raise ValueError(f"SFCW 后处理文件缺少安全的数据集：/{name}")
        dataset = handle[name]
        if (not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external
                or dataset.size == 0):
            raise ValueError(f"SFCW 后处理数据集无效：/{name}")
        datasets[name] = dataset

    matrix = datasets["real_bandpass"]
    delay = datasets["delay_s"]
    midpoint = datasets["midpoint_x_m"]
    if matrix.ndim != 2 or matrix.dtype.kind != "f":
        raise ValueError("SFCW real_bandpass 必须是二维实数矩阵。")
    if delay.ndim != 1 or delay.dtype.kind not in "fiu":
        raise ValueError("SFCW delay_s 必须是一维数值时间轴。")
    if midpoint.ndim != 1 or midpoint.dtype.kind not in "fiu":
        raise ValueError("SFCW midpoint_x_m 必须是一维数值测线坐标。")
    if matrix.shape != (delay.shape[0], midpoint.shape[0]):
        raise ValueError(
            "SFCW 矩阵与物理轴长度不一致："
            f"real_bandpass={matrix.shape}, delay_s={delay.shape}, midpoint_x_m={midpoint.shape}"
        )
    if delay.shape[0] < 2:
        raise ValueError("SFCW 时间轴至少需要两个采样点。")

    delay_s = np.asarray(delay[()], dtype=np.float64)
    midpoint_x_m = np.asarray(midpoint[()], dtype=np.float64)
    if not np.all(np.isfinite(delay_s)) or not np.all(np.diff(delay_s) > 0):
        raise ValueError("SFCW delay_s 必须为有限且严格递增的秒单位时间轴。")
    if not np.all(np.isfinite(midpoint_x_m)):
        raise ValueError("SFCW midpoint_x_m 含非有限坐标。")

    distance_axis_m = np.concatenate((
        np.zeros(1, dtype=np.float64),
        np.cumsum(np.abs(np.diff(midpoint_x_m)), dtype=np.float64),
    ))
    time_axis_ns = delay_s * 1e9
    return {
        "format_name": FORMAT_NAME,
        "source_kind": SOURCE_KIND,
        "representation": representation,
        "matrix_dataset": "real_bandpass",
        "sample_count": int(matrix.shape[0]),
        "trace_count": int(matrix.shape[1]),
        "data_dtype": str(matrix.dtype),
        "unit": str(_decoded(handle.attrs.get("unit", ""))),
        "signed_scale": str(_decoded(handle.attrs.get("signed_scale", ""))),
        "state": str(_decoded(handle.attrs.get("state", ""))),
        "distance_axis_m": distance_axis_m.astype(np.float32),
        "time_axis_ns": time_axis_ns.astype(np.float32),
        "midpoint_x_m": midpoint_x_m.astype(np.float32),
        "time_axis_start_ns": float(time_axis_ns[0]),
        "time_window_ns": float(time_axis_ns[-1] - time_axis_ns[0]),
        "root_attributes": _root_attributes(handle),
    }


def load_sfcw_postprocessing_hdf5(
    handle: h5py.File,
    info: dict[str, Any],
    *,
    source: str | Path,
    line_id: str,
    dielectric_constant: float,
    output_npy: str | Path | None = None,
    length_m: float | None = None,
    cancel_requested: CancelCheck = None,
    progress_callback: ProgressCallback = None,
):
    """Load the signed real B-scan, retaining its sample and trace axes."""
    from core.chunked_gpr_io import _copy_array_rows_to_npy, check_cancel
    from core.gpr_data_model import GPRDataSet, time_to_depth_axis

    check_cancel(cancel_requested)
    dataset = handle[info["matrix_dataset"]]
    if output_npy is None:
        matrix = np.asarray(dataset[()], dtype=np.float32)
    else:
        matrix = _copy_array_rows_to_npy(
            dataset, output_npy, cancel_requested=cancel_requested,
            progress_callback=progress_callback, stage="copy_sfcw_bscan",
        )

    distance_axis_m = np.asarray(info["distance_axis_m"], dtype=np.float32)
    time_axis_ns = np.asarray(info["time_axis_ns"], dtype=np.float32)
    time_window_ns = float(info["time_window_ns"])
    metadata: dict[str, Any] = {
        "source_name": Path(source).name,
        "source_kind": SOURCE_KIND,
        "sfcw_representation": info["representation"],
        "sfcw_matrix_dataset": info["matrix_dataset"],
        "data_unit": info["unit"],
        "signed_scale": info["signed_scale"],
        "simulation_state": info["state"],
        "physical_axes_source": "HDF5 delay_s and midpoint_x_m",
        "distance_axis_status": "sfcw_midpoint_coordinates",
        "time_axis_status": "known",
        "time_axis_endpoint": True,
        "time_axis_start_ns": float(info["time_axis_start_ns"]),
        "midpoint_x_m": info["midpoint_x_m"].tolist(),
        "hdf5_root_attributes": info["root_attributes"],
    }
    if output_npy is not None:
        metadata["staging_matrix_path"] = str(output_npy)
    if length_m is not None and np.isfinite(length_m) and length_m > 0:
        native_length = float(distance_axis_m[-1]) if distance_axis_m.size else 0.0
        if not np.isclose(float(length_m), native_length, rtol=1e-5, atol=1e-5):
            metadata["ignored_length_override_m"] = float(length_m)

    differences_s = np.diff(np.asarray(info["time_axis_ns"], dtype=np.float64)) * 1e-9
    if differences_s.size and np.allclose(differences_s, differences_s[0], rtol=1e-6, atol=1e-15):
        metadata["time_step_s"] = float(differences_s[0])

    try:
        result = GPRDataSet.from_matrix(
            line_id, matrix, length_m=float(distance_axis_m[-1]) if distance_axis_m.size else 0.0,
            time_window_ns=time_window_ns, dielectric_constant=dielectric_constant,
            source_path=str(source), format_name=FORMAT_NAME, metadata=metadata,
        )
        result.distance_axis_m = distance_axis_m
        result.time_axis_ns = time_axis_ns
        result.depth_axis_m = time_to_depth_axis(time_axis_ns, dielectric_constant)
        result.time_window_ns = time_window_ns
        return result
    except Exception:
        if isinstance(matrix, np.memmap):
            matrix._mmap.close()
        if output_npy is not None:
            Path(output_npy).unlink(missing_ok=True)
        raise


__all__ = [
    "FORMAT_NAME", "SOURCE_KIND", "inspect_sfcw_postprocessing_hdf5",
    "load_sfcw_postprocessing_hdf5",
]
