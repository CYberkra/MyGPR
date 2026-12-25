#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone static topography / elevation correction for B-scan profiles."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _extract_finite_vector(
    trace_metadata: Mapping[str, Any],
    key: str,
    expected_len: int,
) -> np.ndarray | None:
    raw = trace_metadata.get(key)
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size != expected_len or not np.isfinite(arr).any():
        return None
    return arr


def _fill_isolated_nans(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if np.all(finite):
        return values
    if np.count_nonzero(finite) < max(2, int(np.ceil(values.size * 0.5))):
        raise ValueError("逐道高程有效值不足 50%，无法执行地形静校正。")
    idx = np.arange(values.size, dtype=np.float64)
    return np.interp(idx, idx[finite], values[finite])


def _resolve_ground_elevation(
    trace_metadata: Mapping[str, Any],
    num_traces: int,
) -> tuple[np.ndarray, str]:
    ground = _extract_finite_vector(trace_metadata, "ground_elevation_m", num_traces)
    if ground is not None:
        return _fill_isolated_nans(ground), "ground_elevation_m"

    for elev_key in ("elevation_m", "trace_elevation_m", "altitude_m", "local_z_m"):
        elev = _extract_finite_vector(trace_metadata, elev_key, num_traces)
        if elev is None:
            continue
        for agl_key in ("height_agl_m", "height_m"):
            agl = _extract_finite_vector(trace_metadata, agl_key, num_traces)
            if agl is not None:
                return _fill_isolated_nans(elev - agl), f"{elev_key}-{agl_key}"
        return _fill_isolated_nans(elev), elev_key

    raise ValueError(
        "地形静校正需要逐道高程元数据（ground_elevation_m 或 elevation_m），"
        "请先导入轨迹/传感器同步数据。"
    )


def _resolve_vertical_step_m(
    header: Mapping[str, Any],
    sample_count: int,
    *,
    velocity: float,
    dt_ns: float,
    dz: float,
) -> tuple[float, str]:
    if dz > 0.0:
        return float(dz), "param_dz"

    if bool(header.get("is_depth")) or bool(header.get("is_elevation")):
        step = header.get("depth_step_m")
        if step is not None and np.isfinite(float(step)) and float(step) > 0.0:
            return float(step), "header_depth_step_m"
        for axis_key in ("depth_axis_m", "elevation_axis_m"):
            axis = header.get(axis_key)
            if axis is not None:
                arr = np.asarray(axis, dtype=np.float64).reshape(-1)
                if arr.size >= 2 and np.all(np.isfinite(arr)):
                    diffs = np.abs(np.diff(arr))
                    diffs = diffs[diffs > 0]
                    if diffs.size:
                        return float(np.median(diffs)), f"header_{axis_key}"

    resolved_dt_ns = float(dt_ns) if dt_ns > 0.0 else 0.0
    if resolved_dt_ns <= 0.0:
        axis = header.get("time_axis_ns")
        if axis is not None:
            arr = np.asarray(axis, dtype=np.float64).reshape(-1)
            if arr.size >= 2 and np.all(np.isfinite(arr)):
                diffs = np.diff(arr)
                diffs = diffs[diffs > 0]
                if diffs.size:
                    resolved_dt_ns = float(np.median(diffs))
    if resolved_dt_ns <= 0.0:
        step_s = header.get("time_step_s")
        if step_s is not None and np.isfinite(float(step_s)) and float(step_s) > 0.0:
            resolved_dt_ns = float(step_s) * 1e9
    if resolved_dt_ns <= 0.0:
        tw = header.get("total_time_ns") or header.get("time_window_ns")
        if tw is not None and np.isfinite(float(tw)) and float(tw) > 0.0 and sample_count > 1:
            resolved_dt_ns = float(tw) / float(sample_count - 1)

    if resolved_dt_ns <= 0.0:
        raise ValueError(
            "地形静校正无法确定纵向采样步长：输入缺少有效时间轴或深度步长，"
            "请先标定时间窗或显式填写 dz（m）。"
        )
    return float(resolved_dt_ns * velocity / 2.0), "time_velocity"


def method_topography_correction(
    data: np.ndarray,
    velocity: float = 0.10,
    dz: float = 0.0,
    fill_mode: str = "zero",
    **kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply static vertical elevation shift per trace to a 2D B-scan."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) <= 0:
        raise ValueError(f"地形静校正输入必须为非空二维矩阵，当前 shape={arr.shape}")

    vel = float(velocity)
    if not np.isfinite(vel) or vel <= 0.0:
        raise ValueError("传播速度 velocity 必须为有限正数（m/ns）。")
    dz_param = float(dz)
    if not np.isfinite(dz_param) or dz_param < 0.0:
        raise ValueError("纵向步长 dz 必须为非负有限数（0 表示自动推导）。")

    mode = str(fill_mode or "zero").strip().lower()
    if mode not in {"zero", "nan"}:
        raise ValueError("fill_mode 仅支持 'zero' 或 'nan'。")

    header = kwargs.get("_header_info", kwargs.get("header_info", {})) or {}
    trace_metadata = kwargs.get("_trace_metadata", kwargs.get("trace_metadata", {})) or {}
    dt_ns = float(kwargs.get("dt_ns", 0.0) or 0.0)

    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    topo, elev_source = _resolve_ground_elevation(trace_metadata, cols)
    dz_m, dz_source = _resolve_vertical_step_m(
        header,
        rows,
        velocity=vel,
        dt_ns=dt_ns,
        dz=dz_param,
    )

    max_elev = float(np.max(topo))
    min_elev = float(np.min(topo))
    shifts = np.round((max_elev - topo) / max(dz_m, 1e-12)).astype(np.int64)
    shifts = np.maximum(shifts, 0)
    pad_rows = int(np.max(shifts)) if shifts.size else 0
    out_rows = rows + pad_rows

    fill_value = np.nan if mode == "nan" else 0.0
    corrected = np.full((out_rows, cols), fill_value, dtype=np.float32)
    for col_idx in range(cols):
        start = int(shifts[col_idx])
        corrected[start : start + rows, col_idx] = arr[:, col_idx]

    elevation_axis_m = max_elev - np.arange(out_rows, dtype=np.float64) * dz_m
    depth_axis_m = np.arange(out_rows, dtype=np.float64) * dz_m
    depth_max_m = float(depth_axis_m[-1]) if out_rows > 0 else 0.0

    metadata: dict[str, Any] = {
        "is_elevation": True,
        "is_depth": False,
        "elevation_source": elev_source,
        "dz_source": dz_source,
        "depth_step_m": float(dz_m),
        "velocity_m_per_ns": vel,
        "elevation_top_m": max_elev,
        "elevation_min_ground_m": min_elev,
        "elevation_relief_m": float(max_elev - min_elev),
        "topography_pad_rows": pad_rows,
        "fill_mode": mode,
        "header_info_updates": {
            "a_scan_length": out_rows,
            "num_traces": cols,
            "is_depth": False,
            "is_elevation": True,
            "depth_step_m": float(dz_m),
            "depth_max_m": depth_max_m,
            "elevation_axis_m": elevation_axis_m,
            "depth_axis_m": depth_axis_m,
            "total_time_ns": 0.0,
        },
    }
    return corrected, metadata


__all__ = ["method_topography_correction"]
