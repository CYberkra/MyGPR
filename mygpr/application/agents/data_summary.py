"""Bounded, deterministic statistics for the Agent privacy whitelist."""
from __future__ import annotations

from threading import Event
from typing import Any, TypedDict

import numpy as np

from mygpr.domain.agents.models import AgentDataSummary, AgentInputRef


MAX_ANALYSIS_SAMPLES = 1024
MAX_ANALYSIS_TRACES = 256
_LOW_ENERGY_RELATIVE_RMS = 0.05


def _cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Agent 数据分析已取消")


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def _has_finite_values(value: Any) -> bool:
    try:
        values = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(values.size and np.isfinite(values).any())


def _finite_series(metadata: dict[str, np.ndarray], names: tuple[str, ...]) -> bool:
    return any(name in metadata and _has_finite_values(metadata[name]) for name in names)


class _SignalMetrics(TypedDict):
    nan_ratio: float
    inf_ratio: float
    zero_trace_ratio: float
    low_energy_trace_ratio: float
    amplitude_abs_p01: float
    amplitude_abs_p50: float
    amplitude_abs_p95: float
    amplitude_abs_p99: float
    late_early_energy_ratio: float | None
    adjacent_trace_similarity: float | None
    background_strength_ratio: float | None


def _signal_metrics(matrix: np.ndarray) -> _SignalMetrics:
    """Calculate all matrix metrics from one already-bounded float64 window."""
    finite_mask = np.isfinite(matrix)
    if not finite_mask.any():
        raise ValueError("Agent 分析窗口没有任何有限数值")
    safe = np.where(finite_mask, matrix, 0.0)
    absolute = np.abs(safe[finite_mask])
    quantiles = np.percentile(absolute, (1, 50, 95, 99))
    trace_rms = np.sqrt(np.mean(np.square(safe), axis=0))
    positive = trace_rms[trace_rms > 0]
    reference = float(np.median(positive)) if positive.size else 0.0
    threshold = max(1e-12, reference * _LOW_ENERGY_RELATIVE_RMS)
    third = max(1, safe.shape[0] // 3)
    early = float(np.mean(np.square(safe[:third])))
    late = float(np.mean(np.square(safe[-third:])))
    centered = safe - np.mean(safe, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    valid_pairs = (norms[:-1] > 0) & (norms[1:] > 0)
    similarity = None
    if valid_pairs.any():
        dots = np.sum(centered[:, :-1] * centered[:, 1:], axis=0)
        values = dots[valid_pairs] / (norms[:-1][valid_pairs] * norms[1:][valid_pairs])
        similarity = float(np.clip(np.median(values), -1.0, 1.0))
    total_energy = float(np.sum(np.square(safe)))
    background = np.mean(safe, axis=1)
    background_ratio = None
    if total_energy > 0:
        background_ratio = float(np.clip(
            np.sum(np.square(background)) * safe.shape[1] / total_energy, 0.0, 1.0))
    return {
        "nan_ratio": float(np.isnan(matrix).mean()),
        "inf_ratio": float(np.isinf(matrix).mean()),
        "zero_trace_ratio": float(np.mean(trace_rms == 0.0)),
        "low_energy_trace_ratio": float(np.mean(trace_rms <= threshold)),
        "amplitude_abs_p01": float(quantiles[0]),
        "amplitude_abs_p50": float(quantiles[1]),
        "amplitude_abs_p95": float(quantiles[2]),
        "amplitude_abs_p99": float(quantiles[3]),
        "late_early_energy_ratio": late / early if early > 0 else None,
        "adjacent_trace_similarity": similarity,
        "background_strength_ratio": background_ratio,
    }


def _frequency_ratio(matrix: np.ndarray, *, time_axis_available: bool) -> float | None:
    if not time_axis_available or matrix.shape[0] < 8:
        return None
    safe = np.where(np.isfinite(matrix), matrix, 0.0)
    centered = safe - np.mean(safe, axis=0, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=0)
    power = np.square(np.abs(spectrum))[1:]
    total = float(np.sum(power))
    if total <= 0:
        return None
    low_bins = max(1, int(np.ceil(power.shape[0] * 0.1)))
    return float(np.clip(np.sum(power[:low_bins]) / total, 0.0, 1.0))


def summarize_agent_input(
    projects: Any,
    ref: AgentInputRef,
    *,
    cancel_event: Event | None = None,
) -> AgentDataSummary:
    """Read at most 1024×256 values, never the complete persisted matrix."""
    _cancelled(cancel_event)
    if ref.is_original:
        info = projects.get_dataset_info(ref.project_id, ref.line_id)
        reader = projects.read_window
        metadata_reader = projects.read_trace_metadata
        matrix, _sample_indices, _trace_indices = reader(
            ref.project_id, ref.line_id,
            max_samples=MAX_ANALYSIS_SAMPLES,
            max_traces=MAX_ANALYSIS_TRACES,
            normalize=False,
        )
    else:
        info = projects.get_artifact_dataset_info(ref.project_id, ref.line_id, ref.artifact_id)
        matrix, _sample_indices, _trace_indices = projects.read_artifact_window(
            ref.project_id, ref.line_id, ref.artifact_id,
            max_samples=MAX_ANALYSIS_SAMPLES,
            max_traces=MAX_ANALYSIS_TRACES,
            normalize=False,
        )
        metadata_reader = projects.read_artifact_trace_metadata
    _cancelled(cancel_event)
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Agent 分析窗口为空或不是二维雷达数据")
    metadata = dict(metadata_reader(
        *((ref.project_id, ref.line_id) if ref.is_original else
          (ref.project_id, ref.line_id, ref.artifact_id))
    ) or {})
    trajectory = all(_has_finite_values(metadata.get(name)) for name in ("longitude", "latitude"))
    trajectory = trajectory or all(_has_finite_values(metadata.get(name)) for name in ("x_m", "y_m"))
    elevation = _finite_series(
        metadata, ("height_agl_m", "elevation_m", "trace_elevation_m"))
    if ref.is_original and not elevation:
        values = projects.line_trace_elevation(ref.project_id, ref.line_id)
        elevation = values is not None and bool(np.isfinite(values).any())
    sample_count, trace_count = (int(value) for value in info.shape)
    time_window = _finite_number(info.time_window_ns)
    length = _finite_number(info.length_m)
    dt = time_window / (sample_count - 1) if time_window and sample_count > 1 else None
    spacing = length / (trace_count - 1) if length and trace_count > 1 else None
    dielectric = _finite_number(info.dielectric_constant)
    metrics = _signal_metrics(array)
    low_frequency_energy_ratio = _frequency_ratio(array, time_axis_available=dt is not None)
    warnings: list[str] = []
    if array.shape != (sample_count, trace_count):
        warnings.append("统计来自全网格均匀抽样，不代表未抽样位置的完整质量。")
    if metrics["nan_ratio"] or metrics["inf_ratio"]:
        warnings.append("抽样窗口含 NaN 或 Inf；统计时已排除非有限值。")
    if metrics["zero_trace_ratio"] or metrics["low_energy_trace_ratio"]:
        warnings.append("抽样窗口含零能量或低能量道；处理前应人工核对这些道。")
    if dt is None:
        warnings.append("缺少有效时间窗，不能可靠选择频率参数或计算低频能量比例。")
    if spacing is None:
        warnings.append("缺少有效测线长度，不能可靠确定道间距。")
    return AgentDataSummary(
        sample_count=sample_count,
        trace_count=trace_count,
        dtype=str(info.dtype),
        analyzed_samples=int(array.shape[0]),
        analyzed_traces=int(array.shape[1]),
        evaluated_values=int(array.size),
        time_window_ns=time_window,
        time_sampling_ns=dt,
        length_m=length,
        trace_interval_m=spacing,
        dielectric_constant=dielectric,
        trajectory_available=trajectory,
        elevation_available=elevation,
        local_warnings=tuple(warnings),
        low_frequency_energy_ratio=low_frequency_energy_ratio,
        **metrics,
    )


__all__ = ["MAX_ANALYSIS_SAMPLES", "MAX_ANALYSIS_TRACES", "summarize_agent_input"]
