"""MyGPR adapter for the opt-in frozen V2 background processing step."""

from hashlib import sha256
from os import environ
from pathlib import Path
from threading import Lock

import numpy as np

from mygpr.application.jobs.context import ExecutionContext
from mygpr.domain.processing.models import ResourceEstimate

METHOD_ID = "frozen_v2_background"
CHECKPOINT_NAME = "MODEL_all38_frozen.pt"
_baseline_guard = Lock()
_baseline_cache = None


def _uniform_axis(values, size, name):
    source = np.asarray(values)
    axis = np.asarray(source, dtype=np.float64)
    if axis.shape != (size,) or not np.isfinite(axis).all() or size < 2:
        raise ValueError(f"冻结 V2 需要完整有效的{name}")
    if np.any(np.diff(axis) <= 0):
        raise ValueError(f"冻结 V2 需要严格递增的{name}")
    linear_axis = np.linspace(axis[0], axis[-1], size)
    step = (axis[-1] - axis[0]) / (size - 1)
    if source.dtype == np.float32:
        # The project stores physical axes as float32. Allow its quantization only.
        allowance = 2 * float(np.spacing(np.float32(np.abs(axis).max())))
        if np.max(np.abs(axis - linear_axis)) <= max(allowance, step * 1e-7):
            return linear_axis
    if not np.allclose(np.diff(axis), step, rtol=1e-7, atol=step * 1e-9):
        raise ValueError(f"冻结 V2 需要等间距{name}，请核对采集坐标和重采样")
    return axis


def _inputs(data, header, traces):
    a = np.asarray(data)
    if a.ndim != 2 or min(a.shape) < 2 or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("冻结 V2 需要有限实数的二维 B-scan")
    if header.get("is_depth") or header.get("is_elevation") or header.get("time_axis_status") == "unknown":
        raise ValueError("冻结 V2 需要有效的原始时间轴")
    if header.get("distance_axis_status") == "unknown":
        raise ValueError("冻结 V2 需要真实沿线距离，请先补录测线长度或同步轨迹")
    source_meta = header.get("metadata") or {}
    acquisition = source_meta.get("acquisition") or {}
    component = (
        header.get("store_component") or source_meta.get("store_component") or acquisition.get("store_component")
    )
    is_signed = str(component).lower() in {"real", "signed"}
    if str(component).lower() in {"mag", "magnitude", "envelope", "fdata"} or (
        not is_signed and not np.any(a < 0) and np.any(a > 0)
    ):
        raise ValueError("冻结 V2 需要带正负极性的线性时域波形，请导入 real 分量")
    time_ns = _uniform_axis(header.get("time_axis_ns"), a.shape[0], "时间轴")
    distances = traces.get("trace_distance_m", header.get("distance_axis_m"))
    distance_m = _uniform_axis(distances, a.shape[1], "沿线距离")
    return np.asarray(a, dtype=np.float64), time_ns * 1e-9, distance_m


def _checkpoint_path():
    configured = environ.get("MYGPR_FROZEN_V2_CHECKPOINT")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).with_name("frozen_v2") / CHECKPOINT_NAME


def estimate_frozen_v2(shape, dtype, params, header):
    del dtype, params
    nt, nx = shape
    span_ns = float(header.get("time_window_ns") or header.get("total_time_ns") or 0.0)
    span_m = float(header.get("length_m") or header.get("track_length_m") or 0.0)
    obs_t = max(nt, int(max(0, span_ns) / 0.5) + 2)
    obs_x = max(nx, int(max(0, span_m) / 0.04) + 2)
    obs_cells = obs_t * obs_x
    # Features, query scores and native operators have separate peak phases.
    # The encoded tensor is file-backed for large observations.
    native_bytes = 352 * nt * nx
    observation_bytes = max(28 * obs_cells + 8 * obs_t * nx, 192 * 2**20)
    if obs_cells <= 1_000_000:
        observation_bytes += 64 * obs_cells
    return ResourceEstimate(
        memory_bytes=160 * 2**20 + max(native_bytes, observation_bytes),
        temporary_disk_bytes=8 * nt * nx + (64 * obs_cells if obs_cells > 1_000_000 else 0),
        relative_cost="very_high",
        notes=("冻结 V2 在整线原生网格执行算子，在物理观察网格分块查询。",),
    )


def method_frozen_v2_background(data, params):
    from .frozen_v2.inference import CHECKPOINT_SHA256, checkpoint_bytes, run_frozen_v2

    header = params.get("_header_info") or {}
    traces = params.get("_trace_metadata") or {}
    context = params.get("_execution_context") or ExecutionContext.null()
    context.raise_if_cancelled()
    field, time_s, distance_m = _inputs(data, header, traces)
    profile = params.get("profile", "standard")
    if profile not in {"standard", "line9"}:
        raise ValueError(f"未知的冻结 V2 候选档：{profile}")
    blob = checkpoint_bytes(_checkpoint_path())

    def progress(percent, message):
        context.report_progress(percent, 100, message)

    if profile == "standard":
        result = run_standard_baseline(field, time_s, distance_m, blob, context.raise_if_cancelled, progress)
    else:
        result = run_frozen_v2(field, time_s, distance_m, blob, profile, context.raise_if_cancelled, progress)
    context.raise_if_cancelled()
    return result.waveform, result_metadata(result, profile, CHECKPOINT_SHA256)


def run_standard_baseline(field, time_s, distance_m, blob, check_cancel, progress):
    """Share the exact same baseline when comparing models in one session."""
    from .frozen_v2.inference import run_frozen_v2

    global _baseline_cache
    check_cancel()
    key = (
        field.shape,
        *(sha256(np.ascontiguousarray(a)).digest() for a in (field, time_s, distance_m)),
        sha256(blob).digest(),
    )
    with _baseline_guard:
        cached = _baseline_cache
    if cached is not None and cached[0] == key:
        progress(97, "复用本次会话中同一测线的冻结 V2 基线")
        return cached[1]
    result = run_frozen_v2(field, time_s, distance_m, blob, "standard", check_cancel, progress)
    check_cancel()
    result.waveform.setflags(write=False)
    result.choices.setflags(write=False)
    with _baseline_guard:
        _baseline_cache = (key, result)
    return result


def result_metadata(result, profile, checkpoint_sha):
    ids, counts = np.unique(result.choices, return_counts=True)
    return {
        "profile": profile,
        "model_sha256": checkpoint_sha,
        "configuration_menu": list(result.actions),
        "configuration_counts": {result.actions[i]: int(count) for i, count in zip(ids, counts)},
        "configuration_map_sha256": sha256(result.choices.astype("<i2", copy=False).tobytes()).hexdigest(),
        "configuration_map": result.choices,
        "uncertified_actions": list(result.rejected_actions),
        "native_action_rejections": dict(result.rejection_reasons),
        "observation_shape": list(result.observation_shape),
        "field_fidelity_status": "unverified",
    }
