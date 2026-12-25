"""Project job adapters for the field-trial automatic background selectors."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from mygpr.application.jobs.context import ExecutionContext
from mygpr.domain.processing.automatic_background import BACKGROUND_MODES, DEFAULT_BACKGROUND_MODE

from .frozen_v2_method import _checkpoint_path, _inputs, estimate_frozen_v2, result_metadata, run_standard_baseline

MODEL_HOME = Path(__file__).with_name("field_models")
ASSETS = {
    "dual_protection": ("dual.npz", "abe3f5c7e9073ab529c2f493ae151dbe091f89d4a49de1ab8c9f139a302b44c5"),
    "period_finetuned": ("cycle.pt", "a4dc574df5b1954325f7681deb900f6d50051e324909a2e2d5d9f89b51819322"),
    "weak_trace": ("weak.pt", "39091e0a470d3c09abfeae677aa378b1d949b8b7c28fef6588993d3b47941d8b"),
    "time_band_auto": ("band.npz", "1ff1d07ac77a29f3c904f74c95f460104c3feafee8d0d69e2192c1c2e0bd26d3"),
}


def _asset(mode):
    name, signature = ASSETS["time_band_auto" if mode == "time_band_forced" else mode]
    try:
        blob = (MODEL_HOME / name).read_bytes()
    except OSError as exc:
        raise ValueError(f"缺少{BACKGROUND_MODES[mode]}模型文件 {name}") from exc
    if sha256(blob).hexdigest() != signature:
        raise ValueError(f"{BACKGROUND_MODES[mode]}模型文件 {name} 校验失败")
    return blob, signature


def _agl(traces, count):
    for key in ("flight_height_m", "height_agl_m", "agl_m"):
        if key in traces:
            h = np.asarray(traces[key], dtype=float)
            if h.shape == (count,) and np.isfinite(h).all() and np.all(h > 0):
                return h
    raise ValueError("所选模式需要完整的逐道离地高（AGL）。请同步含离地高的轨迹后再试。")


def estimate_field_background(shape, dtype, params, header, *, mode):
    estimate = estimate_frozen_v2(shape, dtype, params, header)
    if mode != "time_band_forced":
        return estimate
    template_bytes = 192 * 2**20 + 160 * shape[0] * shape[1]
    return replace(estimate, memory_bytes=max(estimate.memory_bytes, template_bytes),
                   notes=("强制首选需逐道离地高和早时窗，用工程代理估计半空间模板。",))


def run_field_background(data, params, *, mode):
    from .frozen_v2.inference import CHECKPOINT_SHA256, checkpoint_bytes, run_frozen_v2

    context = params.get("_execution_context") or ExecutionContext.null()
    traces = params.get("_trace_metadata") or {}
    context.raise_if_cancelled()
    field, t, x = _inputs(data, params.get("_header_info") or {}, traces)
    blob, model_sha = _asset(mode)
    if mode in {"period_finetuned", "weak_trace"}:
        result = run_frozen_v2(field, t, x, blob, "field", context.raise_if_cancelled,
                               lambda pct, note: context.report_progress(pct, 100, note))
        return result.waveform, {
            **result_metadata(result, "field", model_sha), "requested_mode": mode, "effective_mode": mode,
        }

    height = _agl(traces, field.shape[1])
    baseline = checkpoint_bytes(_checkpoint_path())
    metadata = {"requested_mode": mode, "effective_mode": mode, "baseline_model_sha256": CHECKPOINT_SHA256}
    with np.load(BytesIO(blob), allow_pickle=False) as weights:
        if mode == "dual_protection":
            from .field_dual_protection import apply_dual, choose_dual

            context.report_progress(4, 100, "双保护网络正在选择早时算子")
            plan = choose_dual(field, t, x, height, weights, baseline, context.raise_if_cancelled)
        else:
            from .field_time_band import nominate_band

            context.report_progress(4, 100, "时间带网络正在比较 20 个候选")
            plan = nominate_band(field, t * 1e9, x, height, weights)
            metadata.update(plan)

    context.raise_if_cancelled()
    result = run_standard_baseline(field, t, x, baseline, context.raise_if_cancelled,
                                   lambda pct, note: context.report_progress(12 + 0.7 * pct, 100, note))
    if mode == "dual_protection":
        context.report_progress(85, 100, "正在重放双保护原生算子")
        result, scope = apply_dual(field, t, x, plan, result, context.raise_if_cancelled)
        metadata.update(scope)
    elif mode == "time_band_forced":
        from .field_time_band import apply_forced_band

        context.report_progress(85, 100, "正在拟合半空间代理并强制应用首选带")
        result, scope = apply_forced_band(field, t * 1e9, height, plan, result, context.raise_if_cancelled)
        metadata.update(scope)
    else:
        metadata.update(effective_mode=DEFAULT_BACKGROUND_MODE, applied_samples=0,
                        field_gate_status="uncalibrated",
                        fallback_reason="缺少实测激励、时零和地表到时校准",
                        output_model_sha256=CHECKPOINT_SHA256)
    context.raise_if_cancelled()
    return result.waveform, {**result_metadata(result, "standard", model_sha), **metadata}
