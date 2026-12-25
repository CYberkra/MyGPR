#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DesktopBackendFacade — ui/ 唯一允许接触的 core/ 与跨层导入通道。

所有 ``ui/`` 模块必须通过本文件获取核心数据模型、GUI 渲染辅助、
方法注册表元数据、文件格式过滤器及 job 状态类型；禁止在 ui/ 内直接
``import core.*`` 或 ``import mygpr.domain.*`` / ``import mygpr.application.*``。

本文件是 **deepened** facade：对外只暴露 UI-facing DTO 和 wrapped functions，
raw core / domain 类型只在内部翻译后通过 DTO 返回。
"""
from __future__ import annotations
from mygpr.domain.markers.geographic import geographic_rows as geographic_rows

import logging
from typing import Any, Mapping

from ui.desktop_backend_dtos import (
    UiAgentArtifactOption,
    UiAgentDataSummary,
    UiAgentLineOption,
    UiAgentPlan,
    UiAgentPlanStep,
    UiAgentProjectOption,
    UiJobSnapshot,
    UiMethodEntry,
    UiPipelineDefinition,
    UiPipelineStep,
)
from mygpr.application.jobs.models import JobEventType, JobResultSummary  # noqa: E402 — re-exported for ui/controllers
from mygpr.application.jobs.context import ExecutionContext
from mygpr.application.jobs.cancellation import CancellationTokenSource
from mygpr.domain.project.names import display_name as validate_display_name

# ---------------------------------------------------------------------------
# Backend imports (the only place in ui/ that touches core/mygpr directly)
# ---------------------------------------------------------------------------
from core.gpr_data_model import GPRDataSet, time_to_depth_axis
from core.gui_rendering import align_trace_vector, bundle_from_dataset, compute_levels
from core.gpr_format_registry import supported_file_dialog_filter
from core.app_paths import get_tile_cache_dir
from core.method_registry_metadata import (
    METHOD_CATEGORY_LABELS,
    METHOD_METADATA,
    METHOD_TAGS,
    PREFERRED_METHOD_ORDER,
)
from mygpr.domain.acquisition.models import SensorSyncSettings
from mygpr.domain.interpretation.models import BoreholeRecord, InterpretationZone
from mygpr.domain.processing.models import PipelineDefinition, PipelineStep
from mygpr.domain.processing.automatic_background import (
    BACKGROUND_HINTS as BACKGROUND_HINTS,
    BACKGROUND_MODES as BACKGROUND_MODES,
    DEFAULT_BACKGROUND_MODE as DEFAULT_BACKGROUND_MODE,
)
from mygpr.domain.markers.models import (
    EventInterval as EventInterval, MarkerAnchor as MarkerAnchor,
    MarkerRecord as MarkerRecord, PURPOSES as PURPOSES,
)


def marker_rows_for_view(view):
    from mygpr.application.project.marker_service import project_rows
    return project_rows(view)


def export_marker_views(backend, views, path, format_name):
    return backend.projects.export_markers(views, path, format_name)


def attach_marker_view(backend, bundle, project_id, line_id, artifact_id=''):
    from dataclasses import replace
    # Some isolated previews have no project backend (e.g. standalone CSV tools).
    if not hasattr(backend, 'markers'):
        return bundle
    return replace(bundle, marker_view=backend.markers.view(project_id, line_id, artifact_id))

__all__ = [
    "GPRDataSet",
    "JobEventType",
    "JobResultSummary",
    "PipelineDefinition",
    "PipelineStep",
    "SensorSyncSettings",
    "time_to_depth_axis",
]

_LOGGER = logging.getLogger(__name__)


def windows_update_configuration(path):
    from mygpr.interfaces.updates import update_configuration
    return update_configuration(path)


def windows_update_client(path):
    from mygpr.interfaces.updates import update_client
    return update_client(path)


def kimi_code_subscription_status():
    """Return non-secret state from MyGPR's isolated subscription profile."""
    from mygpr.interfaces.agents import kimi_code_subscription_status as inspect
    return inspect()


def prepare_kimi_code_subscription_process():
    """Create the shared profile and restricted environment for login."""
    from mygpr.interfaces.agents import prepare_kimi_code_subscription_process as prepare
    return prepare()


def clear_kimi_code_subscription():
    """Delete only the MyGPR-owned OAuth token, matching official /logout."""
    from mygpr.interfaces.agents import clear_kimi_code_subscription as clear
    clear()


def agent_project_options(backend) -> tuple[UiAgentProjectOption, ...]:
    """Adapt open projects without exposing backend objects to Qt pages."""
    from mygpr.application.agents.service import AgentContextService

    contexts = AgentContextService(backend.projects).list_projects()
    return tuple(UiAgentProjectOption(
        project_id=context.project_id,
        name=context.project_name,
        lines=tuple(UiAgentLineOption(
            line_id=line_id,
            name=context.line_names.get(line_id, line_id),
            artifacts=tuple(UiAgentArtifactOption(
                artifact_id, context.artifact_names.get(artifact_id, artifact_id))
                for artifact_id in context.artifact_ids.get(line_id, ())),
        ) for line_id in context.line_ids),
    ) for context in contexts)


def generate_agent_plan(
    backend,
    project_id: str,
    line_id: str,
    artifact_id: str,
    requirement: str,
    *,
    cancel_event=None,
    progress_callback=None,
) -> UiAgentPlan:
    """Run one read-only planning request and return only UI-safe DTOs."""
    from mygpr.application.agents.service import AgentPlanService
    from mygpr.domain.agents.models import AgentInputRef
    from mygpr.interfaces.agents import create_kimi_plan_generator

    planner = create_kimi_plan_generator()
    plan = AgentPlanService(backend.projects, backend.processing, planner).generate(
        AgentInputRef(project_id, line_id, artifact_id),
        requirement,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    return UiAgentPlan(
        project_id=plan.input_ref.project_id,
        line_id=plan.input_ref.line_id,
        artifact_id=plan.input_ref.artifact_id,
        input_version=plan.input_version,
        input_digest=plan.input_digest,
        summary=plan.summary,
        steps=tuple(UiAgentPlanStep(step.method_id, dict(step.parameters), step.reason)
                    for step in plan.steps),
        warnings=plan.warnings,
        data_summary=UiAgentDataSummary(plan.data_summary.to_public_dict()),
        model=plan.model,
    )


# ---------------------------------------------------------------------------
# Public wrapped functions
# ---------------------------------------------------------------------------

def write_settings_json(path: str, settings: Mapping[str, Any]) -> None:
    """Persist UI preferences using the same durable atomic writer as projects."""
    import json
    from core.storage_primitives import atomic_write_text

    atomic_write_text(path, json.dumps(settings, ensure_ascii=False, indent=4, allow_nan=False))


def compute_display_envelope(matrix):
    """Analytic envelope of the current bounded preview, without altering source data."""
    from core.display_envelope import display_envelope
    return display_envelope(matrix)


def manual_gain_nodes(value=None):
    """Validated independent node dictionaries for the UI curve editor."""
    from mygpr.domain.processing.manual_gain import normalize_gain_nodes
    return normalize_gain_nodes(value)


def manual_gain_nodes_json(value=None) -> str:
    """Serialize only curve parameters into a reproducible processing draft."""
    from mygpr.domain.processing.manual_gain import encode_gain_nodes
    return encode_gain_nodes(value)


def prepare_manual_gain_preview(backend, project_id, line_id, artifact_id, prefix, context):
    from mygpr.application.processing.gain_preview import prepare_gain_preview
    return prepare_gain_preview(backend.projects, backend.processing, project_id, line_id,
                                artifact_id, prefix, context)


def evaluate_manual_gain_preview(matrix, nodes):
    from mygpr.domain.processing.manual_gain import apply_manual_gain_curve
    return apply_manual_gain_curve(matrix, nodes)[0]


def manual_gain_amplitude_factors(positions, nodes):
    """Evaluate the shared gain curve without allocating a processed matrix."""
    from mygpr.domain.processing.manual_gain import manual_gain_factors
    return manual_gain_factors(positions, nodes)[0]


def apply_display_agc(matrix, window: int, max_db: float):
    from mygpr.domain.processing.display_agc import apply_display_agc as calculate_agc
    return calculate_agc(matrix, window, max_db)


def manual_gain_preview_bundle(matrix, header):
    """Keep every row/trace; use only the stored, matching physical axes."""
    return _preview_with_physical_axes(matrix, header, full_resolution=True)


def _preview_with_physical_axes(matrix, header, *, full_resolution=False):
    import numpy as np
    from core.gui_rendering import make_preview_bundle
    def axis(key, count):
        value = header.get(key)
        array = np.asarray(value) if value is not None else None
        return array if array is not None and array.shape == (count,) else None
    ns, nt = matrix.shape
    depth, time = axis("depth_axis_m", ns), axis("time_axis_ns", ns)
    if header.get("is_elevation"):
        sample, label = axis("elevation_axis_m", ns), "海拔 (m)"
    elif header.get("is_depth"):
        sample, label = depth, "深度 (m)"
    elif header.get("time_axis_status") != "unknown" and time is not None:
        sample, label = time, "时间 (ns)"
    else:
        sample, label = None, "采样点"
    limits = {"max_samples": ns, "max_traces": nt} if full_resolution else {}
    return make_preview_bundle(matrix, trace_axis_m=axis("distance_axis_m", nt), sample_axis=sample,
                               sample_axis_label=label, depth_axis_m=depth, **limits)


def trace_quality_preview_mask(metadata, trace_count):
    """Return the QC/candidate/repaired overlay for the same original trace grid."""
    from core.quality_trace_locations import trace_quality_preview_mask as combine
    return combine(metadata, trace_count)


def trace_local_change_preview_mask(metadata, trace_count):
    from core.quality_trace_locations import trace_local_change_preview_mask as combine
    return combine(metadata, trace_count)


def compute_display_levels(
    matrix: Any,
    *,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> tuple[float, float]:
    """Compute nan/inf-safe percentile display levels for a matrix."""
    return compute_levels(matrix, p_low=p_low, p_high=p_high)


def resample_trace_vector(series: Any, trace_count: int) -> Any:
    """Resample a per-trace series onto the trace grid; ``None`` when unusable."""
    return align_trace_vector(series, trace_count)


def validate_bscan_display_shape(shape):
    """Refuse oversized display grids before allocation, without reducing quality."""
    from mygpr.interfaces.display_resources import validate_full_resolution_bscan

    validate_full_resolution_bscan(shape)


def read_full_resolution_bscan(shape, reader, *, cancel_requested=None):
    """Keep every value with bounded I/O and a file-backed display grid."""
    from core.full_resolution_preview import read_full_resolution_window

    validate_bscan_display_shape(shape)
    return read_full_resolution_window(shape, reader, cancel_requested=cancel_requested)


def build_preview_bundle(
    line_id: str,
    matrix: Any,
    *,
    distance_axis_m: Any = None,
    time_axis_ns: Any = None,
    title: str = "",
    p_low: float = 2.0,
    p_high: float = 98.0,
    time_window_ns: float = 250.0,
    trace_elevation_m: Any = None,
    depth_axis_m: Any = None,
) -> Any:
    """Build a :class:`PreviewBundle` from raw array data.

    Constructs a minimal ``GPRDataSet``-like object internally and forwards
    to ``core.gui_rendering.bundle_from_dataset``.  The UI never sees
    ``GPRDataSet``.  ``time_window_ns`` 必须为真实测线时窗（P1-5），否则
    预览纵轴物理刻度错误。``trace_elevation_m`` 为逐道地面高程（m），缺失
    时 bundle 不带高程、视图侧据此禁用海拔纵轴。

    ``depth_axis_m`` 为「地表以下深度（m）」，与 time_axis_ns 等长；海拔纵轴
    由「地面高程 − 深度」得到，因此需要显式给出（默认缺失时
    ``GPRDataSet`` 会用默认介电常数 9.0 兜底换算，与真实介电常数不符，
    故要求调用方用真实介电常数算好后传入）。
    """
    sample_count = int(getattr(matrix, "shape", (0,))[0])
    trace_count = int(getattr(matrix, "shape", (0, 1))[1])
    time_window_ns = float(time_window_ns or 250.0)
    dataset = GPRDataSet(
        line_id=line_id,
        matrix=matrix,
        distance_axis_m=distance_axis_m if distance_axis_m is not None else [],
        time_axis_ns=time_axis_ns if time_axis_ns is not None else [],
        depth_axis_m=[] if depth_axis_m is None else depth_axis_m,
        sample_count=sample_count,
        trace_count=trace_count,
        time_window_ns=time_window_ns,
    )
    return bundle_from_dataset(
        dataset,
        title=title,
        p_low=p_low,
        p_high=p_high,
        trace_elevation_m=trace_elevation_m,
        max_samples=sample_count,
        max_traces=trace_count,
    )


def file_dialog_filter() -> str:
    """Return the ``;;``-joined file filter string for GPR import dialogs."""
    return supported_file_dialog_filter()


def tile_cache_dir() -> str:
    """Return the shared user-writable basemap and terrain cache directory."""
    return get_tile_cache_dir()


# 常见参数名 → 中文标签（注册表未提供 label 时的显示回退）
_PARAM_LABELS = {
    "mode": "模式", "time_start_ns": "起始时间 (ns)", "time_end_ns": "结束时间 (ns)",
    "trace_start": "起始道号（从1开始）", "trace_end": "结束道号（0=末道）",
    "new_zero_time": "新零时刻 (ns)", "window": "窗口长度", "strength": "强度",
    "smoothing_samples": "平滑采样数", "min_gain": "最小增益", "max_gain": "最大增益",
    "floor_ratio": "基底比例", "scale": "缩放系数", "target": "目标值",
    "ntraces": "道数", "wavelet": "小波基", "levels": "分解层数",
    "threshold": "阈值", "threshold_strategy": "阈值策略", "rank_start": "起始秩",
    "rank_end": "终止秩", "normalize": "归一化", "log_compress": "对数压缩",
    "use_custom_ref": "自定义参考", "reference_trace_index": "参考道号 (0-based, -1=不使用)", "dt": "时间采样 (ns)", "v": "波速 (m/ns)",
    "dz": "深度步长 (m)", "gain_min": "增益下限", "gain_max": "增益上限",
    "empty_rms_threshold": "空道 RMS 阈值", "spike_zscore": "尖峰 Z 分数",
    "manual_trace_indices": "手动指定道号", "spacing_m": "道间距 (m)",
    "t0": "起始时刻 (ns)", "t1": "结束时刻 (ns)", "order": "阶数",
    "fmin": "下限频率 (MHz)", "fmax": "上限频率 (MHz)", "rank": "秩",
    "power": "幂次", "tmax": "最大时窗 (ns)", "factor": "系数",
    "alpha": "权重系数", "lambda_": "正则系数", "max_iter": "最大迭代次数",
    "tol": "收敛容差", "sigma": "标准差", "radius": "半径", "width": "宽度",
    "height": "高度", "depth": "深度", "velocity": "速度", "frequency": "频率",
    "amplitude": "幅度", "phase": "相位", "offset": "偏移量", "ratio": "比例",
    "method": "方法", "axis": "轴向", "dtype": "数据类型", "enabled": "启用",
    "start_trace": "起始道", "end_trace": "结束道", "start_sample": "起始采样点",
    "end_sample": "结束采样点", "traces": "道数", "samples": "采样数",
    "cutoff": "截止频率", "lowcut": "低通截止", "highcut": "高通截止",
    "filter_order": "滤波器阶数", "apply_agc": "应用 AGC", "agc_window": "AGC 窗口",
    "clip": "限幅", "eps": "最小除数", "start": "起始", "end": "结束",
    "step": "步长", "size": "尺寸", "length": "长度", "num": "数量",
}


def _extract_parameter_schema(raw: Mapping[str, Any]) -> tuple[dict, ...]:
    """从注册表原始描述提取参数 schema（统一为 list[dict]，每项必含 name）。

    兼容两种注册表形态：
    - ``parameter_schema`` 为 dict[name -> spec]（domain/infrastructure 侧）
    - ``params`` 为 list[spec]（core.methods_registry 侧，spec 自带 name）
    ``visible=False`` 仅保留给旧配置反序列化，不进入参数表单。

    此前只读 ``parameter_schema`` 键，而 core 注册表实际叫 ``params``，
    导致方法的参数 schema 传到 UI 全为空，参数表单无法构建、
    "应用到选中步骤" 永远禁用 —— 本函数即该缺陷的修复点。
    """
    items: list[dict] = []
    dict_schema = raw.get("parameter_schema")
    if isinstance(dict_schema, Mapping) and dict_schema:
        for key, item in dict_schema.items():
            entry = dict(item) if isinstance(item, Mapping) else {}
            entry.setdefault("name", str(key))
            items.append(entry)
    else:
        list_schema = raw.get("params")
        if isinstance(list_schema, (list, tuple)):
            for index, item in enumerate(list_schema):
                entry = dict(item) if isinstance(item, Mapping) else {}
                entry.setdefault("name", "param_%d" % index)
                items.append(entry)
    visible_items = [entry for entry in items if entry.get("visible", True)]
    for entry in visible_items:
        entry.setdefault("label", _PARAM_LABELS.get(
            str(entry.get("name", "")), str(entry.get("name", ""))))
    return tuple(visible_items)


_TIME_CUT_FIELDS = {
    "mode": {
        "choices": ("remove_below", "remove_above", "keep_range"),
        "choice_labels": {"remove_below": "裁掉结束时间后",
                          "remove_above": "裁掉起始时间前",
                          "keep_range": "保留时间范围"},
    },
    "time_start_ns": {"visible_when": {"mode": ("remove_above", "keep_range")}},
    "time_end_ns": {"tooltip": "填 0 时保留到剖面底部",
                    "visible_when": {"mode": ("remove_below", "keep_range")}},
}


def method_catalog() -> tuple[UiMethodEntry, ...]:
    """Return the processing method catalog as typed, immutable DTOs.

    Each entry is built by merging the raw registry descriptor with
    display metadata from ``core.method_registry_metadata``.

    注册表两级惰性构建（v0.9.38）：本模块被各页面顶层 import，而方法目录
    只需元数据（名称/参数 schema/分类等）——经 ``method_metadata_records``
    取元数据级记录，不触发算法实现与 scipy 导入；仅引擎执行路径按需构建
    完整 ``PROCESSING_METHODS``。
    """
    from core.methods_registry import method_metadata_records

    records = method_metadata_records()
    order = {method_id: index for index, method_id in enumerate(PREFERRED_METHOD_ORDER)}
    items: list[UiMethodEntry] = []
    for method_id, raw in records.items():
        meta = METHOD_METADATA.get(method_id, {})
        category = str(meta.get("category") or raw.get("category") or "experimental")
        tag = METHOD_TAGS.get(method_id)
        fields = _extract_parameter_schema(raw)
        if method_id == "time_cut":
            fields = tuple({**field, **_TIME_CUT_FIELDS.get(field["name"], {})} for field in fields)
        entry = UiMethodEntry(
            method_id=str(method_id),
            name=str(raw.get("name", method_id)),
            display_name=str(meta.get("display_name") or raw.get("name", method_id)),
            category=category,
            category_label=str(METHOD_CATEGORY_LABELS.get(category, category)),
            tags=(str(tag),) if tag else (),
            auto_tune_enabled=bool(raw.get("auto_tune_enabled", False)),
            parameter_schema=fields,
            description=str(raw.get("description") or ""),
        )
        items.append(entry)
    items.sort(key=lambda entry: (order.get(entry.method_id, len(order)), entry.method_id))
    return tuple(items)


def pipeline_from_dicts(
    steps: list[dict[str, Any]],
    name: str = "",
) -> UiPipelineDefinition:
    """Convert a page-provided list of step dicts into an immutable pipeline DTO."""
    ui_steps = tuple(
        UiPipelineStep(
            method_id=str(step.get("method_id", "")),
            params=dict(step.get("params") or {}),
            enabled=bool(step.get("enabled", True)),
            label=str(step.get("label", "") or step.get("method_id", "")),
        )
        for step in steps
    )
    return UiPipelineDefinition(steps=ui_steps, name=str(name or "Processing pipeline"))


def pipeline_to_raw(ui_pipeline: UiPipelineDefinition) -> PipelineDefinition:
    """Convert a UI pipeline DTO back to the domain ``PipelineDefinition`` the backend expects."""
    raw_steps = tuple(
        PipelineStep(
            method_id=step.method_id,
            params=dict(step.params),
            enabled=step.enabled,
            label=step.label,
        )
        for step in ui_pipeline.steps
    )
    return PipelineDefinition(steps=raw_steps, name=ui_pipeline.name)


def job_snapshot_from_raw(raw: Any) -> UiJobSnapshot:
    """Adapt a raw backend ``JobSnapshot`` into a UI-safe DTO."""
    return UiJobSnapshot.from_raw(raw)


# ---------------------------------------------------------------------------
# Re-exports required by ui/controllers/* (no raw core/mygpr types in __all__)
# ---------------------------------------------------------------------------

__all__ = [
    # wrapped functions
    "compute_display_levels",
    "build_preview_bundle",
    "read_full_resolution_bscan",
    "validate_bscan_display_shape",
    "resample_trace_vector",
    "file_dialog_filter",
    "tile_cache_dir",
    "method_catalog",
    "agent_project_options",
    "generate_agent_plan",
    "pipeline_from_dicts",
    "pipeline_to_raw",
    "job_snapshot_from_raw",
    # DTOs (for isinstance checks and signal payloads)
    "UiMethodEntry",
    "UiPipelineStep",
    "UiPipelineDefinition",
    "UiJobSnapshot",
    "UiAgentArtifactOption",
    "UiAgentLineOption",
    "UiAgentProjectOption",
    "UiAgentDataSummary",
    "UiAgentPlanStep",
    "UiAgentPlan",
    # re-exported enums / lightweight types
    "ExecutionContext",
    "CancellationTokenSource",
    "validate_display_name",
    "JobEventType",
    "JobResultSummary",
    "InterpretationZone",
    "BoreholeRecord",
]


def live_capture_reader(path):
    from core.live_acquisition import LiveCaptureReader

    return LiveCaptureReader(path)


def live_raw_preview(snapshot):
    from dataclasses import replace

    bundle = _preview_with_physical_axes(snapshot.matrix, snapshot.header)
    trace_ids = snapshot.trace_metadata["trace_id"][bundle.trace_indices]
    return replace(bundle, source_trace_ids=trace_ids)


def submit_live_processing(backend, snapshot, ui_pipeline):
    """Compute a single snapshot on the backend and retain only its preview."""

    from dataclasses import replace

    pipeline = pipeline_to_raw(ui_pipeline)

    def process(context):
        result = backend.processing.execute_pipeline(
            snapshot.matrix, pipeline, header_info=snapshot.header,
            trace_metadata=snapshot.trace_metadata, context=context,
        )
        bundle = _preview_with_physical_axes(result.data, result.header_info)
        trace_ids = result.trace_metadata.get("trace_id")
        if trace_ids is not None and trace_ids.shape == (bundle.trace_count,):
            bundle = replace(bundle, source_trace_ids=trace_ids[bundle.trace_indices])
        return bundle

    return backend.jobs.submit("实时处理", process)


def export_cscan_geotiff(payload, destination, *, epsg=None, nodata=-9999.0):
    """Export a C-Scan or depth-slice grid payload to a standard Float32 GeoTIFF."""
    from core.engineering_exports import export_grid_geotiff

    return export_grid_geotiff(
        payload["matrix"],
        x_origin_m=float(payload["x_origin_m"]),
        y_origin_m=float(payload["y_origin_m"]),
        cell_size_m=float(payload["cell_size_m"]),
        destination=destination,
        epsg=epsg,
        nodata=nodata,
    )


def export_spatial_dxf(destination, *, tracks=(), interfaces=(), markers=()):
    """Export spatial tracks, interfaces, and markers to AutoCAD DXF R12."""
    from core.engineering_exports import export_spatial_dxf as _export_dxf

    return _export_dxf(destination, tracks=tracks, interfaces=interfaces, markers=markers)


def export_spatial_kml(destination, *, tracks=(), interfaces=(), markers=(), epsg=None, document_name="MyGPR Spatial Export"):
    """Export spatial tracks, interfaces, and markers to OGC KML 2.2."""
    from core.engineering_exports import export_spatial_kml as _export_kml

    return _export_kml(
        destination,
        tracks=tracks,
        interfaces=interfaces,
        markers=markers,
        epsg=epsg,
        document_name=document_name,
    )
