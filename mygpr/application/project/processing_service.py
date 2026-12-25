#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project-bound processing use cases."""
from __future__ import annotations

import uuid

from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from mygpr.application.jobs.context import ExecutionContext
from mygpr.application.processing.service import ProcessingService
from mygpr.application.project.service import (
    ProjectApplicationError,
    ProjectService,
)
from mygpr.domain.processing.automatic_background import BACKGROUND_MODES, DEFAULT_BACKGROUND_MODE
from mygpr.domain.processing.models import BlockPipelineSummary, PipelineDefinition, ResourceEstimate
from mygpr.domain.project.models import LineDatasetInfo, ProjectArtifact


class ProjectReadOnlyError(ProjectApplicationError):
    """只读会话上请求写入类操作（错误码 MYGPR_PROJECT_READ_ONLY）。"""

    error_code = "MYGPR_PROJECT_READ_ONLY"

# 输出 header 中需要持久化的轴标量（P1-1：形状变更方法如 time_cut/set_zero_time
# 会改变时间窗与零点，若不保存，二次处理/成像的物理轴会按原始时窗错误计算）
_OUTPUT_HEADER_KEYS = (
    "marker_source_id", "marker_mapping_kind", "marker_maps",
    "total_time_ns", "time_window_ns", "time_cut_offset_ns",
    "a_scan_length", "num_traces", "dielectric_constant", "axis_transform",
    "time_axis_endpoint", "time_step_s", "distance_axis_status",
    "track_length_m", "trace_interval_m", "source_trace_offset",
    "time_axis_ns", "depth_axis_m", "distance_axis_m",
    "is_depth", "is_elevation", "depth_max_m", "depth_step_m", "time_axis_status", "elevation_axis_m",
)


def _output_header_summary(header: dict[str, Any] | None) -> dict[str, Any]:
    """从处理结果 header 提取可 JSON 序列化的输出轴标量。"""
    header = dict(header or {})
    out: dict[str, Any] = {}
    for key in _OUTPUT_HEADER_KEYS:
        if key not in header:
            continue
        value = header[key]
        if isinstance(value, np.ndarray):
            if key in ("time_axis_ns", "depth_axis_m", "distance_axis_m", "elevation_axis_m") and value.ndim == 1:
                out[key] = value.tolist()
            continue
        if isinstance(value, np.generic):
            value = value.item()
        out[key] = value
    return out


@dataclass(slots=True)
class ProjectLineBlockSource:
    """Adapter exposing a persisted line through bounded row blocks."""

    projects: ProjectService
    project_id: str
    line_id: str
    info: LineDatasetInfo
    artifact_id: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return self.info.shape

    @property
    def dtype(self) -> str:
        return self.info.dtype

    def iter_blocks(self, *, block_rows: int) -> Iterator[tuple[int, int, Any]]:
        if self.artifact_id:
            return self.projects.iter_artifact_blocks(
                self.project_id, self.line_id, self.artifact_id, block_rows=block_rows
            )
        return self.projects.iter_dataset_blocks(
            self.project_id, self.line_id, block_rows=block_rows
        )


class ProjectProcessingService:
    """Run a processing pipeline against a persisted line and commit the result."""

    def __init__(self, projects: ProjectService, processing: ProcessingService) -> None:
        self._projects = projects
        self._processing = processing

    def estimate_pipeline(
        self,
        project_id: str,
        line_id: str,
        pipeline: PipelineDefinition,
        *,
        input_artifact_id: str = "",
        save_intermediates: bool = False,
    ) -> ResourceEstimate:
        info = (
            self._projects.get_artifact_dataset_info(project_id, line_id, input_artifact_id)
            if input_artifact_id else self._projects.get_dataset_info(project_id, line_id)
        )
        return self._processing.estimate_pipeline_shape(
            info.shape, info.dtype, pipeline,
            allow_chunking=not save_intermediates,
            header_info=self._header_from_info(info),
        )

    def execute_auto_background(
        self,
        project_id: str,
        line_id: str,
        *,
        execute: Callable[[np.ndarray, dict], tuple[np.ndarray, dict]],
        estimate: Callable[[tuple[int, int], str, dict, dict], ResourceEstimate],
        context: ExecutionContext,
        mode: str = DEFAULT_BACKGROUND_MODE,
    ) -> ProjectArtifact:
        """Run automatic selection directly on the original project line."""
        self._require_writable_project(project_id)
        label = BACKGROUND_MODES[mode]
        result_name = f"自动选参_{line_id}" if mode == DEFAULT_BACKGROUND_MODE else f"{label}_{line_id}"
        context.report_progress(0, 1, "自动选参资源预检")
        info = self._projects.get_dataset_info(project_id, line_id)
        resources = estimate(info.shape, info.dtype, {}, self._header_from_info(info))
        self._processing.validate_estimate(resources, context=context, operation=result_name)
        context.raise_if_cancelled()
        line = self._projects.read_dataset(project_id, line_id)
        self._init_marker_mapping(project_id, line_id, "", line.header_info, line.trace_metadata, line.data.shape[1])
        waveform, metadata = execute(line.data, {
            "_header_info": line.header_info,
            "_trace_metadata": line.trace_metadata,
            "_execution_context": context.child(0, 2),
        })
        context.raise_if_cancelled()
        run_id = uuid.uuid4().hex
        input_digest = source_sha256(info)
        effective_mode = metadata.get("effective_mode", mode)
        method_name = f"自动背景抑制（{label}）"
        method_id = f"{mode}_background"
        if effective_mode != mode:
            effective_label = BACKGROUND_MODES[effective_mode]
            result_name = f"{label}（回退 {effective_label}）_{line_id}"
            method_name = f"{method_name} → {effective_label}"
        artifact = self._projects.save_processing_artifact(
            project_id, line_id, waveform, name=result_name,
            method_id=method_id, method_name=method_name,
            params={
                "pipeline": [],
                "workflow": "automatic_background",
                "lineage": [{"method_id": method_id, "method_name": method_name,
                             "category": "background_suppression",
                             "implementation_version": "frozen-v2.1" if mode == DEFAULT_BACKGROUND_MODE else "field-trial.1",
                             "metadata": summarize_metadata(metadata)}],
                "output_header": _output_header_summary(line.header_info),
                "artifact_kind": "processing", "run_group_id": run_id, "run_step_index": 1,
                "lineage_version": 2, "execution_mode": "loaded",
                "run_input_artifact_id": "", "step_input_artifact_id": "",
                "result_label": result_name, "run_input_sha256": input_digest, "step_input_sha256": input_digest,
            },
            pipeline=[], branch_id=f"{line_id}:{run_id}", input_dataset={**line.header_info,
                "execution_mode": "loaded", "input_data_sha256": input_digest},
            context=context.child(1, 2), trace_metadata=line.trace_metadata,
            configuration_map=metadata["configuration_map"],
        )
        context.mark_committed()
        self._emit_artifact(artifact, context)
        return artifact

    def _require_writable_project(self, project_id: str) -> None:
        summary = self._projects.get_summary(project_id)
        if summary.read_only:
            raise ProjectReadOnlyError(
                f"项目以只读方式打开（可能存在残留锁或另一实例占用），"
                f"无法保存处理成果：{summary.root_path}。请关闭其他实例后重新打开项目。")

    def execute_pipeline(
        self,
        project_id: str,
        line_id: str,
        pipeline: PipelineDefinition,
        *,
        result_name: str = "",
        branch_id: str = "",
        input_artifact_id: str = "",
        save_intermediates: bool = True,
        context: ExecutionContext | None = None,
    ) -> ProjectArtifact:
        """跑链并提交最终成果。

        ``save_intermediates=True``（默认，需求 B7）时每步输出落盘为
        ``intermediate`` 成果并归入同一 run_group；此时分块流式执行不可用
        （中间矩阵必须物化），自动改走 loaded 路径——多 GB 数据请传 False。
        """
        execution_context = context or ExecutionContext.null()
        self._require_writable_project(project_id)
        use_block = (
            not save_intermediates
            and self._processing.supports_block_pipeline(pipeline)
        )
        run_group_id = uuid.uuid4().hex
        resolved_branch_id = branch_id or f"{line_id}:{run_group_id}"
        if use_block:
            artifact = self._execute_block_pipeline(
                project_id, line_id, pipeline, result_name, resolved_branch_id,
                input_artifact_id, run_group_id, execution_context,
            )
        else:
            artifact = self._execute_loaded_pipeline(
                project_id, line_id, pipeline, result_name, resolved_branch_id,
                input_artifact_id, run_group_id, save_intermediates, execution_context,
            )
        self._emit_artifact(artifact, execution_context)
        return artifact

    def _execute_block_pipeline(
        self,
        project_id: str,
        line_id: str,
        pipeline: PipelineDefinition,
        result_name: str,
        branch_id: str,
        input_artifact_id: str,
        run_group_id: str,
        context: ExecutionContext,
    ) -> ProjectArtifact:
        context.report_progress(0, 1, "准备分块处理")
        info = (
            self._projects.get_artifact_dataset_info(project_id, line_id, input_artifact_id)
            if input_artifact_id else self._projects.get_dataset_info(project_id, line_id)
        )
        source = ProjectLineBlockSource(
            self._projects, project_id, line_id, info, artifact_id=input_artifact_id
        )
        header = self._header_from_info(info)

        def save_result(matrix: Any, summary: BlockPipelineSummary) -> ProjectArtifact:
            return self._save_block_result(
                project_id,
                line_id,
                pipeline,
                matrix,
                summary,
                result_name,
                branch_id,
                input_artifact_id,
                run_group_id,
                context.child(1, 2),
            )

        trace_metadata = (self._projects.read_artifact_trace_metadata(project_id, line_id, input_artifact_id)
                          if input_artifact_id else self._projects.read_trace_metadata(project_id, line_id)) or {}
        self._init_marker_mapping(project_id, line_id, input_artifact_id, header, trace_metadata, info.shape[1])
        from types import SimpleNamespace
        from mygpr.domain.markers.continuity import require_continuity
        for step in pipeline.steps:
            if step.enabled:
                require_continuity(SimpleNamespace(method_id=step.method_id, trace_metadata=trace_metadata, header_info=header))
        return self._processing.execute_pipeline_blocks(
            source, pipeline, header_info=header, trace_metadata=trace_metadata,
            consumer=save_result,
            context=context.child(0, 2),
        )

    def _execute_loaded_pipeline(
        self,
        project_id: str,
        line_id: str,
        pipeline: PipelineDefinition,
        result_name: str,
        branch_id: str,
        input_artifact_id: str,
        run_group_id: str,
        save_intermediates: bool,
        context: ExecutionContext,
    ) -> ProjectArtifact:
        context.report_progress(0, 1, "执行资源预检")
        info = (
            self._projects.get_artifact_dataset_info(project_id, line_id, input_artifact_id)
            if input_artifact_id else self._projects.get_dataset_info(project_id, line_id)
        )
        estimate = self._processing.estimate_pipeline_shape(
            info.shape, info.dtype, pipeline, allow_chunking=False,
            header_info=self._header_from_info(info),
        )
        self._processing.validate_estimate(estimate, context=context, operation=pipeline.name)
        context.report_progress(0, 1, "读取项目测线")
        source = (
            self._projects.read_artifact_dataset(project_id, line_id, input_artifact_id)
            if input_artifact_id else self._projects.read_dataset(project_id, line_id)
        )
        self._init_marker_mapping(project_id, line_id, input_artifact_id,
                                  source.header_info, source.trace_metadata, source.data.shape[1])
        result = self._processing.execute_pipeline(
            source.data,
            pipeline,
            header_info=source.header_info,
            trace_metadata=source.trace_metadata,
            context=context.child(0, 2),
        )
        steps = pipeline_steps(pipeline)
        lineage = loaded_pipeline_lineage(result.step_results, self._processing)
        run_input_sha256 = source_sha256(info)
        step_input_id = input_artifact_id
        step_input_sha256 = run_input_sha256
        final_artifact: ProjectArtifact | None = None
        step_context = context.child(1, 2)
        for index, step_result in enumerate(result.step_results, start=1):
            is_final = index == len(result.step_results)
            if not is_final and not save_intermediates:
                continue
            step_name = (result_name or pipeline.name) if is_final else (
                f"{result_name or pipeline.name} 步骤{index}_{step_result.method_id}"
            )
            final_artifact = self._projects.save_processing_artifact(
                project_id,
                line_id,
                step_result.data,
                name=step_name,
                method_id=step_result.method_id,
                method_name=pipeline.name if is_final else step_result.method_id,
                params={
                    "pipeline": steps[:index],
                    "lineage": lineage[:index],
                    "execution_mode": "loaded",
                    "parent_artifact_id": input_artifact_id,
                    "output_header": _output_header_summary(step_result.header_info),
                    "artifact_kind": "processing" if is_final else "intermediate",
                    "run_group_id": run_group_id,
                    "run_step_index": index,
                    "lineage_version": 2,
                    "result_label": str(result_name or ''),
                    "run_input_artifact_id": input_artifact_id,
                    "step_input_artifact_id": step_input_id,
                    "run_input_sha256": run_input_sha256,
                    "step_input_sha256": step_input_sha256,
                },
                pipeline=[{**step, "lineage": lineage[i]} for i, step in enumerate(steps[:index])],
                branch_id=branch_id,
                input_dataset={
                    **source.header_info, "execution_mode": "loaded",
                    "parent_artifact_id": input_artifact_id,
                    "input_data_sha256": run_input_sha256,
                },
                context=step_context,
                trace_metadata=step_result.trace_metadata,
            )
            step_input_id = final_artifact.artifact_id
            step_input_sha256 = final_artifact.sha256
        assert final_artifact is not None  # the processing service rejects empty pipelines
        return final_artifact

    def _save_block_result(
        self,
        project_id: str,
        line_id: str,
        pipeline: PipelineDefinition,
        matrix: Any,
        summary: BlockPipelineSummary,
        result_name: str,
        branch_id: str,
        input_artifact_id: str,
        run_group_id: str,
        context: ExecutionContext,
    ) -> ProjectArtifact:
        steps = pipeline_steps(pipeline)
        lineage = [
            {
                "method_id": item.method_id,
                "params": dict(item.params),
                "metadata": dict(item.metadata),
                "implementation_version": item.implementation_version,
                "output_shape": list(item.output_shape),
                "output_dtype": item.output_dtype,
                "output_sha256": item.output_sha256,
            }
            for item in summary.step_records
        ]
        final_method = summary.step_records[-1].method_id if summary.step_records else "pipeline"
        input_dataset = {
            **summary.header_info,
            "input_data_sha256": summary.input_sha256,
            "output_data_sha256": summary.output_sha256,
            "execution_mode": "file_backed_blocks",
            "parent_artifact_id": input_artifact_id,
        }
        return self._projects.save_processing_artifact(
            project_id,
            line_id,
            matrix,
            name=result_name or pipeline.name,
            method_id=final_method,
            method_name=pipeline.name,
            params={
                "pipeline": steps, "lineage": lineage,
                "execution_mode": "file_backed_blocks",
                "parent_artifact_id": input_artifact_id,
                "output_header": _output_header_summary(summary.header_info),
                "artifact_kind": "processing",
                "run_group_id": run_group_id,
                "run_step_index": len(summary.step_records),
                "lineage_version": 2,
                "result_label": str(result_name or ''),
                "run_input_artifact_id": input_artifact_id,
                "step_input_artifact_id": input_artifact_id,
                "run_input_sha256": summary.input_sha256,
                "step_input_sha256": summary.input_sha256,
            },
            pipeline=[{**step, "lineage": lineage[index]} for index, step in enumerate(steps)],
            branch_id=branch_id,
            input_dataset=input_dataset,
            context=context,
            trace_metadata=summary.trace_metadata,
        )

    def _init_marker_mapping(self, project_id, line_id, artifact_id, header, trace_metadata, count):
        if not self._projects.get_summary(project_id).storage_backend.startswith('hybrid'):
            return
        from mygpr.domain.markers.mapping import add_source_mapping
        source_id = ('artifact:' + artifact_id if artifact_id
                     else self._projects.marker_source_id(project_id, line_id))
        add_source_mapping(header, trace_metadata, source_id, count)

    @staticmethod
    def _header_from_info(info: LineDatasetInfo) -> dict[str, Any]:
        return {
            **dict(info.metadata),
            "line_id": info.line_id,
            "a_scan_length": info.shape[0],
            "num_traces": info.shape[1],
            "length_m": info.length_m,
            "track_length_m": info.length_m,
            "time_window_ns": info.time_window_ns,
            "total_time_ns": info.time_window_ns,
            "dielectric_constant": info.dielectric_constant,
            "source_path": info.source_path,
            "format_name": info.format_name,
        }

    @staticmethod
    def _emit_artifact(artifact: ProjectArtifact, context: ExecutionContext) -> None:
        context.emit_artifact(
            {
                "artifact_id": artifact.artifact_id,
                "line_id": artifact.line_id,
                "data_reference": artifact.data_reference,
            }
        )
        context.report_progress(1, 1, "项目处理成果已保存")


def pipeline_steps(pipeline: PipelineDefinition) -> list[dict[str, Any]]:
    return [
        {
            "method_id": step.method_id,
            "label": step.label,
            "params": dict(step.params),
            "enabled": bool(step.enabled),
        }
        for step in pipeline.steps
        if step.enabled
    ]


def source_sha256(info: LineDatasetInfo) -> str:
    """Read a persisted source digest without materializing or rehashing its matrix."""
    metadata = dict(info.metadata)
    while metadata:
        manifest = metadata.get("processing_manifest")
        if isinstance(manifest, dict) and manifest.get("output_data_sha256"):
            return str(manifest["output_data_sha256"])
        if metadata.get("data_sha256"):
            return str(metadata["data_sha256"])
        nested = metadata.get("metadata")
        metadata = nested if isinstance(nested, dict) else {}
    return ""


def loaded_pipeline_lineage(step_results: list[Any], processing: ProcessingService) -> list[dict[str, Any]]:
    """Build bounded, serializable lineage for loaded/global execution."""
    lineage: list[dict[str, Any]] = []
    for result in step_results:
        descriptor = processing.get_method(result.method_id)
        metadata = summarize_metadata(result.metadata)
        lineage.append(
            {
                "method_id": result.method_id,
                "params": summarize_metadata(result.params),
                "metadata": metadata,
                "implementation_version": str(
                    result.metadata.get("implementation_version") or descriptor.implementation_version
                ),
                "output_shape": [int(value) for value in result.data.shape],
                "output_dtype": str(result.data.dtype),
                "runtime_warnings": [dict(item) for item in result.runtime_warnings],
            }
        )
    return lineage


def summarize_metadata(value: Any) -> Any:
    """Replace large arrays/opaque values with deterministic structural summaries."""
    if isinstance(value, np.ndarray):
        return {"shape": [int(item) for item in value.shape], "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): summarize_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize_metadata(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"type": type(value).__name__, "repr": repr(value)[:240]}


__all__ = ["ProjectLineBlockSource", "ProjectProcessingService", "loaded_pipeline_lineage"]
