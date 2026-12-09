#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Processing method catalog / pipeline / AutoTune controller."""
from __future__ import annotations

import logging
from typing import Any, Callable, Mapping

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal
from mygpr.domain.processing.automatic_background import BACKGROUND_MODES, DEFAULT_BACKGROUND_MODE

from ui.desktop_backend_facade import (
    CancellationTokenSource,
    ExecutionContext,
    UiMethodEntry,
    manual_gain_preview_bundle,
    method_catalog,
    prepare_manual_gain_preview,
    pipeline_from_dicts,
    pipeline_to_raw,
)
from ui.controllers.backend_controller import EXPECTED_BACKEND_ERRORS, friendly_error_message, run_command

_LOGGER = logging.getLogger(__name__)


class _GainInputSignals(QObject):
    ready = pyqtSignal(str, object, str)


def _cancel_gain_inputs(requests):
    for source in list(requests.values()):
        source.cancel()
    requests.clear()


class _GainInputCommand:
    def __init__(self, backend, signals, cancellation, token, project_id, line_id, artifact_id, prefix):
        self.backend, self.signals, self.cancellation = backend, signals, cancellation
        self.token, self.project_id, self.line_id = token, project_id, line_id
        self.artifact_id, self.prefix = artifact_id, prefix

    def execute(self):
        try:
            payload = prepare_manual_gain_preview(self.backend, self.project_id, self.line_id,
                self.artifact_id, self.prefix, ExecutionContext(cancellation_token=self.cancellation.token))
            payload["bundle"] = manual_gain_preview_bundle(payload.pop("matrix"), payload.pop("header"))
            error = ""
        except (*EXPECTED_BACKEND_ERRORS, MemoryError, OverflowError) as exc:
            payload = None
            error = ("完整预览内存不足，请先裁剪输入范围" if isinstance(exc, MemoryError)
                     else friendly_error_message(exc))
        if not self.cancellation.token.is_cancelled:
            self.signals.ready.emit(self.token, payload, error)


def build_method_dicts(entries: tuple[UiMethodEntry, ...]) -> list[dict]:
    """Convert facade method catalog entries to the list-of-dicts shape the UI expects."""
    items: list[dict] = []
    for entry in entries:
        items.append(
            {
                "method_id": entry.method_id,
                "name": entry.name,
                "display_name": entry.display_name,
                "category": entry.category,
                "category_label": entry.category_label,
                "tags": list(entry.tags),
                "auto_tune_enabled": entry.auto_tune_enabled,
                "parameter_schema": list(entry.parameter_schema),
                "description": entry.description,
            }
        )
    return items


class ProcessingController(QObject):
    """Method catalog loading, pipeline runs and AutoTune submission."""

    log_message = pyqtSignal(str)
    gain_input_ready = pyqtSignal(str, object, str)
    methods_loaded = pyqtSignal(list)       # list[dict], see build_method_dicts
    run_submitted = pyqtSignal(str)         # job_id
    pipeline_job_registered = pyqtSignal(str, dict)
    pipeline_job_rejected = pyqtSignal(dict, str)
    run_finished = pyqtSignal(bool, str)    # success, message
    run_context_finished = pyqtSignal(str, bool, str)  # submitted job_id, success, message
    run_result_ready = pyqtSignal(str, str)  # submitted job_id, actual final artifact_id
    estimate_finished = pyqtSignal(str, object)  # request token, ResourceEstimate
    estimate_failed = pyqtSignal(str, str)
    autotune_finished = pyqtSignal(str, dict)   # method_id, {best_params, ...}
    autotune_failed = pyqtSignal(str, str)
    velocity_submitted = pyqtSignal(str, str)   # job_id, token
    velocity_finished = pyqtSignal(str, str, str, dict)  # token, project_id, line_id, {evidence, ...}
    velocity_failed = pyqtSignal(str, str, str, str)     # token, project_id, line_id, message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._backend_controller = None
        self._gain_preview_requests = {}
        requests = self._gain_preview_requests
        self.destroyed.connect(lambda *_: _cancel_gain_inputs(requests))
        self._gain_input_signals = _GainInputSignals()
        self._gain_input_signals.ready.connect(self.gain_input_ready)
        self.gain_input_ready.connect(lambda token, *_: self._gain_preview_requests.pop(token, None))
        self._loading = False

    # ------------------------------------------------------------------
    def set_backend(self, backend_controller) -> None:
        self._backend_controller = backend_controller

    def _backend(self):
        controller = self._backend_controller
        backend = getattr(controller, "backend", None) if controller is not None else None
        if backend is None:
            self.log_message.emit("后端尚未就绪，请稍后再试")
        return backend

    def _job_bridge(self):
        return getattr(self._backend_controller, "job_bridge", None)

    def prepare_gain_preview(self, token, project_id, line_id, artifact_id, prefix):
        backend = self._backend()
        if backend is None:
            self.gain_input_ready.emit(token, None, "后端尚未就绪，暂时不能预览")
            return
        source = CancellationTokenSource()
        self._gain_preview_requests[token] = source
        run_command(_GainInputCommand(backend, self._gain_input_signals, source, token,
                                     project_id, line_id, artifact_id, prefix), name="mygpr-gain-input")

    def cancel_gain_preview(self, token):
        source = self._gain_preview_requests.pop(token, None)
        if source is not None:
            source.cancel()

    def _watch_with_callback(
        self,
        job_id: str,
        title: str,
        callback: Callable[[bool, str, Any], None],
    ) -> None:
        bridge = self._job_bridge()
        if bridge is None:
            return
        def _on_done(done_id: str, success: bool, message: str, result: Any) -> None:
            if done_id != job_id:
                return
            try:
                bridge.job_completed.disconnect(_on_done)
            except TypeError:
                pass
            callback(success, message, result)

        bridge.job_completed.connect(_on_done)
        bridge.watch(job_id, title=title)

    # ------------------------------------------------------------------
    def load_methods(self) -> None:
        if self._loading:
            return
        self._loading = True
        try:
            entries = method_catalog()
            methods = build_method_dicts(entries)
        except EXPECTED_BACKEND_ERRORS as exc:
            self.log_message.emit(f"加载方法库失败：{friendly_error_message(exc)}")
        else:
            self.methods_loaded.emit(methods)
            self.log_message.emit(f"方法库已加载：{len(methods)} 个方法")
        finally:
            self._loading = False

    # ------------------------------------------------------------------
    def run_pipeline_batch(
        self,
        project_id: str,
        line_ids: list[str],
        pipeline_def: dict,
        result_name: str,
        input_artifact_ids: Mapping[str, str] | None = None,
        save_intermediates: bool = False,
    ) -> list[str]:
        """批量：每条测线一个独立 job，输入成果按测线显式隔离。"""
        submitted: list[str] = []
        inputs = dict(input_artifact_ids or {})
        for line_id in line_ids:
            line_id = str(line_id)
            job_id = self.run_pipeline(
                project_id,
                line_id,
                pipeline_def,
                f"{result_name}_{line_id}" if result_name else result_name,
                input_artifact_id=str(inputs.get(line_id, "")),
                save_intermediates=save_intermediates,
            )
            if job_id:
                submitted.append(job_id)
        return submitted

    def run_pipeline(
        self,
        project_id,
        line_id,
        pipeline_def: dict,
        result_name: str,
        input_artifact_id: str = "",
        save_intermediates: bool = False,
    ) -> str | None:
        context = {
            'project_id': str(project_id), 'line_id': str(line_id),
            'input_artifact_id': str(input_artifact_id or ''),
            'steps': [],
            'result_name': str(result_name or ''),
            'save_intermediates': bool(save_intermediates),
        }
        backend = self._backend()
        bridge = self._job_bridge()
        if backend is None or bridge is None:
            self.pipeline_job_rejected.emit(context, '后端尚未就绪')
            return None
        try:
            context['steps'] = list(dict(pipeline_def or {}).get('steps', []))
            ui_pipeline = pipeline_from_dicts(
                context['steps'],
                name=str(result_name or dict(pipeline_def or {}).get("name", "")),
            )
            pipeline = pipeline_to_raw(ui_pipeline)
        except EXPECTED_BACKEND_ERRORS as exc:
            message = friendly_error_message(exc)
            self.log_message.emit(f"处理链定义无效：{message}")
            self.pipeline_job_rejected.emit(context, message)
            self.run_context_finished.emit('', False, message)
            self.run_finished.emit(False, message)
            return None
        try:
            job_id = backend.submit_project_pipeline(
                str(project_id),
                str(line_id),
                pipeline,
                result_name=str(result_name or ""),
                input_artifact_id=str(input_artifact_id or ""),
                save_intermediates=bool(save_intermediates),
            )
        except EXPECTED_BACKEND_ERRORS as exc:
            message = friendly_error_message(exc)
            self.log_message.emit(f"处理链提交失败：{message}")
            self.pipeline_job_rejected.emit(context, message)
            self.run_context_finished.emit('', False, message)
            self.run_finished.emit(False, message)
            return None
        self.log_message.emit(f"处理链已提交：{line_id}（{len(ui_pipeline.steps)} 步）")
        return self._watch_processing_job(job_id, context, f"处理流水线 {line_id}")

    def run_auto_background(self, project_id: str, line_id: str, mode: str = DEFAULT_BACKGROUND_MODE) -> str | None:
        backend = self._backend()
        if backend is None or self._job_bridge() is None:
            return None
        label = BACKGROUND_MODES[mode]
        result_name = f"自动选参_{line_id}" if mode == DEFAULT_BACKGROUND_MODE else f"{label}_{line_id}"
        context = {"project_id": str(project_id), "line_id": str(line_id), "input_artifact_id": "",
                   "steps": [], "result_name": result_name, "save_intermediates": False}
        try:
            if mode == DEFAULT_BACKGROUND_MODE:
                job_id = backend.submit_project_auto_background(str(project_id), str(line_id))
            else:
                job_id = backend.submit_project_auto_background(str(project_id), str(line_id), mode)
        except EXPECTED_BACKEND_ERRORS as exc:
            message = friendly_error_message(exc)
            self.log_message.emit(f"自动选参提交失败：{message}")
            self.pipeline_job_rejected.emit(context, message)
            self.run_context_finished.emit('', False, message)
            return None
        return self._watch_processing_job(job_id, context, f"{label} {line_id}")

    def _watch_processing_job(self, job_id, context, title):
        self.pipeline_job_registered.emit(str(job_id), context)
        self.run_submitted.emit(job_id)
        def finished(success, message, result):
            if success:
                artifact_id = (result.get('artifact_id', '') if isinstance(result, Mapping)
                               else getattr(result, 'artifact_id', ''))
                if artifact_id:
                    self.run_result_ready.emit(str(job_id), str(artifact_id))
            self.run_context_finished.emit(str(job_id), success, message)
            self.run_finished.emit(success, message)

        self._watch_with_callback(job_id, title, finished)
        return job_id

    def estimate_pipeline(self, token, project_id, line_id, pipeline_def: dict,
                          input_artifact_id: str = "", save_intermediates: bool = False) -> None:
        run_command(
            _EstimatePipelineCommand(
                self, str(token), project_id, line_id, pipeline_def,
                input_artifact_id, save_intermediates,
            ),
            name="mygpr-pipeline-estimate",
        )

    # ------------------------------------------------------------------
    def run_autotune(self, project_id, line_id, method_id: str,
                     params_hint: dict, input_artifact_id: str = "") -> None:
        run_command(
            _AutotuneSubmitCommand(self, project_id, line_id, method_id,
                                   params_hint, input_artifact_id),
            name="mygpr-autotune-submit",
        )


    def run_velocity_analysis(
        self, token: str, project_id, line_id: str,
        picks: list[tuple[int, int]],
    ) -> None:
        """提交速度分析；token 由 coordinator 生成并在提交前登记，用于匹配回调。"""
        run_command(
            _VelocitySubmitCommand(
                self, str(token), project_id, line_id, picks),
            name="mygpr-velocity-submit",
        )


# ------------------------------------------------------------------
# Worker commands (replaces run_worker closures)
# ------------------------------------------------------------------

class _EstimatePipelineCommand:
    __slots__ = (
        "_controller", "_token", "_project_id", "_line_id", "_pipeline_def",
        "_input_artifact_id", "_save_intermediates",
    )

    def __init__(self, controller, token, project_id, line_id, pipeline_def,
                 input_artifact_id, save_intermediates):
        self._controller = controller
        self._token = str(token)
        self._project_id = str(project_id)
        self._line_id = str(line_id)
        self._pipeline_def = dict(pipeline_def or {})
        self._input_artifact_id = str(input_artifact_id or "")
        self._save_intermediates = bool(save_intermediates)

    def execute(self):
        c = self._controller
        backend = c._backend()
        if backend is None:
            c.estimate_failed.emit(self._token, "后端尚未就绪")
            return
        try:
            ui_pipeline = pipeline_from_dicts(
                list(self._pipeline_def.get("steps") or []),
                name=str(self._pipeline_def.get("result_name") or "资源预估"),
            )
            estimate = backend.estimate_project_pipeline(
                self._project_id,
                self._line_id,
                pipeline_to_raw(ui_pipeline),
                input_artifact_id=self._input_artifact_id,
                save_intermediates=self._save_intermediates,
            )
        except EXPECTED_BACKEND_ERRORS as exc:
            c.estimate_failed.emit(self._token, friendly_error_message(exc))
        else:
            c.estimate_finished.emit(self._token, estimate)


class _AutotuneSubmitCommand:
    __slots__ = (
        "_controller",
        "_project_id",
        "_line_id",
        "_method_id",
        "_params_hint",
        "_input_artifact_id",
    )

    def __init__(
        self,
        controller: ProcessingController,
        project_id: Any,
        line_id: Any,
        method_id: str,
        params_hint: dict,
        input_artifact_id: str = "",
    ) -> None:
        self._controller = controller
        self._project_id = project_id
        self._line_id = line_id
        self._method_id = str(method_id)
        self._params_hint = params_hint
        self._input_artifact_id = str(input_artifact_id or "")

    def execute(self) -> None:
        c = self._controller
        backend = c._backend()
        bridge = c._job_bridge()
        if backend is None or bridge is None:
            return
        try:
            if self._input_artifact_id:
                # P2-6：支持对处理成果调参（读取所选成果数据）
                dataset = backend.projects.read_artifact_dataset(
                    str(self._project_id), str(self._line_id),
                    self._input_artifact_id,
                )
            else:
                dataset = backend.projects.read_dataset(
                    str(self._project_id), str(self._line_id))
            data = np.asarray(dataset.data, dtype=np.float32)
            kwargs: dict[str, Any] = {
                "header_info": dict(dataset.header_info),
                "trace_metadata": dict(dataset.trace_metadata),
            }
            if self._params_hint:
                kwargs["candidate_params"] = [dict(self._params_hint)]
            job_id = backend.submit_autotune(data, self._method_id, **kwargs)
        except EXPECTED_BACKEND_ERRORS as exc:
            message = friendly_error_message(exc)
            c.log_message.emit(f"自动调参提交失败：{message}")
            c.autotune_failed.emit(self._method_id, message)
            return
        c.log_message.emit(f"自动调参已提交：{self._method_id}")

        def _done(success: bool, message: str, result: Any) -> None:
            if success:
                c.autotune_finished.emit(
                    self._method_id, dict(result) if isinstance(result, Mapping) else {}
                )
                c.log_message.emit(f"自动调参完成：{self._method_id}")
            else:
                c.autotune_failed.emit(self._method_id, message)
                c.log_message.emit(f"自动调参失败：{message}")

        c._watch_with_callback(job_id, f"自动调参 {self._method_id}", _done)


class _VelocitySubmitCommand:
    """拾取点 → submit_velocity_analysis job → 结果经 velocity_finished 回 UI。"""

    __slots__ = ("_controller", "_token", "_project_id", "_line_id", "_picks")

    def __init__(
        self,
        controller: ProcessingController,
        token: str,
        project_id: Any,
        line_id: str,
        picks: list[tuple[int, int]],
    ) -> None:
        self._controller = controller
        self._token = str(token)
        self._project_id = str(project_id)
        self._line_id = str(line_id)
        self._picks = [(int(t), int(s)) for t, s in (picks or [])]

    def execute(self) -> None:
        c = self._controller
        backend = c._backend()
        bridge = c._job_bridge()
        if backend is None or bridge is None:
            c.velocity_failed.emit(
                self._token, self._project_id, self._line_id, "后端尚未就绪")
            return
        if len(self._picks) < 3:
            c.velocity_failed.emit(
                self._token, self._project_id, self._line_id,
                "双曲线拟合至少需要 3 个拾取点")
            return
        try:
            job_id = backend.submit_velocity_analysis(
                self._project_id,
                self._line_id,
                [{"trace_index": t, "sample_index": s} for t, s in self._picks],
            )
        except EXPECTED_BACKEND_ERRORS as exc:
            message = friendly_error_message(exc)
            c.log_message.emit(f"速度分析提交失败：{message}")
            c.velocity_failed.emit(
                self._token, self._project_id, self._line_id, message)
            return
        c.log_message.emit(f"速度分析已提交：{self._line_id}")
        c.velocity_submitted.emit(job_id, self._token)

        def _done(success: bool, message: str, result: Any) -> None:
            if success:
                c.velocity_finished.emit(
                    self._token, self._project_id, self._line_id,
                    dict(result) if isinstance(result, Mapping) else {}
                )
                c.log_message.emit(f"速度分析完成：{self._line_id}")
            else:
                c.velocity_failed.emit(
                    self._token, self._project_id, self._line_id, message)
                c.log_message.emit(f"速度分析失败：{message}")

        c._watch_with_callback(job_id, f"速度分析 {self._line_id}", _done)


__all__ = ["ProcessingController", "build_method_dicts"]
