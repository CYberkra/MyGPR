#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interactive processing-session use cases for the Studio workbench."""
from __future__ import annotations

from collections import OrderedDict
import copy
import json
import logging
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Sequence

import numpy as np

from mygpr.application.jobs.context import ExecutionContext
from mygpr.application.persistence_ports import DurableWritePort
from mygpr.application.processing.analysis_service import ProcessingAnalysisService
from mygpr.application.processing.service import ProcessingService
from mygpr.application.project.service import ProjectService
from mygpr.application.project.processing_service import _output_header_summary
from mygpr.domain.processing.models import ProcessingRequest
from mygpr.domain.processing.workbench import (
    DatasetComparison,
    ProcessingTemplate,
    ProcessingEvidencePackage,
    ProcessingStepDiagnostic,
    SignalAnalysis,
    WorkbenchPreview,
    WorkbenchSessionSnapshot,
    WorkbenchStep,
)
from mygpr.domain.project.models import ProjectArtifact

_LOGGER = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _durable_writer() -> DurableWritePort:
    """落盘契约入口：实现位于 infrastructure（core 权威原子写）。

    改造前本模块自带一份 ``_atomic_write_json`` 复刻，docstring 自认
    「待 application 引入持久化端口后收敛到单一实现」——该端口现为
    ``mygpr.application.persistence_ports.DurableWritePort``。
    保持为函数级延迟解析：本模块 import 期不得触碰 infrastructure。
    """
    from mygpr.infrastructure.persistence.durable_write import default_durable_write
    return default_durable_write()


def _bounded_indices(size: int, maximum: int) -> np.ndarray:
    if maximum <= 0 or size <= maximum:
        return np.arange(size, dtype=np.int64)
    return np.linspace(0, size - 1, maximum).astype(np.int64)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): item.tolist() if key in ('distance_axis_m', 'time_axis_ns', 'depth_axis_m')
                and isinstance(item, np.ndarray) and item.ndim == 1 else _json_safe(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)[:240]


def _clone_steps(steps: Sequence[WorkbenchStep]) -> list[WorkbenchStep]:
    return [
        WorkbenchStep(
            item.step_id,
            item.method_id,
            item.label,
            copy.deepcopy(dict(item.params)),
            item.enabled,
            tuple(item.output_shape),
            item.output_dtype,
            copy.deepcopy(dict(item.metadata)),
        )
        for item in steps
    ]


_PREFIX_CACHE_MAX_ENTRIES = 24
_PREFIX_CACHE_MAX_BYTES = 64 * 1024 * 1024  # per session; avoid large retained matrices


def _step_signature(step: WorkbenchStep) -> tuple[str, str]:
    return (
        str(step.method_id),
        json.dumps(_json_safe(dict(step.params)), sort_keys=True, separators=(",", ":")),
    )


def _enabled_prefix_key(steps: Sequence[WorkbenchStep]) -> tuple[tuple[str, str], ...]:
    return tuple(_step_signature(item) for item in steps if item.enabled)


@dataclass(slots=True)
class _CachedPrefixState:
    data: np.ndarray
    header: dict[str, Any]
    trace_metadata: dict[str, np.ndarray]
    step_output_shape: tuple[int, ...]
    step_output_dtype: str
    step_metadata: dict[str, Any]
    step_params: dict[str, Any]


@dataclass(slots=True)
class _Session:
    session_id: str
    project_id: str
    line_id: str
    input_artifact_id: str
    branch_id: str
    name: str
    original_data: np.ndarray
    current_data: np.ndarray
    original_header: dict[str, Any]
    current_header: dict[str, Any]
    original_trace_metadata: dict[str, np.ndarray]
    current_trace_metadata: dict[str, np.ndarray]
    steps: list[WorkbenchStep] = field(default_factory=list)
    undo_stack: list[list[WorkbenchStep]] = field(default_factory=list)
    redo_stack: list[list[WorkbenchStep]] = field(default_factory=list)
    revision: int = 0
    prefix_cache: OrderedDict[tuple[tuple[str, str], ...], _CachedPrefixState] = field(default_factory=OrderedDict)


def _entry_nbytes(entry: _CachedPrefixState) -> int:
    return int(entry.data.nbytes) + sum(int(v.nbytes) for v in entry.trace_metadata.values())

def _store_prefix_cache(
    session: _Session,
    prefix_key: tuple[tuple[str, str], ...],
    step: WorkbenchStep,
) -> None:
    if not prefix_key:
        return
    estimated_bytes = int(session.current_data.nbytes) + sum(
        int(v.nbytes) for v in session.current_trace_metadata.values()
    )
    if estimated_bytes > _PREFIX_CACHE_MAX_BYTES:
        return
    entry = _CachedPrefixState(
        data=np.array(session.current_data, dtype=np.float32, copy=True),
        header=copy.deepcopy(session.current_header),
        trace_metadata={k: np.array(v, copy=True) for k, v in session.current_trace_metadata.items()},
        step_output_shape=tuple(step.output_shape),
        step_output_dtype=str(step.output_dtype),
        step_metadata=copy.deepcopy(dict(step.metadata)),
        step_params=copy.deepcopy(dict(step.params)),
    )
    entry_bytes = _entry_nbytes(entry)
    if entry_bytes > _PREFIX_CACHE_MAX_BYTES:
        return
    cache = session.prefix_cache
    cache[prefix_key] = entry
    cache.move_to_end(prefix_key)
    total_bytes = sum(_entry_nbytes(item) for item in cache.values())
    while len(cache) > _PREFIX_CACHE_MAX_ENTRIES or total_bytes > _PREFIX_CACHE_MAX_BYTES:
        _, evicted = cache.popitem(last=False)
        total_bytes -= _entry_nbytes(evicted)


def _restore_cached_prefix(
    session: _Session, specs: Sequence[WorkbenchStep],
) -> tuple[list[WorkbenchStep], int] | None:
    """Restore only a complete cached prefix and its step provenance."""
    cache = session.prefix_cache
    prefix_keys: list[tuple[tuple[str, str], ...] | None] = []
    running_sig: list[tuple[str, str]] = []
    best_hit_index = -1
    best_hit_key: tuple[tuple[str, str], ...] | None = None
    complete_prefix = True
    for idx, spec in enumerate(specs):
        if not spec.enabled:
            prefix_keys.append(None)
            continue
        running_sig.append(_step_signature(spec))
        key = tuple(running_sig)
        prefix_keys.append(key)
        # A later matrix alone cannot prove the intermediate step metadata.
        # After a missing entry, replay from the last complete prefix.
        if complete_prefix and key in cache:
            best_hit_index = idx
            best_hit_key = key
        else:
            complete_prefix = False

    rebuilt: list[WorkbenchStep] = []
    start_index = 0
    if best_hit_index >= 0 and best_hit_key is not None:
        cached = cache[best_hit_key]
        cache.move_to_end(best_hit_key)
        session.current_data = np.array(cached.data, dtype=np.float32, copy=True)
        session.current_header = copy.deepcopy(cached.header)
        session.current_trace_metadata = {k: np.array(v, copy=True) for k, v in cached.trace_metadata.items()}
        for idx in range(best_hit_index + 1):
            spec = specs[idx]
            if not spec.enabled:
                rebuilt.append(spec)
                continue
            key_i = prefix_keys[idx]
            entry_i = cache.get(key_i) if key_i is not None else None
            if entry_i is not None:
                rebuilt.append(WorkbenchStep(
                    spec.step_id, spec.method_id, spec.label, copy.deepcopy(entry_i.step_params), True,
                    entry_i.step_output_shape, entry_i.step_output_dtype, copy.deepcopy(entry_i.step_metadata),
                ))
            else:
                rebuilt.append(spec)
        start_index = best_hit_index + 1
    else:
        return None
    return rebuilt, start_index


class ProcessingWorkbenchService:
    """Own interactive processing sessions independently from the UI toolkit."""

    def __init__(self, projects: ProjectService, processing: ProcessingService) -> None:
        self._projects = projects
        self._processing = processing
        self._analysis = ProcessingAnalysisService(projects, processing)
        self._sessions: dict[str, _Session] = {}
        self._lock = RLock()

    def open_session(
        self,
        project_id: str,
        line_id: str,
        *,
        input_artifact_id: str = "",
        branch_id: str = "",
        name: str = "",
        restore_draft: bool = True,
    ) -> WorkbenchSessionSnapshot:
        payload = (
            self._projects.read_artifact_dataset(project_id, line_id, input_artifact_id)
            if input_artifact_id
            else self._projects.read_dataset(project_id, line_id)
        )
        matrix = np.asarray(payload.data, dtype=np.float32)
        session_id = f"PS-{uuid.uuid4().hex[:16]}"
        session = _Session(
            session_id=session_id,
            project_id=project_id,
            line_id=line_id,
            input_artifact_id=input_artifact_id,
            branch_id=branch_id or f"{line_id}:main",
            name=name or f"{line_id} 交互处理",
            original_data=np.array(matrix, copy=True),
            current_data=np.array(matrix, copy=True),
            original_header=copy.deepcopy(payload.header_info),
            current_header=copy.deepcopy(payload.header_info),
            original_trace_metadata={key: np.array(value, copy=True) for key, value in payload.trace_metadata.items()},
            current_trace_metadata={key: np.array(value, copy=True) for key, value in payload.trace_metadata.items()},
        )
        if restore_draft:
            draft_steps = self._load_draft_steps(session)
            if draft_steps:
                session.steps = draft_steps
                self._replay(session)
                session.revision = 1
        with self._lock:
            self._sessions[session_id] = session
        return self._snapshot(session)

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(str(session_id), None) is not None

    def get_session(self, session_id: str) -> WorkbenchSessionSnapshot:
        return self._snapshot(self._session(session_id))

    def fork_session(
        self, session_id: str, *, branch_id: str, name: str = ""
    ) -> WorkbenchSessionSnapshot:
        source = self._session(session_id)
        fork = _Session(
            session_id=f"PS-{uuid.uuid4().hex[:16]}",
            project_id=source.project_id,
            line_id=source.line_id,
            input_artifact_id=source.input_artifact_id,
            branch_id=str(branch_id).strip() or f"{source.line_id}:branch",
            name=str(name).strip() or str(branch_id).strip() or f"{source.line_id} 分支",
            original_data=np.array(source.original_data, copy=True),
            current_data=np.array(source.current_data, copy=True),
            original_header=copy.deepcopy(source.original_header),
            current_header=copy.deepcopy(source.current_header),
            original_trace_metadata={key: np.array(value, copy=True) for key, value in source.original_trace_metadata.items()},
            current_trace_metadata={key: np.array(value, copy=True) for key, value in source.current_trace_metadata.items()},
            steps=_clone_steps(source.steps),
        )
        with self._lock:
            self._sessions[fork.session_id] = fork
        return self._snapshot(fork)

    def append_step(
        self, session_id: str, method_id: str, params: dict[str, Any] | None = None, *, label: str = ""
    ) -> WorkbenchSessionSnapshot:
        descriptor = self._processing.get_method(method_id)
        with self._edit_session(session_id, copy_current_data=True) as session:
            self._checkpoint(session)
            result = self._execute(session, method_id, params or {})
            step = WorkbenchStep(
                step_id=f"STEP-{uuid.uuid4().hex[:12]}",
                method_id=method_id,
                label=label or descriptor.name,
                params=dict(result.params),
                enabled=True,
                output_shape=tuple(int(value) for value in result.data.shape),
                output_dtype=str(result.data.dtype),
                metadata=_json_safe(result.metadata),
            )
            session.steps.append(step)
            self._accept_result(session, result)
            _store_prefix_cache(session, _enabled_prefix_key(session.steps), step)
            return self._touch(session)

    def update_step(
        self,
        session_id: str,
        index: int,
        *,
        params: dict[str, Any] | None = None,
        enabled: bool | None = None,
        label: str | None = None,
    ) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            self._validate_index(session, index)
            self._checkpoint(session)
            current = session.steps[index]
            session.steps[index] = WorkbenchStep(
                step_id=current.step_id,
                method_id=current.method_id,
                label=current.label if label is None else label,
                params=dict(current.params) if params is None else dict(params),
                enabled=current.enabled if enabled is None else bool(enabled),
            )
            self._replay(session)
            return self._touch(session)

    def remove_step(self, session_id: str, index: int) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            self._validate_index(session, index)
            self._checkpoint(session)
            session.steps.pop(index)
            self._replay(session)
            return self._touch(session)

    def move_step(self, session_id: str, source: int, target: int) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            self._validate_index(session, source)
            self._validate_index(session, target)
            if source == target:
                return self._snapshot(session)
            self._checkpoint(session)
            session.steps.insert(target, session.steps.pop(source))
            self._replay(session)
            return self._touch(session)

    def undo(self, session_id: str) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            if not session.undo_stack:
                return self._snapshot(session)
            session.redo_stack.append(_clone_steps(session.steps))
            session.steps = session.undo_stack.pop()
            self._replay(session)
            return self._touch(session)

    def redo(self, session_id: str) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            if not session.redo_stack:
                return self._snapshot(session)
            session.undo_stack.append(_clone_steps(session.steps))
            session.steps = session.redo_stack.pop()
            self._replay(session)
            return self._touch(session)

    def reset(self, session_id: str) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            if session.steps:
                self._checkpoint(session)
            session.steps = []
            self._restore_original(session)
            snapshot = self._touch(session)
            return snapshot

    def analyze_trace(self, session_id: str, trace_index: int) -> SignalAnalysis:
        session = self._session(session_id)
        from mygpr.domain.processing.timebase import sampling_interval_s
        dt_seconds = sampling_interval_s(session.current_header, session.current_data.shape[0])
        if dt_seconds <= 0:
            raise ValueError('时间轴未知，无法计算时间和频率；请先补录采集时间窗。')
        index = min(max(0, int(trace_index)), session.current_data.shape[1] - 1)
        trace = np.asarray(session.current_data[:, index], dtype=np.float64)
        centered = trace - float(np.mean(trace))
        window = np.hanning(trace.size) if trace.size > 1 else np.ones(trace.size)
        spectrum = np.abs(np.fft.rfft(centered * window))
        source_axis = session.current_header.get('time_axis_ns')
        axis = np.asarray(source_axis, dtype=np.float64) if source_axis is not None else np.empty(0)
        if axis.shape != trace.shape or not np.isfinite(axis).all():
            offset = float(session.current_header.get('time_cut_offset_ns') or 0.0)
            axis = offset + np.arange(trace.size) * dt_seconds * 1e9
        frequency_mhz = np.fft.rfftfreq(trace.size, d=dt_seconds) / 1e6
        statistics = {
            "minimum": float(np.min(trace)),
            "maximum": float(np.max(trace)),
            "mean": float(np.mean(trace)),
            "rms": float(np.sqrt(np.mean(trace * trace))),
            "peak_to_peak": float(np.ptp(trace)),
            "dominant_frequency_mhz": float(frequency_mhz[int(np.argmax(spectrum))]) if spectrum.size else 0.0,
        }
        return SignalAnalysis(
            line_id=session.line_id,
            trace_index=index,
            sample_axis=axis,
            amplitude=trace,
            frequency_axis=frequency_mhz,
            magnitude=spectrum,
            statistics=statistics,
        )

    def compare_original(
        self,
        session_id: str,
        *,
        max_samples: int = 900,
        max_traces: int = 1800,
    ) -> DatasetComparison:
        return self._analysis.compare_original(
            self._session(session_id),
            max_samples=max_samples,
            max_traces=max_traces,
        )

    def compare_candidate(
        self,
        session_id: str,
        method_id: str,
        params: dict[str, Any] | None = None,
        *,
        max_samples: int = 900,
        max_traces: int = 1800,
    ) -> DatasetComparison:
        return self._analysis.compare_candidate(
            self._session(session_id),
            method_id,
            params,
            max_samples=max_samples,
            max_traces=max_traces,
        )

    def diagnose_steps(
        self,
        session_id: str,
    ) -> tuple[ProcessingStepDiagnostic, ...]:
        return self._analysis.diagnose_steps(self._session(session_id))

    def export_evidence(
        self,
        session_id: str,
        destination_dir: str | None = None,
        *,
        include_data: bool = False,
    ) -> ProcessingEvidencePackage:
        return self._analysis.export_evidence(
            self._session(session_id),
            destination_dir,
            include_data=include_data,
        )

    def save_session(self, session_id: str, *, result_name: str = "", branch_id: str = "") -> ProjectArtifact:
        session = self._session(session_id)
        if not session.steps:
            raise ValueError("处理会话没有可保存的步骤")
        pipeline = [
            {"method_id": item.method_id, "label": item.label, "params": dict(item.params), "enabled": item.enabled, "metadata": dict(item.metadata)}
            for item in session.steps
        ]
        final = next((item for item in reversed(session.steps) if item.enabled), session.steps[-1])
        artifact = self._projects.save_processing_artifact(
            session.project_id,
            session.line_id,
            session.current_data,
            name=result_name or session.name,
            method_id=final.method_id,
            method_name=session.name,
            params={"pipeline": pipeline, "parent_artifact_id": session.input_artifact_id, "interactive_session": True,
                    "output_header": _output_header_summary(session.current_header)},
            pipeline=pipeline,
            branch_id=branch_id or session.branch_id,
            input_dataset={**_json_safe(session.original_header), "parent_artifact_id": session.input_artifact_id, "execution_mode": "interactive_workbench"},
            context=ExecutionContext.null(),
            trace_metadata=session.current_trace_metadata,
        )
        session.undo_stack.clear()
        session.redo_stack.clear()
        session.revision += 1
        self._clear_draft(session)
        return artifact

    def list_templates(self, project_id: str) -> tuple[ProcessingTemplate, ...]:
        records = self._read_template_records(project_id)
        return tuple(self._template_from_record(item) for item in records)

    def save_template(
        self, project_id: str, *, name: str, description: str = "", session_id: str
    ) -> ProcessingTemplate:
        session = self._session(session_id)
        if session.project_id != project_id:
            raise ValueError("processing session belongs to another project")
        records = self._read_template_records(project_id)
        now = _utc_now()
        existing = next((item for item in records if item.get("name") == name), None)
        template_id = str(existing.get("template_id")) if existing else f"TPL-{uuid.uuid4().hex[:12]}"
        created_at = str(existing.get("created_at")) if existing else now
        record = {
            "template_id": template_id,
            "name": str(name).strip(),
            "description": str(description or ""),
            "created_at": created_at,
            "updated_at": now,
            "steps": [
                {"step_id": item.step_id, "method_id": item.method_id, "label": item.label, "params": dict(item.params), "enabled": item.enabled}
                for item in session.steps
            ],
        }
        records = [item for item in records if item.get("template_id") != template_id]
        records.append(record)
        self._write_template_records(project_id, records)
        return self._template_from_record(record)

    def delete_template(self, project_id: str, template_id: str) -> bool:
        records = self._read_template_records(project_id)
        remaining = [item for item in records if item.get("template_id") != template_id]
        if len(remaining) == len(records):
            return False
        self._write_template_records(project_id, remaining)
        return True

    def apply_template(self, session_id: str, template_id: str) -> WorkbenchSessionSnapshot:
        with self._edit_session(session_id) as session:
            template = next((item for item in self.list_templates(session.project_id) if item.template_id == template_id), None)
            if template is None:
                raise KeyError(template_id)
            self._checkpoint(session)
            session.steps = [
                WorkbenchStep(f"STEP-{uuid.uuid4().hex[:12]}", item.method_id, item.label, dict(item.params), item.enabled)
                for item in template.steps
            ]
            self._replay(session)
            return self._touch(session)

    def _execute(self, session: _Session, method_id: str, params: dict[str, Any]):
        request = ProcessingRequest(
            data=session.current_data,
            method_id=method_id,
            params=dict(params),
            header_info=session.current_header,
            trace_metadata=session.current_trace_metadata,
        )
        return self._processing.execute_method(request, ExecutionContext.null())

    def _replay(self, session: _Session) -> None:
        specs = _clone_steps(session.steps)
        prefix = _restore_cached_prefix(session, specs)
        if prefix is None:
            self._restore_original(session)
            rebuilt: list[WorkbenchStep] = []
            start_index = 0
        else:
            rebuilt, start_index = prefix

        rebuilt_sig: list[tuple[str, str]] = [
            _step_signature(item) for item in rebuilt if item.enabled
        ]
        for idx in range(start_index, len(specs)):
            spec = specs[idx]
            if not spec.enabled:
                rebuilt.append(spec)
                continue
            result = self._execute(session, spec.method_id, dict(spec.params))
            step_out = WorkbenchStep(
                spec.step_id, spec.method_id, spec.label, dict(result.params), True,
                tuple(int(value) for value in result.data.shape), str(result.data.dtype), _json_safe(result.metadata),
            )
            rebuilt.append(step_out)
            self._accept_result(session, result)
            rebuilt_sig.append(_step_signature(step_out))
            _store_prefix_cache(session, tuple(rebuilt_sig), step_out)
        session.steps = rebuilt

    @staticmethod
    def _accept_result(session: _Session, result: Any) -> None:
        session.current_data = np.asarray(result.data, dtype=np.float32).copy()
        session.current_header = copy.deepcopy(result.header_info)
        session.current_trace_metadata = {key: np.array(value, copy=True) for key, value in result.trace_metadata.items()}

    @staticmethod
    def _restore_original(session: _Session) -> None:
        session.current_data = np.array(session.original_data, copy=True)
        session.current_header = copy.deepcopy(session.original_header)
        session.current_trace_metadata = {key: np.array(value, copy=True) for key, value in session.original_trace_metadata.items()}

    @staticmethod
    def _checkpoint(session: _Session) -> None:
        session.undo_stack.append(_clone_steps(session.steps))
        session.redo_stack.clear()

    @staticmethod
    def _validate_index(session: _Session, index: int) -> None:
        if not 0 <= int(index) < len(session.steps):
            raise IndexError(index)

    def _touch(self, session: _Session) -> WorkbenchSessionSnapshot:
        session.revision += 1
        self._save_draft(session)
        return self._snapshot(session)

    @staticmethod
    def _snapshot(session: _Session) -> WorkbenchSessionSnapshot:
        return WorkbenchSessionSnapshot(
            session.session_id, session.project_id, session.line_id,
            session.input_artifact_id, session.branch_id, session.name,
            tuple(session.steps), tuple(int(value) for value in session.current_data.shape),
            str(session.current_data.dtype), bool(session.undo_stack), bool(session.redo_stack),
            bool(session.steps), session.revision,
        )

    def _session(self, session_id: str) -> _Session:
        with self._lock:
            session = self._sessions.get(str(session_id))
        if session is None:
            raise KeyError(f"processing session not found: {session_id}")
        return session

    @contextmanager
    def _edit_session(self, session_id: str, *, copy_current_data: bool = False) -> Iterator[_Session]:
        """Publish an edit only after processing and atomic draft I/O succeed."""
        with self._lock:
            source = self._session(session_id)
            candidate = replace(
                source,
                # Replay/reset restore original data before executing. Only an
                # append runs directly against the previous current matrix.
                current_data=np.array(source.current_data, copy=True) if copy_current_data else source.current_data,
                current_header=copy.deepcopy(source.current_header),
                current_trace_metadata={key: np.array(value, copy=True) for key, value in source.current_trace_metadata.items()},
                steps=_clone_steps(source.steps),
                undo_stack=[_clone_steps(steps) for steps in source.undo_stack],
                redo_stack=[_clone_steps(steps) for steps in source.redo_stack],
                # Cached entries are copied when read and never mutated in place.
                # Keep LRU mutations private until the edit and durable write succeed.
                prefix_cache=OrderedDict(source.prefix_cache),
            )
            yield candidate
            if candidate.revision != source.revision:
                self._sessions[str(session_id)] = candidate

    @staticmethod
    def _preview(
        session_id: str,
        method_id: str,
        params: dict[str, Any],
        data: np.ndarray,
        metadata: dict[str, Any],
        *,
        max_samples: int,
        max_traces: int,
    ) -> WorkbenchPreview:
        matrix = np.asarray(data)
        sample_indices = _bounded_indices(matrix.shape[0], max_samples)
        trace_indices = _bounded_indices(matrix.shape[1], max_traces)
        window = matrix[np.ix_(sample_indices, trace_indices)]
        return WorkbenchPreview(session_id, method_id, params, np.array(window, copy=True), sample_indices, trace_indices, _json_safe(metadata))

    def _template_path(self, project_id: str) -> Path:
        root = Path(self._projects.get_summary(project_id).root_path)
        return root / ".mygpr" / "processing_templates.json"

    def _draft_path(self, session: _Session) -> Path:
        root = Path(self._projects.get_summary(session.project_id).root_path)
        directory = root / ".mygpr" / "processing_drafts"
        safe_line = "".join(char if char.isalnum() or char in "-_." else "_" for char in session.line_id)
        suffix = session.input_artifact_id or "raw"
        safe_suffix = "".join(char if char.isalnum() or char in "-_." else "_" for char in suffix)
        branch = session.branch_id or f"{session.line_id}:main"
        safe_branch = "".join(char if char.isalnum() or char in "-_." else "_" for char in branch)
        return directory / f"{safe_line}__{safe_suffix}__{safe_branch}.json"

    def _save_draft(self, session: _Session) -> None:
        if self._projects.get_summary(session.project_id).read_only:
            return
        if not session.steps:
            self._clear_draft(session)
            return
        payload = {
            "schema": "mygpr.processing_draft.v1",
            "project_id": session.project_id,
            "line_id": session.line_id,
            "input_artifact_id": session.input_artifact_id,
            "branch_id": session.branch_id,
            "name": session.name,
            "updated_at": _utc_now(),
            "steps": [
                {
                    "step_id": item.step_id,
                    "method_id": item.method_id,
                    "label": item.label,
                    "params": dict(item.params),
                    "enabled": item.enabled,
                }
                for item in session.steps
            ],
        }
        path = self._draft_path(session)
        _durable_writer().write_json(path, payload)

    def _load_draft_steps(self, session: _Session) -> list[WorkbenchStep]:
        path = self._draft_path(session)
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if payload.get("schema") != "mygpr.processing_draft.v1":
            return []
        if payload.get("project_id") != session.project_id or payload.get("line_id") != session.line_id:
            return []
        session.branch_id = str(payload.get("branch_id") or session.branch_id)
        session.name = str(payload.get("name") or session.name)
        return [
            WorkbenchStep(
                str(item.get("step_id") or f"STEP-{uuid.uuid4().hex[:12]}"),
                str(item["method_id"]),
                str(item.get("label") or item["method_id"]),
                dict(item.get("params") or {}),
                bool(item.get("enabled", True)),
            )
            for item in payload.get("steps", [])
            if isinstance(item, dict) and item.get("method_id")
        ]

    def _clear_draft(self, session: _Session) -> None:
        if self._projects.get_summary(session.project_id).read_only:
            return
        path = self._draft_path(session)
        if path.exists():
            path.unlink()

    def _read_template_records(self, project_id: str) -> list[dict[str, Any]]:
        path = self._template_path(project_id)
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "mygpr.processing_templates.v1":
            raise ValueError("invalid processing template store")
        return [dict(item) for item in payload.get("templates", []) if isinstance(item, dict)]

    def _write_template_records(self, project_id: str, records: Sequence[dict[str, Any]]) -> None:
        if self._projects.get_summary(project_id).read_only:
            raise PermissionError("read-only project cannot modify processing templates")
        path = self._template_path(project_id)
        payload = {"schema": "mygpr.processing_templates.v1", "updated_at": _utc_now(), "templates": list(records)}
        _durable_writer().write_json(path, payload)

    @staticmethod
    def _template_from_record(record: dict[str, Any]) -> ProcessingTemplate:
        steps = tuple(
            WorkbenchStep(
                str(item.get("step_id") or f"STEP-{uuid.uuid4().hex[:12]}"),
                str(item["method_id"]),
                str(item.get("label") or item["method_id"]),
                dict(item.get("params") or {}),
                bool(item.get("enabled", True)),
            )
            for item in record.get("steps", [])
        )
        return ProcessingTemplate(
            str(record["template_id"]), str(record["name"]), str(record.get("description") or ""),
            steps, str(record.get("created_at") or ""), str(record.get("updated_at") or ""),
        )


__all__ = ["ProcessingWorkbenchService"]
