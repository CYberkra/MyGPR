"""Application seam joining persisted data, the model port and local validation."""
from __future__ import annotations

import hashlib
import json
from threading import Event
from typing import Any, Callable, Mapping, Protocol

from mygpr.application.agents.data_summary import summarize_agent_input
from mygpr.application.agents.validation import validate_plan_payload
from mygpr.domain.agents.catalog import public_digest, public_method_catalog
from mygpr.domain.agents.models import (
    AgentInputRef,
    AgentPlan,
    AgentProjectContext,
)


class AgentPlannerPort(Protocol):
    model: str

    def propose(
        self,
        *,
        requirement: str,
        summary: Mapping[str, Any],
        methods: tuple[Mapping[str, Any], ...],
        input_digest: str,
        cancel_event: Event | None,
    ) -> Mapping[str, Any]: ...


def _local_input_version(projects: Any, ref: AgentInputRef) -> str:
    project = projects.get_summary(ref.project_id)
    line = projects.get_line(ref.project_id, ref.line_id)
    info = (projects.get_dataset_info(ref.project_id, ref.line_id) if ref.is_original else
            projects.get_artifact_dataset_info(ref.project_id, ref.line_id, ref.artifact_id))
    artifact_sha = ""
    if not ref.is_original:
        artifact = next(
            item for item in projects.list_artifacts(ref.project_id, ref.line_id)
            if item.artifact_id == ref.artifact_id)
        artifact_sha = artifact.sha256
    local = {
        "project_id": ref.project_id,
        "line_id": ref.line_id,
        "artifact_id": ref.artifact_id,
        "project_revision": project.revision,
        "line_updated_at": line.updated_at,
        "artifact_sha256": artifact_sha,
        "shape": info.shape,
        "dtype": info.dtype,
        "time_window_ns": info.time_window_ns,
        "length_m": info.length_m,
    }
    return hashlib.sha256(json.dumps(
        local, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()


class AgentPlanService:
    """Generate one input-bound plan without persisting or executing anything."""

    def __init__(self, projects: Any, processing: Any, planner: AgentPlannerPort) -> None:
        self._projects = projects
        self._processing = processing
        self._planner = planner

    def generate(
        self,
        ref: AgentInputRef,
        requirement: str,
        *,
        cancel_event: Event | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> AgentPlan:
        requirement = str(requirement or "").strip()
        if not requirement:
            raise ValueError("请输入希望通过处理解决的问题或达到的目标")
        if len(requirement) > 2000:
            raise ValueError("处理需求不能超过 2000 字符")
        if "\0" in requirement:
            raise ValueError("处理需求不能包含 NUL 字符")
        report = progress_callback or (lambda _message: None)
        report("正在本地读取有上限的抽样窗口并计算匿名摘要…")
        input_version = _local_input_version(self._projects, ref)
        data_summary = summarize_agent_input(self._projects, ref, cancel_event=cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Agent 数据分析已取消")
        report("匿名摘要已就绪，正在请求 Kimi 生成结构化方案…")
        methods = public_method_catalog(self._processing.list_methods(public_only=True))
        if not methods:
            raise RuntimeError("当前处理注册表没有可用于 Agent 的稳定方法")
        public_summary = data_summary.to_public_dict()
        digest = public_digest(public_summary, methods)
        payload = self._planner.propose(
            requirement=requirement,
            summary=public_summary,
            methods=methods,
            input_digest=digest,
            cancel_event=cancel_event,
        )
        text, steps, warnings = validate_plan_payload(
            payload,
            processing=self._processing,
            summary=data_summary,
            expected_digest=digest,
        )
        if input_version != _local_input_version(self._projects, ref):
            raise RuntimeError("分析期间输入版本已变化，请重新生成方案")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Agent 方案生成已取消")
        return AgentPlan(
            input_ref=ref,
            input_version=input_version,
            input_digest=digest,
            summary=text,
            steps=steps,
            warnings=warnings,
            data_summary=data_summary,
            model=str(getattr(self._planner, "model", "")),
        )


class AgentContextService:
    """Read only currently open projects; never opens or mutates a project."""

    def __init__(self, projects: Any) -> None:
        self._projects = projects

    def list_projects(self) -> tuple[AgentProjectContext, ...]:
        contexts: list[AgentProjectContext] = []
        for project in self._projects.list_open_projects():
            lines = self._projects.list_lines(project.project_id)
            line_ids = tuple(line.line_id for line in lines)
            line_names = {line.line_id: line.name for line in lines}
            artifact_ids: dict[str, tuple[str, ...]] = {}
            artifact_names: dict[str, str] = {}
            for line in lines:
                artifacts = self._projects.list_artifacts(project.project_id, line.line_id)
                artifact_ids[line.line_id] = tuple(item.artifact_id for item in artifacts)
                artifact_names.update({item.artifact_id: item.name for item in artifacts})
            contexts.append(AgentProjectContext(
                project.project_id, project.name, line_ids, line_names,
                artifact_ids, artifact_names,
            ))
        return tuple(contexts)


__all__ = ["AgentContextService", "AgentPlanService", "AgentPlannerPort"]
