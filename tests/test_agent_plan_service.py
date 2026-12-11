"""Privacy, bounded-I/O and validation contracts for Agent planning."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mygpr.application.agents.data_summary import summarize_agent_input
from mygpr.application.agents.service import AgentPlanService
from mygpr.domain.agents.catalog import public_digest, public_method_catalog
from mygpr.domain.agents.models import AGENT_PLAN_SCHEMA, AgentInputRef
from mygpr.domain.processing.models import ProcessingMethodDescriptor
from mygpr.infrastructure.agents.kimi_plan_generator import build_plan_prompt, parse_plan_json


class FakeProjects:
    def __init__(self) -> None:
        self.matrix = np.arange(72, dtype=np.float64).reshape(12, 6) - 30
        self.matrix[0, 0] = np.nan
        self.window_kwargs = None
        self.info = SimpleNamespace(
            shape=self.matrix.shape,
            dtype="float64",
            time_window_ns=120.0,
            length_m=10.0,
            dielectric_constant=9.0,
        )

    def read_window(self, _project_id, _line_id, **kwargs):
        self.window_kwargs = kwargs
        return self.matrix.copy(), np.arange(12), np.arange(6)

    def read_dataset(self, *_args):
        raise AssertionError("Agent must not materialize the full dataset")

    def read_trace_metadata(self, *_args):
        return {
            "longitude": np.array([123.456] * 6),
            "latitude": np.array([45.678] * 6),
            "height_agl_m": np.arange(6, dtype=float),
        }

    def line_trace_elevation(self, *_args):
        return np.arange(6, dtype=float)

    def get_summary(self, project_id):
        return SimpleNamespace(project_id=project_id, revision=7)

    def get_line(self, _project_id, line_id):
        return SimpleNamespace(line_id=line_id, updated_at="2026-12-10T00:00:00Z")

    def get_dataset_info(self, *_args):
        return self.info


class FakeProcessing:
    def __init__(self) -> None:
        self.descriptors = (
            ProcessingMethodDescriptor(
                "dewow", "Dewow", "drift_correction", visibility="public",
                parameter_schema={"window": {"type": "int", "default": 31, "min": 1}}),
            ProcessingMethodDescriptor(
                "subtracting_average_2D", "Background", "background_suppression",
                visibility="public",
                parameter_schema={"ntraces": {"type": "int", "default": 51, "min": 1}}),
            ProcessingMethodDescriptor(
                "frequency_filter_1d", "Frequency", "filtering", visibility="public",
                parameter_schema={
                    "low_freq_mhz": {"type": "float", "default": 10.0},
                    "high_freq_mhz": {"type": "float", "default": 800.0},
                }),
        )

    def list_methods(self, *, public_only=True):
        assert public_only
        return self.descriptors

    def get_method(self, method_id):
        return next(item for item in self.descriptors if item.method_id == method_id)


class FakePlanner:
    model = "fake-model"

    def __init__(self, responder=None) -> None:
        self.responder = responder
        self.received = None

    def propose(self, **kwargs):
        self.received = kwargs
        if self.responder is not None:
            return self.responder(kwargs)
        return payload(kwargs["input_digest"])


def payload(digest: str, method_id: str = "dewow", parameters=None) -> dict:
    return {
        "schema_version": AGENT_PLAN_SCHEMA,
        "input_digest": digest,
        "summary": "匿名摘要适合先抑制漂移。",
        "steps": [{"method_id": method_id, "parameters": parameters or {"window": 31},
                   "reason": "先做保守的基线校正。"}],
        "warnings": ["需要人工检查处理前后的真实剖面。"],
    }


def test_data_summary_uses_bounded_window_and_anonymous_sensor_flags():
    projects = FakeProjects()
    summary = summarize_agent_input(projects, AgentInputRef("project-secret", "line-secret"))
    assert projects.window_kwargs == {
        "max_samples": 1024, "max_traces": 256, "normalize": False}
    assert summary.to_public_dict()["trajectory_available"] is True
    assert summary.to_public_dict()["elevation_available"] is True
    assert summary.nan_ratio > 0
    serialized = json.dumps(summary.to_public_dict(), ensure_ascii=False)
    assert "project-secret" not in serialized
    assert "line-secret" not in serialized
    assert "123.456" not in serialized
    assert "45.678" not in serialized


def test_service_returns_input_bound_plan_without_exposing_identity():
    projects = FakeProjects()
    processing = FakeProcessing()
    planner = FakePlanner()
    plan = AgentPlanService(projects, processing, planner).generate(
        AgentInputRef("project-secret", "line-secret"), "抑制低频漂移")
    assert plan.input_ref.project_id == "project-secret"
    assert plan.steps[0].method_id == "dewow"
    assert planner.received["input_digest"] == public_digest(
        planner.received["summary"], planner.received["methods"])
    outbound = json.dumps({
        "summary": planner.received["summary"],
        "methods": planner.received["methods"],
    }, ensure_ascii=False)
    assert "project-secret" not in outbound
    assert "line-secret" not in outbound


@pytest.mark.parametrize("mutator", [
    lambda body: body.update(steps=[{"method_id": "invented", "parameters": {}, "reason": "x"}]),
    lambda body: body.update(steps=[{"method_id": "dewow", "parameters": {"window": "bad"},
                                      "reason": "x"}]),
    lambda body: body.update(input_digest="wrong"),
    lambda body: body.update(unexpected=True),
])
def test_service_rejects_untrusted_model_payloads(mutator):
    def responder(kwargs):
        body = payload(kwargs["input_digest"])
        mutator(body)
        return body

    with pytest.raises(ValueError):
        AgentPlanService(FakeProjects(), FakeProcessing(), FakePlanner(responder)).generate(
            AgentInputRef("p", "l"), "处理")


def test_service_rejects_processing_order_that_runs_drift_after_background():
    def responder(kwargs):
        body = payload(kwargs["input_digest"])
        body["steps"] = [
            {"method_id": "subtracting_average_2D", "parameters": {"ntraces": 51}, "reason": "背景"},
            {"method_id": "dewow", "parameters": {"window": 31}, "reason": "漂移"},
        ]
        return body

    with pytest.raises(ValueError, match="顺序"):
        AgentPlanService(FakeProjects(), FakeProcessing(), FakePlanner(responder)).generate(
            AgentInputRef("p", "l"), "处理")


def test_prompt_is_not_silently_truncated_and_json_parser_rejects_markdown():
    summary = summarize_agent_input(FakeProjects(), AgentInputRef("p", "l")).to_public_dict()
    methods = public_method_catalog(FakeProcessing().list_methods())
    prompt = build_plan_prompt(
        requirement="抑制漂移", summary=summary, methods=methods, input_digest="a" * 64)
    assert '"task":"抑制漂移"' in prompt
    assert "project-secret" not in prompt
    parsed = parse_plan_json(json.dumps(payload("a" * 64), ensure_ascii=False))
    assert parsed["schema_version"] == AGENT_PLAN_SCHEMA
    with pytest.raises(ValueError, match="纯 JSON"):
        parse_plan_json("```json\n{}\n```")
    with pytest.raises(ValueError, match="重复字段"):
        parse_plan_json('{"steps":[],"steps":[]}')
