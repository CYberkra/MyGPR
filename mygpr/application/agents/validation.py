"""Reject malformed or unsafe model proposals before they reach the UI."""
from __future__ import annotations

import math
from typing import Any, Mapping

from mygpr.application.processing.validation import validate_parameters
from mygpr.domain.agents.catalog import AGENT_METHOD_RULES
from mygpr.domain.agents.models import (
    AGENT_PLAN_SCHEMA,
    AgentDataSummary,
    AgentPlanStep,
)


_ROOT_FIELDS = {"schema_version", "input_digest", "summary", "steps", "warnings"}
_STEP_FIELDS = {"method_id", "parameters", "reason"}


def _text(value: Any, field: str, maximum: int, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Kimi 方案字段 {field} 必须是字符串")
    text = value.strip()
    if not allow_empty and not text:
        raise ValueError(f"Kimi 方案字段 {field} 不能为空")
    if len(text) > maximum:
        raise ValueError(f"Kimi 方案字段 {field} 超过 {maximum} 字符上限")
    return text


def _exact_fields(value: Any, expected: set[str], field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Kimi 方案字段 {field} 必须是对象")
    keys = set(value)
    if keys != expected:
        missing = sorted(expected - keys)
        unknown = sorted(keys - expected)
        details = []
        if missing:
            details.append("缺少 " + ", ".join(missing))
        if unknown:
            details.append("包含未知字段 " + ", ".join(str(key) for key in unknown))
        raise ValueError(f"Kimi 方案字段 {field} 不符合合同：{'；'.join(details)}")
    return value


def _parameters(processing: Any, method_id: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Kimi 方案步骤 {method_id} 的 parameters 必须是对象")
    for key, item in value.items():
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"Kimi 方案参数 {key} 必须是有限数值")
    try:
        descriptor = processing.get_method(method_id)
        return validate_parameters(descriptor, value)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Kimi 方案步骤 {method_id} 的参数未通过本地校验：{exc}") from exc


def _validate_order(steps: tuple[AgentPlanStep, ...], summary: AgentDataSummary) -> None:
    if len(steps) > 5:
        raise ValueError("Kimi 方案最多允许 5 个处理步骤")
    seen_methods: set[str] = set()
    seen_groups: set[str] = set()
    previous_stage = 0
    for step in steps:
        rule = AGENT_METHOD_RULES.get(step.method_id)
        if rule is None:
            raise ValueError(f"Kimi 方案包含未允许的方法：{step.method_id}")
        if step.method_id in seen_methods:
            raise ValueError(f"Kimi 方案重复使用方法：{step.method_id}")
        if rule.group in seen_groups:
            raise ValueError(f"Kimi 方案包含互斥的同类方法：{rule.group}")
        if rule.stage < previous_stage:
            raise ValueError("Kimi 方案顺序不符合漂移→背景→频域→去噪→增益")
        if rule.requires_time_axis and summary.time_sampling_ns is None:
            raise ValueError(f"输入缺少有效时间基准，不能使用 {step.method_id}")
        seen_methods.add(step.method_id)
        seen_groups.add(rule.group)
        previous_stage = rule.stage


def validate_plan_payload(
    payload: Any,
    *,
    processing: Any,
    summary: AgentDataSummary,
    expected_digest: str,
) -> tuple[str, tuple[AgentPlanStep, ...], tuple[str, ...]]:
    """Validate the exact model payload; no automatic repair or model retry."""
    root = _exact_fields(payload, _ROOT_FIELDS, "root")
    if root["schema_version"] != AGENT_PLAN_SCHEMA:
        raise ValueError("Kimi 方案 schema_version 不受支持")
    if root["input_digest"] != expected_digest:
        raise ValueError("Kimi 方案 input_digest 与本次输入或算法目录不匹配")
    text = _text(root["summary"], "summary", 2000)
    raw_steps = root["steps"]
    if not isinstance(raw_steps, list):
        raise ValueError("Kimi 方案 steps 必须是数组")
    steps: list[AgentPlanStep] = []
    for index, raw_step in enumerate(raw_steps):
        item = _exact_fields(raw_step, _STEP_FIELDS, f"steps[{index}]")
        method_id = _text(item["method_id"], f"steps[{index}].method_id", 100)
        if method_id not in AGENT_METHOD_RULES:
            raise ValueError(f"Kimi 方案包含未允许的方法：{method_id}")
        parameters = _parameters(processing, method_id, item["parameters"])
        reason = _text(item["reason"], f"steps[{index}].reason", 1000)
        steps.append(AgentPlanStep(method_id, parameters, reason))
    validated_steps = tuple(steps)
    _validate_order(validated_steps, summary)
    raw_warnings = root["warnings"]
    if not isinstance(raw_warnings, list) or len(raw_warnings) > 8:
        raise ValueError("Kimi 方案 warnings 必须是最多 8 项的数组")
    warnings = tuple(
        _text(item, f"warnings[{index}]", 500)
        for index, item in enumerate(raw_warnings)
    )
    if not validated_steps and not warnings:
        raise ValueError("空处理方案必须说明无法建议的原因")
    return text, validated_steps, warnings


__all__ = ["validate_plan_payload"]
