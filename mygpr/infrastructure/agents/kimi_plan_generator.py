"""Strict JSON planning adapter over the existing no-tools Kimi CLI bridge."""
from __future__ import annotations

import json
from threading import Event
from typing import Any, Mapping

from mygpr.infrastructure.agents.kimi_code_cli import (
    KIMI_CODE_MODEL,
    KimiCodeCliBridge,
)


MAX_PLAN_PROMPT_CHARS = 16_384
MAX_PLAN_RESPONSE_CHARS = 16_384


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Kimi 方案包含重复字段：{key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Kimi 方案包含非有限数值：{value}")


def parse_plan_json(text: str) -> Mapping[str, Any]:
    """Accept exactly one JSON object, without Markdown or surrounding prose."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Kimi 未返回处理方案")
    if len(text) > MAX_PLAN_RESPONSE_CHARS:
        raise ValueError("Kimi 处理方案超过本地长度上限")
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Kimi 未返回符合合同的纯 JSON 方案：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Kimi 处理方案必须是一个 JSON 对象")
    return payload


def build_plan_prompt(
    *,
    requirement: str,
    summary: Mapping[str, Any],
    methods: tuple[Mapping[str, Any], ...],
    input_digest: str,
) -> str:
    """Serialize only the explicit outbound privacy whitelist."""
    payload = {
        "task": requirement,
        "anonymous_data_summary": dict(summary),
        "allowed_methods": list(methods),
        "input_digest": input_digest,
    }
    instructions = (
        "你是探地雷达处理方案规划器。根据用户目标和匿名统计，从 allowed_methods "
        "选择保守的处理链。只使用给定 method_id 和参数；无有效时间采样时禁止需要时间的滤波。"
        "步骤顺序必须为 drift→background→frequency→denoise→gain；每组最多一步，总计最多5步。"
        "不要把统计异常直接解释成地下目标，不要声称处理效果已验证。"
        "仅返回一个 JSON 对象，不要 Markdown、解释前言或额外字段。格式："
        '{"schema_version":"mygpr.agent_plan.v1","input_digest":"原样回显给定值",'
        '"summary":"字符串","steps":[{"method_id":"字符串","parameters":{},'
        '"reason":"字符串"}],"warnings":["字符串"]}。'
        "steps 可为空，但此时 warnings 必须说明原因。输入如下：\n"
    )
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prompt = instructions + serialized
    if len(prompt) > MAX_PLAN_PROMPT_CHARS:
        raise ValueError("Agent 请求超过安全长度上限；未截断或发送，请缩小需求或算法目录")
    return prompt


class KimiPlanGenerator:
    """One-shot model port; parsing and execution authority remain local."""

    model = KIMI_CODE_MODEL

    def __init__(self, bridge: KimiCodeCliBridge | None = None) -> None:
        self._bridge = bridge or KimiCodeCliBridge()

    def propose(
        self,
        *,
        requirement: str,
        summary: Mapping[str, Any],
        methods: tuple[Mapping[str, Any], ...],
        input_digest: str,
        cancel_event: Event | None,
    ) -> Mapping[str, Any]:
        prompt = build_plan_prompt(
            requirement=requirement,
            summary=summary,
            methods=methods,
            input_digest=input_digest,
        )
        response = self._bridge.run(prompt, cancel_event=cancel_event)
        return parse_plan_json(response.text)


__all__ = [
    "KimiPlanGenerator",
    "MAX_PLAN_PROMPT_CHARS",
    "build_plan_prompt",
    "parse_plan_json",
]
