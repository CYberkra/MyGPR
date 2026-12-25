"""Conservative algorithm capabilities exposed to the M1 planning model."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

from mygpr.domain.processing.models import ProcessingMethodDescriptor


@dataclass(frozen=True, slots=True)
class AgentMethodRule:
    stage: int
    group: str
    purpose: str
    risk: str
    requires_time_axis: bool = False


AGENT_METHOD_RULES: Mapping[str, AgentMethodRule] = {
    "dewow": AgentMethodRule(
        10, "drift", "抑制单道低频基线漂移", "窗口过小会削弱真实低频反射"),
    "subtracting_average_2D": AgentMethodRule(
        20, "background", "抑制跨道一致的平均背景", "可能同时减去水平真实反射"),
    "median_background_2D": AgentMethodRule(
        20, "background", "以中值背景抑制相干部位并降低异常道影响", "可能削弱连续水平目标"),
    "frequency_filter_1d": AgentMethodRule(
        30, "frequency", "按有效时间采样抑制频带外噪声", "错误频带会损伤有效信号", True),
    "trace_median_filter": AgentMethodRule(
        40, "denoise", "沿道间方向抑制孤立异常", "窗口过大会降低横向分辨率"),
    "trace_savgol_filter": AgentMethodRule(
        40, "denoise", "沿道间方向做局部多项式平滑", "可能平滑掉窄小或突变目标"),
    "gaussian_smoothing": AgentMethodRule(
        40, "denoise", "按时间或道间方向做高斯平滑", "会削弱高频和横向细节"),
    "running_average_2D": AgentMethodRule(
        40, "denoise", "沿道间方向做滑动平均", "窗口过大会模糊横向变化"),
    "energy_decay_gain": AgentMethodRule(
        50, "gain", "补偿随时间衰减的中位能量", "会同时放大深部噪声，不能恢复已丢失信息"),
    "agcGain": AgentMethodRule(
        50, "gain", "平衡单道局部能量以显示弱信号", "改变相对振幅，不适合直接做定量振幅解释"),
    "amplitude_scale": AgentMethodRule(
        50, "gain", "执行确定的缩放或归一化", "归一化会改变跨成果振幅可比性"),
}

_GROUP_ORDER = ("drift", "background", "frequency", "denoise", "gain")


def public_method_catalog(
    descriptors: Sequence[ProcessingMethodDescriptor],
) -> tuple[dict[str, Any], ...]:
    """Build compact model-facing metadata from actual processing descriptors."""
    public: list[dict[str, Any]] = []
    for descriptor in descriptors:
        rule = AGENT_METHOD_RULES.get(descriptor.method_id)
        if rule is None or descriptor.visibility != "public":
            continue
        parameters = {
            str(name): {
                key: value for key, value in dict(spec or {}).items()
                if key in {"type", "default", "min", "max", "choices", "options"}
            }
            for name, spec in descriptor.parameter_schema.items()
        }
        public.append({
            "method_id": descriptor.method_id,
            "display_name": descriptor.name,
            "category": descriptor.category,
            "maturity": "stable",
            "purpose": rule.purpose,
            "risk": rule.risk,
            "stage": rule.stage,
            "group": rule.group,
            "requires_time_axis": rule.requires_time_axis,
            "parameters": parameters,
        })
    return tuple(sorted(public, key=lambda item: (item["stage"], item["method_id"])))


def public_digest(summary: Mapping[str, Any], methods: Sequence[Mapping[str, Any]]) -> str:
    """Bind a proposal to the exact anonymous summary and method catalog."""
    encoded = json.dumps(
        {"summary": dict(summary), "methods": list(methods)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "AGENT_METHOD_RULES",
    "AgentMethodRule",
    "_GROUP_ORDER",
    "public_digest",
    "public_method_catalog",
]
