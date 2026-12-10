"""Stable contracts for anonymous data analysis and validated Agent plans."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping


AGENT_PLAN_SCHEMA = "mygpr.agent_plan.v1"


def _identifier(value: Any, name: str, *, required: bool = True) -> str:
    text = str(value or "").strip()
    if required and not text:
        raise ValueError(f"{name} must not be empty")
    return text


def _ratio(value: float, name: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    return number


@dataclass(frozen=True, slots=True)
class AgentInputRef:
    """Local-only identity of a persisted input; never serialized for a model."""

    project_id: str
    line_id: str
    artifact_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_id", _identifier(self.project_id, "project_id"))
        object.__setattr__(self, "line_id", _identifier(self.line_id, "line_id"))
        object.__setattr__(self, "artifact_id", _identifier(
            self.artifact_id, "artifact_id", required=False))

    @property
    def is_original(self) -> bool:
        return not self.artifact_id


@dataclass(frozen=True, slots=True)
class AgentDataSummary:
    """Explicit privacy whitelist describing a bounded statistical sample."""

    sample_count: int
    trace_count: int
    dtype: str
    analyzed_samples: int
    analyzed_traces: int
    evaluated_values: int
    time_window_ns: float | None = None
    time_sampling_ns: float | None = None
    length_m: float | None = None
    trace_interval_m: float | None = None
    dielectric_constant: float | None = None
    nan_ratio: float = 0.0
    inf_ratio: float = 0.0
    zero_trace_ratio: float = 0.0
    low_energy_trace_ratio: float = 0.0
    amplitude_abs_p01: float | None = None
    amplitude_abs_p50: float | None = None
    amplitude_abs_p95: float | None = None
    amplitude_abs_p99: float | None = None
    late_early_energy_ratio: float | None = None
    adjacent_trace_similarity: float | None = None
    background_strength_ratio: float | None = None
    low_frequency_energy_ratio: float | None = None
    trajectory_available: bool = False
    elevation_available: bool = False
    local_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("sample_count", "trace_count", "analyzed_samples", "analyzed_traces"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.analyzed_samples > self.sample_count or self.analyzed_traces > self.trace_count:
            raise ValueError("analyzed dimensions must not exceed source dimensions")
        if self.evaluated_values <= 0:
            raise ValueError("evaluated_values must be positive")
        for name in ("nan_ratio", "inf_ratio", "zero_trace_ratio", "low_energy_trace_ratio"):
            object.__setattr__(self, name, _ratio(getattr(self, name), name))
        object.__setattr__(self, "dtype", _identifier(self.dtype, "dtype"))
        object.__setattr__(self, "local_warnings", tuple(
            str(item)[:500] for item in self.local_warnings if str(item).strip()))

    @property
    def sampled(self) -> bool:
        return (self.analyzed_samples, self.analyzed_traces) != (
            self.sample_count, self.trace_count)

    def to_public_dict(self) -> dict[str, Any]:
        """Return the complete outbound whitelist; no local identity is present."""
        return {
            "sample_count": self.sample_count,
            "trace_count": self.trace_count,
            "dtype": self.dtype,
            "analyzed_samples": self.analyzed_samples,
            "analyzed_traces": self.analyzed_traces,
            "sampled": self.sampled,
            "evaluated_values": self.evaluated_values,
            "time_window_ns": self.time_window_ns,
            "time_sampling_ns": self.time_sampling_ns,
            "length_m": self.length_m,
            "trace_interval_m": self.trace_interval_m,
            "dielectric_constant": self.dielectric_constant,
            "nan_ratio": self.nan_ratio,
            "inf_ratio": self.inf_ratio,
            "zero_trace_ratio": self.zero_trace_ratio,
            "low_energy_trace_ratio": self.low_energy_trace_ratio,
            "amplitude_abs_p01": self.amplitude_abs_p01,
            "amplitude_abs_p50": self.amplitude_abs_p50,
            "amplitude_abs_p95": self.amplitude_abs_p95,
            "amplitude_abs_p99": self.amplitude_abs_p99,
            "late_early_energy_ratio": self.late_early_energy_ratio,
            "adjacent_trace_similarity": self.adjacent_trace_similarity,
            "background_strength_ratio": self.background_strength_ratio,
            "low_frequency_energy_ratio": self.low_frequency_energy_ratio,
            "trajectory_available": self.trajectory_available,
            "elevation_available": self.elevation_available,
            "local_warnings": list(self.local_warnings),
        }


@dataclass(frozen=True, slots=True)
class AgentPlanStep:
    method_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "method_id", _identifier(self.method_id, "method_id"))
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters or {})))
        object.__setattr__(self, "reason", str(self.reason).strip())


@dataclass(frozen=True, slots=True)
class AgentPlan:
    """A model proposal validated and bound to one exact local input."""

    input_ref: AgentInputRef
    input_version: str
    input_digest: str
    summary: str
    steps: tuple[AgentPlanStep, ...]
    warnings: tuple[str, ...]
    data_summary: AgentDataSummary
    model: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_version", _identifier(
            self.input_version, "input_version"))
        object.__setattr__(self, "input_digest", _identifier(
            self.input_digest, "input_digest"))
        object.__setattr__(self, "summary", str(self.summary).strip())
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "warnings", tuple(str(item) for item in self.warnings))


@dataclass(frozen=True, slots=True)
class AgentProjectContext:
    """Read-only project options used by the desktop selector."""

    project_id: str
    project_name: str
    line_ids: tuple[str, ...]
    line_names: Mapping[str, str]
    artifact_ids: Mapping[str, tuple[str, ...]]
    artifact_names: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_id", _identifier(self.project_id, "project_id"))
        object.__setattr__(self, "project_name", str(self.project_name or self.project_id))
        object.__setattr__(self, "line_ids", tuple(self.line_ids))
        object.__setattr__(self, "line_names", MappingProxyType(dict(self.line_names)))
        object.__setattr__(self, "artifact_ids", MappingProxyType({
            str(key): tuple(value) for key, value in self.artifact_ids.items()}))
        object.__setattr__(self, "artifact_names", MappingProxyType(dict(self.artifact_names)))


__all__ = [
    "AGENT_PLAN_SCHEMA",
    "AgentDataSummary",
    "AgentInputRef",
    "AgentPlan",
    "AgentPlanStep",
    "AgentProjectContext",
]
