#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure domain 1D/2D layered velocity models for GPR time-depth conversion and migration."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from mygpr.domain.velocity.errors import VelocityAnalysisError

C_M_PER_NS = 0.299792458
_MAX_VELOCITY_M_NS = 0.305  # allow tiny tolerance above vacuum c for numerical inputs


def _validate_velocity(v_m_ns: float, context: str = "velocity") -> float:
    val = float(v_m_ns)
    if not math.isfinite(val) or val <= 0.0 or val > _MAX_VELOCITY_M_NS:
        raise VelocityAnalysisError(
            f"{context} must be in (0, {_MAX_VELOCITY_M_NS}] m/ns, got {v_m_ns!r}"
        )
    return val


@dataclass(frozen=True, slots=True)
class VelocityLayer:
    """Single depth/time interval velocity layer (two-way travel time top boundary)."""

    t_top_ns: float
    v_m_ns: float
    label: str = ""

    def __post_init__(self) -> None:
        t_val = float(self.t_top_ns)
        if not math.isfinite(t_val) or t_val < 0.0:
            raise VelocityAnalysisError(f"t_top_ns must be finite and >= 0, got {self.t_top_ns!r}")
        _validate_velocity(self.v_m_ns, "v_m_ns")

    @property
    def dielectric_constant(self) -> float:
        return (C_M_PER_NS / float(self.v_m_ns)) ** 2

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "t_top_ns": float(self.t_top_ns),
            "v_m_ns": float(self.v_m_ns),
        }
        if self.label:
            payload["label"] = str(self.label)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VelocityLayer:
        if "v_m_ns" in payload:
            v = float(payload["v_m_ns"])
        elif "eps_r" in payload or "dielectric_constant" in payload:
            eps = float(payload.get("eps_r", payload.get("dielectric_constant")))
            if not math.isfinite(eps) or eps < 1.0:
                raise VelocityAnalysisError(f"dielectric_constant must be >= 1.0, got {eps!r}")
            v = C_M_PER_NS / math.sqrt(eps)
        else:
            raise VelocityAnalysisError("VelocityLayer requires 'v_m_ns' or 'eps_r'")
        return cls(
            t_top_ns=float(payload.get("t_top_ns", 0.0)),
            v_m_ns=v,
            label=str(payload.get("label", "") or ""),
        )


def _normalize_layers(layers: Sequence[VelocityLayer]) -> tuple[VelocityLayer, ...]:
    if not layers:
        raise VelocityAnalysisError("Velocity model requires at least one layer")
    ordered = tuple(sorted(layers, key=lambda item: float(item.t_top_ns)))
    for prev, curr in zip(ordered, ordered[1:]):
        if curr.t_top_ns <= prev.t_top_ns:
            raise VelocityAnalysisError(
                f"Velocity layers must have strictly increasing t_top_ns: "
                f"{prev.t_top_ns} vs {curr.t_top_ns}"
            )
    return ordered


@dataclass(frozen=True, slots=True)
class VelocityModel1D:
    """1D vertically varying GPR velocity model v(t) in two-way travel time."""

    layers: tuple[VelocityLayer, ...]
    interpolation: str = "step"  # "step" (piecewise constant) or "linear"

    def __post_init__(self) -> None:
        if self.interpolation not in ("step", "linear"):
            raise VelocityAnalysisError(
                f"interpolation must be 'step' or 'linear', got {self.interpolation!r}"
            )
        normalized = _normalize_layers(self.layers)
        object.__setattr__(self, "layers", normalized)

    @classmethod
    def from_constant(cls, v_m_ns: float, label: str = "homogeneous") -> VelocityModel1D:
        return cls(layers=(VelocityLayer(t_top_ns=0.0, v_m_ns=v_m_ns, label=label),))

    @classmethod
    def from_dielectric_layers(
        cls,
        pairs: Sequence[tuple[float, float]],
        *,
        interpolation: str = "step",
    ) -> VelocityModel1D:
        layers = []
        for t_top_ns, eps_r in pairs:
            eps = float(eps_r)
            if not math.isfinite(eps) or eps < 1.0:
                raise VelocityAnalysisError(f"dielectric constant must be >= 1.0, got {eps_r!r}")
            layers.append(VelocityLayer(t_top_ns=float(t_top_ns), v_m_ns=C_M_PER_NS / math.sqrt(eps)))
        return cls(layers=tuple(layers), interpolation=interpolation)

    @classmethod
    def from_dix_rms(
        cls,
        t_ns: Sequence[float],
        v_rms_m_ns: Sequence[float],
    ) -> VelocityModel1D:
        """Convert (t_i, v_rms_i) picks into a 1D interval velocity model via Dix formula."""
        if len(t_ns) != len(v_rms_m_ns) or len(t_ns) == 0:
            raise VelocityAnalysisError("t_ns and v_rms_m_ns must be non-empty and have equal length")
        pairs = sorted(zip((float(t) for t in t_ns), (float(v) for v in v_rms_m_ns)), key=lambda p: p[0])
        layers: list[VelocityLayer] = []
        prev_t = 0.0
        prev_v2t = 0.0
        for idx, (t_i, v_i) in enumerate(pairs):
            if not math.isfinite(t_i) or t_i <= prev_t:
                raise VelocityAnalysisError(f"Dix times must be strictly increasing and > 0, got {t_i!r}")
            _validate_velocity(v_i, f"v_rms[{idx}]")
            v2t = (v_i ** 2) * t_i
            numerator = v2t - prev_v2t
            dt = t_i - prev_t
            if numerator <= 0.0:
                raise VelocityAnalysisError(
                    f"Non-physical Dix inversion at t={t_i} ns: v_rms^2*t decreased ({v2t:.6g} <= {prev_v2t:.6g})"
                )
            v_int = math.sqrt(numerator / dt)
            _validate_velocity(v_int, f"Dix interval velocity at layer {idx}")
            layers.append(VelocityLayer(t_top_ns=prev_t, v_m_ns=v_int, label=f"dix_layer_{idx + 1}"))
            prev_t = t_i
            prev_v2t = v2t
        return cls(layers=tuple(layers), interpolation="step")

    def interval_velocity_at(self, t_ns: np.ndarray | Sequence[float]) -> np.ndarray:
        """Evaluate interval velocity v_int(t) in m/ns at two-way travel times t_ns."""
        t = np.asarray(t_ns, dtype=np.float64)
        knots_t = np.array([layer.t_top_ns for layer in self.layers], dtype=np.float64)
        knots_v = np.array([layer.v_m_ns for layer in self.layers], dtype=np.float64)
        if self.interpolation == "linear":
            return np.interp(t, knots_t, knots_v, left=knots_v[0], right=knots_v[-1])
        idx = np.searchsorted(knots_t, t, side="right") - 1
        idx = np.clip(idx, 0, len(knots_v) - 1)
        return knots_v[idx]

    def time_to_depth(self, t_ns: np.ndarray | Sequence[float]) -> np.ndarray:
        """Exact two-way travel time to depth conversion z(t) = 0.5 * integral_0^t v(tau) dtau."""
        t = np.asarray(t_ns, dtype=np.float64)
        if t.size == 0:
            return np.zeros_like(t, dtype=np.float64)
        knots_t = np.array([layer.t_top_ns for layer in self.layers], dtype=np.float64)
        knots_v = np.array([layer.v_m_ns for layer in self.layers], dtype=np.float64)

        # Build breakpoints starting from 0.0
        if knots_t[0] > 0.0:
            bp_t = np.concatenate(([0.0], knots_t))
            bp_v = np.concatenate(([knots_v[0]], knots_v))
        else:
            bp_t = knots_t
            bp_v = knots_v

        z_out = np.zeros_like(t, dtype=np.float64)
        # Precompute cumulative depth at each breakpoint
        bp_z = np.zeros_like(bp_t, dtype=np.float64)
        for i in range(len(bp_t) - 1):
            dt_seg = bp_t[i + 1] - bp_t[i]
            if self.interpolation == "linear":
                bp_z[i + 1] = bp_z[i] + 0.5 * 0.5 * (bp_v[i] + bp_v[i + 1]) * dt_seg
            else:
                bp_z[i + 1] = bp_z[i] + 0.5 * bp_v[i] * dt_seg

        positive = t > 0.0
        if not np.any(positive):
            return z_out

        tp = t[positive]
        seg = np.clip(np.searchsorted(bp_t, tp, side="right") - 1, 0, len(bp_t) - 1)
        dt_rem = tp - bp_t[seg]
        if self.interpolation == "linear":
            v_start = bp_v[seg]
            v_end = np.interp(tp, bp_t, bp_v, left=bp_v[0], right=bp_v[-1])
            z_out[positive] = bp_z[seg] + 0.25 * (v_start + v_end) * dt_rem
        else:
            z_out[positive] = bp_z[seg] + 0.5 * bp_v[seg] * dt_rem
        return z_out

    def depth_to_time(self, z_m: np.ndarray | Sequence[float]) -> np.ndarray:
        """Inverse depth-to-time mapping t(z) in ns."""
        z = np.asarray(z_m, dtype=np.float64)
        if z.size == 0:
            return np.zeros_like(z, dtype=np.float64)
        knots_t = np.array([layer.t_top_ns for layer in self.layers], dtype=np.float64)
        knots_v = np.array([layer.v_m_ns for layer in self.layers], dtype=np.float64)
        if knots_t[0] > 0.0:
            bp_t = np.concatenate(([0.0], knots_t))
            bp_v = np.concatenate(([knots_v[0]], knots_v))
        else:
            bp_t = knots_t
            bp_v = knots_v

        bp_z = self.time_to_depth(bp_t)
        t_out = np.zeros_like(z, dtype=np.float64)
        positive = z > 0.0
        if not np.any(positive):
            return t_out

        zp = z[positive]
        if self.interpolation == "step":
            seg = np.clip(np.searchsorted(bp_z, zp, side="right") - 1, 0, len(bp_z) - 1)
            dz_rem = zp - bp_z[seg]
            t_out[positive] = bp_t[seg] + 2.0 * dz_rem / bp_v[seg]
            return t_out

        # Linear velocity: solve quadratic per segment or dense monotonic interpolation
        max_z = float(np.max(zp))
        v_min = float(np.min(bp_v))
        t_hi = max(float(bp_t[-1]) + 2.0 * max(0.0, max_z - float(bp_z[-1])) / v_min, float(bp_t[-1]) + 1.0)
        grid_t = np.unique(np.concatenate((bp_t, np.linspace(0.0, t_hi, 2048))))
        grid_z = self.time_to_depth(grid_t)
        t_out[positive] = np.interp(zp, grid_z, grid_t)
        return t_out

    def rms_velocity_at(self, t_ns: np.ndarray | Sequence[float]) -> np.ndarray:
        """Exact Dix RMS velocity v_rms(t) = sqrt((1/t) * integral_0^t v_int(tau)^2 dtau)."""
        t = np.asarray(t_ns, dtype=np.float64)
        if t.size == 0:
            return np.zeros_like(t, dtype=np.float64)
        knots_t = np.array([layer.t_top_ns for layer in self.layers], dtype=np.float64)
        knots_v = np.array([layer.v_m_ns for layer in self.layers], dtype=np.float64)
        if knots_t[0] > 0.0:
            bp_t = np.concatenate(([0.0], knots_t))
            bp_v = np.concatenate(([knots_v[0]], knots_v))
        else:
            bp_t = knots_t
            bp_v = knots_v

        bp_int = np.zeros_like(bp_t, dtype=np.float64)
        for i in range(len(bp_t) - 1):
            dt_seg = bp_t[i + 1] - bp_t[i]
            if self.interpolation == "linear":
                v0, v1 = bp_v[i], bp_v[i + 1]
                bp_int[i + 1] = bp_int[i] + dt_seg * (v0 * v0 + v0 * v1 + v1 * v1) / 3.0
            else:
                bp_int[i + 1] = bp_int[i] + dt_seg * (bp_v[i] ** 2)

        v_rms = np.full_like(t, bp_v[0], dtype=np.float64)
        positive = t > 0.0
        if not np.any(positive):
            return v_rms

        tp = t[positive]
        seg = np.clip(np.searchsorted(bp_t, tp, side="right") - 1, 0, len(bp_t) - 1)
        dt_rem = tp - bp_t[seg]
        if self.interpolation == "linear":
            v0 = bp_v[seg]
            v1 = np.interp(tp, bp_t, bp_v, left=bp_v[0], right=bp_v[-1])
            cum_int = bp_int[seg] + dt_rem * (v0 * v0 + v0 * v1 + v1 * v1) / 3.0
        else:
            cum_int = bp_int[seg] + dt_rem * (bp_v[seg] ** 2)
        v_rms[positive] = np.sqrt(np.maximum(cum_int / tp, 1e-12))
        return v_rms

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "1d",
            "interpolation": self.interpolation,
            "layers": [layer.to_dict() for layer in self.layers],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VelocityModel1D:
        raw_layers = payload.get("layers")
        if not isinstance(raw_layers, Sequence) or not raw_layers:
            raise VelocityAnalysisError("1D velocity model requires non-empty 'layers' list")
        layers = tuple(VelocityLayer.from_dict(item) for item in raw_layers)
        return cls(
            layers=layers,
            interpolation=str(payload.get("interpolation", "step") or "step"),
        )


@dataclass(frozen=True, slots=True)
class VelocityControlProfile:
    """1D velocity profile anchored at lateral survey distance x_m."""

    x_m: float
    model: VelocityModel1D

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.x_m)):
            raise VelocityAnalysisError(f"x_m must be finite, got {self.x_m!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_m": float(self.x_m),
            "layers": [layer.to_dict() for layer in self.model.layers],
        }


@dataclass(frozen=True, slots=True)
class VelocityModel2D:
    """2D laterally and vertically varying GPR velocity model v(t, x)."""

    profiles: tuple[VelocityControlProfile, ...]
    interpolation: str = "step"

    def __post_init__(self) -> None:
        if not self.profiles:
            raise VelocityAnalysisError("2D velocity model requires at least one control profile")
        if self.interpolation not in ("step", "linear"):
            raise VelocityAnalysisError(
                f"interpolation must be 'step' or 'linear', got {self.interpolation!r}"
            )
        ordered = tuple(sorted(self.profiles, key=lambda p: float(p.x_m)))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.x_m <= prev.x_m:
                raise VelocityAnalysisError(
                    f"2D control profiles must have strictly increasing x_m: {prev.x_m} vs {curr.x_m}"
                )
        object.__setattr__(self, "profiles", ordered)

    def _lateral_interpolate_matrix(
        self,
        t_ns: np.ndarray,
        x_m: np.ndarray,
        evaluator: str,
    ) -> np.ndarray:
        t = np.asarray(t_ns, dtype=np.float64)
        x = np.asarray(x_m, dtype=np.float64)
        ctrl_x = np.array([p.x_m for p in self.profiles], dtype=np.float64)
        # (n_ctrl, nt)
        ctrl_vals = np.vstack([getattr(p.model, evaluator)(t) for p in self.profiles])
        if len(self.profiles) == 1:
            return np.repeat(ctrl_vals[0][:, None], x.size, axis=1)

        out = np.empty((t.size, x.size), dtype=np.float64)
        # Vectorized linear interpolation along x with endpoint clamping
        x_clipped = np.clip(x, ctrl_x[0], ctrl_x[-1])
        hi = np.clip(np.searchsorted(ctrl_x, x_clipped, side="right"), 1, len(ctrl_x) - 1)
        lo = hi - 1
        denom = np.maximum(ctrl_x[hi] - ctrl_x[lo], 1e-12)
        w = (x_clipped - ctrl_x[lo]) / denom  # (nx,)
        out = (1.0 - w[None, :]) * ctrl_vals[lo].T + w[None, :] * ctrl_vals[hi].T
        return out

    def velocity_grid(self, t_ns: np.ndarray | Sequence[float], x_m: np.ndarray | Sequence[float]) -> np.ndarray:
        """Evaluate (nt, nx) interval velocity grid v(t, x) in m/ns."""
        return self._lateral_interpolate_matrix(
            np.asarray(t_ns, dtype=np.float64),
            np.asarray(x_m, dtype=np.float64),
            "interval_velocity_at",
        )

    def rms_velocity_grid(self, t_ns: np.ndarray | Sequence[float], x_m: np.ndarray | Sequence[float]) -> np.ndarray:
        """Evaluate (nt, nx) Dix RMS velocity grid v_rms(t, x) in m/ns."""
        return self._lateral_interpolate_matrix(
            np.asarray(t_ns, dtype=np.float64),
            np.asarray(x_m, dtype=np.float64),
            "rms_velocity_at",
        )

    def time_to_depth_grid(self, t_ns: np.ndarray | Sequence[float], x_m: np.ndarray | Sequence[float]) -> np.ndarray:
        """Evaluate (nt, nx) depth grid z(t, x) in meters via exact per-column integration."""
        return self._lateral_interpolate_matrix(
            np.asarray(t_ns, dtype=np.float64),
            np.asarray(x_m, dtype=np.float64),
            "time_to_depth",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "2d",
            "interpolation": self.interpolation,
            "profiles": [p.to_dict() for p in self.profiles],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VelocityModel2D:
        interp = str(payload.get("interpolation", "step") or "step")
        raw_profiles = payload.get("profiles")
        if not isinstance(raw_profiles, Sequence) or not raw_profiles:
            raise VelocityAnalysisError("2D velocity model requires non-empty 'profiles' list")
        profiles = []
        for item in raw_profiles:
            model_1d = VelocityModel1D.from_dict(
                {"layers": item.get("layers"), "interpolation": interp}
            )
            profiles.append(VelocityControlProfile(x_m=float(item["x_m"]), model=model_1d))
        return cls(profiles=tuple(profiles), interpolation=interp)


def parse_velocity_model(spec: Any) -> VelocityModel1D | VelocityModel2D | None:
    """Parse JSON string, mapping, or model instance into VelocityModel1D/2D (None if empty)."""
    if spec is None:
        return None
    if isinstance(spec, (VelocityModel1D, VelocityModel2D)):
        return spec
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return None
        try:
            spec = json.loads(text)
        except json.JSONDecodeError as exc:
            raise VelocityAnalysisError(f"Invalid velocity_model JSON: {exc}") from exc
    if not isinstance(spec, Mapping):
        raise VelocityAnalysisError(f"Unsupported velocity_model type: {type(spec).__name__}")

    kind = str(spec.get("type", "") or "").strip().lower()
    if kind == "2d" or ("profiles" in spec and kind != "1d"):
        return VelocityModel2D.from_dict(spec)
    return VelocityModel1D.from_dict(spec)


__all__ = [
    "C_M_PER_NS",
    "VelocityControlProfile",
    "VelocityLayer",
    "VelocityModel1D",
    "VelocityModel2D",
    "parse_velocity_model",
]
