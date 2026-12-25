"""Layered time→depth conversion for airborne GPR.

雷达波从空中天线到地下目标要穿过两层介质：空气层（εr=1，波速≈c）
与地下层（εr=9，波速=c/3）。把双程时间直接按单一 εr 换算会把浅部
深度算错——全程用 9 会压扁空气段，全程用 1 会把地下深度放大约 3 倍。
本模块先扣除空气段双程时间，再按地下 εr 把剩余时间换算成地下深度。

深度以地表为 0；空气段（t ≤ t_air）对应深度 ≤ 0，返回 0，不进入
地下图层。纯数学、不依赖 core，供 application 层直接复用。
"""
from __future__ import annotations

import math

import numpy as np

SPEED_OF_LIGHT_M_PER_NS = 0.299792458
AIR_RELATIVE_PERMITTIVITY = 1.0

__all__ = [
    "AIR_RELATIVE_PERMITTIVITY",
    "SPEED_OF_LIGHT_M_PER_NS",
    "air_two_way_time_ns",
    "depth_to_time_layered",
    "time_to_depth_layered",
]


def air_two_way_time_ns(
    height_m: float,
    *,
    air_relative_permittivity: float = AIR_RELATIVE_PERMITTIVITY,
) -> float:
    """天线离地高度 → 空气段双程时间（ns）。

    ``t_air = 2h / v``，其中 ``v = c / sqrt(εr_air)``。高度为负或非有限
    值时按 0 处理（等价于天线贴地，即单一地下介质换算）。
    """
    eps = max(float(air_relative_permittivity), 1.0)
    height = float(height_m)
    if not math.isfinite(height) or height <= 0.0:
        return 0.0
    velocity_m_per_ns = SPEED_OF_LIGHT_M_PER_NS / math.sqrt(eps)
    return 2.0 * height / velocity_m_per_ns


def time_to_depth_layered(
    time_axis_ns,
    *,
    dielectric_constant: float = 9.0,
    air_relative_permittivity: float = AIR_RELATIVE_PERMITTIVITY,
    air_two_way_time_ns: float = 0.0,
) -> np.ndarray:
    """分层时间→深度：扣除空气段双程时间后按地下 εr 换算。

    与 :func:`core.gpr_data_model.time_to_depth_axis` 的单一 εr 公式保持
    同一量纲（``d = t·c / (2√εr)``），只是先减掉空气段双程时间。结果以
    地表为 0，空气段返回 0。
    """
    times = np.asarray(time_axis_ns, dtype=np.float32)
    eps_ground = max(float(dielectric_constant), 1.0)
    t_air = max(float(air_two_way_time_ns), 0.0)
    two_way_velocity = SPEED_OF_LIGHT_M_PER_NS / (2.0 * math.sqrt(eps_ground))
    below = np.maximum(times - t_air, 0.0)
    return (below * two_way_velocity).astype(np.float32)


def depth_to_time_layered(
    depth_axis_m,
    *,
    dielectric_constant: float = 9.0,
    air_two_way_time_ns: float = 0.0,
) -> np.ndarray:
    """分层深度→双程时间（:func:`time_to_depth_layered` 的逆换算）。

    地下深度以地表为 0：``t_total = t_air + d · 2√εr / c``。空气段由
    ``air_two_way_time_ns`` 单独承担（其 εr 只影响 ``t_air`` 的求法，不进入
    地下段的斜率），所以这里不需要空气 εr 参数。
    """
    depths = np.asarray(depth_axis_m, dtype=np.float32)
    eps_ground = max(float(dielectric_constant), 1.0)
    t_air = max(float(air_two_way_time_ns), 0.0)
    two_way_slowness = 2.0 * math.sqrt(eps_ground) / SPEED_OF_LIGHT_M_PER_NS
    return (t_air + np.maximum(depths, 0.0) * two_way_slowness).astype(np.float32)
