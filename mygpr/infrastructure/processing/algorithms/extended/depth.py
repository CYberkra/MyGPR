#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深度转换与标定（支持常速、1D 分层速度模型与 2D 横向变速模型）。"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from mygpr.domain.velocity.velocity_model import (
    VelocityModel1D,
    VelocityModel2D,
    parse_velocity_model,
)


def _resolve_distance_axis(nx: int, kwargs: dict) -> np.ndarray:
    axis = kwargs.get("distance_axis_m")
    if axis is None:
        header = kwargs.get("_header_info") or kwargs.get("header_info") or {}
        axis = header.get("distance_axis_m")
    if axis is not None:
        arr = np.asarray(axis, dtype=np.float64)
        if arr.shape == (nx,) and np.all(np.isfinite(arr)):
            return arr
    dx = float(kwargs.get("dx", 0.05) or 0.05)
    return np.arange(nx, dtype=np.float64) * dx


def method_time_to_depth(data, dt=0.1, v=0.10, dz=0.02, velocity_model="", **kwargs):
    """深度转换与标定。

    - ``velocity_model`` 为空时：沿用常速 ``v``（m/ns）进行时深转换。
    - ``velocity_model`` 为 1D 分层模型（JSON/dict/VelocityModel1D）时：
      按精确积分 ``z(t) = 0.5 * integral v(tau) dtau`` 重采样到等间距深度网格。
    - ``velocity_model`` 为 2D 变速模型（JSON/dict/VelocityModel2D）时：
      按测线横向距离 ``distance_axis_m`` 逐道计算 ``z(t, x)`` 并重采样到统一深度网格。
    """
    arr = np.asarray(data, dtype=np.float64)
    ny, nx = arr.shape
    t = np.arange(ny, dtype=np.float64) * float(dt)
    model = parse_velocity_model(velocity_model)

    if model is None:
        z_old = t * float(v) / 2.0
        z_max = float(z_old[-1]) if ny > 0 else 0.0
        num_z = int(z_max / dz) + 1 if dz > 0 else ny
        z_new = np.linspace(0.0, z_max, max(num_z, 1))
        f = interp1d(z_old, arr, axis=0, bounds_error=False, fill_value=0.0)
        depth_data = f(z_new)
        return depth_data, {"is_depth": True, "z_max": z_max, "velocity_model_type": "constant"}

    if isinstance(model, VelocityModel1D):
        z_old = model.time_to_depth(t)
        z_max = float(z_old[-1]) if ny > 0 else 0.0
        num_z = int(z_max / dz) + 1 if dz > 0 else ny
        z_new = np.linspace(0.0, z_max, max(num_z, 1))
        f = interp1d(z_old, arr, axis=0, bounds_error=False, fill_value=0.0)
        depth_data = f(z_new)
        return depth_data, {
            "is_depth": True,
            "z_max": z_max,
            "velocity_model_type": "1d",
            "velocity_layers": len(model.layers),
        }

    # VelocityModel2D: trace-by-trace depth resampling onto common uniform z grid
    x_axis = _resolve_distance_axis(nx, kwargs)
    z_grid = model.time_to_depth_grid(t, x_axis)  # (ny, nx)
    z_max = float(np.max(z_grid[-1, :])) if ny > 0 and nx > 0 else 0.0
    num_z = int(z_max / dz) + 1 if dz > 0 else ny
    z_new = np.linspace(0.0, z_max, max(num_z, 1))
    depth_data = np.zeros((z_new.size, nx), dtype=np.float64)
    for col in range(nx):
        depth_data[:, col] = np.interp(z_new, z_grid[:, col], arr[:, col], left=0.0, right=0.0)
    return depth_data, {
        "is_depth": True,
        "z_max": z_max,
        "velocity_model_type": "2d",
        "velocity_profiles": len(model.profiles),
    }
