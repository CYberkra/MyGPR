# -*- coding: utf-8 -*-
"""C 扫（水平时间/深度切片）网格化辅助模块。

纯 UI/数组层（numpy + scipy），不直接 import core/。
输出 payload 与 :class:`ui.widgets.depth_slice_view.DepthSliceView` 对齐：
- matrix: (nrows, ncols)，行序 = y 降序，列序 = x 升序（GIS 惯例）
- x_origin_m / y_origin_m: 首 cell 中心坐标（y_origin 为最高行的 y）
- cell_size_m: 网格步长（m）
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

_MODE_LABELS = {
    'rms': 'C 扫（RMS 能量）',
    'max_abs': 'C 扫（最大绝对振幅）',
    'mean_abs': 'C 扫（平均绝对振幅）',
}


def _track_xy(track: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """兼容常见 SpatialTrack 属性名，提取东向/北向坐标（m）。"""
    for x_attr, y_attr in (
        ('x', 'y'),
        ('east', 'north'),
        ('easting', 'northing'),
        ('xs', 'ys'),
    ):
        xv = getattr(track, x_attr, None)
        yv = getattr(track, y_attr, None)
        if xv is not None and yv is not None:
            xa = np.asarray(xv, dtype=np.float64).ravel()
            ya = np.asarray(yv, dtype=np.float64).ravel()
            if xa.size >= 2 and xa.size == ya.size:
                return xa, ya
    pts = getattr(track, 'points', None)
    if pts is not None:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
            return arr[:, 0], arr[:, 1]
    return None


def _slice_trace_values(matrix: np.ndarray, slice_frac: float,
                        window_frac: float, mode: str) -> np.ndarray:
    """沿时间/深度维按窗口聚合得到每道标量振幅。"""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    n_samp = mat.shape[0]
    center = float(np.clip(slice_frac, 0.0, 1.0)) * (n_samp - 1)
    half = max(0.5, float(np.clip(window_frac, 0.005, 0.5)) * n_samp * 0.5)
    lo = max(0, int(math.floor(center - half)))
    hi = min(n_samp, int(math.ceil(center + half)) + 1)
    if hi <= lo:
        hi = min(n_samp, lo + 1)
    win = mat[lo:hi, :]
    if mode == 'max_abs':
        return np.nanmax(np.abs(win), axis=0)
    if mode == 'mean_abs':
        return np.nanmean(np.abs(win), axis=0)
    return np.sqrt(np.nanmean(win * win, axis=0))


def build_cscan_grid(
    tracks: list[Any],
    matrices_by_line: dict[str, np.ndarray],
    *,
    slice_frac: float = 0.5,
    window_frac: float = 0.04,
    cell_size_m: float = 1.0,
    mode: str = 'rms',
    max_grid_dim: int = 240,
) -> dict[str, Any] | None:
    """将多条测线的指定时间/深度窗口振幅插值为 2D C-Scan 网格。"""
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    vs_list: list[np.ndarray] = []

    for track in tracks or ():
        lid = str(getattr(track, 'line_id', '') or '')
        mat = matrices_by_line.get(lid)
        if mat is None:
            continue
        xy = _track_xy(track)
        if xy is None:
            continue
        tx, ty = xy
        vals = _slice_trace_values(mat, slice_frac, window_frac, mode)
        if vals.size == 0:
            continue
        # 将轨迹重采样到矩阵道数（长度一致时零拷贝）
        if tx.size != vals.size:
            src_u = np.linspace(0.0, 1.0, tx.size)
            dst_u = np.linspace(0.0, 1.0, vals.size)
            tx = np.interp(dst_u, src_u, tx)
            ty = np.interp(dst_u, src_u, ty)
        valid = np.isfinite(tx) & np.isfinite(ty) & np.isfinite(vals)
        if np.any(valid):
            xs_list.append(tx[valid])
            ys_list.append(ty[valid])
            vs_list.append(vals[valid])

    if not xs_list:
        return None

    all_x = np.concatenate(xs_list)
    all_y = np.concatenate(ys_list)
    all_v = np.concatenate(vs_list)
    if all_x.size < 3:
        return None

    cell = max(0.05, float(cell_size_m or 1.0))
    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
    span_x = max(xmax - xmin, cell)
    span_y = max(ymax - ymin, cell)

    # 限制网格上限，保证拖动层位滑条时的交互帧率
    if span_x / cell > max_grid_dim or span_y / cell > max_grid_dim:
        cell = max(span_x / max_grid_dim, span_y / max_grid_dim)

    ncols = max(2, int(math.ceil(span_x / cell)) + 1)
    nrows = max(2, int(math.ceil(span_y / cell)) + 1)
    grid_x = xmin + np.arange(ncols, dtype=np.float64) * cell
    # 行序 = y 降序（与 DepthSliceView GIS 惯例一致）
    grid_y = ymax - np.arange(nrows, dtype=np.float64) * cell
    xx, yy = np.meshgrid(grid_x, grid_y)

    tree = cKDTree(np.column_stack((all_x, all_y)))
    k = min(8, all_x.size)
    dists, idxs = tree.query(np.column_stack((xx.ravel(), yy.ravel())), k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # 自适应掩膜：距最近测线点过远的角落保留 NaN，避免外推假象
    max_dist = max(cell * 6.0, 0.25 * max(span_x, span_y) / 6.0)
    near = dists[:, 0] <= max_dist
    safe_d = np.maximum(dists, 1e-6)
    weights = 1.0 / (safe_d * safe_d)
    interp = np.sum(weights * all_v[idxs], axis=1) / np.sum(weights, axis=1)
    interp[~near] = np.nan
    grid = interp.reshape(nrows, ncols)

    label = _MODE_LABELS.get(mode, 'C 扫切片')
    return {
        'matrix': grid,
        'x_origin_m': float(grid_x[0]),
        'y_origin_m': float(grid_y[0]),
        'cell_size_m': float(cell),
        'attribute': f'{label} · 层位 {int(round(slice_frac * 100))}%',
        'slice_frac': float(slice_frac),
        'point_count': int(all_x.size),
    }


def read_preview_matrices_for_lines(backend: Any, project_id: str,
                                    line_ids: list[str]) -> dict[str, np.ndarray]:
    """通过后端公共预览接口读取多条测线的 2D 数组（无侵入式）。"""
    result: dict[str, np.ndarray] = {}
    if backend is None or not project_id:
        return result
    reader = getattr(backend, 'read_line_preview', None) or getattr(backend, 'get_line_preview', None)
    if not callable(reader):
        return result
    for lid in line_ids or ():
        key = str(lid)
        if not key:
            continue
        try:
            payload = reader(project_id, key)
        except Exception:
            continue
        mat = None
        if isinstance(payload, dict):
            mat = payload.get('matrix')
        else:
            mat = getattr(payload, 'matrix', None)
        if mat is not None:
            arr = np.asarray(mat, dtype=np.float64)
            if arr.ndim == 2 and arr.size > 0:
                result[key] = arr
    return result
