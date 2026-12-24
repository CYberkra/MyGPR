# -*- coding: utf-8 -*-
"""C 扫（水平时间/深度切片）网格化与真实后端数据读取模块。

纯 UI/数组层（numpy + scipy + ui.desktop_backend_facade），不直接 import core/。
输出 payload 与 :class:`ui.widgets.depth_slice_view.DepthSliceView` 对齐：
- matrix: (nrows, ncols)，行序 = y 降序，列序 = x 升序（GIS 惯例）
- x_origin_m / y_origin_m: 首 cell 中心坐标（y_origin 为最高行的 y）
- cell_size_m: 网格步长（m）
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import hilbert
from scipy.spatial import cKDTree

from ui.desktop_backend_facade import read_full_resolution_bscan

logger = logging.getLogger(__name__)

_C_M_PER_NS = 0.299792458

_MODE_LABELS = {
    'rms': 'C 扫（RMS 能量）',
    'max_abs': 'C 扫（最大绝对振幅）',
    'mean_abs': 'C 扫（平均绝对振幅）',
}


def compute_envelope(matrix: np.ndarray) -> np.ndarray:
    """沿时间/深度维计算 Hilbert 包络（瞬时振幅），用于更聚集的 C 扫成像。"""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        return mat
    return np.abs(hilbert(mat, axis=0))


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


def _thin_track_points(
    tx: np.ndarray,
    ty: np.ndarray,
    vals: np.ndarray,
    bin_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按空间格箱对沿线极密采样做均值抽稀，减弱平行测线 IDW 串珠条带。"""
    if tx.size <= 32 or bin_size <= 0.0:
        return tx, ty, vals
    ix = np.floor(tx / bin_size).astype(np.int64)
    iy = np.floor(ty / bin_size).astype(np.int64)
    keys = np.column_stack((ix, iy))
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if counts.size >= tx.size:
        return tx, ty, vals
    n_bins = counts.size
    bx = np.bincount(inv, weights=tx, minlength=n_bins) / counts
    by = np.bincount(inv, weights=ty, minlength=n_bins) / counts
    bv = np.bincount(inv, weights=vals, minlength=n_bins) / counts
    return bx, by, bv


def _masked_gaussian_smooth(grid: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """保留 NaN 边界的归一化高斯平滑，避免外缘零值污染。"""
    mask = np.isfinite(grid).astype(np.float64)
    if not np.any(mask):
        return grid
    data = np.where(np.isfinite(grid), grid, 0.0)
    num = gaussian_filter(data, sigma=sigma, mode='nearest')
    den = gaussian_filter(mask, sigma=sigma, mode='nearest')
    out = np.full_like(grid, np.nan, dtype=np.float64)
    valid = (mask > 0.5) & (den > 1e-6)
    out[valid] = num[valid] / den[valid]
    return out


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


def _normalize_line_values(vals: np.ndarray) -> np.ndarray:
    """按单测线稳健能量尺度归一化，消除航高/耦合差异引起的亮条带。"""
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return vals
    scale = float(np.median(finite))
    if not math.isfinite(scale) or scale <= 1e-9:
        scale = float(np.percentile(finite, 90))
    if not math.isfinite(scale) or scale <= 1e-9:
        return vals
    return vals / scale


def _common_time_window_ns(meta_by_line: dict[str, dict[str, Any]] | None) -> float:
    """返回参与切片测线的最大有效时窗（ns）；无物理时窗则返回 0。"""
    if not meta_by_line:
        return 0.0
    tws = [
        float(m.get('time_window_ns') or 0.0)
        for m in meta_by_line.values()
        if isinstance(m, dict) and float(m.get('time_window_ns') or 0.0) > 0.0
    ]
    return max(tws) if tws else 0.0


def _median_dielectric(meta_by_line: dict[str, dict[str, Any]] | None) -> float:
    """返回有效介电常数中位数（无则默认 9.0，仅用于显示估算深度）。"""
    if not meta_by_line:
        return 9.0
    eps = [
        float(m.get('dielectric_constant') or 0.0)
        for m in meta_by_line.values()
        if isinstance(m, dict) and float(m.get('dielectric_constant') or 0.0) > 0.0
    ]
    return float(np.median(eps)) if eps else 9.0


def build_cscan_grid(
    tracks: list[Any],
    matrices_by_line: dict[str, np.ndarray],
    *,
    slice_frac: float = 0.5,
    window_frac: float = 0.04,
    cell_size_m: float = 1.0,
    mode: str = 'rms',
    meta_by_line: dict[str, dict[str, Any]] | None = None,
    normalize_lines: bool = False,
    smooth: bool = True,
    max_grid_dim: int = 240,
) -> dict[str, Any] | None:
    """将多条测线的指定时间/深度窗口振幅插值为 2D C-Scan 网格。

    若 ``meta_by_line`` 中携带 ``time_window_ns``，则按统一的物理时间（ns）
    对齐各测线的切片层位；否则回退到采样百分比 ``slice_frac``。
    """
    max_tw_ns = _common_time_window_ns(meta_by_line)
    target_ns = max_tw_ns * float(np.clip(slice_frac, 0.0, 1.0)) if max_tw_ns > 0.0 else 0.0
    cell = max(0.05, float(cell_size_m or 1.0))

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

        line_meta = (meta_by_line or {}).get(lid) or {}
        line_tw = float(line_meta.get('time_window_ns') or 0.0)
        if max_tw_ns > 0.0 and line_tw > 0.0:
            if target_ns > line_tw:
                continue
            line_frac = target_ns / line_tw
            line_win_frac = (window_frac * max_tw_ns) / line_tw
        else:
            line_frac = slice_frac
            line_win_frac = window_frac

        vals = _slice_trace_values(mat, line_frac, line_win_frac, mode)
        if vals.size == 0:
            continue
        if normalize_lines:
            vals = _normalize_line_values(vals)
        if tx.size != vals.size:
            src_u = np.linspace(0.0, 1.0, tx.size)
            dst_u = np.linspace(0.0, 1.0, vals.size)
            tx = np.interp(dst_u, src_u, tx)
            ty = np.interp(dst_u, src_u, ty)
        valid = np.isfinite(tx) & np.isfinite(ty) & np.isfinite(vals)
        if np.any(valid):
            vx, vy, vv = tx[valid], ty[valid], vals[valid]
            if smooth:
                vx, vy, vv = _thin_track_points(vx, vy, vv, cell * 0.5)
            xs_list.append(vx)
            ys_list.append(vy)
            vs_list.append(vv)

    if not xs_list:
        return None

    all_x = np.concatenate(xs_list)
    all_y = np.concatenate(ys_list)
    all_v = np.concatenate(vs_list)
    if all_x.size < 3:
        return None

    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
    span_x = max(xmax - xmin, cell)
    span_y = max(ymax - ymin, cell)

    if span_x / cell > max_grid_dim or span_y / cell > max_grid_dim:
        cell = max(span_x / max_grid_dim, span_y / max_grid_dim)

    ncols = max(2, int(math.ceil(span_x / cell)) + 1)
    nrows = max(2, int(math.ceil(span_y / cell)) + 1)
    grid_x = xmin + np.arange(ncols, dtype=np.float64) * cell
    grid_y = ymax - np.arange(nrows, dtype=np.float64) * cell
    xx, yy = np.meshgrid(grid_x, grid_y)

    tree = cKDTree(np.column_stack((all_x, all_y)))
    k = min(8, all_x.size)
    dists, idxs = tree.query(np.column_stack((xx.ravel(), yy.ravel())), k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    max_dist = max(cell * 6.0, 0.25 * max(span_x, span_y) / 6.0)
    near = dists[:, 0] <= max_dist
    safe_d = np.maximum(dists, 1e-6)
    weights = 1.0 / (safe_d * safe_d)
    interp = np.sum(weights * all_v[idxs], axis=1) / np.sum(weights, axis=1)
    interp[~near] = np.nan
    grid = interp.reshape(nrows, ncols)
    if smooth:
        grid = _masked_gaussian_smooth(grid, sigma=0.8)

    label = _MODE_LABELS.get(mode, 'C 扫切片')
    if max_tw_ns > 0.0:
        eps_r = _median_dielectric(meta_by_line)
        v_m_ns = _C_M_PER_NS / math.sqrt(max(eps_r, 1.0))
        depth_m = v_m_ns * target_ns * 0.5
        attr = f'{label} · {target_ns:.1f} ns（≈ {depth_m:.2f} m）'
    else:
        depth_m = 0.0
        attr = f'{label} · 层位 {int(round(slice_frac * 100))}%'

    return {
        'matrix': grid,
        'x_origin_m': float(grid_x[0]),
        'y_origin_m': float(grid_y[0]),
        'cell_size_m': float(cell),
        'attribute': attr,
        'slice_frac': float(slice_frac),
        'slice_ns': float(target_ns),
        'max_tw_ns': float(max_tw_ns),
        'depth_m': float(depth_m),
        'point_count': int(all_x.size),
    }


def _pick_latest_artifact_id(backend: Any, project_id: str, line_id: str) -> str:
    """选取该测线最新的一条已处理产物 ID；无产物返回空串。"""
    lister = getattr(backend.projects, 'list_artifacts', None)
    if not callable(lister):
        return ''
    try:
        items = list(lister(project_id, line_id) or ())
    except Exception as exc:
        logger.warning('读取测线 %s 产物列表失败（项目 %s）: %s', line_id, project_id, exc)
        return ''
    if not items:
        return ''
    items_sorted = sorted(
        items,
        key=lambda a: str(getattr(a, 'created_at', '') or getattr(a, 'timestamp', '') or ''),
    )
    return str(getattr(items_sorted[-1], 'artifact_id', '') or '')


def read_cscan_sources(
    backend: Any,
    project_id: str,
    line_ids: list[str],
    *,
    source_mode: str = 'latest_artifact',
    cancel_requested=None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """通过真实的 ``backend.projects`` 窗口读取接口批量获取测线矩阵与物理轴元数据。

    ``source_mode``:
    - ``'latest_artifact'``：优先读取最新已处理产物，无产物时自动回退原始测线。
    - ``'raw'``：强制读取原始测线。
    """
    matrices: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}
    if backend is None or not project_id or not hasattr(backend, 'projects'):
        return matrices, meta

    projects = backend.projects
    for lid in line_ids or ():
        if callable(cancel_requested) and cancel_requested():
            break
        key = str(lid)
        if not key:
            continue
        artifact_id = ''
        if source_mode == 'latest_artifact':
            artifact_id = _pick_latest_artifact_id(backend, project_id, key)
        try:
            if artifact_id:
                info = projects.get_artifact_dataset_info(project_id, key, artifact_id)
                mat, _sidx, _tidx = read_full_resolution_bscan(
                    info.shape,
                    lambda _aid=artifact_id, _lid=key, **window: projects.read_artifact_window(
                        project_id, _lid, _aid, **window),
                    cancel_requested=cancel_requested,
                )
                source_label = '产物'
            else:
                info = projects.get_dataset_info(project_id, key)
                mat, _sidx, _tidx = read_full_resolution_bscan(
                    info.shape,
                    lambda _lid=key, **window: projects.read_window(
                        project_id, _lid, **window),
                    cancel_requested=cancel_requested,
                )
                source_label = '原始'
        except Exception as exc:
            logger.warning(
                '读取 C-Scan 测线 %s 数据失败（项目 %s，产物 %s）: %s',
                key, project_id, artifact_id or 'raw', exc,
            )
            continue
        if mat is None:
            continue
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0:
            continue
        matrices[key] = arr
        meta[key] = {
            'time_window_ns': float(getattr(info, 'time_window_ns', 0.0) or 0.0),
            'dielectric_constant': float(getattr(info, 'dielectric_constant', 0.0) or 0.0),
            'source_label': source_label,
            'artifact_id': artifact_id,
        }
    return matrices, meta
