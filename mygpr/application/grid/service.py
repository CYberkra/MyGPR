#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网格化服务：轨迹分组 → 属性网格 → GIS 图层 GeoJSON。

application 层只依赖 domain 与 ProjectService 委托；core 投影、
持久化、GIS 入库全部经 ProjectSessionPort 的 infrastructure 混入完成。
属性数据源参数化：v1 内置 interface_depth（界面深度切片），
Phase 3.1/4 换数据源即可复用整条管线。
"""
from __future__ import annotations

import json
import math

import numpy as np

from pathlib import Path
from typing import Any, Sequence

from mygpr.application.persistence_ports import DurableWritePort
from mygpr.application.project.service import ProjectService
from mygpr.domain.grid.clustering import group_tracks
from mygpr.domain.grid.errors import GridAnalysisError
from mygpr.domain.grid.models import (
    LINE_GROUPS_SCHEMA,
    AttributeGrid,
    AttributeGridRequest,
    TrackGrouping,
)
from mygpr.domain.spatial.depth_axis import (
    air_two_way_time_ns,
    depth_to_time_layered,
    time_to_depth_layered,
)

DEFAULT_GROUP_TOLERANCE_M = 20.0
INTERFACE_DEPTH_ATTRIBUTE = "interface_depth_m"
CSCAN_AMPLITUDE_ATTRIBUTE = "cscan_amplitude"
_CSCAN_METRICS = ("rms", "peak")


def group_project_tracks(
    projects: ProjectService, project_id: str, *, tolerance_m: float = DEFAULT_GROUP_TOLERANCE_M
) -> TrackGrouping:
    """读取空间轨迹并聚类分组（不落盘；落盘走 save_line_groups）。"""
    tracks = projects.load_spatial_tracks(project_id)
    return group_tracks(list(tracks), tolerance_m=tolerance_m)


def _grid_geojson_payload(grid: AttributeGrid) -> dict[str, Any]:
    """把规则网格序列化为 GeoJSON FeatureCollection（Polygon cell 中心点）。

    用 Point + 值属性承载规则网格，GIS 侧可直接做点插值或格网渲染；
    crs 由调用方在 import 时声明。
    """
    features: list[dict[str, Any]] = []
    for row_idx, row in enumerate(grid.values):
        y = grid.y_origin_m - row_idx * grid.cell_size_m
        for col_idx, value in enumerate(row):
            if value is None:
                continue
            x = grid.x_origin_m + col_idx * grid.cell_size_m
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(x, 4), round(y, 4)]},
                "properties": {grid.attribute_name: round(float(value), 4)},
            })
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "attribute": grid.attribute_name,
            "cell_size_m": grid.cell_size_m,
            "ncols": grid.ncols,
            "nrows": grid.nrows,
            "x_origin_m": grid.x_origin_m,
            "y_origin_m": grid.y_origin_m,
            "valid_count": grid.valid_count,
        },
    }


def gridded_interface_depth(
    projects: ProjectService,
    project_id: str,
    line_ids: Sequence[str],
    *,
    cell_size_m: float = 1.0,
) -> AttributeGrid:
    """从界面标注采集 (x, y, 深度) 点并网格化。

    每条测线：load_interface_annotation 的界面点 → sample→depth 轴换算 →
    轨迹按 trace_index 插值取 x/y。无标注或无轨迹的测线跳过。
    """
    if not line_ids:
        raise GridAnalysisError(
            "网格化至少需要一条测线。", hint="先选择有界面标注的测线。")
    xs: list[float] = []
    ys: list[float] = []
    values: list[float] = []
    for line_id in line_ids:
        annotation = projects.load_interface_annotation(project_id, line_id, create=False)
        if annotation is None or not annotation.points:
            continue
        tracks = {t.line_id: t for t in projects.load_spatial_tracks(project_id)}
        track = tracks.get(line_id)
        if track is None or not track.points:
            continue
        samples = [float(p.sample_index) for p in annotation.points]
        depths = projects.depth_at_samples(project_id, line_id, samples)
        trace_to_xy = {int(p.trace_index): (float(p.x), float(p.y)) for p in track.points}
        for point, depth in zip(annotation.points, depths):
            xy = trace_to_xy.get(int(round(float(point.trace_index))))
            if xy is None or not math.isfinite(depth):
                continue
            xs.append(xy[0])
            ys.append(xy[1])
            values.append(float(depth))
    if not values:
        raise GridAnalysisError(
            "没有可用的界面深度点（需测线同时具备界面标注与投影轨迹）。",
            hint="先在解释页拾取界面并完成测线轨迹投影。",
        )
    request = AttributeGridRequest(
        x_m=tuple(xs), y_m=tuple(ys), values=tuple(values),
        attribute_name=INTERFACE_DEPTH_ATTRIBUTE, cell_size_m=cell_size_m,
    )
    return grid_attribute(request)


def grid_attribute(request: AttributeGridRequest) -> AttributeGrid:
    """把散乱属性点放进规则网格（cell 内取均值，空 cell 为 None）。

    行序 = y 降序（GIS 惯例，北在上），列序 = x 升序。
    """
    points = list(zip(request.x_m, request.y_m, request.values))
    if request.value_missing_ok:
        points = [(x, y, v) for x, y, v in points if math.isfinite(v)]
    else:
        for x, y, v in points:
            if not math.isfinite(v):
                raise GridAnalysisError(
                    f"属性点含 NaN/Inf（{request.attribute_name}）。",
                    hint="检查属性来源数据。",
                )
    if not points:
        raise GridAnalysisError(
            "网格化没有有效属性点。", hint="检查输入点是否全部为 NaN。")
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    cell = float(request.cell_size_m)
    ncols = max(int(math.floor((x_max - x_min) / cell)) + 1, 1)
    nrows = max(int(math.floor((y_max - y_min) / cell)) + 1, 1)
    if ncols * nrows > 4_000_000:
        raise GridAnalysisError(
            f"网格过大（{ncols}x{nrows}），请增大 cell_size_m。",
            hint="cell_size_m 至少应约为测区边长的 1/500。",
        )
    buckets: dict[tuple[int, int], list[float]] = {}
    for x, y, v in points:
        col = min(int((x - x_min) / cell), ncols - 1)
        row = min(int((y_max - y) / cell), nrows - 1)
        buckets.setdefault((row, col), []).append(v)
    rows: list[tuple[float | None, ...]] = []
    for row_idx in range(nrows):
        row: list[float | None] = []
        for col_idx in range(ncols):
            vals = buckets.get((row_idx, col_idx))
            row.append(sum(vals) / len(vals) if vals else None)
        rows.append(tuple(row))
    return AttributeGrid(
        attribute_name=request.attribute_name,
        x_origin_m=x_min + cell / 2.0,
        y_origin_m=y_max - cell / 2.0,
        cell_size_m=cell,
        ncols=ncols,
        nrows=nrows,
        values=tuple(rows),
    )


def write_grid_geojson(
    grid: AttributeGrid, destination: Path, *, crs_name: str,
    writer: DurableWritePort | None = None,
) -> Path:
    """把网格写成 GeoJSON（投影坐标），crs 写入 payload。

    落盘经``DurableWritePort``（默认实现见
    ``mygpr.infrastructure.persistence.durable_write``）：临时文件 + fsync +
    原子替换 + 目录 fsync。改造前这里是独立一份 ``mkstemp`` + replace 且
    **完全没有 fsync**——同一 application 层内因此存在多种落盘安全等级。
    ``writer`` 缺省时按契约注入（见 ``GridService.__init__``）；此处保留
    ``None`` 兜底只为让纯函数在无参环境下仍可测。
    """
    payload = _grid_geojson_payload(grid)
    if crs_name:
        payload["crs"] = {"type": "name", "properties": {"name": crs_name}}
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if writer is not None:
        return writer.write_text(Path(destination), text)
    from mygpr.infrastructure.persistence.durable_write import default_durable_write
    return default_durable_write().write_text(Path(destination), text)


def persist_grouping(
    projects: ProjectService, project_id: str, grouping: TrackGrouping,
    *, crs_name: str,
) -> dict[str, Any]:
    """把分组结果（含 schema、容差、CRS）交给持久化层写旁车。"""
    payload: dict[str, Any] = {
        "schema": LINE_GROUPS_SCHEMA,
        "tolerance_m": grouping.tolerance_m,
        "crs": crs_name,
        "groups": [
            {
                "group_id": g.group_id,
                "line_ids": list(g.line_ids),
                "representative_xy_m": [g.representative_x_m, g.representative_y_m],
                "track_count": g.track_count,
                "max_pair_distance_m": g.max_pair_distance_m,
            }
            for g in grouping.groups
        ],
    }
    projects.save_line_groups(project_id, payload)
    return payload


def interface_depth_preview(
    projects: ProjectService,
    project_id: str,
    line_ids: Sequence[str],
    *,
    cell_size_m: float = 1.0,
) -> dict[str, Any]:
    """界面深度网格 → UI 预览 payload（不落盘；落盘走 submit_grid_layer）。

    复用 gridded_interface_depth 的采集与网格化；把规则网格转成
    pyqtgraph ImageItem 直接可用的矩阵（行序 = y 降序，与 AttributeGrid
    一致）+ 等值线/滑条所需的元数据。Phase 3.1 深度切片视图数据源；
    Phase 4 能量切片换属性采集函数即可复用同一 payload 契约。
    """
    grid = gridded_interface_depth(
        projects, project_id, line_ids, cell_size_m=cell_size_m)
    matrix = np.full((grid.nrows, grid.ncols), np.nan, dtype=float)
    for row_idx, row in enumerate(grid.values):
        for col_idx, value in enumerate(row):
            if value is not None:
                matrix[row_idx, col_idx] = value
    finite = matrix[np.isfinite(matrix)]
    return {
        "attribute": grid.attribute_name,
        "cell_size_m": grid.cell_size_m,
        "ncols": grid.ncols,
        "nrows": grid.nrows,
        "x_origin_m": grid.x_origin_m,
        "y_origin_m": grid.y_origin_m,
        "valid_count": grid.valid_count,
        "matrix": matrix,
        "depth_min_m": float(finite.min()) if finite.size else float("nan"),
        "depth_max_m": float(finite.max()) if finite.size else float("nan"),
    }


def _trace_amplitude_block(block: np.ndarray, metric: str) -> np.ndarray:
    """每道幅值指标：block 形状 (samples, traces)，返回长度 = 道数。

    C 扫不能用有符号幅值直接沿时间平均（正负会抵消），所以取窗口内的
    RMS 能量或峰值绝对值。
    """
    values = np.asarray(block, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        return np.zeros(values.shape[1] if values.ndim == 2 else 0, dtype=float)
    if metric == "peak":
        return np.nanmax(np.abs(values), axis=0)
    return np.sqrt(np.nanmean(np.square(values), axis=0))


def _resolve_time_axis(
    projects: ProjectService, project_id: str, line_id: str, data: Any, rows: int,
) -> np.ndarray:
    """取逐采样时间轴：优先 header 自带，否则按时间窗长度重建。"""
    header = getattr(data, "header_info", {}) or {}
    axis = header.get("time_axis_ns")
    if axis is not None:
        values = np.asarray(axis, dtype=float).ravel()
        if values.size == rows and np.all(np.isfinite(values)):
            return values
    info = projects.get_dataset_info(project_id, line_id)
    window = float(getattr(info, "time_window_ns", 0.0) or 0.0)
    if window <= 0.0:
        window = 250.0
    return np.linspace(0.0, window, rows, dtype=float)


def _sample_window(
    time_axis: np.ndarray, start_ns: float | None, end_ns: float | None,
) -> tuple[float, float, np.ndarray]:
    """解析时间窗并按时间轴取采样掩码（超出数据范围时收敛到数据边界）。"""
    lo = float(time_axis[0])
    hi = float(time_axis[-1])
    raw0 = lo if start_ns is None else float(start_ns)
    raw1 = hi if end_ns is None else float(end_ns)
    if not (math.isfinite(raw0) and math.isfinite(raw1)):
        raise GridAnalysisError(
            "C 扫时间窗/深度窗含非有限值。", hint="输入有效的范围。")
    t0 = max(raw0, lo)
    t1 = min(raw1, hi)
    if t1 <= t0:
        raise GridAnalysisError(
            "C 扫时间窗（或深度窗换算结果）无效。",
            hint="检查深度/时间窗是否超出数据记录范围，且结束大于开始。")
    mask = (time_axis >= t0) & (time_axis <= t1)
    if not mask.any():
        raise GridAnalysisError(
            "时间窗内没有采样点。", hint="扩大深度/时间窗或检查数据时间轴。")
    return t0, t1, mask


def _collect_cscan_measurements(
    projects: ProjectService,
    project_id: str,
    line_ids: Sequence[str],
    *,
    time_start_ns: float | None,
    time_end_ns: float | None,
    metric: str,
) -> tuple[list[float], list[float], list[float], float, float]:
    """逐线按时间窗提取每道幅值，并经 trace_index 映射到 (x, y) 平面。"""
    tracks = {str(track.line_id): track
              for track in projects.load_spatial_tracks(project_id)}
    xs: list[float] = []
    ys: list[float] = []
    values: list[float] = []
    window_start: float | None = None
    window_end: float | None = None
    for line_id in line_ids:
        line_id = str(line_id)
        track = tracks.get(line_id)
        if track is None or not getattr(track, "points", ()):
            continue
        trace_to_xy = {int(point.trace_index): (float(point.x), float(point.y))
                       for point in track.points}
        data = projects.read_dataset(project_id, line_id)
        matrix = np.asarray(getattr(data, "data", None))
        if matrix.ndim != 2 or matrix.size == 0:
            continue
        time_axis = _resolve_time_axis(
            projects, project_id, line_id, data, int(matrix.shape[0]))
        t0, t1, mask = _sample_window(time_axis, time_start_ns, time_end_ns)
        window_start = t0 if window_start is None else min(window_start, t0)
        window_end = t1 if window_end is None else max(window_end, t1)
        amplitudes = _trace_amplitude_block(matrix[mask, :], metric)
        for trace_index, xy in trace_to_xy.items():
            if 0 <= trace_index < amplitudes.size:
                amplitude = float(amplitudes[trace_index])
                if math.isfinite(amplitude):
                    xs.append(xy[0])
                    ys.append(xy[1])
                    values.append(amplitude)
    return xs, ys, values, float(window_start or 0.0), float(window_end or 0.0)


def _auto_height_for_line(
    projects: ProjectService, project_id: str, line_id: str,
) -> float | None:
    info = projects.get_dataset_info(project_id, line_id)
    metadata = getattr(info, "metadata", {}) or {}
    value = metadata.get("model_antenna_height_m")
    if value is None:
        return None
    try:
        height = float(value)
    except (TypeError, ValueError):
        return None
    return height if math.isfinite(height) and height >= 0.0 else None


def _resolve_height_for_preview(
    projects: ProjectService, project_id: str, line_ids: Sequence[str],
    antenna_height_m: float | None,
) -> tuple[float, str]:
    """(高度 m, 来源 manual/model/none)：手工 >0 优先，否则逐线 .in 兜底。

    自动模式下多选测线的模型高度不一致时直接报错，避免静默用第一条线
    的高度套用到整批测线。
    """
    if antenna_height_m is not None:
        manual = float(antenna_height_m)
        if not math.isfinite(manual) or manual < 0.0:
            raise GridAnalysisError(
                "天线离地高度无效。", hint="填写非负的有限高度（m）。")
        if manual > 0.0:
            return manual, "manual"
    values = [_auto_height_for_line(projects, project_id, str(line_id))
              for line_id in line_ids]
    effective = [value if value is not None else 0.0 for value in values]
    if max(effective) - min(effective) > 1e-6:
        detail = "、".join(f"{value:.2f}" for value in effective)
        raise GridAnalysisError(
            f"所选测线自动天线离地高度不一致（{detail} m）。",
            hint="统一填写手动离地高度，或分开预览同批模型的测线。",
        )
    if any(value is not None for value in values):
        return float(effective[0]), "model"
    return 0.0, "none"


def _auto_eps_for_line(
    projects: ProjectService, project_id: str, line_id: str,
) -> tuple[float, str]:
    info = projects.get_dataset_info(project_id, line_id)
    metadata = getattr(info, "metadata", {}) or {}
    raw = metadata.get("model_ground_relative_permittivity")
    try:
        model_eps = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        model_eps = 0.0
    if math.isfinite(model_eps) and model_eps > 0.0:
        return model_eps, "model"
    try:
        dataset_eps = float(getattr(info, "dielectric_constant", 0.0) or 0.0)
    except (TypeError, ValueError):
        dataset_eps = 0.0
    if math.isfinite(dataset_eps) and dataset_eps > 0.0:
        return dataset_eps, "dataset"
    return 9.0, "default"


def _resolve_permittivity(
    projects: ProjectService, project_id: str, line_ids: Sequence[str],
    ground_relative_permittivity: float | None,
) -> tuple[float, str]:
    """手工值 > .in 地下介质 εr > 数据集 εr > 默认 9；多线不一致报错。"""
    if ground_relative_permittivity is not None:
        eps = float(ground_relative_permittivity)
        if not math.isfinite(eps) or eps < 1.0:
            raise GridAnalysisError(
                "地下相对介电常数无效。", hint="εr 应为不小于 1 的有限值。")
        return eps, "manual"
    resolved = [_auto_eps_for_line(projects, project_id, str(line_id))
                for line_id in line_ids]
    values = [item[0] for item in resolved]
    if max(values) - min(values) > 1e-6:
        detail = "、".join(f"{value:.2f}" for value in values)
        raise GridAnalysisError(
            f"所选测线自动地下 εr 不一致（{detail}）。",
            hint="手工填写统一的地下 εr，或分开预览测线。",
        )
    sources = {item[1] for item in resolved}
    source = next(iter(sources)) if len(sources) == 1 else "mixed"
    return float(values[0]), source


def _depth_limit_m(
    projects: ProjectService, project_id: str, line_ids: Sequence[str], *,
    dielectric_constant: float, air_two_way_time_ns: float,
) -> float:
    """按各测线记录时间窗换算有效深度，取最浅上限作为可选深度范围。"""
    limits: list[float] = []
    for line_id in line_ids:
        info = projects.get_dataset_info(project_id, str(line_id))
        time_max = float(getattr(info, "time_window_ns", 0.0) or 0.0)
        if math.isfinite(time_max) and time_max > 0.0:
            depth = time_to_depth_layered(
                np.asarray([time_max], dtype=np.float32),
                dielectric_constant=dielectric_constant,
                air_two_way_time_ns=air_two_way_time_ns,
            )[0]
            if math.isfinite(depth) and depth > 0.0:
                limits.append(float(depth))
    if not limits:
        raise GridAnalysisError(
            "无法根据数据时间窗确定有效深度范围。",
            hint="检查测线时间窗是否有效，或手工填写薄片深度。",
        )
    return min(limits)


def _active_cscan_line_ids(
    projects: ProjectService, project_id: str, line_ids: Sequence[str],
) -> list[str]:
    """只保留有轨迹点的测线：无轨迹数据不参与参数与深度范围计算。"""
    tracks = {str(track.line_id): track
              for track in projects.load_spatial_tracks(project_id)}
    active = [str(line_id) for line_id in line_ids
              if getattr(tracks.get(str(line_id)), "points", ())]
    if not active:
        raise GridAnalysisError(
            "所选测线均缺少可用于 C 扫的轨迹点。",
            hint="先为测线同步定位轨迹，或改选有轨迹投影的测线。")
    return active


def _default_depth_window(
    max_depth: float,
) -> tuple[float, float]:
    """在有效深度上限内生成首个薄片（默认中心 2 m、半厚 0.25 m）。"""
    half = min(0.25, max(0.01, max_depth * 0.15))
    if max_depth <= 2.0 * half:
        return 0.0, max_depth
    center = max(half, min(min(2.0, max_depth / 2.0), max_depth - half))
    return center - half, center + half


def _depth_window_to_time(
    depth_start_m: float | None,
    depth_end_m: float | None,
    *,
    dielectric_constant: float,
    air_two_way_time_ns: float,
) -> tuple[float | None, float | None]:
    """地下深度窗（m）→ 双程时间窗（ns）；未给深度窗时返回 (None, None)。"""
    if depth_start_m is None and depth_end_m is None:
        return None, None
    if depth_start_m is None or depth_end_m is None:
        raise GridAnalysisError(
            "深度窗需同时给出起止深度。", hint="填起始和结束深度（m）。")
    d0, d1 = float(depth_start_m), float(depth_end_m)
    if not (math.isfinite(d0) and math.isfinite(d1)):
        raise GridAnalysisError(
            "深度窗含非有限值。", hint="输入有效的深度范围（m）。")
    if d0 < 0.0 or d1 <= d0:
        raise GridAnalysisError(
            "深度窗无效：需 0 ≤ 起始 < 结束。", hint="检查深度起止值（m）。")
    times = depth_to_time_layered(
        np.asarray([d0, d1], dtype=np.float32),
        dielectric_constant=dielectric_constant,
        air_two_way_time_ns=air_two_way_time_ns,
    )
    return float(times[0]), float(times[1])


def cscan_amplitude_preview(
    projects: ProjectService,
    project_id: str,
    line_ids: Sequence[str],
    *,
    cell_size_m: float = 1.0,
    time_start_ns: float | None = None,
    time_end_ns: float | None = None,
    depth_start_m: float | None = None,
    depth_end_m: float | None = None,
    auto_depth: bool = False,
    metric: str = "rms",
    ground_relative_permittivity: float | None = None,
    air_relative_permittivity: float = 1.0,
    antenna_height_m: float | None = None,
) -> dict[str, Any]:
    """C 扫幅值网格 → UI 预览 payload（与 ``interface_depth_preview`` 同契约）。

    从每条测线 B-scan 的指定时间窗内按道提取幅值（RMS 能量 / 峰值绝对值），
    用轨迹的 ``trace_index`` → (x, y) 把每道幅值放回平面并网格化。C 扫是
    指定深度的俯视平面图：给 ``depth_start_m`` / ``depth_end_m`` 时按分层
    换算反推双程时间窗（先加空气段 ``t_air``，再加地下 ``2d√εr/c``）；
    ``auto_depth=True`` 时按有效数据深度生成首个薄片。地下 εr 留空时按
    .in 模型、数据集设置、默认 9 的顺序解析并返回来源。
    """
    if not line_ids:
        raise GridAnalysisError(
            "C 扫至少需要一条测线。", hint="先勾选有轨迹投影的测线。")
    metric = str(metric or "rms").strip().lower()
    if metric not in _CSCAN_METRICS:
        raise GridAnalysisError(
            f"未知 C 扫幅值指标：{metric}。", hint="可选 rms / peak。")
    line_ids = _active_cscan_line_ids(projects, project_id, line_ids)
    height, height_source = _resolve_height_for_preview(
        projects, project_id, line_ids, antenna_height_m)
    eps, eps_source = _resolve_permittivity(
        projects, project_id, line_ids, ground_relative_permittivity)
    air_time = air_two_way_time_ns(
        height, air_relative_permittivity=air_relative_permittivity)
    depth_limit = _depth_limit_m(
        projects, project_id, line_ids,
        dielectric_constant=eps, air_two_way_time_ns=air_time)
    if auto_depth:
        depth_start_m, depth_end_m = _default_depth_window(depth_limit)
    if depth_start_m is not None or depth_end_m is not None:
        time_start_ns, time_end_ns = _depth_window_to_time(
            depth_start_m, depth_end_m,
            dielectric_constant=eps, air_two_way_time_ns=air_time)
    xs, ys, values, start_ns, end_ns = _collect_cscan_measurements(
        projects, project_id, line_ids,
        time_start_ns=time_start_ns, time_end_ns=time_end_ns, metric=metric)
    if not values:
        raise GridAnalysisError(
            "没有可用的 C 扫幅值点（需测线同时具备数据与轨迹投影）。",
            hint="先在空间页同步测线轨迹，并确认时间窗覆盖有效信号。",
        )
    grid = grid_attribute(AttributeGridRequest(
        x_m=tuple(xs), y_m=tuple(ys), values=tuple(values),
        attribute_name=CSCAN_AMPLITUDE_ATTRIBUTE, cell_size_m=cell_size_m,
    ))
    matrix = np.full((grid.nrows, grid.ncols), np.nan, dtype=float)
    for row_idx, row in enumerate(grid.values):
        for col_idx, value in enumerate(row):
            if value is not None:
                matrix[row_idx, col_idx] = value
    finite = matrix[np.isfinite(matrix)]
    depths = time_to_depth_layered(
        np.asarray([start_ns, end_ns], dtype=np.float32),
        dielectric_constant=eps,
        air_relative_permittivity=air_relative_permittivity,
        air_two_way_time_ns=air_time,
    )
    return {
        "attribute": grid.attribute_name,
        "cell_size_m": grid.cell_size_m,
        "ncols": grid.ncols,
        "nrows": grid.nrows,
        "x_origin_m": grid.x_origin_m,
        "y_origin_m": grid.y_origin_m,
        "valid_count": grid.valid_count,
        "matrix": matrix,
        "value_min": float(finite.min()) if finite.size else float("nan"),
        "value_max": float(finite.max()) if finite.size else float("nan"),
        "metric": metric,
        "time_start_ns": start_ns,
        "time_end_ns": end_ns,
        "ground_relative_permittivity": eps,
        "ground_relative_permittivity_source": eps_source,
        "air_relative_permittivity": float(air_relative_permittivity),
        "antenna_height_m": height,
        "antenna_height_source": height_source,
        "air_two_way_time_ns": float(air_time),
        "depth_min_m": float(depths.min()) if depths.size else float("nan"),
        "depth_max_m": float(depths.max()) if depths.size else float("nan"),
        "depth_limit_m": float(depth_limit),
    }


__all__ = [
    "DEFAULT_GROUP_TOLERANCE_M",
    "INTERFACE_DEPTH_ATTRIBUTE",
    "CSCAN_AMPLITUDE_ATTRIBUTE",
    "AttributeGrid",
    "AttributeGridRequest",
    "TrackGrouping",
    "cscan_amplitude_preview",
    "grid_attribute",
    "gridded_interface_depth",
    "group_project_tracks",
    "interface_depth_preview",
    "persist_grouping",
    "write_grid_geojson",
]
