#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gprMax 4.x HDF5 仿真输出：结构识别与归一化导入。

gprMax 4 每次模型运行写出一个 ``.h5``，B-scan 由 ``-n`` 多次运行后经
``gprMax.toolboxes.Utilities.outputfiles_merge`` 合并为 ``*_merged.h5``。
合并文件的接收器数据集为 ``(iterations, ntraces)``，与 MyGPR 内部的
「行=采样点、列=道」约定一致，无需转置。

仿真数据没有 GPS、姿态与真实采集时间。本模块只依据文件内的网格、
采样间隔与逐道接收器坐标重建物理轴；缺少证据时保持未知，不猜测。
"""
from __future__ import annotations

import math

from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

FORMAT_NAME = "gprmax-hdf5"
SOURCE_KIND = "gprMax 正演仿真 B-scan"
COMPONENT_ORDER = ("Ez", "Ex", "Ey", "Hx", "Hy", "Hz")
_DEFAULT_BLOCK_ROWS = 512
_MAX_INLINE_POSITIONS = 512

CancelCheck = Callable[[], bool] | None
ProgressCallback = Callable[[str, int, int], None] | None


def _decoded(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    return value


def _hard_group(parent: h5py.Group, name: str) -> h5py.Group:
    link = parent.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise ValueError(f"gprMax 输出不允许外部/软链接：{name}")
    group = parent[name]
    if not isinstance(group, h5py.Group):
        raise ValueError(f"gprMax 输出结构异常：{name} 不是分组")
    return group


def _hard_dataset(group: h5py.Group, name: str) -> h5py.Dataset:
    link = group.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise ValueError(f"gprMax 输出不允许外部/软链接：{name}")
    dataset = group[name]
    if (not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external
            or dataset.size == 0 or dataset.dtype.kind not in "fiu"):
        raise ValueError(f"gprMax 输出数据集无效：{name}")
    return dataset


def _vector_attr(handle, name: str, size: int = 3) -> tuple[float, ...] | None:
    if name not in handle.attrs:
        return None
    try:
        value = np.asarray(handle.attrs[name], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if value.size != size or not np.all(np.isfinite(value)):
        return None
    return tuple(float(v) for v in value)


def is_gprmax_hdf5(handle: h5py.File | h5py.Group) -> bool:
    """内容判定：gprMax 输出必有 ``/rxs``，并带版本号或 Iterations+dt。"""
    if "rxs" not in handle:
        return False
    if not isinstance(handle.get("rxs", getlink=True), h5py.HardLink):
        return False
    if not isinstance(handle["rxs"], h5py.Group):
        return False
    if "gprMax" in handle.attrs:
        return True
    return "Iterations" in handle.attrs and "dt" in handle.attrs


def receiver_names(handle) -> list[str]:
    """按构建序号返回公共接收器组（rx1, rx2, ...）。"""
    group = handle["rxs"]
    names = [
        name for name in group.keys()
        if isinstance(group.get(name, getlink=True), h5py.HardLink)
        and isinstance(group[name], h5py.Group)
    ]

    def sort_key(name: str):
        tail = name[2:]
        if name.startswith("rx") and tail.isdigit():
            return (0, int(tail), name)
        return (1, 0, name)

    return sorted(names, key=sort_key)


def _receiver_component(group: h5py.Group, component: str | None) -> str:
    available = [
        name for name in COMPONENT_ORDER
        if name in group and isinstance(group.get(name, getlink=True), h5py.HardLink)
        and isinstance(group[name], h5py.Dataset)
    ]
    if not available:
        raise ValueError(f"接收器 {group.name} 没有任何 Ex/Ey/Ez/Hx/Hy/Hz 数据集")
    if component:
        if component not in available:
            raise ValueError(
                f"接收器 {group.name} 不含分量 {component}；可用分量：{', '.join(available)}"
            )
        return component
    return available[0]


def _trace_positions(handle, receiver: str, count: int) -> np.ndarray | None:
    """合并文件优先读取逐道接收器坐标，这是唯一可信的道间距证据。"""
    path = f"trace_metadata/rxs/{receiver}/Position"
    if path not in handle:
        return None
    dataset = _hard_dataset(handle["trace_metadata/rxs"][receiver], "Position")
    if dataset.shape != (count, 3):
        raise ValueError(f"gprMax 逐道坐标长度与道数不一致：{dataset.shape} vs {count}")
    positions = np.asarray(dataset[()], dtype=np.float64)
    if not np.all(np.isfinite(positions)):
        raise ValueError("gprMax 逐道坐标存在非有限值")
    return positions


def _distance_axis(positions: np.ndarray | None, steps_m: tuple[float, ...] | None,
                   count: int) -> tuple[np.ndarray, str]:
    if positions is not None and count > 1:
        deltas = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        axis = np.concatenate(([0.0], np.cumsum(deltas)))
        if np.all(np.isfinite(axis)) and axis[-1] > 0:
            return axis.astype(np.float32), "gprmax_trace_positions"
    if steps_m is not None and count > 1:
        step = float(np.linalg.norm(np.asarray(steps_m, dtype=np.float64)))
        if step > 0:
            return (np.arange(count, dtype=np.float64) * step).astype(np.float32), "gprmax_rx_steps"
    return np.zeros(count, dtype=np.float32), "unknown"


def _shape_fields(
    dataset: h5py.Dataset, iterations: int, receiver_count: int, label: str,
) -> tuple[int, int, bool, str, bool]:
    """归一化数据维度，返回 ``(采样点, 道数, 是否合并, 存储方向, 是否转置)``。"""
    if dataset.ndim == 1:
        return int(dataset.shape[0]), receiver_count, False, "samples_by_traces", False
    if dataset.ndim != 2:
        raise ValueError(f"gprMax 接收器数据集必须是一维或二维，当前 {dataset.ndim} 维")
    # 二维数据集本身就以道为列；MergedOutput 只是合并工具的标记，
    # 不作为是否多道的必要条件。
    if dataset.shape[0] == iterations:
        return int(dataset.shape[0]), int(dataset.shape[1]), True, "samples_by_traces", False
    if dataset.shape[1] == iterations:
        # 防御性兼容：若某一版本按 (道, 采样) 写出，明确记录并转置。
        return int(dataset.shape[1]), int(dataset.shape[0]), True, "traces_by_samples", True
    raise ValueError(
        f"gprMax 数据集 {label} 的维度与 Iterations={iterations} 不匹配：{dataset.shape}"
    )


def _timing_fields(dataset: h5py.Dataset, handle: h5py.File) -> tuple[float, float]:
    try:
        dt = float(dataset.attrs.get("SampleInterval", handle.attrs.get("dt")))
    except (TypeError, ValueError):
        raise ValueError("gprMax 输出缺少可用的采样间隔 dt / SampleInterval") from None
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"gprMax 采样间隔非正：{dt!r}")
    offset = float(dataset.attrs.get("TimeSampleOffset", 0.0) or 0.0)
    if not np.isfinite(offset):
        raise ValueError("gprMax TimeSampleOffset 非有限值")
    return dt, offset


def _resolve_spacing(handle: h5py.File) -> tuple[tuple[float, ...] | None, str]:
    """优先用文件头 ``dx_dy_dz``；缺失时向上找同批次模型的 ``.in``。"""
    spacing = _vector_attr(handle, "dx_dy_dz")
    if spacing is not None:
        return spacing, "header"
    neighbour = _neighbour_grid_spacing(Path(handle.filename or ""))
    if neighbour is None:
        return None, ""
    spacing, filename = neighbour
    return spacing, f"sidecar:{filename}"


def _steps_in_metres(
    handle: h5py.File, spacing: tuple[float, ...] | None, rxsteps: tuple[float, ...] | None,
) -> tuple[float, ...] | None:
    if rxsteps is None:
        return None
    raw = np.asarray(handle.attrs.get("rxsteps"))
    if spacing is not None and np.issubdtype(raw.dtype, np.integer):
        # gprMax 4 在输出里存网格步数（整数），需要乘 dx 才是米。
        return tuple(float(step * dx) for step, dx in zip(rxsteps, spacing))
    if raw.dtype.kind == "f":
        # 旧版/自定义合并可能直接写米。
        return tuple(float(step) for step in rxsteps)
    return None


def _receiver_position(group: h5py.Group) -> tuple[float, float, float] | None:
    attr = group.attrs.get("Position")
    if attr is None:
        return None
    try:
        values = np.asarray(attr, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if values.size != 3 or not np.all(np.isfinite(values)):
        return None
    return tuple(float(v) for v in values)


def _receiver_positions(group: h5py.Group, names: list[str]) -> np.ndarray | None:
    positions = [_receiver_position(group[name]) for name in names]
    if any(position is None for position in positions):
        return None
    return np.asarray(positions, dtype=np.float64)


def _component_names(group: h5py.Group) -> list[str]:
    return [name for name in COMPONENT_ORDER
            if name in group and isinstance(group[name], h5py.Dataset)]


def inspect_gprmax_hdf5(
    handle: h5py.File,
    *,
    component: str | None = None,
    receiver: str | None = None,
) -> dict[str, Any] | None:
    """只读元数据，不展开波形矩阵；非 gprMax 文件返回 None。"""
    if not is_gprmax_hdf5(handle):
        return None

    names = receiver_names(handle)
    if not names:
        raise ValueError("gprMax 输出中没有公共接收器组 /rxs/rxN")
    if receiver is None:
        receiver = names[0]
    elif receiver not in names:
        raise ValueError(f"gprMax 输出中没有接收器 {receiver}；可用：{', '.join(names)}")

    group = _hard_group(handle["rxs"], receiver)
    chosen = _receiver_component(group, component)
    dataset = _hard_dataset(group, chosen)

    iterations = int(handle.attrs.get("Iterations", 0) or 0)
    if iterations <= 0:
        iterations = int(dataset.shape[0])

    sample_count, trace_count, merged, order, transposed = _shape_fields(
        dataset, iterations, len(names), f"{group.name}/{chosen}")
    if sample_count <= 0 or trace_count <= 0:
        raise ValueError(f"gprMax 输出为空：{sample_count} 采样点 × {trace_count} 道")

    dt, offset = _timing_fields(dataset, handle)
    dx_dy_dz, spacing_source = _resolve_spacing(handle)
    rxsteps = _vector_attr(handle, "rxsteps")
    srcsteps = _vector_attr(handle, "srcsteps")
    steps_m = _steps_in_metres(handle, dx_dy_dz, rxsteps) if merged else None
    positions = (_trace_positions(handle, receiver, trace_count) if merged
                 else _receiver_positions(handle["rxs"], names))
    distance, distance_status = _distance_axis(positions, steps_m, trace_count)

    grid = _vector_attr(handle, "nx_ny_nz")
    if grid is not None and all(float(v).is_integer() for v in grid):
        grid = tuple(int(v) for v in grid)

    receiver_position = _receiver_position(group)

    info: dict[str, Any] = {
        "format_name": FORMAT_NAME,
        "source_kind": SOURCE_KIND,
        "gprmax_version": str(_decoded(handle.attrs.get("gprMax", ""))),
        "title": str(_decoded(handle.attrs.get("Title", ""))),
        "merged_output": merged,
        "iterations": iterations,
        "sample_count": sample_count,
        "trace_count": trace_count,
        "dt_s": dt,
        "time_sample_offset_s": offset,
        "time_window_ns": float((max(sample_count - 1, 1) * dt) + offset) * 1e9,
        "nx_ny_nz": grid,
        "dx_dy_dz": dx_dy_dz,
        "grid_spacing_source": spacing_source,
        "srcsteps": srcsteps,
        "rxsteps": rxsteps,
        "component": chosen,
        "component_names": _component_names(group),
        "available_receivers": names,
        "receiver": receiver,
        "receiver_name": str(_decoded(group.attrs.get("Name", ""))),
        "receiver_position_m": receiver_position,
        "matrix_order": order,
        "transposed": transposed,
        "distance_axis_m": distance,
        "distance_axis_status": distance_status,
        "trace_positions_m": positions,
        "time_axis_endpoint": False,
        "time_axis_status": "known",
    }
    if info["gprmax_version"] == "":
        info["gprmax_version"] = "unknown"
    return info


def _check_cancel(cancel_requested: CancelCheck) -> None:
    if cancel_requested is not None:
        from core.chunked_gpr_io import check_cancel

        check_cancel(cancel_requested)


def _emit(callback: ProgressCallback, stage: str, current: int, total: int) -> None:
    if callback is not None:
        callback(stage, int(current), int(max(total, 1)))


def _output_array(output_npy: Path | None, shape: tuple[int, int]):
    if output_npy is None:
        return np.empty(shape, dtype=np.float32)
    from core.chunked_gpr_io import _require_output_space

    _require_output_space(output_npy, int(shape[0] * shape[1] * 4))
    return np.lib.format.open_memmap(output_npy, mode="w+", dtype=np.float32, shape=shape)


def _allocate_matrix(handle: h5py.File, info: dict[str, Any], source: Path,
                     path: Path | None):
    """返回 ``(矩阵, 是否惰性代理)``；单接收器合并文件不复制进内存。"""
    lazy = (path is None and info["merged_output"] and not info["transposed"]
            and len(info["available_receivers"]) == 1)
    if lazy:
        from core.hdf5_array_proxy import HDF5ArrayProxy

        return HDF5ArrayProxy(
            source, f"/rxs/{info['receiver']}/{info['component']}", swmr=False,
        ), True
    return _output_array(path, (int(info["sample_count"]), int(info["trace_count"]))), False


def _copy_waveforms(handle, info, matrix, cancel_requested, progress_callback) -> None:
    samples = int(info["sample_count"])
    traces = int(info["trace_count"])
    block_rows = _DEFAULT_BLOCK_ROWS
    if info["merged_output"]:
        group = _hard_group(handle["rxs"], info["receiver"])
        dataset = _hard_dataset(group, info["component"])
        for start in range(0, samples, block_rows):
            _check_cancel(cancel_requested)
            end = min(start + block_rows, samples)
            if info["transposed"]:
                matrix[start:end, :] = dataset[:, start:end].T
            else:
                matrix[start:end, :] = dataset[start:end, :]
            _emit(progress_callback, "copy_gprmax", end * traces, samples * traces)
        return
    for column, name in enumerate(info["available_receivers"]):
        _check_cancel(cancel_requested)
        group = _hard_group(handle["rxs"], name)
        chosen = _receiver_component(group, info["component"])
        dataset = _hard_dataset(group, chosen)
        if dataset.ndim != 1:
            raise ValueError(f"未合并的 gprMax 接收器 {name} 必须是一维时间序列")
        if int(dataset.shape[0]) != samples:
            raise ValueError(f"gprMax 接收器 {name} 的采样点数与其他接收器不一致")
        for start in range(0, samples, block_rows):
            _check_cancel(cancel_requested)
            end = min(start + block_rows, samples)
            matrix[start:end, column] = dataset[start:end]
        _emit(progress_callback, "copy_gprmax", (column + 1) * samples, samples * traces)


def _build_metadata(info: dict[str, Any], source: Path, traces: int,
                    path: Path | None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source_name": source.name,
        "source_format": FORMAT_NAME,
        "source_kind": SOURCE_KIND,
        "simulation": True,
        "gprmax": {
            "version": info["gprmax_version"],
            "title": info["title"],
            "merged_output": info["merged_output"],
            "component": info["component"],
            "receiver": info["receiver"],
            "receiver_name": info["receiver_name"],
            "receiver_position_m": info["receiver_position_m"],
            "nx_ny_nz": info["nx_ny_nz"],
            "dx_dy_dz": info["dx_dy_dz"],
            "grid_spacing_source": info.get("grid_spacing_source", ""),
            "srcsteps": info["srcsteps"],
            "rxsteps": info["rxsteps"],
        },
        "simulation_component": info["component"],
        "simulation_ntraces": traces,
        "time_axis_status": "known",
        "time_axis_endpoint": False,
        "time_step_s": info["dt_s"],
        "time_sample_offset_s": info["time_sample_offset_s"],
        "time_axis_convention": "gprmax_sample_interval",
        "distance_axis_status": info["distance_axis_status"],
    }
    if path is not None:
        metadata["staging_matrix_path"] = str(path)
    if traces > 1 and info["distance_axis_status"] != "unknown":
        step = float(np.median(np.diff(np.asarray(info["distance_axis_m"], dtype=np.float64))))
        if np.isfinite(step) and step > 0:
            metadata["trace_interval_m"] = step
    sidecar = read_input_sidecar_metadata(source)
    if sidecar:
        metadata["gprmax_input"] = sidecar
        if sidecar.get("center_frequency_hz"):
            metadata["center_frequency_hz"] = float(sidecar["center_frequency_hz"])
        if sidecar.get("relative_permittivity"):
            metadata["model_relative_permittivity"] = float(sidecar["relative_permittivity"])
        # C 扫分层换算所需的几何：地表高程、天线离地高度、地下介质 εr
        if "ground_surface_y_m" in sidecar:
            metadata["model_ground_surface_y_m"] = float(sidecar["ground_surface_y_m"])
        if "antenna_height_m" in sidecar:
            metadata["model_antenna_height_m"] = float(sidecar["antenna_height_m"])
        if sidecar.get("ground_relative_permittivity"):
            metadata["model_ground_relative_permittivity"] = float(
                sidecar["ground_relative_permittivity"])
    positions = info.get("trace_positions_m")
    if positions is not None:
        if len(positions) <= _MAX_INLINE_POSITIONS:
            metadata["trace_positions_m"] = np.asarray(positions, dtype=np.float64).tolist()
        else:
            metadata["trace_positions_m_first"] = np.asarray(positions[0], dtype=np.float64).tolist()
            metadata["trace_positions_m_last"] = np.asarray(positions[-1], dtype=np.float64).tolist()
            metadata["trace_positions_m_truncated"] = True
    return metadata


def load_gprmax_hdf5(
    handle: h5py.File,
    info: dict[str, Any],
    *,
    source: Path,
    line_id: str,
    dielectric_constant: float,
    output_npy: Path | None = None,
    cancel_requested: CancelCheck = None,
    progress_callback: ProgressCallback = None,
):
    """把 gprMax 接收器数据集归一化为 ``(采样点, 道)`` 矩阵。"""
    from core.gpr_data_model import GPRDataSet, time_to_depth_axis

    samples = int(info["sample_count"])
    traces = int(info["trace_count"])
    path = Path(output_npy) if output_npy is not None else None
    matrix = None
    try:
        _check_cancel(cancel_requested)
        matrix, lazy = _allocate_matrix(handle, info, source, path)
        if not lazy:
            _copy_waveforms(handle, info, matrix, cancel_requested, progress_callback)
        if path is not None:
            matrix.flush()

        dt = float(info["dt_s"])
        offset = float(info["time_sample_offset_s"])
        time_axis = ((np.arange(samples, dtype=np.float64) * dt) + offset).astype(np.float32) * 1e9
        window_ns = float(time_axis[-1]) if samples > 1 else float(dt * 1e9)
        metadata = _build_metadata(info, source, traces, path)

        return GPRDataSet(
            line_id=line_id,
            matrix=matrix,
            distance_axis_m=np.asarray(info["distance_axis_m"], dtype=np.float32),
            time_axis_ns=time_axis,
            depth_axis_m=time_to_depth_axis(time_axis, dielectric_constant),
            source_path=str(source),
            time_window_ns=window_ns,
            dielectric_constant=dielectric_constant,
            format_name=FORMAT_NAME,
            metadata=metadata,
        )
    except Exception:
        if matrix is not None:
            del matrix
        if path is not None:
            path.unlink(missing_ok=True)
        raise
def apply_neighbour_grid_spacing(dataset: Any, source_hdf5: str | Path) -> bool:
    """导入到项目后，用原始路径旁的 ``.in`` 补算 rxsteps 横轴。

    项目内的副本不带邻接模型文件，因此必须在原始路径上取一次网格间距。
    """
    metadata = getattr(dataset, "metadata", None)
    if not isinstance(metadata, dict):
        return False
    if metadata.get("distance_axis_status") != "unknown":
        return False
    trace_count = int(getattr(dataset, "trace_count", 0) or 0)
    if trace_count < 2:
        return False
    gprmax = metadata.get("gprmax") or {}
    steps = gprmax.get("rxsteps")
    if not (gprmax.get("merged_output") and steps):
        return False
    neighbour = _neighbour_grid_spacing(Path(source_hdf5))
    if neighbour is None:
        return False
    spacing, filename = neighbour
    step = float(np.linalg.norm(np.asarray(steps, dtype=np.float64) * np.asarray(spacing, dtype=np.float64)))
    if not np.isfinite(step) or step <= 0:
        return False
    dataset.distance_axis_m = (np.arange(trace_count, dtype=np.float64) * step).astype(np.float32)
    metadata["distance_axis_status"] = "gprmax_rx_steps"
    gprmax["grid_spacing_source"] = f"sidecar:{filename}"
    return True


def is_simulation_dataset(dataset: Any) -> bool:
    """判断已加载数据集是否来自正演仿真（兼容 NPZ 与线容器两种元数据层级）。"""
    if getattr(dataset, "format_name", "") == FORMAT_NAME:
        return True
    metadata = getattr(dataset, "metadata", None)
    if not isinstance(metadata, dict):
        return False
    if metadata.get("simulation"):
        return True
    nested = metadata.get("metadata")
    return isinstance(nested, dict) and bool(nested.get("simulation"))


def read_input_sidecar_metadata(hdf5_path: str | Path) -> dict[str, Any]:
    """读取同名 ``.in`` 的少量模型参数，仅作提示，不覆盖文件内物理轴。"""
    source = Path(hdf5_path)
    candidates = [source.with_suffix(".in")]
    if source.stem.endswith("_merged"):
        candidates.append(source.with_name(source.stem[:-7] + ".in"))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        return _parse_input_text(text, candidate)
    return {}


def _neighbour_grid_spacing(hdf5_path: Path) -> tuple[tuple[float, float, float], str] | None:
    """h5 未写网格间距时，向上最多两级找同批次 ``.in``。

    只有找到的模型全部声明同一组 ``#dx_dy_dz`` 才采用；互相矛盾时保持未知。
    """
    if not hdf5_path.name:
        return None
    folders = [hdf5_path.parent]
    if hdf5_path.parent.parent != hdf5_path.parent:
        folders.append(hdf5_path.parent.parent)
    for folder in folders:
        found: list[tuple[tuple[float, float, float], str]] = []
        for candidate in sorted(folder.glob("*.in"))[:8]:
            try:
                text = candidate.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            spacing = _parse_input_text(text, candidate).get("grid_spacing_m")
            if spacing:
                found.append((spacing, candidate.name))
        if not found:
            continue
        first = found[0][0]
        if any(abs(a - b) > 1e-12 for spacing, _ in found for a, b in zip(first, spacing)):
            return None
        return first, found[0][1]
    return None


_NON_GROUND_MATERIALS = {"pec", "free_space", "vacuum", "air"}


def _parse_input_text(text: str, path: Path) -> dict[str, Any]:
    """解析 `.in` 的少量模型参数；材料/几何额外收集供 C 扫分层换算。"""
    result: dict[str, Any] = {"input_file": path.name}
    materials: dict[str, float] = {}
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], str]] = []
    sources: list[tuple[float, float, float]] = []
    receivers: list[tuple[float, float, float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("#"):
            continue
        name, _, rest = line.partition(":")
        name = name.strip().lower()
        values = rest.split()
        try:
            if name == "#title" and "title" not in result:
                result["title"] = rest.strip()
            elif name == "#time_window" and values:
                result["requested_time_window_ns"] = float(values[0]) * 1e9
            elif name == "#material" and len(values) >= 1:
                eps = float(values[0])
                if "relative_permittivity" not in result:
                    result["relative_permittivity"] = eps
                if len(values) >= 5:
                    materials[str(values[-1]).strip().lower()] = eps
            elif name == "#waveform" and "center_frequency_hz" not in result and len(values) >= 3:
                result["waveform"] = values[0]
                result["center_frequency_hz"] = float(values[2])
            elif name == "#dx_dy_dz" and "grid_spacing_m" not in result and len(values) >= 3:
                result["grid_spacing_m"] = tuple(float(v) for v in values[:3])
            elif name == "#domain" and len(values) >= 3:
                result["domain_m"] = tuple(float(v) for v in values[:3])
            elif name == "#box" and len(values) >= 7:
                boxes.append((
                    tuple(float(v) for v in values[:3]),
                    tuple(float(v) for v in values[3:6]),
                    str(values[6]).strip().lower(),
                ))
            elif name in {"#hertzian_dipole", "#electric_dipole", "#magnetic_dipole"} and len(values) >= 4:
                sources.append((float(values[1]), float(values[2]), float(values[3])))
            elif name == "#rx" and len(values) >= 3:
                receivers.append((float(values[0]), float(values[1]), float(values[2])))
        except (TypeError, ValueError):
            continue
    if materials:
        result["materials"] = dict(sorted(materials.items()))
    _resolve_input_geometry(result, boxes, sources, receivers, materials)
    return result


def _resolve_input_geometry(
    result: dict[str, Any],
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], str]],
    sources: list[tuple[float, float, float]],
    receivers: list[tuple[float, float, float]],
    materials: dict[str, float],
) -> None:
    """从 box / 收发器几何推算地表高程与天线离地高度。

    gprMax 原点在域左下角、y 向上，土壤 box 的顶面就是地表。取覆盖收发器
    x 的、非 pec/自由空间的 box 顶面最高者作为地表；天线高度 = 收发器 y
    减地表 y。找不到可用几何时保持未知，不猜测。
    """
    antennas = [*receivers, *sources]
    if not boxes or not antennas:
        return
    antenna_x, antenna_y = float(antennas[0][0]), float(antennas[0][1])
    candidates: list[tuple[float, str]] = []
    for lower, upper, material in boxes:
        if material in _NON_GROUND_MATERIALS:
            continue
        if not (float(lower[0]) <= antenna_x <= float(upper[0])):
            continue
        y_top = float(upper[1])
        if math.isfinite(y_top):
            candidates.append((y_top, material))
    if not candidates:
        return
    surface_y, material = max(candidates, key=lambda item: item[0])
    result["ground_surface_y_m"] = float(surface_y)
    height = antenna_y - surface_y
    result["antenna_height_m"] = float(height) if math.isfinite(height) else 0.0
    if material in materials:
        result["ground_relative_permittivity"] = float(materials[material])


__all__ = [
    "FORMAT_NAME",
    "SOURCE_KIND",
    "COMPONENT_ORDER",
    "apply_neighbour_grid_spacing",
    "inspect_gprmax_hdf5",
    "is_gprmax_hdf5",
    "is_simulation_dataset",
    "load_gprmax_hdf5",
    "read_input_sidecar_metadata",
    "receiver_names",
]
