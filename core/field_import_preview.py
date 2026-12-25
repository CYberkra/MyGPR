#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight, cancellable import preflight for field measurement files.

Preflight must never materialise a multi-gigabyte matrix.  It inspects headers,
array metadata or a bounded CSV sample and leaves the full two-pass scan to the
transactional background import job.
"""
from __future__ import annotations

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from core.gpr_data_model import detect_mygpr_airborne_sidecar_csv
from core.gpr_format_registry import get_format_spec
from core.gpr_vendor_readers import VENDOR_DIRECT_IMPORT_EXTENSIONS

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover
    h5py = None

DIRECT_IMPORT_EXTENSIONS = {".csv", ".txt", ".npy", ".npz", ".h5", ".hdf5"} | set(VENDOR_DIRECT_IMPORT_EXTENSIONS)
CancelCheck = Callable[[], bool] | None
ProgressCallback = Callable[[str, int, int], None] | None


@dataclass(frozen=True)
class ImportPreflightResult:
    """Result shown to users before importing one measurement file."""

    path: str
    exists: bool
    is_file: bool
    extension: str
    format_name: str
    support: str
    can_import: bool
    message: str
    suggestions: tuple[str, ...] = ()
    sample_count: int = 0
    trace_count: int = 0
    length_m: float = 0.0
    time_window_ns: float = 0.0
    dielectric_constant: float = 0.0
    data_min: float = 0.0
    data_max: float = 0.0
    source_kind: str = ""
    has_trajectory: bool = False
    column_summary: str = ""

    @property
    def shape_text(self) -> str:
        return f"{self.sample_count} × {self.trace_count}" if self.sample_count and self.trace_count else "导入后确定"

    def to_log_lines(self) -> list[str]:
        lines = [
            f"文件：{Path(self.path).name}",
            f"格式：{self.format_name or self.extension or '--'}",
            f"支持状态：{self.support}",
            f"矩阵尺寸：{self.shape_text}",
        ]
        if self.source_kind:
            lines.append(f"数据类型：{self.source_kind}")
        if self.length_m:
            lines.append(f"测线长度：{self.length_m:.2f} m")
        if self.time_window_ns:
            lines.append(f"时间窗：{self.time_window_ns:.2f} ns")
        if self.column_summary:
            lines.append(f"列识别：{self.column_summary}")
        lines.append(f"定位信息：{'已识别' if self.has_trajectory else '未识别'}")
        lines.append(f"结论：{self.message}")
        if self.suggestions:
            lines.append("建议：" + "；".join(self.suggestions))
        return lines


def _check_cancel(cancel_requested: CancelCheck) -> None:
    if cancel_requested is not None and cancel_requested():
        from core.job_manager import JobCancelled
        raise JobCancelled("导入预检已取消")


def _emit(callback: ProgressCallback, stage: str, current: int, total: int) -> None:
    if callback is not None:
        callback(stage, int(current), int(max(total, 1)))


def _sample_minmax(array: np.ndarray, *, max_values: int = 65536) -> tuple[float, float]:
    if array.size <= max_values:
        sample = np.asarray(array, dtype=np.float32).reshape(-1)
    else:
        row_step = max(int(np.ceil(array.shape[0] / 128)), 1)
        col_step = max(int(np.ceil(array.shape[1] / 512)), 1)
        sample = np.asarray(array[::row_step, ::col_step], dtype=np.float32).reshape(-1)
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return 0.0, 0.0
    return float(np.min(finite)), float(np.max(finite))


def _sample_numeric_csv(
    path: Path,
    *,
    cancel_requested: CancelCheck,
    progress_callback: ProgressCallback,
    max_numeric_rows: int = 4096,
) -> tuple[int, int, float, float, int]:
    """Inspect a bounded CSV sample instead of scanning the entire source."""
    total = max(path.stat().st_size, 1)
    numeric_rows = 0
    min_cols: int | None = None
    data_min = float("inf")
    data_max = float("-inf")
    consumed = 0
    with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as fh:
        reader = csv.reader(fh)
        for row_index, row in enumerate(reader, start=1):
            if row_index % 256 == 0:
                _check_cancel(cancel_requested)
                try:
                    consumed = int(fh.buffer.tell())
                except (AttributeError, OSError, ValueError):
                    consumed = min(total, row_index)
                _emit(progress_callback, "sample_csv", consumed, total)
            values: list[float] = []
            for item in row:
                try:
                    values.append(float(str(item).strip()))
                except (TypeError, ValueError):
                    continue
            if not values:
                continue
            numeric_rows += 1
            min_cols = len(values) if min_cols is None else min(min_cols, len(values))
            finite = np.asarray(values, dtype=np.float64)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                data_min = min(data_min, float(np.min(finite)))
                data_max = max(data_max, float(np.max(finite)))
            if numeric_rows >= max_numeric_rows:
                break
        try:
            consumed = int(fh.buffer.tell())
        except (AttributeError, OSError, ValueError):
            consumed = total if numeric_rows < max_numeric_rows else consumed
    _check_cancel(cancel_requested)
    _emit(progress_callback, "sample_csv", min(consumed or total, total), total)
    return (
        numeric_rows,
        int(min_cols or 0),
        0.0 if data_min == float("inf") else data_min,
        0.0 if data_max == float("-inf") else data_max,
        consumed,
    )


def _npz_matrix_shape(path: Path) -> tuple[tuple[int, ...], str]:
    """Read an embedded NPY header without decompressing the matrix payload."""
    with zipfile.ZipFile(path, "r") as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".npy")]
        if not names:
            raise ValueError("NPZ 内未找到 NPY 数组。")
        preferred = ["matrix.npy", "data.npy", "bscan.npy", "radargram.npy", "arr_0.npy"]
        member = next((name for wanted in preferred for name in names if Path(name).name.lower() == wanted), names[0])
        with archive.open(member, "r") as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
            else:
                shape, _fortran, dtype = np.lib.format.read_array_header_2_0(fh)
    return tuple(int(v) for v in shape), str(dtype)


def _hdf5_matrix_shape(path: Path) -> tuple[tuple[int, ...], str, str]:
    if h5py is None:
        raise RuntimeError("h5py 不可用，无法预检 HDF5。")
    found: tuple[tuple[int, ...], str, str] | None = None
    with h5py.File(path, "r") as handle:
        for key in ("matrix", "data", "bscan", "radargram"):
            if key in handle and getattr(handle[key], "ndim", 0) == 2:
                dataset = handle[key]
                return tuple(int(v) for v in dataset.shape), str(dataset.dtype), key

        def visitor(name, obj) -> None:
            nonlocal found
            if found is None and getattr(obj, "ndim", 0) == 2:
                found = (tuple(int(v) for v in obj.shape), str(obj.dtype), str(name))

        handle.visititems(visitor)
    if found is None:
        raise ValueError("HDF5 内未找到二维矩阵数据集。")
    return found


def _sidecar_preflight(src, suffix, sidecar, dielectric_constant, size, progress_callback):
    sample_count = int(sidecar["sample_count"])
    trace_count = int(sidecar["trace_count"])
    interval = float(sidecar["trace_interval_m"])
    from core.cdut_acquisition_import import csv_session, marker_sidecars

    identity = csv_session(src, trace_count)
    markers, _, _ = marker_sidecars(src, trace_count)
    if identity and not src.with_name(src.name + '.meta.jsonl').is_file():
        raise ValueError('带测次身份的CSV缺少原始元数据日志')
    suggestions = ["完整矩阵解析、轨迹提取和质检将在后台导入任务中执行"]
    if identity:
        suggestions.append("已识别测次身份；逐道 UUID、道号、波形 CRC 将在后台完整校验，当前并非完整性通过")
    if not src.with_name(src.name + '.meta.jsonl').is_file():
        suggestions.append("未提供逐道原始日志：原始道ID、姿态、采集时间不可恢复；第3列仍按旧地表高程解释，平台海拔角色需另行确认")
    if markers:
        suggestions.append(f"已识别 {len(markers)} 个采集标记（文件内1基道号；不代表已确认目标）")
    _emit(progress_callback, "inspect_header", size, size)
    return ImportPreflightResult(
        path=str(src), exists=True, is_file=True, extension=suffix,
        format_name="mygpr-airborne-sidecar-csv", support="direct", can_import=True,
        message="可直接导入；已由头信息识别为 MyGPR 航空 GPR 主数据。",
        suggestions=tuple(suggestions),
        sample_count=sample_count, trace_count=trace_count,
        length_m=interval * max(trace_count - 1, 1),
        time_window_ns=float(sidecar["time_window_ns"]), dielectric_constant=float(dielectric_constant),
        source_kind="MyGPR 航空 GPR 主数据 CSV", has_trajectory=True,
        column_summary="longitude, latitude, elevation_m, amplitude, height_m, timestamp_s",
    )


def _gprmax_distance_hint(simulation) -> str:
    status = simulation["distance_axis_status"]
    if status == "unknown":
        return "文件中的信息不足以确定横轴距离；可在测线属性中补录长度"
    if status == "gprmax_rx_steps":
        source = str(simulation.get("grid_spacing_source") or "")
        origin = (f"（网格间距取自 {source.split(':', 1)[1]}）"
                  if source.startswith("sidecar:") else "")
        return f"横轴按 rxsteps × 网格间距推算{origin}，不是逐道实测坐标"
    return "仿真数据不含 GPS、姿态与真实采集时间，横轴由逐道接收器坐标推导"


def _gprmax_preflight(src, suffix, size, dielectric_constant, progress_callback):
    """gprMax 4.x 仿真分支；不是仿真文件时返回 None，交回 CDUT / 矩阵分支。"""
    if h5py is None:
        return None
    from core.gprmax_hdf5 import (
        FORMAT_NAME as GPRMAX_FORMAT_NAME,
        SOURCE_KIND as GPRMAX_SOURCE_KIND,
        inspect_gprmax_hdf5,
        read_input_sidecar_metadata,
    )

    with h5py.File(src, "r") as handle:
        simulation = inspect_gprmax_hdf5(handle)
    if simulation is None:
        return None

    _emit(progress_callback, "inspect_header", size, size)
    model = read_input_sidecar_metadata(src)
    suggestions = [
        _gprmax_distance_hint(simulation),
        "深度换算使用导入时的介电常数，不等同于实测标定",
    ]
    if model.get("relative_permittivity"):
        suggestions.append(
            f"同目录 .in 声明背景相对介电常数 {model['relative_permittivity']:g}；"
            "如用于深度换算请在导入时确认")
    if model.get("center_frequency_hz"):
        suggestions.append(f"激励波形中心频率约 {model['center_frequency_hz'] / 1e9:.3g} GHz")
    version = str(simulation["gprmax_version"] or "")
    version_label = (f"gprMax {version}" if version and version != "unknown"
                     else "gprMax（未写入版本号）")
    suggestions.append(f"已识别 {version_label}，分量 {simulation['component']}")

    if simulation["merged_output"]:
        message = ("可直接导入；已识别 gprMax 正演仿真 B-scan，"
                   f"{simulation['sample_count']} 采样点 × {simulation['trace_count']} 道。")
    else:
        message = "可直接导入；已识别 gprMax 正演仿真结果（单次运行 / 多接收器）。"

    return ImportPreflightResult(
        path=str(src), exists=True, is_file=True, extension=suffix,
        format_name=GPRMAX_FORMAT_NAME, support="direct", can_import=True,
        message=message,
        suggestions=tuple(suggestions),
        sample_count=simulation["sample_count"], trace_count=simulation["trace_count"],
        length_m=float(simulation["distance_axis_m"][-1]),
        time_window_ns=float(simulation["time_window_ns"]),
        dielectric_constant=float(dielectric_constant),
        source_kind=GPRMAX_SOURCE_KIND, has_trajectory=False,
        column_summary=(f"dtype=float32; 分量={simulation['component']}; "
                        f"接收器={simulation['receiver']}"),
    )


def _sfcw_postprocessing_preflight(src, suffix, size, dielectric_constant, progress_callback):
    """Recognize signed UAV-SFCW postprocessing output before matrix fallback."""
    if h5py is None:
        return None
    from core.sfcw_postprocessing_hdf5 import (
        FORMAT_NAME,
        SOURCE_KIND,
        inspect_sfcw_postprocessing_hdf5,
    )

    with h5py.File(src, "r") as handle:
        info = inspect_sfcw_postprocessing_hdf5(handle)
        if info is None:
            return None
        low, high = _sample_minmax(handle[info["matrix_dataset"]])

    _emit(progress_callback, "inspect_header", size, size)
    suggestions = [
        "B-scan 使用有符号实数 real_bandpass；时间轴读取 delay_s，测线距离由 midpoint_x_m 累积计算",
        "相对深度按导入时的介电常数换算；仿真结果不含 GPS、姿态或真实采集时间",
    ]
    if info["state"].lower() == "diagnostic":
        suggestions.append("文件标记为 diagnostic，适用于诊断与对照，不代表已完成现场标定")
    unit_note = f"; 单位={info['unit']}" if info["unit"] else ""
    scale_note = f"; signed_scale={info['signed_scale']}" if info["signed_scale"] else ""
    return ImportPreflightResult(
        path=str(src), exists=True, is_file=True, extension=suffix,
        format_name=FORMAT_NAME, support="direct", can_import=True,
        message=("可直接导入；已识别 UAV-SFCW 后处理 B-scan，"
                 f"{info['sample_count']} 采样点 × {info['trace_count']} 道。"),
        suggestions=tuple(suggestions),
        sample_count=info["sample_count"], trace_count=info["trace_count"],
        length_m=float(info["distance_axis_m"][-1]) if info["distance_axis_m"].size else 0.0,
        time_window_ns=info["time_window_ns"], dielectric_constant=float(dielectric_constant),
        data_min=low, data_max=high, source_kind=SOURCE_KIND,
        has_trajectory=False,
        column_summary=(f"dtype={info['data_dtype']}; 波形=real_bandpass"
                        f"{unit_note}{scale_note}"),
    )


def _vendor_preflight(src, suffix, spec, size, dielectric_constant, progress_callback):
    """Inspect a native-subset vendor binary GPR file via gpr_io."""
    from core.gpr_io import auto_load_data
    from core.gpr_vendor_readers import find_vendor_sidecars

    payload = auto_load_data(str(src))
    matrix = np.asarray(payload["data"], dtype=np.float32)
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise ValueError(f"厂商 GPR 矩阵必须为非空二维数组，当前 shape={matrix.shape}")
    low, high = _sample_minmax(matrix)
    sample_count, trace_count = int(matrix.shape[0]), int(matrix.shape[1])
    header = dict(payload.get("header_info") or {})
    time_window_ns = float(header.get("total_time_ns") or 0.0)
    if not np.isfinite(time_window_ns) or time_window_ns < 0:
        time_window_ns = 0.0
    trace_interval_m = float(header.get("trace_interval_m") or 0.0)
    length_m = (
        float(trace_interval_m * max(trace_count - 1, 0))
        if np.isfinite(trace_interval_m) and trace_interval_m > 0 and trace_count > 1
        else 0.0
    )
    display_name = spec.display_name if spec is not None else suffix
    suggestions: list[str] = []
    if spec is not None and spec.notes:
        suggestions.append(spec.notes)
    sidecars = find_vendor_sidecars(src)
    if sidecars:
        names = "、".join(item.name for item in sidecars)
        suggestions.append(f"已检测到伴随文件（{names}），导入时将一并复制到项目目录")
    if time_window_ns <= 0.0 or length_m <= 0.0:
        suggestions.append("未从文件头提取到完整物理轴，可在导入时手动补录时间窗或道间距")
    _emit(progress_callback, "inspect_header", size, size)
    return ImportPreflightResult(
        path=str(src),
        exists=True,
        is_file=True,
        extension=suffix,
        format_name=display_name,
        support="native-subset",
        can_import=True,
        message=f"可直接导入；已解析 {display_name}，{sample_count} 采样点 × {trace_count} 道。",
        suggestions=tuple(suggestions),
        sample_count=sample_count,
        trace_count=trace_count,
        length_m=length_m,
        time_window_ns=time_window_ns,
        dielectric_constant=float(dielectric_constant),
        data_min=low,
        data_max=high,
        source_kind=display_name,
        has_trajectory=False,
        column_summary=f"dtype={matrix.dtype}; format={payload.get('format', suffix)}",
    )


def build_import_preflight(
    source: str | Path,
    *,
    line_id: str = "L01",
    dielectric_constant: float = 9.0,
    cancel_requested: CancelCheck = None,
    progress_callback: ProgressCallback = None,
) -> ImportPreflightResult:
    del line_id  # identity is validated by the project operation layer
    src = Path(source).expanduser().resolve()
    suffix = src.suffix.lower()
    spec = get_format_spec(src)
    display_name = spec.display_name if spec else (suffix or "未知格式")

    if not src.exists():
        return ImportPreflightResult(str(src), False, False, suffix, display_name, "missing", False, "数据文件不存在。", ("检查文件路径是否正确",))
    if not src.is_file():
        return ImportPreflightResult(str(src), True, False, suffix, display_name, "directory", False, "当前导入入口只支持单个文件，不支持目录。", ("请选择一个支持的 GPR 数据文件",))

    if suffix in DIRECT_IMPORT_EXTENSIONS:
        try:
            _check_cancel(cancel_requested)
            size = max(src.stat().st_size, 1)
            _emit(progress_callback, "inspect_header", 0, size)
            if suffix in VENDOR_DIRECT_IMPORT_EXTENSIONS:
                return _vendor_preflight(
                    src, suffix, spec, size, dielectric_constant, progress_callback
                )
            if suffix in {".csv", ".txt"}:
                sidecar = detect_mygpr_airborne_sidecar_csv(src)
                if sidecar is not None:
                    return _sidecar_preflight(
                        src, suffix, sidecar, dielectric_constant, size, progress_callback)
                rows, cols, low, high, consumed = _sample_numeric_csv(
                    src, cancel_requested=cancel_requested, progress_callback=progress_callback,
                )
                if rows < 32 or cols < 2:
                    raise ValueError(f"数值抽样不足以构成 B-scan：rows={rows}, cols={cols}")
                sampled_all = consumed >= size
                return ImportPreflightResult(
                    path=str(src), exists=True, is_file=True, extension=suffix,
                    format_name="csv-matrix", support="direct", can_import=True,
                    message="可直接导入；完整行列数将在后台两遍扫描后确定。" if not sampled_all else "可直接导入；数值矩阵抽样通过。",
                    suggestions=("导入任务支持进度、取消和事务回滚",
                                 "该矩阵未提供物理轴；未手动指定时，时间与距离显示为未知。"),
                    sample_count=rows if sampled_all else 0, trace_count=cols if sampled_all else 0,
                    dielectric_constant=float(dielectric_constant), data_min=low, data_max=high,
                    source_kind="二维数值矩阵", has_trajectory=False,
                    column_summary=f"已抽样 {rows} 个数值行，至少 {cols} 列" + ("（完整文件）" if sampled_all else "（有限抽样）"),
                )

            if suffix == ".npy":
                array = np.load(src, mmap_mode="r", allow_pickle=False)
                if array.ndim != 2:
                    raise ValueError(f"GPR 矩阵必须为二维，当前 shape={array.shape}")
                low, high = _sample_minmax(array)
                shape = tuple(int(v) for v in array.shape)
                dtype = str(array.dtype)
                del array
            elif suffix == ".npz":
                shape, dtype = _npz_matrix_shape(src)
                low = high = 0.0
            else:
                from core.acquisition_hdf5 import FORMAT_NAME, inspect_acquisition_hdf5

                if h5py is not None:
                    handled = _gprmax_preflight(
                        src, suffix, size, dielectric_constant, progress_callback)
                    if handled is not None:
                        return handled
                    handled = _sfcw_postprocessing_preflight(
                        src, suffix, size, dielectric_constant, progress_callback)
                    if handled is not None:
                        return handled
                    with h5py.File(src, "r") as handle:
                        acquisition = inspect_acquisition_hdf5(handle)
                    if acquisition is not None:
                        _emit(progress_callback, "inspect_header", size, size)
                        suggestions = ["传感器快照按道保留，缺失值不填零；未提供道间距时横轴仅表示道序号",
                                       "请在采集结束后导入；传感器有效值将在后台导入时读取"]
                        if acquisition.get('acquisition_markers'):
                            suggestions.append(f"已识别 {len(acquisition['acquisition_markers'])} 个采集标记（文件内1基道号；不代表已确认目标）")
                        if acquisition["time_axis_convention"] == "legacy_window_over_samples":
                            suggestions.append("文件未声明时间轴端点，沿用时窗/N；定量解释前请核对采集时间轴")
                        displayed = acquisition["store_component"] == "fdata"
                        if displayed:
                            suggestions.append("fdata 为仪器显示采样，保留原值；不等同于复数 S21 或已确认的时域实部")
                        magnitude = acquisition["store_component"] in ("mag", "magnitude")
                        if magnitude:
                            suggestions.append("幅值数据不含原始相位和正负号，不能视为有符号时域实部")
                        companions = acquisition.get("sfcw_companions", {})
                        if companions:
                            if companions["manifest"] == "missing":
                                suggestions.append("SFCW 原处理配置文件缺失；主波形可导入，原始频率及 ICZT 配置未确认")
                            else:
                                suggestions.append("已匹配同测次 SFCW 配置，时间轴采用原 ICZT 含末点约定")
                            if companions["raw_s21"] == "missing":
                                suggestions.append("SFCW 原始 S21 伴随文件缺失；可处理主波形，但无法从本文件重算原始频谱")
                            else:
                                suggestions.append("检测到原始 S21 伴随文件，本次仅导入主波形，未校验或重算频谱；请保留配套文件")
                        return ImportPreflightResult(
                            path=str(src), exists=True, is_file=True, extension=suffix,
                            format_name=FORMAT_NAME, support="direct", can_import=True,
                            message="可直接导入；已识别采集 HDF5，道×采样点将转换为采样点×道。",
                            suggestions=tuple(suggestions),
                            sample_count=acquisition["sample_count"], trace_count=acquisition["trace_count"],
                            time_window_ns=acquisition["time_window_ns"], dielectric_constant=float(dielectric_constant),
                            source_kind=("CDUT 仪器显示采样 A-Scan" if displayed else
                                         "CDUT 采集时域幅值 A-Scan" if magnitude else "CDUT 采集时域实部 A-Scan"),
                            column_summary=f"dtype=float32; 分量={acquisition['store_component']}",
                        )
                shape, dtype, dataset_name = _hdf5_matrix_shape(src)
                low = high = 0.0
                display_name = f"HDF5:{dataset_name}"
            if len(shape) != 2 or min(shape) <= 0:
                raise ValueError(f"GPR 矩阵必须为非空二维数组，当前 shape={shape}")
            _emit(progress_callback, "inspect_header", size, size)
            return ImportPreflightResult(
                path=str(src), exists=True, is_file=True, extension=suffix,
                format_name=display_name, support="direct", can_import=True,
                message="可直接导入；预检仅读取数组元数据，没有展开完整矩阵。",
                suggestions=(("完整复制、转换和质检将在统一后台任务中执行",
                              "该矩阵未提供物理轴；未手动指定时，时间与距离显示为未知。")
                             if suffix == '.npy' else ("完整复制、转换和质检将在统一后台任务中执行",)),
                sample_count=int(shape[0]), trace_count=int(shape[1]),
                dielectric_constant=float(dielectric_constant), data_min=low, data_max=high,
                source_kind="二维矩阵数据", column_summary=f"dtype={dtype}",
            )
        except Exception as exc:
            from core.job_manager import JobCancelled
            if isinstance(exc, JobCancelled):
                raise
            return ImportPreflightResult(
                path=str(src), exists=True, is_file=True, extension=suffix,
                format_name=display_name, support="direct-failed", can_import=False,
                message=f"文件格式已支持，但轻量预检未通过：{exc}",
                suggestions=("确认文件包含非空二维数值矩阵", "必要时先导出为标准 CSV / NPY / NPZ / H5"),
            )

    if spec is not None:
        return ImportPreflightResult(
            path=str(src), exists=True, is_file=True, extension=suffix,
            format_name=spec.display_name, support=spec.support, can_import=False,
            message=f"已识别 {spec.display_name}，但当前项目向导尚未直接解码该格式。",
            suggestions=(spec.notes or "建议先转换为 CSV / NPY / NPZ / H5 后导入", "后续可作为厂商格式专项适配"),
        )
    return ImportPreflightResult(
        path=str(src), exists=True, is_file=True, extension=suffix,
        format_name=display_name, support="unsupported", can_import=False,
        message=f"暂不支持该数据格式：{suffix or '无扩展名'}。",
        suggestions=("当前正式导入入口支持 CSV / TXT / NPY / NPZ / H5 / HDF5",),
    )


__all__ = ["DIRECT_IMPORT_EXTENSIONS", "ImportPreflightResult", "build_import_preflight"]
