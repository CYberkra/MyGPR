#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Line, raw-data and trajectory persistence mixin for field projects."""

from __future__ import annotations

import shutil
import json
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from core.field_project_models import FieldLineRecord, local_now, validate_line_id
from core.coordinate_projection import ProjectionError, project_lonlat_to_xy
from core.security_paths import resolve_managed_path
from core.gpr_data_model import GPRDataSet, load_gpr_dataset, load_gpr_dataset_for_import
from core.chunked_gpr_io import (
    ImportCancelled,
    LARGE_DATASET_THRESHOLD_BYTES,
    copy_file_chunked,
    save_dataset_directory,
)
from core.trajectory_model import TrajectoryModel, TrajectoryPoint
from core.field_data_quality import LineDataQualityReport, evaluate_line_data_quality


def _attach_source_metadata(dataset, source) -> None:
    """项目副本旁没有 .in：横轴与模型参数从原始路径补一次。"""
    if dataset.format_name != "gprmax-hdf5":
        return
    from core.gprmax_hdf5 import apply_neighbour_grid_spacing, read_input_sidecar_metadata

    apply_neighbour_grid_spacing(dataset, source)
    if "gprmax_input" in dataset.metadata:
        return
    sidecar = read_input_sidecar_metadata(source)
    if not sidecar:
        return
    dataset.metadata["gprmax_input"] = sidecar
    if sidecar.get("center_frequency_hz"):
        dataset.metadata["center_frequency_hz"] = float(sidecar["center_frequency_hz"])
    if sidecar.get("relative_permittivity"):
        dataset.metadata["model_relative_permittivity"] = float(sidecar["relative_permittivity"])


def _apply_manual_axes(dataset, time_window_ns, trace_interval_m) -> None:
    if time_window_ns is None and trace_interval_m is None:
        return
    if dataset.format_name not in {'csv-matrix-chunked', 'npy-matrix-chunked', 'hdf5-matrix-chunked'}:
        raise ValueError('手动轴参数仅适用于不含物理轴的纯矩阵文件。')
    if dataset.sample_count < 2:
        raise ValueError('至少需要两个采样点才能设置首末采样跨度。')
    if (time_window_ns is None or trace_interval_m is None or
            not np.isfinite(time_window_ns) or not np.isfinite(trace_interval_m) or
            time_window_ns <= 0 or trace_interval_m <= 0):
        raise ValueError('时间窗和道间距必须为有限正数。')
    dataset.time_window_ns = float(time_window_ns)
    dataset.time_axis_ns = np.linspace(0, time_window_ns, dataset.sample_count, dtype=np.float32)
    from core.gpr_data_model import time_to_depth_axis
    dataset.depth_axis_m = time_to_depth_axis(dataset.time_axis_ns, dataset.dielectric_constant)
    dataset.distance_axis_m = np.arange(dataset.trace_count, dtype=np.float32) * float(trace_interval_m)
    dataset.metadata.update(physical_axes_source='user_input', time_axis_endpoint=True,
                            time_axis_status='known',
                            time_step_s=float(time_window_ns) * 1e-9 / max(dataset.sample_count - 1, 1),
                            trace_interval_m=float(trace_interval_m), distance_axis_status='provided_length')


class FieldLineStoreMixin:
    """Manage measurement-line records and normalized raw artifacts."""

    # 宿主类（FieldProjectStore）注入的状态与能力：mixin 只声明契约、不持有
    # 状态。纯类级注解，不产生实例属性，零运行时影响；此前 mypy 因缺声明
    # 在本文件上报 51 个 attr-defined 错误。
    root: Any
    storage: Any
    manifest: Any
    write_json: Any
    save_manifest: Any
    append_log: Any
    assert_writable: Any

    @staticmethod
    def _safe_line_id(line_id: str) -> str:
        return validate_line_id(line_id)

    def list_lines(self) -> list[FieldLineRecord]:
        return self.manifest.line_records()

    def upsert_line(self, line: FieldLineRecord) -> None:
        lines = self.list_lines()
        for idx, existing in enumerate(lines):
            if existing.line_id == line.line_id:
                lines[idx] = line
                break
        else:
            lines.append(line)
        self.manifest.set_lines(lines)
        self.save_manifest()
        if getattr(self.storage, "is_hybrid", False):
            h5_path = self.storage.line_container_relative_path(line.line_id) if self.storage.line_container_path(line.line_id).exists() else ""
            self.storage.catalog.upsert_line(line, h5_path=h5_path)

    def get_line(self, line_id: str) -> FieldLineRecord:
        line_id = self._safe_line_id(line_id)
        for line in self.list_lines():
            if line.line_id == line_id:
                return line
        raise KeyError(line_id)

    def import_line_file(
        self, line_id: str, source: str | Path, *, name: str | None = None,
        copy_into_project: bool = True, dielectric_constant: float = 9.0,
        time_window_ns: float | None = None, trace_interval_m: float | None = None,
        cancel_requested=None, progress_callback=None,
    ) -> FieldLineRecord:
        from core.project_mutation import project_mutation

        safe = self._safe_line_id(line_id)
        with project_mutation(self, "import-line", files=(self.gpr_dataset_path(safe),),
                              trees=(self.root / "raw" / safe,)):
            return self._import_line_file(
                safe, source, name=name, copy_into_project=copy_into_project,
                dielectric_constant=dielectric_constant, cancel_requested=cancel_requested,
                time_window_ns=time_window_ns, trace_interval_m=trace_interval_m,
                progress_callback=progress_callback,
            )

    def _prepare_import_companions(self, line_id, src, dest, copy_into_project, *,
                                   cancel_requested=None, progress_callback=None):
        companion_files = []
        previous_manifest = self.root / "raw" / line_id / "import_manifest.json"
        from core.cdut_acquisition_import import remove_owned_companions
        if previous_manifest.is_file():
            with previous_manifest.open(encoding="utf-8") as stream:
                previous_import = json.load(stream)
            companion_files = previous_import.get("acquisition_companion_files", [])
            if companion_files:
                owned_parent = (self.root / previous_import['copied_path']).resolve().parent
                if not owned_parent.is_relative_to(previous_manifest.parent.resolve()):
                    raise ValueError('项目伴随文件目录越界')
                if owned_parent != dest.parent.resolve():
                    # Includes copy -> external-reference replacements. Clean
                    # owned project copies, never the external source folder.
                    remove_owned_companions(owned_parent, companion_files)
                    companion_files = []
        if copy_into_project:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src != dest:
                copy_file_chunked(
                    src, dest, cancel_requested=cancel_requested, progress_callback=progress_callback
                )
                from core.cdut_acquisition_import import copy_acquisition_companions

                companion_files = copy_acquisition_companions(
                    src, dest, companion_files, copy_file_chunked,
                    cancel_requested=cancel_requested, progress_callback=progress_callback,
                )
                from core.gpr_vendor_readers import VENDOR_DIRECT_IMPORT_EXTENSIONS, find_vendor_sidecars

                if src.suffix.lower() in VENDOR_DIRECT_IMPORT_EXTENSIONS:
                    for sidecar in find_vendor_sidecars(src):
                        target = dest.parent / sidecar.name
                        if sidecar.resolve() != target.resolve():
                            copy_file_chunked(
                                sidecar, target, cancel_requested=cancel_requested,
                                progress_callback=progress_callback,
                            )
        else:
            # If the reference itself is an existing project copy, retain its
            # ownership record for safe cleanup on the next replacement.
            if not dest.is_relative_to(previous_manifest.parent):
                companion_files = []
        return companion_files

    def _import_line_file(
        self,
        line_id: str,
        source: str | Path,
        *,
        name: str | None = None,
        copy_into_project: bool = True,
        dielectric_constant: float = 9.0,
        time_window_ns: float | None = None,
        trace_interval_m: float | None = None,
        cancel_requested=None,
        progress_callback=None,
    ) -> FieldLineRecord:
        """Import one line with cooperative cancellation and bounded memory.

        Matrix normalization is performed through a project-local staging
        directory.  The caller's transaction removes the entire raw directory
        on failure/cancellation, while this method also cleans its own staging
        artifacts defensively.
        """
        line_id = self._safe_line_id(line_id)
        src = Path(source).resolve()
        if not src.exists():
            raise FileNotFoundError(src)
        dest = self.root / "raw" / line_id / src.name if copy_into_project else src
        if copy_into_project and dest == self.trajectory_path(line_id):
            dest = dest.parent / "sources" / src.name
        staging = self.root / "raw" / line_id / f".import_staging_{uuid.uuid4().hex}"
        companion_files = self._prepare_import_companions(
            line_id, src, dest, copy_into_project, cancel_requested=cancel_requested,
            progress_callback=progress_callback,
        )
        try:
            line = self.get_line(line_id)
        except KeyError:
            line = FieldLineRecord(line_id=line_id, name=name or line_id)
        size_mb = dest.stat().st_size / (1024 * 1024)
        line.name = name or line.name
        line.time_window_override_ns = 0.0
        line.raw_path = dest.relative_to(self.root).as_posix() if dest.is_relative_to(self.root) else str(dest)
        # Avoid scanning a multi-gigabyte CSV a second time only to populate a
        # decorative row count.  The normalized dataset supplies sample_count.
        line.raw_rows = 0
        line.raw_size_mb = round(size_mb, 3)
        line.processing_status = "已导入"
        line.updated_at = local_now()
        self._clear_import_navigation(line, dest)
        self.upsert_line(line)
        self.append_log(f"导入测线 {line_id}: {dest.name}, size={line.raw_size_mb:.3f}MB")
        dataset = None
        try:
            from core.gpr_vendor_readers import VENDOR_DIRECT_IMPORT_EXTENSIONS

            allowed_import_suffixes = {".csv", ".txt", ".npy", ".npz", ".h5", ".hdf5"} | set(
                VENDOR_DIRECT_IMPORT_EXTENSIONS
            )
            if src.suffix.lower() not in allowed_import_suffixes:
                return self.get_line(line_id)
            dataset = load_gpr_dataset_for_import(
                dest,
                line_id=line_id,
                staging_dir=staging,
                length_m=line.length_m or None,
                dielectric_constant=float(dielectric_constant),
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
            )
            _attach_source_metadata(dataset, src)
            _apply_manual_axes(dataset, time_window_ns, trace_interval_m)
            trajectory_rows = dataset.metadata.pop("trajectory_rows", None) if isinstance(dataset.metadata, dict) else None
            dataset.metadata["acquisition_companion_files"] = companion_files
            dataset.metadata["marker_source_version"] = str(uuid.uuid4())
            self.save_gpr_dataset(
                line_id, dataset, cancel_requested=cancel_requested, progress_callback=progress_callback
            )
            projection_payload = self._import_line_trajectory(line_id, trajectory_rows)
            self._write_import_manifest(line_id, src, dest, dataset, trajectory_rows, projection_payload)
            self._check_imported_line_quality(line_id)
            return self.get_line(line_id)
        except ImportCancelled:
            self.append_log(f"测线 {line_id} 导入已取消，正在回滚。")
            raise
        except Exception as exc:
            self.append_log(f"测线 {line_id} 未归一化为矩阵数据: {exc}")
            raise
        finally:
            if dataset is not None and isinstance(dataset.matrix, np.memmap):
                dataset.matrix._mmap.close()
            shutil.rmtree(staging, ignore_errors=True)


    def _check_imported_line_quality(self, line_id: str) -> None:
        try:
            self.run_line_quality_check(line_id)
        except Exception as exc:
            self.append_log(f"测线 {line_id} 数据质检失败: {exc}")

    def _clear_import_navigation(self, line: FieldLineRecord, import_path: Path) -> None:
        """Unbind navigation from the replaced acquisition inside its transaction."""
        line.trajectory_path = ""
        line.sensor_sync_manifest_path = ""
        line.trace_metadata_path = ""
        line.rtk_status = "未定位"
        line.sensor_sync_status = "未同步"
        # load_trajectory also supports this historical path without a pointer.
        legacy_path = self.trajectory_path(line.line_id)
        if legacy_path != import_path:
            legacy_path.unlink(missing_ok=True)


    def _import_line_trajectory(self, line_id, trajectory_rows):
        """Persist projected navigation from the normalized import."""
        projection_payload = {"status": "not_applicable"}
        if trajectory_rows:
            lon = [float(row.get("longitude", 0.0)) for row in trajectory_rows]
            lat = [float(row.get("latitude", 0.0)) for row in trajectory_rows]
            try:
                x_values, y_values, projection = project_lonlat_to_xy(
                    lon, lat, coordinate_system=getattr(self.manifest, "coordinate_system", ""),
                )
                projection_payload = {
                    "status": "ok", "coordinate_system": projection.description,
                    "epsg": projection.epsg, "zone": projection.zone,
                    "source_epsg": projection.source_epsg, "is_auto": projection.is_auto,
                }
            except ProjectionError as exc:
                x_values, y_values = lon, lat
                projection_payload = {
                    "status": "failed",
                    "coordinate_system": getattr(self.manifest, "coordinate_system", ""),
                    "error": str(exc),
                }
                self.append_log(f"测线 {line_id} 坐标投影失败，空间成果将标记为未投影：{exc}")
            coord_text = str(projection_payload.get("coordinate_system") or "未投影")
            points = [
                TrajectoryPoint(
                    distance_m=float(row.get("distance_m", 0.0)),
                    x=float(x_values[idx]), y=float(y_values[idx]),
                    # CSV 第 3 列 elevation 是地表高程、第 5 列 height_m 是
                    # 飞行高度（离地）；轨迹海拔 = 地表 + 飞行高度，
                    # 与 sensor_sync 的 local_z = ground + flight 语义一致
                    z=(float(row.get("elevation", 0.0)) if row.get('elevation_role') == 'platform'
                       else float(row.get("elevation", 0.0)) + float(row.get("height_m", 0.0))),
                    flight_height_m=float(row.get("height_m", 0.0)),
                    timestamp_s=float(row.get("timestamp_s", float('nan'))),
                    roll_deg=float(row.get("roll_deg", float('nan'))),
                    pitch_deg=float(row.get("pitch_deg", float('nan'))),
                    yaw_deg=float(row.get("yaw_deg", float('nan'))),
                    quality="已投影" if projection_payload.get("status") == "ok" else "未投影",
                    longitude=float(row.get("longitude", 0.0)),
                    latitude=float(row.get("latitude", 0.0)),
                    coordinate_system=coord_text,
                )
                for idx, row in enumerate(trajectory_rows)
            ]
            self.save_trajectory(line_id, TrajectoryModel(points))
            projected_line = self.get_line(line_id)
            projected_line.rtk_status = "已投影" if projection_payload.get("status") == "ok" else "未投影"
            self.upsert_line(projected_line)
        return projection_payload

    def _write_import_manifest(self, line_id, src, dest, dataset, trajectory_rows, projection_payload):
        """Record the fact source and normalization evidence after data commit."""
        self.write_json(
            self.root / "raw" / line_id / "import_manifest.json",
            {
                "schema": "mygpr.import_manifest.v2",
                "line_id": line_id, "source_path": str(src),
                "copied_path": dest.relative_to(self.root).as_posix() if dest.is_relative_to(self.root) else str(dest),
                "format_name": dataset.format_name, "sample_count": dataset.sample_count,
                "trace_count": dataset.trace_count, "length_m": dataset.length_m,
                "time_window_ns": dataset.time_window_ns, "has_trajectory": bool(trajectory_rows),
                "projection": projection_payload,
                "acquisition_companion_files": dataset.metadata.get("acquisition_companion_files", []),
                "columns": dataset.metadata.get("columns", []) if isinstance(dataset.metadata, dict) else [],
                "storage_mode": (
                    "hdf5_line_container" if getattr(self.storage, "is_hybrid", False)
                    else ("memmap_directory" if Path(self.root / self.get_line(line_id).gpr_dataset_path).is_dir() else "npz")
                ),
                "imported_at": local_now(),
            },
        )

    def gpr_dataset_path(self, line_id: str) -> Path:
        line_id = self._safe_line_id(line_id)
        if getattr(self.storage, "is_hybrid", False):
            return self.storage.line_container_path(line_id)
        return self.root / "raw" / line_id / f"{line_id}_gpr_dataset.npz"

    def gpr_chunked_dataset_path(self, line_id: str) -> Path:
        line_id = self._safe_line_id(line_id)
        return self.root / "raw" / line_id / f"{line_id}_gpr_dataset"

    def gpr_metadata_path(self, line_id: str) -> Path:
        line_id = self._safe_line_id(line_id)
        return self.root / "raw" / line_id / f"{line_id}_gpr_meta.json"

    def trajectory_path(self, line_id: str) -> Path:
        line_id = self._safe_line_id(line_id)
        return self.root / "raw" / line_id / f"{line_id}_trajectory.csv"

    def quality_report_path(self, line_id: str) -> Path:
        line_id = self._safe_line_id(line_id)
        return self.root / "raw" / line_id / f"{line_id}_quality_report.json"

    def save_quality_report(self, line_id: str, report: LineDataQualityReport) -> Path:
        line_id = self._safe_line_id(line_id)
        path = self.quality_report_path(line_id)
        self.write_json(path, report.to_dict())
        try:
            line = self.get_line(line_id)
        except KeyError:
            line = FieldLineRecord(line_id=line_id, name=line_id)
        line.data_quality = report.status_label
        line.updated_at = report.checked_at
        self.upsert_line(line)
        self.append_log(f"数据质检 {line_id}: {report.status_label}; {report.orientation_message}")
        return path

    def load_quality_report(self, line_id: str) -> LineDataQualityReport | None:
        line_id = self._safe_line_id(line_id)
        path = self.quality_report_path(line_id)
        if not path.exists():
            return None
        try:
            import json
            report = LineDataQualityReport.from_dict(json.loads(path.read_text(encoding="utf-8")))
            return self._quality_report_axes(line_id, report)
        except Exception:
            return None

    def run_line_quality_check(self, line_id: str) -> LineDataQualityReport:
        line_id = self._safe_line_id(line_id)
        dataset = self.load_gpr_dataset(line_id)
        try:
            trajectory = self.load_trajectory(line_id)
        except Exception:
            trajectory = None
        report = evaluate_line_data_quality(dataset, trajectory)
        report = self._quality_report_axes(line_id, report, dataset)
        self.save_quality_report(line_id, report)
        return report

    def _quality_report_axes(self, line_id, report, dataset=None):
        """Expose current project calibration, never matrix placeholder axes."""
        dataset = dataset if dataset is not None else self.load_gpr_dataset(line_id)
        line = self.get_line(line_id)
        metadata = dataset.metadata or {}
        matrix = str(line.data_format or '').split('+')[0] in {
            'csv-matrix-chunked', 'npy-matrix-chunked', 'hdf5-matrix-chunked'}
        legacy_unknown = (matrix and metadata.get('time_axis_status') != 'known'
                          and metadata.get('physical_axes_source') != 'user_input')
        time_known = line.time_window_override_ns > 0 or (metadata.get('time_axis_status') != 'unknown' and not legacy_unknown)
        distance_known = (line.distance_override == 'measured' or
                          (line.distance_override != 'unknown' and metadata.get('distance_axis_status') != 'unknown' and not legacy_unknown))
        return replace(report,
                       time_window_ns=float(line.time_window_override_ns or dataset.time_window_ns) if time_known else 0.0,
                       length_m=float(line.length_m if line.distance_override == 'measured' else dataset.length_m) if distance_known else 0.0,
                       time_axis_status='known' if time_known else 'unknown',
                       distance_axis_status='known' if distance_known else 'unknown')

    def run_project_quality_check(
        self,
        *,
        cancel_requested=None,
        progress_callback=None,
    ) -> list[LineDataQualityReport]:
        reports: list[LineDataQualityReport] = []
        lines = [line for line in self.list_lines() if line.gpr_dataset_path]
        for index, line in enumerate(lines, start=1):
            if cancel_requested is not None and cancel_requested():
                from core.job_manager import JobCancelled
                raise JobCancelled("项目质检已取消")
            try:
                reports.append(self.run_line_quality_check(line.line_id))
            except Exception as exc:
                self.append_log(f"数据质检 {line.line_id} 失败: {exc}")
            if progress_callback is not None:
                progress_callback(index, max(len(lines), 1), f"质检 {line.line_id}")
        return reports

    def save_gpr_dataset(
        self,
        line_id: str,
        dataset: GPRDataSet,
        *,
        cancel_requested=None,
        progress_callback=None,
    ) -> Path:
        self.assert_writable()
        line_id = self._safe_line_id(line_id)
        matrix_bytes = int(dataset.matrix.size * np.dtype(dataset.matrix.dtype).itemsize)
        dataset.metadata.setdefault("marker_source_version", str(uuid.uuid4()))
        if getattr(self.storage, "is_hybrid", False):
            path, data_sha256 = self.storage.save_raw_dataset(
                line_id, dataset, cancel_requested=cancel_requested, progress_callback=progress_callback
            )
            storage_mode = "hdf5_line_container"
        else:
            npz_path = self.gpr_dataset_path(line_id)
            chunked_path = self.gpr_chunked_dataset_path(line_id)
            if matrix_bytes >= LARGE_DATASET_THRESHOLD_BYTES:
                source_npy = dataset.metadata.get("staging_matrix_path") if isinstance(dataset.metadata, dict) else None
                path = save_dataset_directory(
                    chunked_path, matrix=dataset.matrix,
                    distance_axis_m=dataset.distance_axis_m, time_axis_ns=dataset.time_axis_ns,
                    depth_axis_m=dataset.depth_axis_m, metadata=dataset.to_metadata(),
                    cancel_requested=cancel_requested, progress_callback=progress_callback,
                    source_npy=source_npy if source_npy and Path(source_npy).exists() else None,
                )
                npz_path.unlink(missing_ok=True)
                storage_mode = "memmap_directory"
            else:
                path = dataset.save_npz(
                    npz_path,
                    cancel_checker=cancel_requested,
                    progress_callback=(
                        (lambda current, total, message: progress_callback(message, current, total))
                        if progress_callback is not None else None
                    ),
                )
                if chunked_path.exists():
                    from core.permanent_delete import safe_rmtree
                    safe_rmtree(chunked_path)
                storage_mode = "npz"
        metadata = dataset.to_metadata()
        metadata["storage_mode"] = storage_mode
        metadata["matrix_bytes"] = matrix_bytes
        if getattr(self.storage, "is_hybrid", False):
            metadata["data_sha256"] = data_sha256
            metadata["dataset_path"] = "/raw/bscan"
        self.write_json(self.gpr_metadata_path(line_id), metadata)
        try:
            line = self.get_line(line_id)
        except KeyError:
            line = FieldLineRecord(line_id=line_id, name=line_id)
        line.length_m = round(float(dataset.length_m), 2) if dataset.length_m else line.length_m
        if dataset.metadata.get('distance_axis_status') == 'unknown':
            line.distance_override = 'unknown'
        elif dataset.metadata.get('distance_axis_status') and line.distance_override == 'unknown':
            line.distance_override = ''
        line.raw_rows = int(dataset.sample_count)
        line.trace_count = int(dataset.trace_count)
        line.raw_size_mb = round(self._path_size(path) / (1024 * 1024), 3)
        line.gpr_dataset_path = path.relative_to(self.root).as_posix()
        line.data_format = dataset.format_name
        line.processing_status = "已导入" if line.processing_status in {"未处理", "未定位", ""} else line.processing_status
        line.updated_at = local_now()
        self.upsert_line(line)
        length_text = '未知' if dataset.metadata.get('distance_axis_status') == 'unknown' else f'{dataset.length_m:.2f}m'
        self.append_log(
            f"保存归一化 GPR 数据 {line_id}: {dataset.sample_count}×{dataset.trace_count}, "
            f"length={length_text}, storage={storage_mode}"
        )
        return path

    @staticmethod
    def _path_size(path: Path) -> int:
        if path.is_dir():
            return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        return path.stat().st_size

    def load_gpr_dataset(self, line_id: str) -> GPRDataSet:
        line_id = self._safe_line_id(line_id)
        line = self.get_line(line_id)
        if getattr(self.storage, "is_hybrid", False):
            path = self.storage.line_container_path(line_id)
            if not path.exists():
                raise FileNotFoundError(path)
            return self.storage.load_raw_dataset(line_id)
        # manifest JSON 是用户可写字段，相对路径必须证明仍受管理目录约束
        path = (
            resolve_managed_path(self.root, line.gpr_dataset_path)
            if line.gpr_dataset_path
            else self.gpr_dataset_path(line_id)
        )
        if not path.exists():
            alternative = self.gpr_chunked_dataset_path(line_id)
            if alternative.exists():
                path = alternative
            else:
                raise FileNotFoundError(path)
        return load_gpr_dataset(path, line_id=line_id, length_m=line.length_m or None, mmap_mode="r")

    def transpose_gpr_dataset(
        self,
        line_id: str,
        *,
        cancel_requested=None,
        progress_callback=None,
    ) -> LineDataQualityReport:
        """Transpose a normalized B-scan through a background-safe transaction.

        The original normalized dataset is backed up before the replacement is
        committed.  Large datasets use a directory-backed, cancellable backup;
        compact datasets keep the historical NPZ backup contract.
        """
        from core.job_manager import JobCancelled

        self.assert_writable()

        def check_cancel() -> None:
            if cancel_requested is not None and cancel_requested():
                raise JobCancelled("B-scan 方向修正已取消")

        def report(current: int, total: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(int(current), int(total), str(message))

        line_id = self._safe_line_id(line_id)
        check_cancel()
        report(0, 100, "读取当前标准化 B-scan")
        dataset = self.load_gpr_dataset(line_id)
        old_shape = [int(dataset.sample_count), int(dataset.trace_count)]
        matrix_bytes = int(dataset.matrix.size * dataset.matrix.dtype.itemsize)
        fix_dir = self.root / "raw" / line_id / "orientation_fixes"
        fix_dir.mkdir(parents=True, exist_ok=True)
        timestamp = local_now().replace(":", "-").replace(" ", "_")

        report(5, 100, "备份修正前数据")
        if matrix_bytes >= LARGE_DATASET_THRESHOLD_BYTES:
            backup_path = fix_dir / f"{line_id}_before_transpose_{timestamp}"
            save_dataset_directory(
                backup_path,
                matrix=dataset.matrix,
                distance_axis_m=dataset.distance_axis_m,
                time_axis_ns=dataset.time_axis_ns,
                depth_axis_m=dataset.depth_axis_m,
                metadata=dataset.to_metadata(),
                cancel_requested=cancel_requested,
                progress_callback=(
                    (lambda _stage, current, total: report(5 + int(25 * current / max(total, 1)), 100, "分块备份原始矩阵"))
                    if progress_callback is not None else None
                ),
            )
        else:
            backup_path = fix_dir / f"{line_id}_before_transpose_{timestamp}.npz"
            dataset.save_npz(
                backup_path,
                cancel_checker=cancel_requested,
                progress_callback=lambda current, total, message: report(5 + 25 * current, 100, message),
            )

        check_cancel()
        metadata = dict(dataset.metadata or {})
        fixes = list(metadata.get("orientation_fixes", [])) if isinstance(metadata.get("orientation_fixes", []), list) else []
        fixes.append(
            {
                "operation": "transpose",
                "applied_at": local_now(),
                "old_shape": old_shape,
                "backup_path": backup_path.relative_to(self.root).as_posix(),
                "reason": "manual_quality_action",
            }
        )
        metadata["orientation_fixes"] = fixes
        metadata["orientation_corrected"] = True
        metadata['marker_source_version'] = str(uuid.uuid4())
        metadata['marker_source_orientation_valid'] = False
        transposed = GPRDataSet.from_matrix(
            line_id,
            dataset.matrix.T,
            length_m=float(dataset.length_m),
            time_window_ns=float(dataset.time_window_ns),
            dielectric_constant=float(dataset.dielectric_constant),
            source_path=dataset.source_path,
            format_name=f"{dataset.format_name}+transpose",
            metadata=metadata,
        )
        report(35, 100, "分块写入转置结果")
        saved_path = self.save_gpr_dataset(
            line_id,
            transposed,
            cancel_requested=cancel_requested,
            progress_callback=(
                (lambda current, total, _message: report(35 + int(50 * current / max(total, 1)), 100, "写入转置矩阵"))
                if progress_callback is not None else None
            ),
        )
        # The replacement has committed.  Do not honour a late cancellation as
        # an apparent rollback; complete metadata and quality records atomically.
        manifest_path = self.root / "raw" / line_id / "orientation_fix_manifest.json"
        payload = {
            "schema": "mygpr.orientation_fix.v2",
            "line_id": line_id,
            "operation": "transpose",
            "applied_at": local_now(),
            "old_shape": old_shape,
            "new_shape": [int(transposed.sample_count), int(transposed.trace_count)],
            "backup_path": backup_path.relative_to(self.root).as_posix(),
            "dataset_path": saved_path.relative_to(self.root).as_posix(),
            "axis_rebuild_policy": "matrix_transposed_axes_rebuilt_from_previous_length_and_time_window",
            "axis_warning": "Distance/time/depth axes were rebuilt from the previous normalized dataset metadata; verify against source CSV before using as final engineering deliverable.",
        }
        self.write_json(manifest_path, payload)
        report(90, 100, "重新执行数据质检")
        quality = self.run_line_quality_check(line_id)
        self.append_log(
            f"B-scan 方向修正 {line_id}: {old_shape[0]}×{old_shape[1]} -> {transposed.sample_count}×{transposed.trace_count}"
        )
        report(100, 100, "B-scan 方向修正完成")
        return quality

    def save_trajectory(self, line_id: str, trajectory: TrajectoryModel) -> Path:
        self.assert_writable()
        line_id = self._safe_line_id(line_id)
        path = trajectory.to_csv(self.trajectory_path(line_id))
        try:
            line = self.get_line(line_id)
        except KeyError:
            line = FieldLineRecord(line_id=line_id, name=line_id)
        line.trajectory_path = path.relative_to(self.root).as_posix()
        line.updated_at = local_now()
        self.upsert_line(line)
        self.append_log(f"保存 RTK/IMU 轨迹 {line_id}: {path.name}, points={len(trajectory.points)}")
        return path

    def load_trajectory(self, line_id: str) -> TrajectoryModel:
        line_id = self._safe_line_id(line_id)
        try:
            line = self.get_line(line_id)
            # trajectory_path 同样来自用户可写的 manifest，需受控解析
            path = (
                resolve_managed_path(self.root, line.trajectory_path)
                if line.trajectory_path
                else self.trajectory_path(line_id)
            )
        except KeyError:
            path = self.trajectory_path(line_id)
        if path.exists():
            return TrajectoryModel.from_csv(path)
        raise FileNotFoundError(path)


__all__ = ["FieldLineStoreMixin"]
