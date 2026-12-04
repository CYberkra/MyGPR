"""Load completed CDUT streaming files for the strict batch input contract."""
from __future__ import annotations

import csv
import math
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np

from core.acquisition_hdf5 import (
    FORMAT_NAME,
    acquisition_trace_metadata,
    inspect_acquisition_hdf5,
    load_acquisition_hdf5,
)
from core.cdut_acquisition_import import csv_companion_metadata
from core.gpr_data_model import read_mygpr_airborne_sidecar_header
MemoryCheck = Callable[[int], None]

CDUT_BATCH_INPUT = "cdut_acquisition_v1"
CDUT_BATCH_CAPABILITY = "cdut_quick_process_v1"
CDUT_BATCH_SUFFIXES = frozenset({".csv", ".h5", ".hdf5"})
_FLOAT32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class CaptureInput:
    matrix: np.memmap
    header: dict[str, Any]
    trace_metadata: dict[str, np.ndarray]
    evidence: dict[str, Any]


def _preflight(
    samples: int, traces: int, directory: Path, output_count: int, check_memory: MemoryCheck,
) -> None:
    if min(samples, traces) < 2:
        raise ValueError("CDUT acquisition must have at least two samples and two traces")
    cells = samples * traces
    # Allow for the FFT work arrays, float conversion, CSV writer buffers and
    # per-trace metadata. The estimate is a guard, not a capacity guarantee.
    check_memory(cells * 96 + (samples + traces) * 1024 + 64 * 2**20)
    # Pandas serializes each sample as text. Keep room for every step, the
    # final matrix, the staging float32 matrix, and PNG/log overhead.
    byte_budget = cells * (4 + 32 * output_count) + 64 * 2**20
    if shutil.disk_usage(directory).free < byte_budget:
        raise OSError(f"CDUT batch requires approximately {byte_budget} bytes of free disk space")


def _fill_csv_matrix(path: Path, header_lines: int, matrix: np.memmap) -> None:
    samples, traces = matrix.shape
    expected = samples * traces
    count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        for _ in range(header_lines):
            next(reader, None)
        for row in reader:
            if not any(value.strip() for value in row):
                continue
            if count >= expected:
                raise ValueError(f"CDUT acquisition CSV row count exceeds {expected}")
            if not 4 <= len(row) <= 6:
                raise ValueError(f"CDUT acquisition CSV row {reader.line_num} must have 4 to 6 columns")
            try:
                amplitude = float(row[3])
            except ValueError as exc:
                raise ValueError(f"CDUT acquisition CSV row {reader.line_num} has an invalid amplitude") from exc
            if not math.isfinite(amplitude) or abs(amplitude) > _FLOAT32_MAX:
                raise ValueError(f"CDUT acquisition CSV row {reader.line_num} amplitude must be finite float32")
            trace, sample = divmod(count, samples)
            matrix[sample, trace] = amplitude
            count += 1
    if count != expected:
        raise ValueError(f"CDUT acquisition CSV row count is {count}; expected {expected}")


def _capture(matrix: np.memmap, details: dict[str, Any]) -> CaptureInput:
    samples, traces = matrix.shape
    window = float(details["time_window_ns"])
    endpoint = bool(details["time_axis_endpoint"])
    step = window / (samples - int(endpoint))
    header = {
        "a_scan_length": samples,
        "num_traces": traces,
        "total_time_ns": window,
        "time_step_s": step * 1e-9,
        "time_axis_endpoint": endpoint,
        "time_axis_ns": np.arange(samples, dtype=np.float64) * step,
        "time_axis_status": "known" if window > 0 else "unknown",
        "trace_interval_m": float(details.get("trace_interval_m", 0)),
        "distance_axis_status": details.get("distance_axis_status", "unknown"),
        "source_format": details["source_format"],
    }
    evidence = {
        "format": details["source_format"],
        "sample_count": samples,
        "trace_count": traces,
        "acquisition_id": details.get("acquisition_id"),
        "time_axis_status": header["time_axis_status"],
        "time_axis_convention": details["time_axis_convention"],
        "time_axis_endpoint": endpoint if window else None,
        "time_window_ns": window if window else None,
        "time_step_s": header["time_step_s"] if window else None,
        "csv_metadata_status": details.get("csv_metadata_status"),
        "store_component": details.get("store_component"),
    }
    return CaptureInput(matrix, header, acquisition_trace_metadata(details), evidence)


@contextmanager
def _csv_capture(
    source: Path, staging: Path, output_count: int, check_memory: MemoryCheck,
) -> Iterator[CaptureInput]:
    header, header_lines = read_mygpr_airborne_sidecar_header(source)
    samples, traces = int(header["sample_count"]), int(header["trace_count"])
    _preflight(samples, traces, staging.parent, output_count, check_memory)
    matrix = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32,
                                       shape=(samples, traces), fortran_order=True)
    try:
        _fill_csv_matrix(source, header_lines, matrix)
        companions = csv_companion_metadata(source, matrix)
        metadata = {
            **header,
            "source_format": "mygpr-airborne-sidecar-csv",
            "time_axis_endpoint": True,
            "time_axis_convention": "csv_reader_inclusive_interpretation",
            "csv_metadata_status": "unbound",
            **companions,
        }
        yield _capture(matrix, metadata)
    finally:
        getattr(matrix, "_mmap").close()


@contextmanager
def _hdf5_capture(
    source: Path, staging: Path, output_count: int, check_memory: MemoryCheck,
) -> Iterator[CaptureInput]:
    with h5py.File(source, "r") as handle:
        info = inspect_acquisition_hdf5(handle)
        if info is None:
            raise ValueError("Input is not a CDUT acquisition HDF5")
        _preflight(info["sample_count"], info["trace_count"], staging.parent, output_count, check_memory)
        dataset = load_acquisition_hdf5(handle, info, source=source, line_id=source.stem,
                                         length_m=None, dielectric_constant=9.0, output_npy=staging)
    matrix = dataset.matrix
    try:
        for start in range(0, info["sample_count"], 256):
            if not np.isfinite(matrix[start:start + 256]).all():
                raise ValueError("CDUT acquisition HDF5 amplitudes must be finite")
        yield _capture(matrix, {**dataset.metadata, "source_format": FORMAT_NAME})
    finally:
        getattr(matrix, "_mmap").close()


@contextmanager
def load_cdut_batch_input(
    source: Path, job_dir: Path, output_count: int, *, check_memory: MemoryCheck,
) -> Iterator[CaptureInput]:
    suffix = source.suffix.lower()
    if suffix not in CDUT_BATCH_SUFFIXES:
        raise ValueError("CDUT acquisition input must be a streaming CSV or HDF5")
    load = _csv_capture if suffix == ".csv" else _hdf5_capture
    with TemporaryDirectory(prefix=".input-", dir=job_dir) as directory:
        with load(source, Path(directory) / "matrix.npy", output_count, check_memory) as capture:
            yield capture
