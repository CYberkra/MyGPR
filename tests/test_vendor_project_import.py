# -*- coding: utf-8 -*-
"""Regression tests for wiring vendor binary GPR formats into project import."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from core.field_import_preview import build_import_preflight
from core.field_project_operations import (
    create_project,
    import_line_data,
    validate_import_source,
)
from core.gpr_vendor_readers import VENDOR_DIRECT_IMPORT_EXTENSIONS
from core.field_project_operations import RecentProjectsStore


def _write_mala_rd3(directory: Path, stem: str = "line_mala", samples: int = 40, traces: int = 12) -> Path:
    rad = directory / f"{stem}.rad"
    rad.write_text(
        "\n".join(
            [
                f"SAMPLES:{samples}",
                "FREQUENCY:400",
                "TIMEWINDOW:50.0",
                "DISTANCE INTERVAL:0.05",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = np.arange(samples * traces, dtype="<i2").reshape(traces, samples)
    rd3 = directory / f"{stem}.rd3"
    rd3.write_bytes(data.tobytes())
    return rd3


def _write_gssi_dzt(directory: Path, stem: str = "line_gssi", samples: int = 36, traces: int = 10) -> Path:
    header = bytearray(1024)
    struct.pack_into("<H", header, 0, 0x00FF)      # rh_tag
    struct.pack_into("<H", header, 2, 1024)        # rh_data offset
    struct.pack_into("<H", header, 4, samples)     # rh_nsamp
    struct.pack_into("<H", header, 6, 16)          # rh_bits
    struct.pack_into("<f", header, 10, 20.0)       # rh_sps
    struct.pack_into("<f", header, 14, 10.0)       # rh_spm
    struct.pack_into("<f", header, 26, 40.0)       # rh_range (ns)
    struct.pack_into("<H", header, 30, 1)          # rh_npass
    struct.pack_into("<H", header, 52, 1)          # rh_nchan
    payload = (np.arange(samples * traces, dtype="<u2") + 1000).tobytes()
    dzt = directory / f"{stem}.dzt"
    dzt.write_bytes(bytes(header) + payload)
    return dzt


def test_vendor_rd3_preflight_and_project_import_copies_rad_sidecar(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = _write_mala_rd3(src_dir)

    resolved, support, _ = validate_import_source(src)
    assert resolved == src.resolve()
    assert support == "native"

    preview = build_import_preflight(src, line_id="L01")
    assert preview.can_import is True
    assert preview.support == "native-subset"
    assert preview.sample_count == 40
    assert preview.trace_count == 12
    assert abs(preview.time_window_ns - 50.0) < 1e-4
    assert preview.length_m > 0.0

    recent = RecentProjectsStore(tmp_path / "recent.json")
    store = create_project(tmp_path / "proj", name="厂商格式测试", recent_store=recent)
    line = import_line_data(store, src, line_id="L01", name="MALA测线")

    assert line.line_id == "L01"
    assert line.gpr_dataset_path == "data/lines/L01.h5"
    assert (store.root / "raw" / "L01" / "line_mala.rad").is_file()
    dataset = store.load_gpr_dataset("L01")
    assert dataset.sample_count == 40
    assert dataset.trace_count == 12
    assert abs(dataset.time_window_ns - 50.0) < 1e-4
    assert dataset.metadata.get("time_axis_status") == "known"


def test_vendor_dzt_preflight_and_project_import(tmp_path: Path) -> None:
    src_dir = tmp_path / "dzt_src"
    src_dir.mkdir()
    src = _write_gssi_dzt(src_dir)

    preview = build_import_preflight(src, line_id="L01")
    assert preview.can_import is True
    assert preview.sample_count == 36
    assert preview.trace_count == 10
    assert abs(preview.time_window_ns - 40.0) < 1e-4

    recent = RecentProjectsStore(tmp_path / "recent_dzt.json")
    store = create_project(tmp_path / "proj_dzt", name="DZT测试", recent_store=recent)
    line = import_line_data(store, src, line_id="L01")
    dataset = store.load_gpr_dataset(line.line_id)
    assert dataset.sample_count == 36
    assert dataset.trace_count == 10


def test_invalid_vendor_dzt_fails_preflight_cleanly(tmp_path: Path) -> None:
    bad = tmp_path / "broken.dzt"
    bad.write_bytes(b"not a real dzt")

    preview = build_import_preflight(bad, line_id="L01")
    assert preview.can_import is False
    assert preview.support == "direct-failed"


def test_file_drop_accepts_all_vendor_direct_extensions() -> None:
    pytest.importorskip("PyQt6")
    from ui.file_drop import DATA_SUFFIXES

    assert VENDOR_DIRECT_IMPORT_EXTENSIONS.issubset(DATA_SUFFIXES)
