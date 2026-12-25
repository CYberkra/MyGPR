# -*- coding: utf-8 -*-
"""Tests for standalone static topography / elevation correction operator."""
from __future__ import annotations

import numpy as np
import pytest

from mygpr.domain.processing.models import ProcessingRequest
from mygpr.infrastructure.processing.algorithms.extended.topography import (
    method_topography_correction,
)
from mygpr.infrastructure.processing.native_adapter import (
    NativeProcessingCatalog,
    NativeProcessingExecutor,
)


def test_topography_correction_aligns_sloped_reflector_to_true_elevation() -> None:
    rows, cols = 40, 10
    dz = 0.05  # m/sample
    # Surface rises from 100.0 m to 100.9 m in steps of 0.1 m (2 samples per trace)
    ground_elev = 100.0 + np.arange(cols, dtype=np.float64) * 0.10
    # Horizontal reflector at true elevation 99.5 m -> depth below surface = ground_elev - 99.5
    data = np.zeros((rows, cols), dtype=np.float32)
    for j in range(cols):
        depth_m = ground_elev[j] - 99.5
        row_idx = int(round(depth_m / dz))
        data[row_idx, j] = 1.0

    output, meta = method_topography_correction(
        data,
        velocity=0.10,
        dz=dz,
        fill_mode="zero",
        _header_info={"is_depth": True, "depth_step_m": dz},
        _trace_metadata={"ground_elevation_m": ground_elev},
    )

    assert meta["is_elevation"] is True
    assert meta["topography_pad_rows"] == 18
    assert output.shape == (rows + 18, cols)
    # After static shift, the horizontal reflector at 99.5 m must align on the same row
    peak_rows = np.argmax(output, axis=0)
    assert np.all(peak_rows == peak_rows[0])
    elev_axis = meta["header_info_updates"]["elevation_axis_m"]
    assert abs(float(elev_axis[peak_rows[0]]) - 99.5) < 1e-6


def test_topography_correction_uses_elevation_minus_agl_fallback_and_time_axis() -> None:
    rows, cols = 30, 6
    dt_ns = 1.0
    velocity = 0.10  # dz = 0.05 m
    data = np.ones((rows, cols), dtype=np.float32)
    alt = np.full(cols, 210.0, dtype=np.float64)
    agl = np.array([10.0, 10.0, 10.1, 10.1, 10.2, 10.2], dtype=np.float64)

    output, meta = method_topography_correction(
        data,
        velocity=velocity,
        fill_mode="nan",
        _header_info={"time_axis_ns": np.arange(rows, dtype=np.float64) * dt_ns},
        _trace_metadata={"elevation_m": alt, "height_agl_m": agl},
    )

    assert meta["elevation_source"] == "elevation_m-height_agl_m"
    assert meta["dz_source"] == "time_velocity"
    assert abs(meta["depth_step_m"] - 0.05) < 1e-9
    assert output.shape == (rows + 4, cols)
    assert np.isnan(output[0, -1])
    assert output[4, -1] == 1.0


def test_topography_correction_requires_elevation_metadata() -> None:
    data = np.zeros((16, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="高程"):
        method_topography_correction(
            data,
            velocity=0.10,
            dz=0.05,
            _header_info={},
            _trace_metadata={},
        )


def test_topography_correction_runs_via_native_catalog_and_executor() -> None:
    catalog = NativeProcessingCatalog()
    desc = catalog.get("topography_correction")
    assert desc is not None
    assert desc.visibility == "public"
    assert desc.category == "depth_conversion"

    executor = NativeProcessingExecutor()
    req = ProcessingRequest(
        method_id="topography_correction",
        data=np.ones((20, 5), dtype=np.float32),
        params={"velocity": 0.10, "dz": 0.05, "fill_mode": "zero"},
        header_info={"is_depth": True, "depth_step_m": 0.05},
        trace_metadata={"ground_elevation_m": np.array([50.0, 50.1, 50.2, 50.1, 50.0])},
    )
    res = executor.execute(req)
    assert res.data.shape == (24, 5)
    assert res.metadata["is_elevation"] is True
