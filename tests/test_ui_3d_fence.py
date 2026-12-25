# -*- coding: utf-8 -*-
"""Tests for 3D B-Scan fence diagram and linked horizontal C-Scan slice mesh builders."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from ui.widgets.trajectory_3d_view import (
    build_bscan_fence_mesh,
    build_horizontal_slice_mesh,
)


def test_build_bscan_fence_mesh_aligns_top_edge_and_extends_downward() -> None:
    track_xyz = np.array(
        [
            [100.0, 200.0, 50.0],
            [110.0, 200.0, 52.0],
            [120.0, 200.0, 54.0],
        ],
        dtype=np.float64,
    )
    origin = np.array([110.0, 200.0, 52.0], dtype=np.float64)
    matrix = np.linspace(-1.0, 1.0, 20 * 12, dtype=np.float32).reshape(20, 12)

    built = build_bscan_fence_mesh(
        track_xyz,
        matrix,
        depth_m=6.0,
        origin=origin,
        exag=2.0,
        opacity=0.8,
        max_traces=6,
        max_samples=10,
    )
    assert built is not None
    vertices, faces, colors = built

    assert vertices.shape == (10 * 6, 3)
    assert faces.shape == ((10 - 1) * (6 - 1) * 2, 3)
    assert colors.shape == (10 * 6, 4)

    # Top row matches track endpoints relative to origin
    top_row = vertices[:6]
    assert top_row[0, 0] == pytest.approx(-10.0)
    assert top_row[-1, 0] == pytest.approx(10.0)
    assert top_row[0, 2] == pytest.approx(-2.0)
    assert top_row[-1, 2] == pytest.approx(2.0)

    # Bottom row extends downward by depth_m * exag = 12.0 m
    bottom_row = vertices[-6:]
    assert bottom_row[0, 2] == pytest.approx(-2.0 - 12.0)
    assert bottom_row[-1, 2] == pytest.approx(2.0 - 12.0)
    assert np.allclose(colors[:, 3], 0.8, atol=1e-5)


def test_build_horizontal_slice_mesh_culls_nan_quads_and_places_at_elevation() -> None:
    grid = np.array(
        [
            [1.0, 2.0, np.nan],
            [3.0, 4.0, np.nan],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    payload = {
        "matrix": grid,
        "x_origin_m": 500.0,
        "y_origin_m": 1000.0,
        "cell_size_m": 1.0,
    }
    origin = np.array([500.0, 1000.0, 50.0], dtype=np.float64)

    built = build_horizontal_slice_mesh(
        payload,
        z_elevation_m=45.0,
        origin=origin,
        exag=2.0,
        opacity=0.65,
    )
    assert built is not None
    vertices, faces, colors = built

    # Only the top-left 2x2 quad is fully finite -> exactly 2 triangles
    assert faces.shape == (2, 3)
    assert vertices.shape == (9, 3)
    assert np.allclose(vertices[:, 2], -10.0)
    # Valid cells have alpha=0.65; NaN cells have alpha=0.0
    assert colors[0, 3] == pytest.approx(0.65)
    assert colors[2, 3] == pytest.approx(0.0)


def test_build_bscan_fence_mesh_rejects_invalid_inputs() -> None:
    origin = np.zeros(3)
    assert build_bscan_fence_mesh(np.zeros((1, 3)), np.ones((4, 4)), 5.0, origin=origin) is None
    assert build_bscan_fence_mesh(np.zeros((3, 3)), np.ones((4, 4)), 0.0, origin=origin) is None
    assert build_horizontal_slice_mesh({}, 0.0, origin=origin) is None
