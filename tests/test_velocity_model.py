#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for 1D/2D layered velocity models and variable-velocity time-to-depth conversion."""
from __future__ import annotations

import json

import numpy as np
import pytest

from mygpr.domain.velocity import (
    VelocityAnalysisError,
    VelocityControlProfile,
    VelocityLayer,
    VelocityModel1D,
    VelocityModel2D,
    parse_velocity_model,
)
from mygpr.infrastructure.processing.algorithms.extended import native_time_to_depth
from mygpr.infrastructure.processing.algorithms.extended.depth import method_time_to_depth


def test_velocity_model_1d_step_time_depth_and_inverse_roundtrip():
    # Two-layer road pavement: 0..10 ns at 0.12 m/ns (z1 = 0.60 m), >10 ns at 0.08 m/ns
    model = VelocityModel1D(
        layers=(
            VelocityLayer(t_top_ns=0.0, v_m_ns=0.12, label="asphalt"),
            VelocityLayer(t_top_ns=10.0, v_m_ns=0.08, label="subgrade"),
        ),
        interpolation="step",
    )
    t = np.array([0.0, 5.0, 10.0, 20.0])
    z = model.time_to_depth(t)
    np.testing.assert_allclose(z, [0.0, 0.30, 0.60, 1.00], atol=1e-9)

    t_back = model.depth_to_time(z)
    np.testing.assert_allclose(t_back, t, atol=1e-9)


def test_velocity_model_1d_dix_rms_inversion_recovers_exact_layers():
    # Known 2-layer step model: 0..10 ns v1=0.12, 10..30 ns v2=0.08
    v1, v2 = 0.12, 0.08
    t1, t2 = 10.0, 30.0
    v_rms_1 = v1
    v_rms_2 = np.sqrt((v1 * v1 * t1 + v2 * v2 * (t2 - t1)) / t2)

    recovered = VelocityModel1D.from_dix_rms([t1, t2], [v_rms_1, v_rms_2])
    assert len(recovered.layers) == 2
    assert recovered.layers[0].t_top_ns == pytest.approx(0.0)
    assert recovered.layers[0].v_m_ns == pytest.approx(v1, rel=1e-6)
    assert recovered.layers[1].t_top_ns == pytest.approx(t1)
    assert recovered.layers[1].v_m_ns == pytest.approx(v2, rel=1e-6)

    # Check forward rms_velocity_at matches exact Dix RMS
    rms_eval = recovered.rms_velocity_at([t1, t2])
    np.testing.assert_allclose(rms_eval, [v_rms_1, v_rms_2], rtol=1e-6)


def test_velocity_model_1d_linear_gradient_and_serialization():
    model = VelocityModel1D(
        layers=(
            VelocityLayer(t_top_ns=0.0, v_m_ns=0.14),
            VelocityLayer(t_top_ns=10.0, v_m_ns=0.10),
        ),
        interpolation="linear",
    )
    # Integral from 0 to 10 ns of linear 0.14->0.10 is mean(0.12)*10*0.5 = 0.60 m
    z = model.time_to_depth([0.0, 10.0, 20.0])
    np.testing.assert_allclose(z, [0.0, 0.60, 1.10], atol=1e-9)
    t_back = model.depth_to_time(z)
    np.testing.assert_allclose(t_back, [0.0, 10.0, 20.0], atol=1e-3)

    roundtrip = parse_velocity_model(json.dumps(model.to_dict()))
    assert isinstance(roundtrip, VelocityModel1D)
    assert roundtrip == model


def test_velocity_model_2d_lateral_interpolation_and_serialization():
    left = VelocityModel1D.from_constant(0.12)
    right = VelocityModel1D.from_constant(0.08)
    model_2d = VelocityModel2D(
        profiles=(
            VelocityControlProfile(x_m=0.0, model=left),
            VelocityControlProfile(x_m=10.0, model=right),
        ),
        interpolation="step",
    )
    t = np.array([0.0, 10.0, 20.0])
    x = np.array([0.0, 5.0, 10.0])
    v_grid = model_2d.velocity_grid(t, x)
    assert v_grid.shape == (3, 3)
    np.testing.assert_allclose(v_grid[1, :], [0.12, 0.10, 0.08], atol=1e-9)

    z_grid = model_2d.time_to_depth_grid(t, x)
    # At t=20 ns: x=0 -> 1.2 m, x=5 -> 1.0 m, x=10 -> 0.8 m
    np.testing.assert_allclose(z_grid[2, :], [1.20, 1.00, 0.80], atol=1e-9)

    roundtrip = parse_velocity_model(json.dumps(model_2d.to_dict()))
    assert isinstance(roundtrip, VelocityModel2D)
    assert roundtrip == model_2d


def test_method_time_to_depth_1d_places_impulse_at_layered_depth():
    # dt = 0.5 ns, 61 samples => t in [0, 30] ns
    # Layer 1: 0..10 ns v=0.12 (0.60 m); Layer 2: >10 ns v=0.08
    # Impulse at t = 20 ns (index 40) => exact depth = 0.60 + 0.5*0.08*10 = 1.00 m
    data = np.zeros((61, 4), dtype=np.float32)
    data[40, :] = 10.0
    model = VelocityModel1D(
        layers=(
            VelocityLayer(t_top_ns=0.0, v_m_ns=0.12),
            VelocityLayer(t_top_ns=10.0, v_m_ns=0.08),
        )
    )
    out, meta = method_time_to_depth(
        data, dt=0.5, v=0.10, dz=0.02, velocity_model=json.dumps(model.to_dict())
    )
    assert meta["velocity_model_type"] == "1d"
    assert meta["velocity_layers"] == 2
    z_axis = np.linspace(0.0, meta["z_max"], out.shape[0])
    peak_z = float(z_axis[int(np.argmax(out[:, 0]))])
    assert abs(peak_z - 1.00) <= 0.025


def test_native_time_to_depth_2d_shifts_flat_reflector_laterally():
    # Flat-in-time impulse at t = 20 ns (dt=0.5 ns, index 40) across 3 traces at x=[0, 5, 10] m
    # Left v=0.12 -> z=1.20 m; Middle v=0.10 -> z=1.00 m; Right v=0.08 -> z=0.80 m
    data = np.zeros((61, 3), dtype=np.float32)
    data[40, :] = 10.0
    model_2d = VelocityModel2D(
        profiles=(
            VelocityControlProfile(x_m=0.0, model=VelocityModel1D.from_constant(0.12)),
            VelocityControlProfile(x_m=10.0, model=VelocityModel1D.from_constant(0.08)),
        )
    )
    out, meta = native_time_to_depth(
        data,
        {
            "dt": 0.5,
            "v": 0.10,
            "dz": 0.02,
            "velocity_model": json.dumps(model_2d.to_dict()),
            "_header_info": {
                "distance_axis_m": np.array([0.0, 5.0, 10.0]),
                "time_axis_ns": np.arange(61, dtype=np.float64) * 0.5,
            },
        },
    )
    assert meta["velocity_model_type"] == "2d"
    z_axis = meta["header_info_updates"]["depth_axis_m"]
    peak_depths = [float(z_axis[int(np.argmax(out[:, c]))]) for c in range(3)]
    np.testing.assert_allclose(peak_depths, [1.20, 1.00, 0.80], atol=0.025)


def test_velocity_model_rejects_invalid_inputs():
    with pytest.raises(VelocityAnalysisError):
        VelocityLayer(t_top_ns=0.0, v_m_ns=0.0)
    with pytest.raises(VelocityAnalysisError):
        VelocityLayer(t_top_ns=-1.0, v_m_ns=0.10)
    with pytest.raises(VelocityAnalysisError):
        VelocityModel1D.from_dix_rms([10.0, 20.0], [0.15, 0.05])
    with pytest.raises(VelocityAnalysisError):
        parse_velocity_model("{not valid json")
