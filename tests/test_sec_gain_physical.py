#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for physical SEC (Spreading + Exponential Compensation) gain and gain numerical safety."""
from __future__ import annotations

import numpy as np

from mygpr.infrastructure.processing.algorithms.basic import (
    compute_physical_sec_curve,
    method_agc,
    method_compensating_gain,
    method_sec_gain_native,
)


def test_sec_gain_default_power_ramp_preserves_legacy_behavior():
    data = np.ones((11, 3), dtype=np.float32)
    out, meta = method_sec_gain_native(data, {"gain_min": 1.0, "gain_max": 5.0, "power": 2.0})
    expected = (1.0 + 4.0 * (np.linspace(0.0, 1.0, 11) ** 2.0)).astype(np.float32)
    np.testing.assert_allclose(out[:, 0], expected, rtol=1e-5)
    assert meta["mode"] == "power_ramp"


def test_physical_sec_pure_exponential_matches_exact_db_formula():
    # alpha = 2.0 dB/m, v = 0.10 m/ns, beta = 0.0 -> at t = 10 ns, r_2way = 1.0 m -> gain = 10^(2/20) = 10^0.1
    time_ns = np.array([0.0, 5.0, 10.0, 20.0], dtype=np.float64)
    curve, clamped_frac = compute_physical_sec_curve(
        time_ns,
        dt_ns=5.0,
        start_gain=1.0,
        attenuation_db_per_m=2.0,
        velocity_m_ns=0.10,
        spreading_exponent=0.0,
        start_time_ns=0.0,
        max_gain=100.0,
    )
    assert clamped_frac == 0.0
    expected = 10.0 ** (2.0 * 0.10 * time_ns / 20.0)
    np.testing.assert_allclose(curve, expected, rtol=1e-5)


def test_physical_sec_respects_start_time_and_clamps_extreme_attenuation():
    data = np.ones((101, 2), dtype=np.float32)
    time_ns = np.linspace(0.0, 100.0, 101)
    out, meta = method_sec_gain_native(
        data,
        {
            "mode": "physical",
            "gain_min": 1.5,
            "attenuation_db_per_m": 40.0,
            "velocity_m_ns": 0.10,
            "spreading_exponent": 1.0,
            "start_time_ns": 10.0,
            "max_gain": 50.0,
            "_header_info": {"time_axis_ns": time_ns},
        },
    )
    assert np.all(np.isfinite(out))
    # Before start_time_ns=10 ns (indices 0..9), gain must remain flat at start_gain=1.5
    np.testing.assert_allclose(out[:10, 0], 1.5, rtol=1e-5)
    # Late-time gain must be clamped at max_gain=50.0 without overflow
    assert float(np.max(out)) <= 50.0 + 1e-4
    assert meta["clamped_fraction"] > 0.0
    assert any(w.get("code") == "sec_gain_clamped" for w in meta.get("runtime_warnings", []))


def test_compensating_gain_and_agc_stay_finite_under_extreme_inputs():
    data = np.ones((20, 3), dtype=np.float32)
    out_comp, _ = method_compensating_gain(data, {"gain_min": -500.0, "gain_max": 500.0})
    assert np.all(np.isfinite(out_comp))

    zeros = np.zeros((20, 3), dtype=np.float32)
    out_agc, _ = method_agc(zeros, {"window": 5})
    assert np.all(np.isfinite(out_agc))
    np.testing.assert_allclose(out_agc, 0.0)
