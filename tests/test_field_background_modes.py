"""Regression coverage for forced time-band blending and field input validation."""

import numpy as np
import pytest

from mygpr.infrastructure.processing.algorithms.field_background import _agl
from mygpr.infrastructure.processing.algorithms.field_time_band import ACTION, PERIOD_NS, apply_forced_band
from mygpr.infrastructure.processing.algorithms import field_time_band_template
from mygpr.infrastructure.processing.algorithms.frozen_v2.inference import FrozenResult


def test_forced_band_preserves_baseline_outside_and_marks_applied_rows(monkeypatch):
    time = np.array([0, .25, .5, .625, .75, 1.25, 1.375, 1.5, 2.]) * PERIOD_NS
    field = np.full((len(time), 3), 8.)
    base = FrozenResult(np.full_like(field, 2.), np.zeros(field.shape, np.int16), ("global_mean",), (), field.shape)
    monkeypatch.setattr(field_time_band_template, "fit_template",
                        lambda data, *args: (np.full_like(data, 2.), {}))
    plan = {"proposed_cycles": [.5, 1.5], "anchor_ns": 0., "proposed_band_ns": [.5 * PERIOD_NS, 1.5 * PERIOD_NS]}
    output, info = apply_forced_band(field, time, np.ones(3), plan, base, lambda: None)
    np.testing.assert_allclose(output.waveform[:, 0], [2, 2, 2, 4, 6, 6, 4, 2, 2])
    np.testing.assert_array_equal(output.choices[:, 0], [0, 0, 0, 1, 1, 1, 1, 0, 0])
    assert output.actions == ("global_mean", ACTION)
    assert info["applied_samples"] == 12
    np.testing.assert_array_equal(base.waveform, np.full_like(field, 2.))


@pytest.mark.parametrize("values", [[], [8., 0.], [8., np.nan], [8.], 8.])
def test_field_modes_require_positive_agl_for_each_trace(values):
    with pytest.raises(ValueError, match="逐道离地高"):
        _agl({"flight_height_m": values}, 2)
