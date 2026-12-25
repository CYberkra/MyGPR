"""Small CPU regressions for the optional background-processing pipeline.

Synthetic data and untrained weights exercise software contracts only; they
are not evidence of field-data quality or checkpoint fidelity.
"""
from io import BytesIO

import numpy as np
import pytest

from mygpr.infrastructure.processing.algorithms import field_time_band as band
from mygpr.infrastructure.processing.algorithms import field_time_band_template as template
from mygpr.infrastructure.processing.algorithms import field_background
from mygpr.infrastructure.processing.algorithms.frozen_v2 import coordinates, inference, native_filters, pcp


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield torch
    torch.set_num_threads(previous)


def _waveform():
    time = np.arange(0, 32, 0.5) * 1e-9
    distance = np.arange(9) * 0.04
    field = np.sin(2 * np.pi * 0.095e9 * time[:, None]) * (1 + 0.05 * np.arange(9))
    field += 0.1 * np.cos(2 * np.pi * 0.04e9 * time[:, None] + np.arange(9))
    return field, time, distance


def test_physical_view_retains_signed_input_and_encodes_actual_native_parameters():
    field, time, distance = _waveform()
    original = field.copy()
    view = coordinates.physical_view(field, time, distance, grid_dx_m=0.08,
                                     time_step_s=1e-9, max_frequency_hz=3e8,
                                     max_wavenumber_per_m=2.0)
    np.testing.assert_array_equal(field, original)
    assert view["raw_shape"] == field.shape
    assert view["features"].shape == (3, len(view["time_s"]), len(view["distance_m"]))
    assert np.isfinite(view["features"]).all()
    assert view["time_s"][-1] == time[-1]
    assert view["distance_m"][-1] == distance[-1]
    actions = ("global_mean", "local_w03", "svd_k02", "fk_p1p0", "rpca_c076")
    codes, apertures = coordinates.native_parameter_queries(actions, view)
    assert codes.shape == (len(actions), 12)
    np.testing.assert_allclose(codes[:, :5], np.eye(5))
    assert apertures[1] == pytest.approx(0.08)
    assert codes[1, 5] > 0 and codes[0, 5] == 0
    assert coordinates.NativeConfig.parse("rpca_c076").parameter == pytest.approx(0.76)


def test_physical_view_rejects_unsafe_resampling_and_invalid_catalog():
    field, time, distance = _waveform()
    with pytest.raises(ValueError, match="抗混叠"):
        coordinates.physical_view(field, time, distance, grid_dx_m=0.08)
    with pytest.raises(ValueError, match="increasing physical axes"):
        coordinates.physical_view(field, time[::-1], distance)
    with pytest.raises(ValueError, match="unknown actual native"):
        coordinates.NativeConfig.parse("local_wbad")
    with pytest.raises(ValueError, match="odd"):
        coordinates.catalog_for_axes(64, 9, 0.04, extra_windows=(4,))
    view = coordinates.physical_view(field, time, distance)
    assert view["period_s"] > 0
    assert "global_mean" in coordinates.catalog_for_axes(64, 9, 0.04)


def test_native_filters_agree_with_independent_fk_and_preserve_dimensions():
    field, _, _ = _waveform()
    output, diagnostic = native_filters.fk_directional(field, 0.5e-9, 0.04, 1.0)
    expected = native_filters.independent_fk(field, 0.5e-9, 0.04, 1.0)
    np.testing.assert_allclose(output, expected, rtol=1e-12, atol=1e-12)
    assert diagnostic["relative_imaginary"] < 1e-12
    assert diagnostic["padding"] is True
    unpadded, info = native_filters.fk_directional(field, 0.5e-9, 0.04, 1.0, padding=False)
    assert unpadded.shape == field.shape and not info["padding"]
    factors = native_filters.decompose(field)
    for config in ({"family": "identity"}, {"family": "global_mean"},
                   {"family": "local_mean", "w": 3}, {"family": "svd", "k": 2}):
        result = native_filters.reconstruct_output(field, config, factors)
        assert result.shape == field.shape and np.isfinite(result).all()
    np.testing.assert_allclose(native_filters.global_mean(field).mean(axis=1), 0, atol=1e-15)
    with pytest.raises(ValueError, match="odd integer"):
        native_filters.local_mean(field, 4)
    with pytest.raises(ValueError, match="nonfinite"):
        native_filters.matrix(np.full((2, 2), np.nan))


def test_pcp_returns_finite_decomposition_and_certifies_zero_input():
    field = np.arange(24, dtype=float).reshape(6, 4) / 24
    sparse, low, info = pcp.rpca_pcp(field, max_iter=100, return_dual=True)
    assert sparse.shape == low.shape == field.shape
    assert np.isfinite(sparse).all() and np.isfinite(low).all()
    assert np.linalg.norm(field - sparse - low) < np.linalg.norm(field)
    assert info["status"] in {"converged", "max_iter"}
    assert np.isfinite(info["dual_witness"]).all()
    zero, low_zero, info_zero = pcp.rpca_pcp(np.zeros((3, 4)), return_dual=True)
    np.testing.assert_array_equal(zero, low_zero)
    assert info_zero["status"] == "converged"
    assert inference._pcp_certified(zero, zero, low_zero, 1.0, info_zero)
    tall = np.arange(48, dtype=float).reshape(12, 4)
    gram, _, _ = pcp.svt(tall, 1.0)
    direct, _, _ = pcp.svt(tall, 1.0, fast=False)
    np.testing.assert_allclose(gram, direct, atol=1e-11)
    with pytest.raises(ValueError, match="positive integer"):
        pcp.rpca_pcp(field, max_iter=0)


def test_selector_native_operators_and_configuration_ranking():
    field, _, _ = _waveform()
    factors = native_filters.decompose(field)
    def check_cancel():
        return None
    for action in ("global_mean", "local_w03", "svd_k02", "fk_p1p0"):
        actual = inference._native_output(field, action, 0.5e-9, 0.04, factors, False, check_cancel)
        assert actual is not None and actual.shape == field.shape and np.isfinite(actual).all()
    np.testing.assert_allclose(
        inference._native_output(field, "global_mean", 0.5e-9, 0.04, factors, False, check_cancel),
        native_filters.global_mean(field),
    )
    zero = np.zeros((3, 4))
    pcp_output = inference._native_output(zero, "rpca_c1p0", 0.5e-9, 0.04, None, False, check_cancel)
    np.testing.assert_array_equal(pcp_output, zero)
    scores = np.array([[[[1., 2., 3.], [1., 1., 5.], [0.5, 9., 9.]]]])
    ranked = coordinates.rank_configurations(scores, [True, True, False])
    np.testing.assert_array_equal(ranked, [[[1, 0]]])
    assert coordinates.choose_configuration(scores, [True, True, False])[0, 0] == 1
    with pytest.raises(ValueError, match="at least one"):
        coordinates.choose_configuration(scores, [False, False, False])


def test_untrained_network_tiled_encoding_and_native_query_are_consistent(torch_cpu):
    torch = torch_cpu
    from mygpr.infrastructure.processing.algorithms.frozen_v2.network import FullResolutionConfigNetwork

    torch.manual_seed(7)
    model = FullResolutionConfigNetwork().eval()
    image = torch.randn(1, 3, 9, 11)
    spectrum = torch.zeros(1, 8)
    codes = torch.zeros(2, 12)
    with torch.inference_mode():
        encoded = model.encode(image)
        tiled = model.encode_tiled(image, (5, 6), lambda: None)
        np.testing.assert_allclose(tiled.numpy(), encoded.numpy(), rtol=1e-5, atol=1e-6)
        direct = model.query_region(encoded, spectrum, codes, [-1, 1],
                                    t_slice=slice(1, 5), x_slice=slice(2, 7))
        selected = model.query_region(encoded, spectrum, codes, [-1, 1],
                                      coordinates=(torch.arange(1, 5), torch.arange(2, 7)))
    assert direct.shape == (1, 4, 5, 2, 3)
    assert torch.isfinite(direct).all() and torch.all(direct >= 0)
    np.testing.assert_allclose(direct.numpy(), selected.numpy(), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="positive tile"):
        model.encode_tiled(image, (0, 3), lambda: None)


def test_frozen_selector_executes_real_network_and_native_mean(monkeypatch, torch_cpu):
    torch = torch_cpu
    from mygpr.infrastructure.processing.algorithms.frozen_v2.network import FullResolutionConfigNetwork

    torch.manual_seed(8)
    model = FullResolutionConfigNetwork().eval()
    checkpoint = {"query_encoding_version": "native_parameters_v2", "state": model.state_dict(),
                  "actions": ["global_mean"], "grid_dx_m": 0.04, "time_step_s": 0.5e-9}
    stream = BytesIO()
    torch.save(checkpoint, stream)
    monkeypatch.setattr(inference, "action_menu", lambda *args: ("global_mean",))
    field, time, distance = _waveform()
    progress = []
    result = inference.run_frozen_v2(field, time, distance, stream.getvalue(), "standard",
                                     lambda: None, lambda value, message: progress.append(value))
    np.testing.assert_allclose(result.waveform, native_filters.global_mean(field))
    np.testing.assert_array_equal(result.choices, np.zeros(field.shape, dtype=np.int16))
    assert result.actions == ("global_mean",) and not result.rejected_actions
    assert 3 in progress and 10 in progress


def test_dual_protection_selects_and_applies_early_operator(monkeypatch, torch_cpu):
    torch = torch_cpu
    from mygpr.infrastructure.processing.algorithms import field_dual_protection as dual
    from mygpr.infrastructure.processing.algorithms.frozen_v2.network import FullResolutionConfigNetwork

    model = FullResolutionConfigNetwork().eval()
    monkeypatch.setattr(dual, "_configure_model", lambda _: (
        torch, model, {"grid_dx_m": 0.04, "time_step_s": 0.5e-9}, None))
    weights = {"v2_sha256": np.array(inference.CHECKPOINT_SHA256),
               "arrival_center": np.zeros(114), "arrival_scale": np.ones(114),
               "actions": np.array(["early_mean_half", "global_mean"]),
               "arrival_coef": np.zeros((115, 6))}
    field, time, distance = _waveform()
    plan = dual.choose_dual(field, time, distance, np.full(len(distance), 0.5), weights, b"unused", lambda: None)
    assert plan[0] == ("early_mean_half", "global_mean")
    np.testing.assert_array_equal(plan[1], np.zeros(len(distance), dtype=int))
    base = inference.FrozenResult(field.copy(), np.zeros(field.shape, np.int16), ("global_mean",), (), field.shape)
    result, metadata = dual.apply_dual(field, time, distance, plan, base, lambda: None)
    assert result.waveform.shape == field.shape and metadata["applied_samples"] > 0
    assert "early_mean_half" in result.actions
    np.testing.assert_array_equal(base.waveform, field)


def test_time_band_model_produces_a_bounded_proposal_from_signed_data(torch_cpu):
    time = np.arange(-15, 70, 0.5)
    distance = np.arange(4) * 0.08
    height = np.full(4, 0.5)
    field = np.sin(2 * np.pi * band.F0_GHZ * time[:, None] + np.arange(4) * 0.1)
    weights = {"raw_nonlinear::center": np.zeros(40), "raw_nonlinear::scale": np.ones(40),
               "raw_nonlinear::0.weight": np.zeros((16, 40), np.float32),
               "raw_nonlinear::0.bias": np.zeros(16, np.float32),
               "raw_nonlinear::2.weight": np.zeros((5, 16), np.float32),
               "raw_nonlinear::2.bias": np.zeros(5, np.float32)}
    plan = band.nominate_band(field, time, distance, height, weights)
    assert len(plan["proposed_cycles"]) == 2
    assert plan["proposed_cycles"][0] < plan["proposed_cycles"][1]
    assert np.isfinite(plan["proposed_margin"])
    assert plan["proxy_frequency_mhz"] == pytest.approx(95)


def test_halfspace_template_has_finite_output_and_does_not_modify_input():
    time = np.arange(-2, 10, 0.5)
    field = np.column_stack((np.sin(2 * np.pi * 0.095 * time), np.cos(2 * np.pi * 0.095 * time)))
    original = field.copy()
    result, info = template.fit_template(field, time, np.array([0.5, 0.5]), lambda: None)
    assert result.shape == field.shape and np.isfinite(result).all()
    assert np.isfinite(info["fit_relative_rms"])
    assert info["fit_samples_per_trace"] == 11
    np.testing.assert_array_equal(field, original)


@pytest.mark.parametrize("mode", ["dual_protection", "time_band_auto", "time_band_forced", "weak_trace"])
def test_field_mode_dispatch_preserves_input_and_reports_effective_mode(monkeypatch, mode):
    from mygpr.infrastructure.processing.algorithms import field_dual_protection as dual

    field, time, distance = _waveform()
    original = field.copy()
    choices = np.zeros(field.shape, np.int16)
    base = inference.FrozenResult(field.copy(), choices, ("global_mean",), (), field.shape)
    buffer = BytesIO()
    np.savez(buffer, marker=np.array(1))
    monkeypatch.setattr(field_background, "_inputs", lambda *args: (field, time, distance))
    monkeypatch.setattr(field_background, "_asset", lambda _: (buffer.getvalue(), "test-model"))
    monkeypatch.setattr(inference, "checkpoint_bytes", lambda _: b"test-baseline")
    monkeypatch.setattr(inference, "run_frozen_v2", lambda *args: base)
    monkeypatch.setattr(field_background, "run_standard_baseline", lambda *args: base)
    monkeypatch.setattr(dual, "choose_dual", lambda *args: "dual-plan")
    monkeypatch.setattr(dual, "apply_dual", lambda *args: (base, {"applied_samples": 1}))
    monkeypatch.setattr(band, "nominate_band", lambda *args: {"proposed_cycles": [0.5, 1.0]})
    monkeypatch.setattr(band, "apply_forced_band", lambda *args: (base, {"applied_samples": 2}))
    output, metadata = field_background.run_field_background(
        field, {"_trace_metadata": {"height_agl_m": np.full(field.shape[1], 0.5)}}, mode=mode)
    np.testing.assert_array_equal(output, field)
    np.testing.assert_array_equal(field, original)
    assert metadata["requested_mode"] == mode
    if mode == "time_band_auto":
        assert metadata["field_gate_status"] == "uncalibrated"
        assert metadata["applied_samples"] == 0
    elif mode in {"dual_protection", "time_band_forced"}:
        assert metadata["applied_samples"] > 0
    else:
        assert metadata["effective_mode"] == mode
