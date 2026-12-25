"""Frozen V2 menus, signed input, native assembly and persisted output."""

import numpy as np
import pytest

from core.hdf5_line_container import read_artifact_configuration_map
from mygpr.infrastructure.processing.algorithms.frozen_v2 import inference
from mygpr.infrastructure.processing.algorithms.frozen_v2.pcp import svt
from mygpr.infrastructure.processing.algorithms.frozen_v2_method import METHOD_ID, _inputs, estimate_frozen_v2
from mygpr.interfaces.backend import MyGPRBackend


def test_frozen_v2_legal_menus_keep_the_historical_order():
    assert inference.action_menu((512, 72), 0.09) == inference.STANDARD_MENU
    short = inference.action_menu((2545, 41), 0.08)
    assert len(short) == 39
    assert tuple(action for action in inference.STANDARD_MENU if action not in short) == (
        "local_w43",
        "local_w45",
        "local_w47",
        "local_w49",
        "local_w51",
    )
    assert "local_w501" not in inference.action_menu((501, 2378), 0.09)
    assert "local_w501" in inference.action_menu((501, 2378), 0.09, "line9", inference.STANDARD_MENU)


def test_input_keeps_signed_data_and_uses_actual_coordinates():
    data = np.array([[1, -1, 2], [-2, 1, -2], [0, -1, 0]], dtype=np.float32)
    header = {
        "time_axis_ns": np.arange(3, dtype=np.float32) + 5,
        "distance_axis_m": np.array([0, 0.08, 0.16], dtype=np.float32),
    }
    waves, t, x = _inputs(data, header, {})
    np.testing.assert_array_equal(waves, data)
    np.testing.assert_allclose(t, [5e-9, 6e-9, 7e-9], rtol=0, atol=1e-22)
    np.testing.assert_allclose(x, [0, 0.08, 0.16])
    with pytest.raises(ValueError, match="等间距"):
        _inputs(data, header, {"trace_distance_m": np.array([0, 0.06, 0.16])})
    with pytest.raises(ValueError, match="real 分量"):
        _inputs(data, {**header, "metadata": {"store_component": "mag"}}, {})
    with pytest.raises(ValueError, match="真实沿线距离"):
        _inputs(data, {**header, "distance_axis_status": "unknown"}, {})


def test_reselection_excludes_a_rejected_native_configuration(monkeypatch):
    field = np.arange(12, dtype=np.float64).reshape(3, 4)
    actions = "global_mean", "local_w03"
    expected = inference.local_mean(field, 3)
    calls = []

    def evaluate(field, action, *args):
        calls.append(action)
        return None if action == "global_mean" else expected

    def select(available):
        return np.full(field.shape, np.flatnonzero(available)[0], dtype=np.int16)

    monkeypatch.setattr(inference, "_native_output", evaluate)
    output, choice, rejected = inference._assemble(
        field, actions, select, 1e-9, 0.08, False, lambda: None, lambda *_: None
    )
    assert calls == list(actions)
    assert rejected == ("global_mean",)
    np.testing.assert_array_equal(choice, np.ones(field.shape, dtype=np.int16))
    np.testing.assert_array_equal(output, expected)


def test_long_line_budget_includes_disk_backing_and_fits_the_reproduced_host():
    estimate = estimate_frozen_v2((501, 2378), "float32", {}, {"time_window_ns": 700.0, "length_m": 216.14})
    assert estimate.memory_bytes < 700 * 2**20
    assert estimate.temporary_disk_bytes > 450 * 2**20


def test_subsampling_before_configuration_sort_preserves_ties_and_availability():
    scores = np.random.default_rng(44).integers(0, 3, size=(7, 9, 8, 3)).astype(np.float32)
    scores[:, :, 3] = scores[:, :, 1]
    active = np.array([False, True, True, True, False, True, False, True])
    time_ids, trace_ids = np.array([0, 2, 4, 6]), np.array([0, 1, 1, 4, 8])
    expected = inference.choose_configuration(scores, active)[np.ix_(time_ids, trace_ids)]
    actual = inference._query_native_choices(
        3, expected.shape, active,
        lambda sl: scores[np.ix_(time_ids[sl], trace_ids)], lambda: None, lambda *_: None,
    )
    np.testing.assert_array_equal(actual, expected)


def test_standard_pcp_timeout_reselects_without_using_the_timed_out_waveform(monkeypatch):
    field = np.arange(12, dtype=float).reshape(3, 4)
    actions = ("rpca_c0p5", "rpca_c1p0", "global_mean", "local_w03")
    ranking = np.tile(np.arange(len(actions), dtype=np.uint8), (*field.shape, 1))
    ranking[0] = [3, 2, 0, 1]
    visited = []

    def evaluate(data, action, *args):
        visited.append(action)
        if action == "rpca_c0p5":
            raise inference._UnavailableNativeAction("time_budget")
        return inference.global_mean(data) if action == "global_mean" else inference.local_mean(data, 3)

    monkeypatch.setattr(inference, "_native_output", evaluate)
    reasons = {}

    def no_cancel():
        return None

    output, choices, rejected = inference._assemble(
        field, actions, lambda active: inference._cached_native_choices(ranking, active, no_cancel), 1e-9, .08,
        False, no_cancel, lambda *_: None, reasons,
    )
    assert visited == ["rpca_c0p5", "local_w03", "global_mean"]
    assert rejected == ("rpca_c0p5", "rpca_c1p0")
    assert reasons == {"rpca_c0p5": "time_budget", "rpca_c1p0": "pcp_budget_exhausted"}
    assert np.all(choices[0] == 3) and np.all(choices[1:] == 2)
    np.testing.assert_array_equal(output[0], inference.local_mean(field, 3)[0])
    np.testing.assert_array_equal(output[1:], inference.global_mean(field)[1:])


def test_desktop_field_profile_keeps_its_orientation_and_can_recover_from_timeout(monkeypatch):
    field = np.arange(12, dtype=float).reshape(3, 4)
    calls = []

    def timeout(raw, *args, **kwargs):
        calls.append((raw.shape, kwargs["max_seconds"]))
        return raw, raw, {"status": "time_budget"}

    monkeypatch.setattr(inference, "rpca_pcp", timeout)
    actions = ("rpca_c1p0", "global_mean")
    output, choices, rejected = inference._assemble(
        field, actions, lambda active: np.full(field.shape, np.flatnonzero(active)[0], dtype=np.int16),
        1e-9, .08, True, lambda: None, lambda *_: None, strict=False,
    )
    assert calls == [((4, 3), 180.0)]
    assert rejected == ("rpca_c1p0",)
    assert np.all(choices == 1)
    np.testing.assert_array_equal(output, inference.global_mean(field))


def test_wide_pcp_gram_shrinkage_agrees_with_direct_svd():
    field = np.random.default_rng(45).normal(size=(15, 64))
    actual, _, mode = svt(field, 2.0)
    reference, _, _ = svt(field, 2.0, fast=False)
    assert mode == "gram"
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2e-14)


def test_project_auto_background_publishes_waveform_and_map_without_an_algorithm_step(tmp_path, monkeypatch):
    backend = MyGPRBackend.create_default(max_workers=1)
    project = backend.projects.create_project(tmp_path / "frozen", name="Frozen V2")
    pid = project.project_id
    raw = np.random.default_rng(231).normal(size=(48, 41)).astype(np.float32)
    output = np.asarray(inference.global_mean(raw.astype(float)), dtype=np.float32)
    choices = np.zeros(raw.shape, dtype=np.int16)
    monkeypatch.setattr(inference, "checkpoint_bytes", lambda path: b"test checkpoint")

    def process(field, *args):
        np.testing.assert_array_equal(field, raw)
        return inference.FrozenResult(output, choices, ("global_mean",), (), raw.shape)

    monkeypatch.setattr(inference, "run_frozen_v2", process)
    try:
        backend.projects.save_line_dataset(pid, "L01", raw, time_window_ns=48, length_m=3.2)
        assert METHOD_ID not in {entry.method_id for entry in backend.processing.list_methods(public_only=False)}
        job = backend.submit_project_auto_background(pid, "L01")
        assert backend.jobs.wait(job, timeout=15).status.value == "completed"
        (artifact,) = backend.projects.list_artifacts(pid, "L01")
        loaded = backend.projects.read_artifact_dataset(pid, "L01", artifact.artifact_id)
        container = backend.projects._session(pid)._store.storage.line_container_path("L01")
        np.testing.assert_array_equal(loaded.data, output)
        np.testing.assert_array_equal(read_artifact_configuration_map(container, artifact.artifact_id), choices)
        np.testing.assert_array_equal(backend.projects.read_dataset(pid, "L01").data, raw)
        metadata = artifact.manifest["params"]["lineage"][0]["metadata"]
        assert metadata["configuration_menu"] == ["global_mean"]
        assert metadata["configuration_counts"] == {"global_mean": raw.size}
        assert artifact.manifest["params"]["pipeline"] == []
        assert artifact.manifest["params"]["run_input_artifact_id"] == ""
        assert artifact.manifest["params"]["step_input_artifact_id"] == ""
    finally:
        backend.shutdown()


def test_invalid_checkpoints_are_rejected_before_loading_torch(tmp_path):
    path = tmp_path / "model.pt"
    with pytest.raises(ValueError, match="无法读取"):
        inference.checkpoint_bytes(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="校验失败"):
        inference.checkpoint_bytes(path)
