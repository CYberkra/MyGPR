"""gprMax 4.x 仿真 HDF5 的识别、归一化与项目导入契约。"""
import h5py
import numpy as np
import pytest

from core.chunked_gpr_io import ImportCancelled
from core.field_import_preview import build_import_preflight
from core.field_project_operations import import_line_data
from core.field_project_store import FieldProjectStore
from core.gpr_data_model import load_gpr_dataset, load_gpr_dataset_for_import
from core.gprmax_hdf5 import (
    FORMAT_NAME,
    inspect_gprmax_hdf5,
    is_gprmax_hdf5,
    is_simulation_dataset,
    read_input_sidecar_metadata,
)

DT = 4.0e-12


def _receiver(handle, name, values, *, merged, position=(0.2, 0.3, 0.0)):
    group = handle.create_group(f"rxs/{name}")
    group.attrs["Name"] = f"Rx{position}"
    group.attrs["Position"] = position
    for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        data = values if component == "Ez" else np.zeros_like(values)
        dataset = group.create_dataset(component, data=data)
        dataset.attrs["SampleInterval"] = DT
        dataset.attrs["TimeSampleOffset"] = 0.0
        dataset.attrs["Quantity"] = component
    return group


def write_gprmax_merged(path, *, traces=12, samples=64, step=0.02, dtype=np.float32):
    rng = np.random.default_rng(3)
    ez = rng.normal(size=(samples, traces)).astype(dtype)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            gprMax="4.0.2", Title="unit-test B-scan", Iterations=samples, dt=DT,
            nx_ny_nz=(100, 50, 1), dx_dy_dz=(0.002, 0.002, 0.002),
            srcsteps=(1, 0, 0), rxsteps=(1, 0, 0), nsrc=1, nrx=1,
            MergedOutput=True, MergedOutputSchemaVersion=2, ntraces=traces,
        )
        _receiver(handle, "rx1", ez, merged=True)
        positions = np.stack([
            0.2 + step * np.arange(traces),
            np.full(traces, 0.3),
            np.zeros(traces),
        ], axis=1)
        metadata = handle.create_group("trace_metadata/rxs/rx1")
        metadata.create_dataset("Position", data=positions)
        metadata.create_dataset("Recorded", data=np.ones(traces, dtype=bool))
    return ez


def write_gprmax_single(path, *, samples=64):
    values = np.arange(samples, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            gprMax="4.0.2", Title="unit-test A-scan", Iterations=samples, dt=DT,
            nx_ny_nz=(100, 50, 1), dx_dy_dz=(0.002, 0.002, 0.002),
        )
        _receiver(handle, "rx1", values, merged=False)
    return values


def write_cdut_acquisition(path, *, traces=20, samples=64):
    values = np.arange(traces * samples, dtype=np.float32).reshape(traces, samples)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(samples_per_trace=samples, time_window_ns=100.0, store_component="real")
        handle.create_dataset("traces", data=values)
    return values


def test_detects_and_loads_merged_bscan(tmp_path):
    source = tmp_path / "model_merged.h5"
    expected = write_gprmax_merged(source, traces=12, samples=64)

    with h5py.File(source, "r") as handle:
        assert is_gprmax_hdf5(handle)
        info = inspect_gprmax_hdf5(handle)
    assert info["merged_output"] is True
    assert (info["sample_count"], info["trace_count"]) == (64, 12)
    assert info["component"] == "Ez"
    assert info["distance_axis_status"] == "gprmax_trace_positions"

    dataset = load_gpr_dataset(source)
    np.testing.assert_array_equal(dataset.matrix, expected)
    assert dataset.format_name == FORMAT_NAME
    assert dataset.metadata["simulation"] is True
    np.testing.assert_allclose(dataset.time_axis_ns, np.arange(64) * DT * 1e9, rtol=1e-6)
    np.testing.assert_allclose(dataset.distance_axis_m, 0.02 * np.arange(12), atol=1e-6)


@pytest.mark.parametrize(
    ("x_positions", "expected_distances"),
    [([1.0, 0.7, 0.1], [0.0, 0.3, 0.9]), ([0.0, 0.4, 0.2], [0.0, 0.4, 0.6])],
)
def test_merged_scan_uses_cumulative_distance_in_trace_order(tmp_path, x_positions, expected_distances):
    source = tmp_path / "study_merged.h5"
    write_gprmax_merged(source, traces=len(x_positions))
    with h5py.File(source, "r+") as handle:
        handle["trace_metadata/rxs/rx1/Position"][:, 0] = x_positions

    preview = build_import_preflight(source)
    assert preview.length_m == pytest.approx(expected_distances[-1])
    store = FieldProjectStore.create_empty(tmp_path / "project", name="study")
    import_line_data(store, source, line_id="L01", name="Study")
    imported = FieldProjectStore.open(store.root).load_gpr_dataset("L01")
    assert imported.metadata["distance_axis_status"] == "gprmax_trace_positions"
    np.testing.assert_allclose(imported.distance_axis_m, expected_distances, atol=1e-6)


def write_legacy_merged(path, *, traces=20, samples=64):
    """模拟无 gprMax 版本号、无 dx_dy_dz、无逐道坐标的自定义合并文件。"""
    values = np.arange(samples * traces, dtype=np.float32).reshape(samples, traces)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            Iterations=samples, Title="legacy merged", dt=DT, nrx=traces,
            nx_ny_nz=(600, 1150, 1), srcsteps=(12, 7, 0), rxsteps=(12, 7, 0),
        )
        _receiver(handle, "rx1", values, merged=True)
    return values


def test_legacy_merged_without_version_or_grid_is_still_detected(tmp_path):
    source = tmp_path / "Bscan_merged.h5"
    expected = write_legacy_merged(source)
    preview = build_import_preflight(source)
    assert preview.can_import
    assert preview.format_name == FORMAT_NAME
    assert (preview.sample_count, preview.trace_count) == (64, 20)
    assert preview.length_m == 0.0
    dataset = load_gpr_dataset(source)
    np.testing.assert_array_equal(dataset.matrix, expected)
    assert dataset.metadata["distance_axis_status"] == "unknown"
    assert dataset.metadata["simulation"] is True


def test_grid_spacing_falls_back_to_sibling_input_file(tmp_path):
    out = tmp_path / "cases" / "out"
    out.mkdir(parents=True)
    (out / "run_00.in").write_text(
        "#domain: 12 8 16.4\n#dx_dy_dz: 0.02 0.02 0.02\n#rx_steps: 0.24 0.14 0\n",
        encoding="utf-8",
    )
    target = out / "B扫合并"
    target.mkdir()
    source = target / "Bscan_merged.h5"
    values = np.arange(32 * 5, dtype=np.float32).reshape(32, 5)
    with h5py.File(source, "w") as handle:
        handle.attrs.update(Iterations=32, Title="no grid", dt=DT, nrx=5,
                            nx_ny_nz=(600, 1150, 1), rxsteps=(12, 7, 0))
        _receiver(handle, "rx1", values, merged=True)

    dataset = load_gpr_dataset(source)
    assert dataset.metadata["distance_axis_status"] == "gprmax_rx_steps"
    assert dataset.metadata["gprmax"]["grid_spacing_source"] == "sidecar:run_00.in"
    step = float(np.hypot(0.24, 0.14))
    np.testing.assert_allclose(dataset.distance_axis_m, step * np.arange(5), rtol=1e-5)


def test_project_import_derives_spacing_from_source_neighbour(tmp_path):
    out = tmp_path / "cases" / "out"
    out.mkdir(parents=True)
    (out / "run_00.in").write_text("#dx_dy_dz: 0.02 0.02 0.02\n", encoding="utf-8")
    folder = out / "B扫合并"
    folder.mkdir()
    source = folder / "Bscan_merged.h5"
    values = np.arange(32 * 5, dtype=np.float32).reshape(32, 5)
    with h5py.File(source, "w") as handle:
        handle.attrs.update(Iterations=32, Title="moved", dt=DT, nrx=5,
                            nx_ny_nz=(600, 1150, 1), rxsteps=(12, 7, 0))
        _receiver(handle, "rx1", values, merged=True)

    store = FieldProjectStore.create_empty(tmp_path / "project", name="legacy")
    line = import_line_data(store, source, line_id="L01", name="测试-1")
    assert line.length_m == pytest.approx(float(np.hypot(0.24, 0.14)) * 4, abs=0.01)
    reopened = FieldProjectStore.open(store.root)
    dataset = reopened.load_gpr_dataset("L01")
    assert dataset.metadata["distance_axis_status"] == "gprmax_rx_steps"


def test_preflight_reports_simulation_without_matrix_expansion(tmp_path):
    source = tmp_path / "model_merged.h5"
    write_gprmax_merged(source)
    preview = build_import_preflight(source)
    assert preview.can_import
    assert preview.format_name == FORMAT_NAME
    assert "仿真" in preview.source_kind
    assert (preview.sample_count, preview.trace_count) == (64, 12)
    assert any("仿真" in text for text in preview.suggestions)


def test_single_ascan_becomes_one_trace(tmp_path):
    source = tmp_path / "a_scan.h5"
    expected = write_gprmax_single(source, samples=32)
    dataset = load_gpr_dataset(source)
    assert dataset.matrix.shape == (32, 1)
    np.testing.assert_array_equal(dataset.matrix[:, 0], expected)
    assert dataset.metadata["distance_axis_status"] == "unknown"
    assert np.all(dataset.distance_axis_m == 0)


def test_transposed_dataset_is_reoriented(tmp_path):
    source = tmp_path / "transposed.h5"
    values = np.arange(8 * 5, dtype=np.float32).reshape(8, 5)  # (道, 采样)
    with h5py.File(source, "w") as handle:
        handle.attrs.update(gprMax="4.0.2", Title="t", Iterations=5, dt=DT)
        _receiver(handle, "rx1", values, merged=True)
    dataset = load_gpr_dataset(source)
    assert dataset.matrix.shape == (5, 8)
    np.testing.assert_array_equal(dataset.matrix, values.T)


def test_multiple_receivers_become_columns(tmp_path):
    source = tmp_path / "multi_rx.h5"
    first = np.arange(16, dtype=np.float32)
    second = first + 100
    with h5py.File(source, "w") as handle:
        handle.attrs.update(
            gprMax="4.0.2", Title="multi", Iterations=16, dt=DT,
            dx_dy_dz=(0.01, 0.01, 0.01), rxsteps=(2, 0, 0),
        )
        _receiver(handle, "rx1", first, merged=False, position=(0.1, 0.3, 0.0))
        _receiver(handle, "rx2", second, merged=False, position=(0.2, 0.3, 0.0))
    dataset = load_gpr_dataset(source)
    assert dataset.matrix.shape == (16, 2)
    np.testing.assert_array_equal(dataset.matrix[:, 0], first)
    np.testing.assert_array_equal(dataset.matrix[:, 1], second)
    np.testing.assert_allclose(dataset.distance_axis_m, [0.0, 0.1], atol=1e-6)
    assert build_import_preflight(source).length_m == pytest.approx(0.1)


def test_project_import_does_not_infer_receiver_spacing_from_model_run_steps(tmp_path):
    source = tmp_path / "multi_rx.h5"
    (tmp_path / "multi_rx.in").write_text("#dx_dy_dz: 0.01 0.01 0.01\n", encoding="utf-8")
    values = np.arange(16, dtype=np.float32)
    with h5py.File(source, "w") as handle:
        handle.attrs.update(gprMax="4.0.2", Iterations=16, dt=DT, rxsteps=(2, 0, 0))
        _receiver(handle, "rx1", values, merged=False)
        receiver = _receiver(handle, "rx2", values, merged=False)
        del receiver.attrs["Position"]

    assert build_import_preflight(source).length_m == 0.0
    store = FieldProjectStore.create_empty(tmp_path / "project", name="multi")
    import_line_data(store, source, line_id="L01", name="Receivers")
    dataset = FieldProjectStore.open(store.root).load_gpr_dataset("L01")
    assert dataset.metadata["distance_axis_status"] == "unknown"
    np.testing.assert_array_equal(dataset.distance_axis_m, [0.0, 0.0])


def test_component_selection_requires_existing_dataset(tmp_path):
    source = tmp_path / "a_scan.h5"
    write_gprmax_single(source)
    with h5py.File(source, "r") as handle:
        assert inspect_gprmax_hdf5(handle, component="Ey")["component"] == "Ey"
        with pytest.raises(ValueError):
            inspect_gprmax_hdf5(handle, component="Iz")


def test_missing_sample_interval_is_rejected(tmp_path):
    source = tmp_path / "no_dt.h5"
    with h5py.File(source, "w") as handle:
        handle.attrs.update(gprMax="4.0.2", Title="no dt", Iterations=8)
        group = handle.create_group("rxs/rx1")
        group.create_dataset("Ez", data=np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError):
        load_gpr_dataset(source)


def test_acquisition_hdf5_is_not_detected_as_simulation(tmp_path):
    source = tmp_path / "line.h5"
    write_cdut_acquisition(source)
    with h5py.File(source, "r") as handle:
        assert not is_gprmax_hdf5(handle)
    preview = build_import_preflight(source)
    assert preview.format_name != FORMAT_NAME
    assert "仿真" not in preview.source_kind


def test_project_import_marks_simulation_and_survives_reopen(tmp_path):
    source = tmp_path / "model_merged.h5"
    expected = write_gprmax_merged(source, traces=6, samples=32)
    (tmp_path / "model.in").write_text(
        "#material: 6 0.001 1 0 soil\n#waveform: ricker 1 1.2e9 my_ricker\n", encoding="utf-8")
    store = FieldProjectStore.create_empty(tmp_path / "project", name="gprmax")
    line = import_line_data(store, source, line_id="L01", name="仿真测线")
    assert line.data_format == FORMAT_NAME
    assert (line.trace_count, line.raw_rows) == (6, 32)
    assert line.length_m == pytest.approx(0.1, abs=1e-6)
    reopened = FieldProjectStore.open(store.root)
    dataset = reopened.load_gpr_dataset("L01")
    np.testing.assert_array_equal(dataset.matrix, expected)
    assert is_simulation_dataset(dataset)
    metadata = dataset.metadata.get("metadata") or dataset.metadata
    assert metadata["trace_interval_m"] == pytest.approx(0.02)
    assert metadata["center_frequency_hz"] == pytest.approx(1.2e9)
    assert metadata["model_relative_permittivity"] == pytest.approx(6.0)


def test_direct_load_keeps_merged_matrix_lazy(tmp_path):
    from core.hdf5_array_proxy import HDF5ArrayProxy

    source = tmp_path / "model_merged.h5"
    write_gprmax_merged(source)
    dataset = load_gpr_dataset(source)
    assert isinstance(dataset.matrix, HDF5ArrayProxy)
    assert dataset.preview_matrix().shape[0] <= 900


def test_staged_import_copies_into_memmap(tmp_path):
    source = tmp_path / "model_merged.h5"
    expected = write_gprmax_merged(source, traces=5, samples=32)
    staging = tmp_path / "stage"
    dataset = load_gpr_dataset_for_import(source, line_id="L01", staging_dir=staging)
    assert isinstance(dataset.matrix, np.memmap)
    np.testing.assert_array_equal(np.asarray(dataset.matrix), expected)
    assert dataset.metadata["staging_matrix_path"] == str(staging / "matrix.npy")


def test_cancelled_staged_import_leaves_no_matrix(tmp_path):
    source = tmp_path / "model_merged.h5"
    write_gprmax_merged(source)
    staging = tmp_path / "stage"
    with pytest.raises(ImportCancelled):
        load_gpr_dataset_for_import(
            source, line_id="L01", staging_dir=staging,
            cancel_requested=lambda: True,
        )
    assert not (staging / "matrix.npy").exists()


def test_input_sidecar_metadata_is_advisory_only(tmp_path):
    source = tmp_path / "model_merged.h5"
    write_gprmax_merged(source)
    (tmp_path / "model.in").write_text(
        "#title: demo\n#time_window: 1e-8\n#material: 6 0.001 1 0 soil\n"
        "#waveform: ricker 1 1.2e9 my_ricker\n",
        encoding="utf-8",
    )
    metadata = read_input_sidecar_metadata(source)
    assert metadata["relative_permittivity"] == 6.0
    assert metadata["center_frequency_hz"] == pytest.approx(1.2e9)
    assert metadata["relative_permittivity"] != 9.0
