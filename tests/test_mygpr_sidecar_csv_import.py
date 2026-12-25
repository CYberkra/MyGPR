from __future__ import annotations

from pathlib import Path

import numpy as np

from core.field_import_preview import build_import_preflight
from core.field_project_store import FieldProjectStore
from core.gpr_data_model import detect_mygpr_airborne_sidecar_csv, load_gpr_dataset
from core.sensor_sync_service import infer_trace_timestamps
from mygpr.infrastructure.persistence.field_project_adapter import LegacyFieldProjectSession


def test_detect_and_load_legacy_mygpr_sidecar_csv() -> None:
    path = Path("sample_data/gui_sidecar_all_data_main.csv")
    header = detect_mygpr_airborne_sidecar_csv(path)
    assert header is not None
    assert int(header["sample_count"]) == 10
    assert int(header["trace_count"]) == 12

    dataset = load_gpr_dataset(path, line_id="L99")
    assert dataset.format_name == "mygpr-airborne-sidecar-csv"
    assert dataset.matrix.shape == (10, 12)
    assert dataset.metadata["columns"][3] == "amplitude"
    assert len(dataset.metadata["trajectory_rows"]) == 12


def test_preflight_reports_sidecar_csv_details() -> None:
    result = build_import_preflight("sample_data/gui_sidecar_all_data_main.csv", line_id="L98")
    assert result.can_import is True
    assert result.format_name == "mygpr-airborne-sidecar-csv"
    assert result.source_kind == "MyGPR 航空 GPR 主数据 CSV"
    assert result.has_trajectory is True
    assert result.sample_count == 10
    assert result.trace_count == 12


def test_project_import_normalizes_sidecar_csv(tmp_path: Path) -> None:
    project = FieldProjectStore.create_empty(tmp_path / "project", name="sidecar-import-test")
    src = Path("sample_data/uav_gpr_motion_demo_v1/main.csv")
    line = project.import_line_file("L01", src, name="uav-demo-line", copy_into_project=True)

    assert line.data_format == "mygpr-airborne-sidecar-csv"
    dataset = project.load_gpr_dataset("L01")
    assert dataset.matrix.shape == (160, 180)
    trajectory = project.load_trajectory("L01")
    assert len(trajectory.points) == 180
    assert (project.root / "raw" / "L01" / "import_manifest.json").exists()


def test_project_import_preserves_precise_trace_timestamps(tmp_path: Path) -> None:
    source = tmp_path / 'main.csv'
    source.write_text(
        'Number of Samples = 2\nTime windows (ns) = 120\n'
        'Number of Traces = 2\nTrace interval (m) = 0.5\n'
        '104,30,700,1,2,1700000000.125\n104,30,700,2,2,1700000000.125\n'
        '104,30,700,3,2,1700000000.375\n104,30,700,4,2,1700000000.375\n', encoding='utf-8')
    project = FieldProjectStore.create_empty(tmp_path / 'project', name='timestamp-test')
    try:
        project.import_line_file('L01', source)
        actual = infer_trace_timestamps(project.load_gpr_dataset('L01'))
        np.testing.assert_array_equal(actual, [1700000000.125, 1700000000.375])
        dataset = project.load_gpr_dataset('L01')
        project.save_gpr_dataset('L01', dataset)
        np.testing.assert_array_equal(infer_trace_timestamps(project.load_gpr_dataset('L01')),
                                      [1700000000.125, 1700000000.375])
    finally:
        project.close()


def test_inconsistent_per_sample_timestamps_are_not_used_for_sync(tmp_path: Path) -> None:
    source = tmp_path / 'main.csv'
    source.write_text(
        'Number of Samples = 2\nTime windows (ns) = 120\n'
        'Number of Traces = 1\nTrace interval (m) = 0.5\n'
        '104,30,700,1,2,1000.0\n104,30,700,2,2,1000.1\n', encoding='utf-8')
    assert infer_trace_timestamps(load_gpr_dataset(source, line_id='L01')) is None


def test_legacy_import_restores_height_in_raw_trace_order(tmp_path: Path) -> None:
    source = tmp_path / "main.csv"
    source.write_text(
        "Number of Samples = 2\nTime windows (ns) = 120\n"
        "Number of Traces = 3\nTrace interval (m) = 0.5\n"
        "104,30,700,1,8\n104,30,700,2,81\n"
        "104,30,700,3,9\n104,30,700,4,91\n"
        "104,30,700,5,7\n104,30,700,6,71\n", encoding="utf-8",
    )
    project = FieldProjectStore.create_empty(tmp_path / "project", name="field-height-test")
    try:
        project.import_line_file("L01", source)
        session = LegacyFieldProjectSession(project)
        first = session.read_dataset("L01")
        np.testing.assert_array_equal(first.trace_metadata["flight_height_m"], [8., 9., 7.])

        # The original CSV is sufficient to open projects created before heights were included in the HDF5 metadata.
        dataset = project.load_gpr_dataset("L01")
        dataset.metadata.get("metadata", dataset.metadata).pop("embedded_flight_height_m")
        project.save_gpr_dataset("L01", dataset)
        recovered = session.read_dataset("L01")
        np.testing.assert_array_equal(recovered.trace_metadata["flight_height_m"], [8., 9., 7.])
        np.testing.assert_array_equal(recovered.data, first.data)
    finally:
        project.close()
