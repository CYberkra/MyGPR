"""Regression coverage for the DAQ quick-processing CLI contract."""

import hashlib
import json
import zlib
from pathlib import Path

import h5py
import numpy as np
import pytest

import cli_batch
from core.cdut_acquisition_import import FLOAT_FIELDS

FORMAT = "cdut_acquisition_v1"
CAPABILITY = "cdut_quick_process_v1"
IDENTITY = "d54b6f93-9d38-4d61-bd08-10882ef54a53"
WAVEFORMS = np.asarray(
    [[0, 1, 5, -2, 3, 0], [0, 3, 1, -1, 0, 2], [2, 0, 4, 1, -2, -1]],
    dtype=np.float32,
)


def _write_csv(path, *, bound=True):
    path.write_text(
        "Number of Samples = 6\nTime windows (ns) = 25\n"
        "Number of Traces = 3\nTrace interval (m) = 0\n"
        + "".join(f"104.1,30.6,500,{sample},\n" for trace in WAVEFORMS for sample in trace),
        encoding="utf-8",
    )
    if not bound:
        return
    session = {
        "schema": 1,
        "data_file": path.name,
        "acquisition_id": IDENTITY,
        "committed_trace_count": len(WAVEFORMS),
    }
    Path(str(path) + ".session.json").write_text(json.dumps(session), encoding="utf-8")
    rows = []
    for number, waveform in enumerate(WAVEFORMS, 1):
        fields = dict.fromkeys(FLOAT_FIELDS)
        rows.append(dict(fields, row=number, trace_id=number * 20, acquisition_id=IDENTITY,
                         samples_crc32=zlib.crc32(waveform.astype("<f4").tobytes())))
    Path(str(path) + ".meta.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _write_hdf5(path):
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            samples_per_trace=6, time_window_ns=25, time_axis_endpoint=True,
            store_component="real", acquisition_id=IDENTITY, committed_trace_count=3,
        )
        handle.create_dataset("traces", data=WAVEFORMS)
        handle.create_dataset("trace_meta/trace_id", data=np.array([20, 40, 60], np.uint64))


def _job(path):
    return {"id": "line-1", "input": str(path), "input_format": FORMAT,
            "methods": [{"key": "sec_gain", "params": {"gain_min": 1, "gain_max": 1}}]}


def test_capabilities_is_machine_readable(capsys):
    assert cli_batch.main(["capabilities"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert CAPABILITY in payload["capabilities"]
    assert payload["version"]


@pytest.mark.parametrize("suffix", [".csv", ".h5"])
def test_run_reads_waveforms_with_acquisition_identity_and_preserves_source(tmp_path, suffix):
    path = tmp_path / ("新测线 B" + suffix)
    (_write_csv if suffix == ".csv" else _write_hdf5)(path)
    original = {file: hashlib.sha256(file.read_bytes()).digest() for file in tmp_path.iterdir()}
    config = tmp_path / "job.json"
    config.write_text(json.dumps({"output_dir": "results", "jobs": [_job(path)]}), encoding="utf-8")

    assert cli_batch.main(["run", "--repo-root", str(tmp_path), "--config", str(config)]) == 0

    (summary_path,) = (tmp_path / "results").glob("summary_*.json")
    (result,) = json.loads(summary_path.read_text(encoding="utf-8"))["results"]
    assert result["input"] == str(path)
    assert result["status"] == "ok"
    assert result["final_shape"] == [6, 3]
    assert result["input_read"]["acquisition_id"] == IDENTITY
    assert result["input_read"]["time_axis_status"] == "known"
    assert result["input_read"]["time_step_s"] == pytest.approx(5e-9)
    if suffix == ".csv":
        assert result["input_read"]["csv_metadata_status"] == "uuid_and_crc_verified"
    assert (tmp_path / result["final_png"]).stat().st_size > 0
    np.testing.assert_array_equal(
        np.loadtxt(tmp_path / result["final_csv"], delimiter=","), WAVEFORMS.T
    )
    assert {file: hashlib.sha256(file.read_bytes()).digest() for file in original} == original


@pytest.mark.parametrize("fault,match", [
    ("nonfinite", "finite"), ("truncated", "row count"),
    ("extra", "row count"), ("missing_journal", "元数据日志"), ("bad_crc", "CRC"),
])
def test_csv_rejects_damaged_acquisition_before_processing(tmp_path, fault, match):
    source = tmp_path / "capture.csv"
    _write_csv(source, bound=fault in {"missing_journal", "bad_crc"})
    lines = source.read_text(encoding="utf-8").splitlines()
    journal = Path(str(source) + ".meta.jsonl")
    if fault == "nonfinite":
        lines[4] = "104.1,30.6,500,nan,"
    elif fault == "truncated":
        lines.pop()
    elif fault == "extra":
        lines.append(lines[-1])
    elif fault == "missing_journal":
        journal.unlink()
    else:
        lines[4] = "104.1,30.6,500,1,"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        cli_batch.run_job(_job(source), str(tmp_path), str(tmp_path / "output"))


def test_unbound_legacy_csv_keeps_unknown_time_and_identity(tmp_path):
    source = tmp_path / "capture.csv"
    _write_csv(source, bound=False)
    source.write_text(
        source.read_text(encoding="utf-8").replace("Time windows (ns) = 25", "Time windows (ns) = 0"),
        encoding="utf-8",
    )
    result = cli_batch.run_job(_job(source), str(tmp_path), str(tmp_path / "output"))
    assert result["input_read"]["acquisition_id"] is None
    assert result["input_read"]["time_axis_status"] == "unknown"
    assert result["input_read"]["time_step_s"] is None
    assert result["input_read"]["csv_metadata_status"] == "unbound"


def test_plain_hdf5_matrix_is_not_a_cdut_acquisition(tmp_path):
    source = tmp_path / "plain.h5"
    with h5py.File(source, "w") as handle:
        handle.create_dataset("traces", data=WAVEFORMS)
    with pytest.raises(ValueError, match="acquisition HDF5"):
        cli_batch.run_job(_job(source), str(tmp_path), str(tmp_path / "output"))


def test_unknown_input_format_does_not_fall_back_to_legacy_processing(tmp_path):
    source = tmp_path / "capture.csv"
    _write_csv(source)
    job = dict(_job(source), input_format="unknown_format")
    result = cli_batch.validate_config({"jobs": [job]}, str(tmp_path))
    assert not result.ok
    assert any("input_format" in error for error in result.errors)



def test_hdf5_nonfinite_waveform_does_not_become_a_valid_result(tmp_path):
    source = tmp_path / "bad.h5"
    _write_hdf5(source)
    with h5py.File(source, "r+") as handle:
        handle["traces"][1, 2] = np.inf
    with pytest.raises(ValueError, match="finite"):
        cli_batch.run_job(_job(source), str(tmp_path), str(tmp_path / "output"))


def test_resource_shortage_is_reported_before_matrix_staging(tmp_path, monkeypatch):
    from mygpr.infrastructure.system import resource_policy

    monkeypatch.setattr(resource_policy, "available_memory_bytes", lambda: 128)
    source = tmp_path / "capture.csv"
    _write_csv(source)
    output = tmp_path / "output"
    with pytest.raises(resource_policy.InsufficientProcessingMemory, match="CDUT batch"):
        cli_batch.run_job(_job(source), str(tmp_path), str(output))
    assert list(output.rglob("*.npy")) == []


@pytest.mark.parametrize("suffix", [".csv", ".h5"])
def test_unknown_capture_time_runs_full_quick_chain_in_index_space(tmp_path, suffix):
    source = tmp_path / ("capture" + suffix)
    if suffix == ".csv":
        _write_csv(source)
        source.write_text(
            source.read_text(encoding="utf-8").replace("Time windows (ns) = 25", "Time windows (ns) = 0"),
            encoding="utf-8",
        )
    else:
        _write_hdf5(source)
        with h5py.File(source, "r+") as handle:
            handle.attrs["time_window_ns"] = 0
            handle.attrs["store_component"] = "fdata"

    methods = ("dewow", "subtracting_average_2D", "fk_filter", "sec_gain")
    job = dict(_job(source), methods=[{"key": method, "params": {}} for method in methods])
    result = cli_batch.run_job(job, str(tmp_path), str(tmp_path / "output"))
    assert result["input_read"]["time_axis_status"] == "unknown"
    assert result["input_read"]["time_step_s"] is None
    assert [step["key"] for step in result["steps"]] == list(methods)
    assert result["steps"][2]["coordinate_system"] == "sample_trace_index"


def test_ordinary_fk_processing_still_requires_known_time_axis():
    from mygpr.domain.processing.models import ProcessingRequest
    from mygpr.infrastructure.processing.native_adapter import NativeProcessingExecutor

    with pytest.raises(ValueError, match="缺少有效时间轴"):
        NativeProcessingExecutor().execute(
            ProcessingRequest(data=WAVEFORMS.T, method_id="fk_filter",
                              header_info={"time_axis_status": "unknown"})
        )


def test_strict_capture_does_not_accept_nonfinite_algorithm_output(tmp_path):
    source = tmp_path / "large.h5"
    _write_hdf5(source)
    with h5py.File(source, "r+") as handle:
        handle["traces"][:] = np.float32(np.finfo(np.float32).max / 2)
    job = dict(_job(source), methods=[{"key": "sec_gain", "params": {"gain_min": 4, "gain_max": 4}}])

    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite"):
        cli_batch.run_job(job, str(tmp_path), str(tmp_path / "output"))



def test_two_by_two_capture_runs_the_quick_chain(tmp_path):
    source = tmp_path / "boundary.h5"
    with h5py.File(source, "w") as handle:
        handle.attrs.update(samples_per_trace=2, time_window_ns=0, store_component="fdata")
        handle.create_dataset("traces", data=np.array([[1, -1], [3, -3]], dtype=np.float32))
    methods = ("dewow", "subtracting_average_2D", "fk_filter", "sec_gain")
    job = dict(_job(source), methods=[{"key": method, "params": {}} for method in methods])
    result = cli_batch.run_job(job, str(tmp_path), str(tmp_path / "output"))
    assert result["final_shape"] == [2, 2]
