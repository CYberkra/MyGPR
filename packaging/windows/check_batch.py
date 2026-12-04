"""Verify the frozen CDUT batch executable before shipping its installer."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import time
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
from PIL import Image

METHODS = ("dewow", "subtracting_average_2D", "fk_filter", "sec_gain")
CAPABILITY = "cdut_quick_process_v1"
IDENTITY = "d54b6f93-9d38-4d61-bd08-10882ef54a53"


def _write_capture(path, trace_major, window_ns):
    traces, samples = trace_major.shape
    if path.suffix == ".csv":
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(
                f"Number of Samples = {samples}\nTime windows (ns) = {window_ns}\n"
                f"Number of Traces = {traces}\nTrace interval (m) = 0\n"
            )
            for trace in trace_major:
                for value in trace:
                    stream.write(f"104.1,30.6,500,{value:.9g},\n")
        from core.cdut_acquisition_import import FLOAT_FIELDS

        binding = {"schema": 1, "data_file": path.name, "acquisition_id": IDENTITY,
                   "committed_trace_count": traces}
        path.with_name(path.name + ".session.json").write_text(json.dumps(binding), encoding="utf-8")
        with path.with_name(path.name + ".meta.jsonl").open("w", encoding="utf-8") as stream:
            for number, trace in enumerate(trace_major, 1):
                fields = dict.fromkeys(FLOAT_FIELDS)
                record = dict(fields, row=number, trace_id=number * 2, acquisition_id=IDENTITY,
                              samples_crc32=zlib.crc32(np.asarray(trace, dtype="<f4").tobytes()))
                stream.write(json.dumps(record) + "\n")
        return
    with h5py.File(path, "w") as handle:
        handle.attrs.update(samples_per_trace=samples, time_window_ns=window_ns,
                            store_component="real" if window_ns else "fdata", time_axis_endpoint=True,
                            acquisition_id=IDENTITY, committed_trace_count=traces)
        handle.create_dataset("traces", data=trace_major)
        handle.create_dataset("trace_meta/trace_id", data=np.arange(2, 2 * (traces + 1), 2, dtype=np.uint64))


def _invoke(executable, arguments, cwd, env, expected=0):
    result = subprocess.run(
        [str(executable), *arguments], cwd=cwd, env=env, capture_output=True,
        encoding="utf-8", errors="replace", timeout=120,
    )
    if result.returncode != expected:
        raise RuntimeError(
            f"Frozen batch returned {result.returncode}, expected {expected}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result.stdout


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("page_fault_count", ctypes.c_uint32),
        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
    ]


def _peak_working_set(process_id: int) -> int:
    """Read the Windows process lifetime peak, even if sampling is infrequent."""
    counters = _ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, process_id)
    if not handle:
        return 0
    try:
        get_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        return int(counters.peak_working_set) if get_info(handle, ctypes.byref(counters), counters.size) else 0
    finally:
        kernel.CloseHandle(handle)


def _profile_run(executable, arguments, cwd, env):
    deadline = time.monotonic() + 180
    peak = 0
    with subprocess.Popen(
        [str(executable), "run", *arguments], cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
    ) as process:
        while True:
            peak = max(peak, _peak_working_set(process.pid))
            try:
                stdout, stderr = process.communicate(timeout=0.25)
                peak = max(peak, _peak_working_set(process.pid))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    process.kill()
                    process.communicate()
                    raise RuntimeError("Frozen batch resource check timed out") from None
    if process.returncode:
        raise RuntimeError(f"Frozen batch resource check failed\n{stdout}\n{stderr}")
    if not peak:
        raise RuntimeError("Could not measure frozen batch peak working set")
    return peak


def _capture_check(executable, cwd, env, suffix, trace_major, *, profile=False, window_ns=80):
    source = cwd / f"测试 capture{suffix}"
    _write_capture(source, trace_major, window_ns)
    sources = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in cwd.iterdir()}
    results = cwd / "results"
    job: dict[str, Any] = {
        "id": "capture",
        "input": str(source),
        "input_format": "cdut_acquisition_v1",
        "methods": [{"key": method, "params": {}} for method in METHODS],
    }
    config: dict[str, Any] = {"output_dir": str(results), "jobs": [job]}
    path = cwd / "job.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    arguments = ["--config", str(path), "--repo-root", str(cwd)]
    _invoke(executable, ["validate", *arguments], cwd, env)
    peak = (_profile_run(executable, arguments, cwd, env) if profile else None)
    if not profile:
        _invoke(executable, ["run", *arguments], cwd, env)
    (summary,) = results.glob("summary_*.json")
    (result,) = json.loads(summary.read_text(encoding="utf-8"))["results"]
    if result["status"] != "ok" or result["input"] != str(source):
        raise RuntimeError(f"Frozen batch returned the wrong acquisition: {result}")
    if tuple(step["key"] for step in result["steps"]) != METHODS:
        raise RuntimeError("Frozen batch did not run the full quick-processing chain")
    expected_shape = trace_major.T.shape
    final = np.loadtxt(cwd / result["final_csv"], delimiter=",")
    if final.shape != expected_shape or not np.isfinite(final).all() or not np.any(final):
        raise RuntimeError(f"Frozen batch produced unusable data, shape={final.shape}")
    with Image.open(cwd / result["final_png"]) as image:
        if image.format != "PNG":
            raise RuntimeError("Frozen batch did not produce a PNG")
        image.verify()
    evidence = result["input_read"]
    if (evidence["sample_count"], evidence["trace_count"]) != expected_shape:
        raise RuntimeError(f"Frozen batch read the wrong axes: {evidence}")
    if evidence["acquisition_id"] != IDENTITY:
        raise RuntimeError(f"Frozen batch lost the acquisition identity: {evidence}")
    if suffix == ".csv" and evidence.get("csv_metadata_status") != "uuid_and_crc_verified":
        raise RuntimeError(f"Frozen batch did not verify the CSV journal: {evidence}")
    if window_ns:
        step = window_ns * 1e-9 / (expected_shape[0] - 1)
        if not np.isclose(evidence["time_step_s"], step, rtol=1e-7, atol=0):
            raise RuntimeError(f"Frozen batch produced the wrong time axis: {evidence}")
    elif evidence["time_axis_status"] != "unknown" or evidence["time_step_s"] is not None:
        raise RuntimeError(f"Frozen batch fabricated a time axis: {evidence}")
    if result["steps"][2].get("coordinate_system") != "sample_trace_index":
        raise RuntimeError("Frozen quick processing did not identify its index-space F-K step")
    if {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources} != sources:
        raise RuntimeError("Frozen batch changed the original capture or its companions")

    # A unit-gain job observes the raw matrix without duplicating the loader.
    config["output_dir"] = str(cwd / "raw-results")
    job["methods"] = [{"key": "sec_gain", "params": {"gain_min": 1, "gain_max": 1}}]
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    _invoke(executable, ["run", *arguments], cwd, env)
    observed = np.loadtxt(cwd / "raw-results/capture/final.csv", delimiter=",")
    np.testing.assert_allclose(observed, trace_major.T, rtol=1e-7, atol=1e-8)
    return {"source_sha256": sources[source], "input_read": evidence, "methods": list(METHODS),
            "peak_working_set_bytes": peak,
            "output_bytes": sum(item.stat().st_size for item in results.rglob("*") if item.is_file())}


def verify_frozen_batch(executable: Path, version: str, report: Path, *, env: dict[str, str]) -> None:
    rng = np.random.default_rng(20261204)
    trace_major = rng.standard_normal((13, 48), dtype=np.float32)
    with TemporaryDirectory(prefix="batch-check-", dir=report.parent) as work:
        working = Path(work)
        capabilities = json.loads(_invoke(executable, ["capabilities"], working, env))
        if capabilities["version"] != version or CAPABILITY not in capabilities["capabilities"]:
            raise RuntimeError(f"Frozen batch advertised the wrong capabilities: {capabilities}")
        captures = {}
        for suffix in (".csv", ".h5"):
            folder = working / suffix[1:]
            folder.mkdir()
            captures[suffix] = _capture_check(
                executable, folder, env, suffix, trace_major, window_ns=0 if suffix == ".h5" else 80,
            )

        profiles = {}
        for traces, samples in ((13, 48), (128, 256), (501, 700)):
            folder = working / f"profile-{traces}x{samples}"
            folder.mkdir()
            matrix = rng.standard_normal((traces, samples), dtype=np.float32)
            profiles[folder.name] = _capture_check(executable, folder, env, ".h5", matrix, profile=True)

        plain_hdf5 = working / "plain.h5"
        with h5py.File(plain_hdf5, "w") as handle:
            handle.create_dataset("traces", data=trace_major)
        bad_config = working / "bad.json"
        bad_config.write_text(json.dumps({"output_dir": str(working / "invalid"), "jobs": [{
            "input": str(plain_hdf5), "input_format": "cdut_acquisition_v1",
            "methods": [{"key": "dewow", "params": {}}],
        }]}), encoding="utf-8")
        output = _invoke(executable, ["run", "--config", str(bad_config), "--repo-root", str(working)],
                         working, env, expected=2)
        if "acquisition HDF5" not in output:
            raise RuntimeError(f"Frozen batch did not explain the invalid acquisition: {output}")

    report.write_text(json.dumps({
        "status": "passed", "capabilities": capabilities, "captures": captures,
        "invalid_hdf5_exit_code": 2, "resource_profiles": profiles,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_installed_batch(build_output: Path) -> None:
    """Install in a fresh Windows runner account and inspect the installed entry."""
    from verify_install import ensure_clean_installation

    build_output = build_output.resolve()
    provenance = json.loads((build_output / "build-provenance.json").read_text(encoding="utf-8"))
    expected_hash = provenance["batch_executable_sha256"]
    installer = build_output / "assets" / provenance["installer_name"]
    ensure_clean_installation()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    system_root = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join([str(system_root / "System32"), str(system_root)])
    with TemporaryDirectory(prefix="mygpr-batch-install-") as working:
        directory = Path(working)
        install = directory / "MyGPR"
        flags = ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-"]
        uninstall = install / "unins000.exe"
        try:
            subprocess.run([str(installer), *flags, "/CURRENTUSER", "/NOICONS", f"/DIR={install}"],
                           cwd=directory, env=env, check=True, timeout=180)
            executable = install / "mygpr-batch.exe"
            with executable.open("rb") as stream:
                actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_hash != expected_hash:
                raise RuntimeError("Installed batch executable differs from the built executable")
            capabilities = json.loads(_invoke(executable, ["capabilities"], directory, env))
            if capabilities["version"] != provenance["version"] or CAPABILITY not in capabilities["capabilities"]:
                raise RuntimeError(f"Installed batch capabilities differ from the build: {capabilities}")
        finally:
            if uninstall.is_file():
                subprocess.run([str(uninstall), *flags], cwd=directory, env=env, check=True, timeout=180)
                deadline = time.monotonic() + 30
                while install.exists() and time.monotonic() < deadline:
                    time.sleep(0.25)
                if (install / "mygpr-batch.exe").exists():
                    raise RuntimeError("The installed batch executable remained after uninstall")

    (build_output / "installed-batch-check.json").write_text(json.dumps({
        "status": "passed", "sha256": actual_hash, "capabilities": capabilities,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_output", type=Path)
    verify_installed_batch(parser.parse_args().build_output)
