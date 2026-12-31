# -*- coding: utf-8 -*-
"""Reproducible CPU UI verification suite for v0.16.0 SpatialPage async scheduling.

Run directly with the project venv Python (no pytest required):
    python scripts/verify_spatial_async_ui.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication


@dataclass
class _Pt:
    x: float
    y: float
    elevation_m: float
    ground_elevation_m: float = 100.0


@dataclass
class _Track:
    line_id: str
    name: str
    points: list
    coordinate_system: str = 'EPSG:32650'


def _make_dataset(seed: int = 42, n_lines: int = 6, n_traces: int = 250, n_samples: int = 512):
    rng = np.random.default_rng(seed)
    tracks = []
    matrices = {}
    meta = {}
    for i in range(n_lines):
        pts = [
            _Pt(500000.0 + j * 0.5, 3400000.0 + i * 2.0,
                105.0 + 0.01 * j, 100.0 + 0.01 * j)
            for j in range(n_traces)
        ]
        lid = f'L{i}'
        tracks.append(_Track(lid, f'Line {i}', pts))
        matrices[lid] = rng.standard_normal((n_samples, n_traces)).astype(np.float32)
        meta[lid] = {'time_window_ns': 100.0, 'axis_type': 'time'}
    return tracks, matrices, meta


def _pump_until(predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            QCoreApplication.processEvents()
            return True
        time.sleep(0.005)
    QCoreApplication.processEvents()
    return bool(predicate())


def _write_temp_xyz(path: str, base_elev: float = 120.0) -> None:
    lines = []
    for lat in np.linspace(30.720, 30.730, 8):
        for lon in np.linspace(117.000, 117.010, 8):
            lines.append(f'{lon:.6f} {lat:.6f} {base_elev + (lon - 117.0) * 100.0:.3f}\n')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.writelines(lines)


def main() -> int:
    app = QApplication.instance() or QApplication([])
    unhandled_errors: list[str] = []

    orig_thread_hook = threading.excepthook

    def _thread_hook(args):
        unhandled_errors.append(f'{args.exc_type.__name__}: {args.exc_value}')
        orig_thread_hook(args)

    threading.excepthook = _thread_hook

    from ui.pages.spatial_cscan import build_cscan_grid, compute_envelope
    from ui.pages.spatial_page import SpatialPage
    from ui.widgets.trajectory_3d_view import _TerrainSignals, _TerrainWorker, _terrain_cmap

    tracks, matrices, meta = _make_dataset()

    # =========================================================================
    # 1. Responsiveness & Zero-Matplotlib Colormap
    # =========================================================================
    page = SpatialPage()
    page.set_tracks(tracks)
    page._cscan_env_chk.setChecked(True)

    t0 = time.perf_counter()
    page.set_cscan_matrices(matrices, meta)
    cscan_cold_gui_ms = (time.perf_counter() - t0) * 1000.0

    # Wait for cold async C-scan to finish
    ok = _pump_until(lambda: page._cscan_last_payload is not None, timeout_s=15.0)
    assert ok, 'Cold async C-scan did not complete in time'

    # Numerical parity check against synchronous reference
    ref_envs = {lid: compute_envelope(mat) for lid, mat in matrices.items()}
    ref_payload = build_cscan_grid(
        tracks,
        ref_envs,
        slice_frac=float(page._cscan_slider.value()) / 100.0,
        window_frac=float(page._cscan_window_spin.value()) / 100.0,
        cell_size_m=float(page._cscan_cell_spin.value()),
        mode=str(page._cscan_mode_combo.currentData() or 'rms'),
        meta_by_line=meta,
        normalize_lines=bool(page._cscan_norm_chk.isChecked()),
        smooth=bool(page._cscan_smooth_chk.isChecked()),
    )
    assert ref_payload is not None
    assert np.allclose(page._cscan_last_payload['matrix'], ref_payload['matrix'], equal_nan=True), \
        'Async C-scan matrix differs from synchronous reference'

    # 10 rapid slider drags (GUI thread dispatch latency)
    drag_times = []
    for v in range(10, 100, 9):
        ts = time.perf_counter()
        page._cscan_slider.setValue(v)
        drag_times.append((time.perf_counter() - ts) * 1000.0)
    ok = _pump_until(
        lambda: page._cscan_pool.activeThreadCount() == 0 and page._cscan_last_payload is not None,
        timeout_s=10.0,
    )
    assert ok, 'Slider drag async C-scan did not settle'

    # Offline terrain colormap (Dot-verified gist_earth LUT, zero matplotlib import)
    mpl_before = 'matplotlib' in sys.modules
    t0 = time.perf_counter()
    cmap = _terrain_cmap()
    terrain_cmap_ms = (time.perf_counter() - t0) * 1000.0
    mpl_after = 'matplotlib' in sys.modules
    assert cmap is not None and not mpl_after, f'Unexpected matplotlib import: {mpl_before} -> {mpl_after}'
    assert getattr(cmap, 'name', '') == 'gist_earth'
    from ui.widgets._colormap_data import COLORMAP_DATA
    positions, colors = COLORMAP_DATA['gist_earth']
    assert len(cmap.getColors(mode='byte')) == len(positions)
    assert tuple(int(c) for c in cmap.getColors(mode='byte')[1][:3]) == tuple(colors[1])

    # _prepare_terrain GUI-thread latency (imagery planning moved to worker)
    v3d = page._3d_view
    v3d._terrain_source = 'estimated'
    v3d._ground_points = np.array(
        [[p.x, p.y, p.ground_elevation_m] for tr in tracks for p in tr.points], dtype=float
    )
    bbox = (500000.0, 3400000.0, 500125.0, 3400010.0)
    t0 = time.perf_counter()
    prep = v3d._prepare_terrain(32650, bbox)
    terrain_prep_ms = (time.perf_counter() - t0) * 1000.0
    assert prep is not None and prep.get('imagery') is None and prep.get('imagery_inputs') is not None

    print(f'[PASS 1] Responsiveness & Parity:')
    print(f'  AFTER_CSCAN_COLD_GUI_MS={cscan_cold_gui_ms:.2f}')
    print(f'  AFTER_CSCAN_DRAG_MEAN_MS={np.mean(drag_times):.2f}')
    print(f'  AFTER_CSCAN_DRAG_MAX_MS={np.max(drag_times):.2f}')
    print(f'  AFTER_CSCAN_DRAG_TOTAL10_MS={np.sum(drag_times):.2f}')
    print(f'  AFTER_TERRAIN_CMAP_MS={terrain_cmap_ms:.2f} (mpl: {mpl_before} -> {mpl_after})')
    print(f'  AFTER_TERRAIN_PREP_MS={terrain_prep_ms:.2f} (imagery offloaded to worker)')

    # =========================================================================
    # 2. Rapid Switching & Stale Cancellation (C-Scan, Line Clear, Terrain, DEM)
    # =========================================================================
    applied_labels: list[str] = []
    orig_set_grid = page.set_cscan_grid

    def _spy_set_grid(payload):
        applied_labels.append(str(payload.get('position_label', '')))
        return orig_set_grid(payload)

    page.set_cscan_grid = _spy_set_grid
    # Burst 20 slider changes ending at 82%
    for val in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 82]:
        page._cscan_slider.setValue(val)
    ok = _pump_until(
        lambda: page._cscan_pool.activeThreadCount() == 0 and len(applied_labels) > 0,
        timeout_s=10.0,
    )
    assert ok, 'Rapid C-scan burst did not finish'
    # Verify final rendered payload matches 82% (82.0 ns for 100 ns window)
    assert '82' in applied_labels[-1], f'Expected final label ~82, got {applied_labels[-1]!r}'
    assert len(applied_labels) < 20, f'Expected coalescing (<20 renders), got {len(applied_labels)}'
    page.set_cscan_grid = orig_set_grid

    # Line switch / clear_cscan_grid invalidates in-flight worker
    import ui.pages.spatial_cscan as sc_mod
    real_build = sc_mod.build_cscan_grid

    def _slow_build(*args, **kwargs):
        time.sleep(0.15)
        return real_build(*args, **kwargs)

    with patch.object(sc_mod, 'build_cscan_grid', side_effect=_slow_build):
        page._cscan_slider.setValue(33)
        time.sleep(0.02)
        page.clear_cscan_grid()
        _pump_until(lambda: page._cscan_pool.activeThreadCount() == 0, timeout_s=5.0)
    assert page._cscan_last_payload is None, 'Stale C-scan worker overwrote cleared state!'

    # Reload matrices for subsequent tests
    page.set_cscan_matrices(matrices, meta)
    assert _pump_until(lambda: page._cscan_last_payload is not None, timeout_s=10.0)

    # 3D Terrain stale generation cancellation
    terrain_results: list[tuple[int, object]] = []
    tsig = _TerrainSignals()
    tsig.finished.connect(lambda g, p: terrain_results.append((g, p)))
    current_gen = [1]
    w_stale = _TerrainWorker(
        1, prep, tempfile.gettempdir(), tsig,
        is_stale=lambda: current_gen[0] != 1,
    )
    current_gen[0] = 2  # supersede before run
    w_stale.run()
    QCoreApplication.processEvents()
    assert len(terrain_results) == 0, 'Stale terrain worker emitted result!'

    # Valid terrain worker with imagery skipped (offline) produces valid payload
    prep_no_img = dict(prep, imagery_inputs=None)
    w_valid = _TerrainWorker(
        2, prep_no_img, tempfile.gettempdir(), tsig,
        is_stale=lambda: current_gen[0] != 2,
    )
    w_valid.run()
    QCoreApplication.processEvents()
    assert len(terrain_results) == 1 and terrain_results[0][0] == 2 and terrain_results[0][1] is not None

    # Local DEM rapid switching (2 files back-to-back -> only 2nd applied)
    with tempfile.TemporaryDirectory() as tmpdir:
        dem1 = os.path.join(tmpdir, 'dem_old.xyz')
        dem2 = os.path.join(tmpdir, 'dem_new.xyz')
        _write_temp_xyz(dem1, base_elev=100.0)
        _write_temp_xyz(dem2, base_elev=250.0)
        page._start_dem_load(dem1, auto=False)
        page._start_dem_load(dem2, auto=False)
        ok = _pump_until(
            lambda: page._dem_pool.activeThreadCount() == 0 and 'dem_new.xyz' in page._3d_dem_label.text(),
            timeout_s=5.0,
        )
        assert ok, f'Expected dem_new.xyz applied, got label={page._3d_dem_label.text()!r}'

    print(f'[PASS 2] Rapid Switching & Stale Cancellation:')
    print(f'  20-tick C-scan burst coalesced into {len(applied_labels)} render(s), final={applied_labels[-1]!r}')
    print(f'  clear_cscan_grid() invalidated in-flight worker cleanly')
    print(f'  Stale 3D terrain worker dropped; valid worker succeeded')
    print(f'  Rapid DEM switch applied only latest file (dem_new.xyz)')

    # =========================================================================
    # 3. Error Recovery (C-Scan, DEM, 3D Terrain)
    # =========================================================================
    with patch.object(sc_mod, 'build_cscan_grid', side_effect=ValueError('injected boom')):
        page._cscan_slider.setValue(44)
        ok = _pump_until(
            lambda: page._cscan_pool.activeThreadCount() == 0 and '失败' in page._cscan_value_label.text(),
            timeout_s=5.0,
        )
        assert ok, f'Expected error text after C-scan exception, got {page._cscan_value_label.text()!r}'
        assert page._cscan_last_payload is None

    # Recover immediately on next slider change
    page._cscan_slider.setValue(48)
    ok = _pump_until(lambda: page._cscan_last_payload is not None, timeout_s=10.0)
    assert ok, 'C-scan failed to recover after worker exception'

    # DEM error -> recover
    page._start_dem_load(os.path.join(tempfile.gettempdir(), '__nonexistent_mygpr_dem__.xyz'), auto=False)
    ok = _pump_until(
        lambda: page._dem_pool.activeThreadCount() == 0 and '导入失败' in page._3d_dem_label.text(),
        timeout_s=5.0,
    )
    assert ok, f'Expected DEM error label, got {page._3d_dem_label.text()!r}'
    with tempfile.TemporaryDirectory() as tmpdir:
        dem_ok = os.path.join(tmpdir, 'dem_recover.xyz')
        _write_temp_xyz(dem_ok, base_elev=180.0)
        page._start_dem_load(dem_ok, auto=False)
        ok = _pump_until(
            lambda: page._dem_pool.activeThreadCount() == 0 and 'dem_recover.xyz' in page._3d_dem_label.text(),
            timeout_s=5.0,
        )
        assert ok, 'DEM failed to recover after error'

    # 3D Terrain worker error -> degrades to payload=None without crash
    err_results: list[tuple[int, object]] = []
    tsig2 = _TerrainSignals()
    tsig2.finished.connect(lambda g, p: err_results.append((g, p)))
    bad_prep = {'estimate': {'px': None, 'py': None, 'pz': None, 'qx': None, 'qy': None}, 'gx': [], 'gy': [], 'shape': (1, 1)}
    _TerrainWorker(1, bad_prep, tempfile.gettempdir(), tsig2).run()
    QCoreApplication.processEvents()
    assert len(err_results) == 1 and err_results[0][1] is None, 'Terrain error did not degrade cleanly'

    print('[PASS 3] Error Recovery: C-scan, DEM, and 3D terrain all recovered cleanly after injected errors')

    # =========================================================================
    # 4. Audit Edge Cases (Line-Set Switch, Clear->Set, SimpleNamespace, Main Thread, Label Sync)
    # =========================================================================
    from types import SimpleNamespace
    from PyQt6.QtCore import QThread

    # 4a. Non-QObject SimpleNamespace contract (mirrors tests/test_ui_cscan_state_contracts.py)
    stub_source = {'line': np.zeros((2, 3))}
    stub_history = []
    stub_slider = SimpleNamespace(value=lambda: 50)
    stub_switch = SimpleNamespace(isChecked=lambda: False)
    stub_state = SimpleNamespace(
        _cscan_matrices=stub_source, _cscan_meta={'line': {'axis_kind': 'index'}}, _cscan_env_cache={},
        _cscan_env_chk=stub_switch, _cscan_norm_chk=stub_switch, _cscan_smooth_chk=stub_switch,
        _cscan_slider=stub_slider, _cscan_window_spin=stub_slider, _cscan_cell_spin=stub_slider,
        _cscan_mode_combo=SimpleNamespace(currentData=lambda: 'rms'),
        _checked_tracks=lambda: [], _clear_cscan_display=lambda msg: stub_history.append(('empty', msg)),
        set_cscan_grid=lambda payload: stub_history.append(('render', payload)),
    )
    stub_payloads = iter([None, {'fixture': 'valid'}])
    with patch.object(sc_mod, 'build_cscan_grid', side_effect=lambda *a, **kw: next(stub_payloads)):
        SpatialPage._recompute_cscan_slice(stub_state)
        assert stub_history[0][0] == 'empty' and stub_state._cscan_matrices is stub_source
        stub_slider.value = lambda: 10
        SpatialPage._recompute_cscan_slice(stub_state)
        assert stub_history[1] == ('render', {'fixture': 'valid'})

    # 4b. Rapid switch between two different line sets (A slow -> B fast) + immediate payload clear + main-thread affinity
    tracks_b, matrices_b, meta_b = _make_dataset(seed=99, n_lines=3, n_traces=120, n_samples=256)
    matrices_b = {f'B_{k}': v for k, v in matrices_b.items()}
    meta_b = {f'B_{k}': v for k, v in meta_b.items()}
    for t in tracks_b:
        t.line_id = f'B_{t.line_id}'

    callback_threads: list = []
    orig_set_grid2 = page.set_cscan_grid

    def _thread_spy_set_grid(payload):
        callback_threads.append(QThread.currentThread())
        return orig_set_grid2(payload)

    page.set_cscan_grid = _thread_spy_set_grid
    page.set_tracks(tracks + tracks_b)
    with patch.object(sc_mod, 'build_cscan_grid', side_effect=_slow_build):
        page.set_cscan_matrices(matrices, meta)
        assert page._cscan_last_payload is None, 'set_cscan_matrices did not clear stale payload immediately!'
        time.sleep(0.02)
    # Immediately switch to line set B (fast)
    page.set_cscan_matrices(matrices_b, meta_b)
    assert page._cscan_last_payload is None
    ok = _pump_until(
        lambda: page._cscan_pool.activeThreadCount() == 0 and page._cscan_last_payload is not None,
        timeout_s=10.0,
    )
    assert ok, 'Line set B did not finish'
    assert set(page._cscan_env_cache.keys()).issubset(set(matrices_b.keys())), \
        f'Stale line set A envelopes polluted B cache: {set(page._cscan_env_cache.keys())}'
    assert callback_threads and all(t == app.thread() for t in callback_threads), \
        'set_cscan_grid was not executed on GUI main thread!'
    page.set_cscan_grid = orig_set_grid2

    # 4c. clear_cscan_grid() -> immediate set_cscan_matrices() reverse alternation
    page.clear_cscan_grid()
    page.set_cscan_matrices(matrices_b, meta_b)
    assert _pump_until(lambda: page._cscan_last_payload is not None, timeout_s=10.0)

    # 4d. Immediate slider label & pending-vs-displayed slice correspondence while async is running
    with patch.object(sc_mod, 'build_cscan_grid', side_effect=_slow_build):
        page._cscan_slider.setValue(67)
        assert '67%' in page._cscan_value_label.text(), \
            f'Expected immediate slider label update, got {page._cscan_value_label.text()!r}'
        assert abs(page._cscan_pending_slice_frac - 0.67) <= 1e-6, \
            f'Expected pending slice 0.67, got {page._cscan_pending_slice_frac!r}'
        assert _pump_until(lambda: page._cscan_pool.activeThreadCount() == 0, timeout_s=10.0)
    assert page._cscan_pending_slice_frac is None
    assert page._cscan_last_payload is not None and abs(page._cscan_last_payload['slice_frac'] - 0.67) <= 1e-6

    print('[PASS 4] Audit Edge Cases: SimpleNamespace stub, A->B switch isolation, clear->set, main-thread affinity, label sync')

    # =========================================================================
    # 5. Shutdown, Repeated Idempotency & closeEvent Cleanup Under In-Flight Load
    # =========================================================================
    with patch.object(sc_mod, 'build_cscan_grid', side_effect=_slow_build):
        page._cscan_slider.setValue(60)
        t_shut = time.perf_counter()
        page.shutdown()
        shutdown_ms = (time.perf_counter() - t_shut) * 1000.0
    # Repeated shutdown must be strictly idempotent
    page.shutdown()
    page.shutdown()
    page.close()
    page.deleteLater()
    for _ in range(30):
        QCoreApplication.processEvents()
        time.sleep(0.01)

    assert page._closed is True
    assert page._cscan_async_shutdown is True
    assert page._3d_view._terrain_shutdown is True
    assert page._cscan_pool.activeThreadCount() == 0
    assert page._dem_pool.activeThreadCount() == 0

    # Verify closeEvent triggers shutdown automatically without explicit page.shutdown()
    page2 = SpatialPage()
    page2.set_tracks(tracks_b)
    page2.set_cscan_matrices(matrices_b, meta_b)
    page2.close()
    QCoreApplication.processEvents()
    assert page2._closed is True and page2._cscan_async_shutdown is True
    page2.deleteLater()
    QCoreApplication.processEvents()

    assert not unhandled_errors, f'Unhandled thread errors during shutdown: {unhandled_errors}'

    print(f'[PASS 5] Shutdown & Cleanup: completed in {shutdown_ms:.2f} ms, idempotent x3, closeEvent auto-shutdown, activeThreads=0, errors=0')
    print('ALL_SPATIAL_ASYNC_TESTS_PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
