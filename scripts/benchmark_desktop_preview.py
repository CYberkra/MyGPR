"""Measure lossless Qt project previews with two synthetic HDF5 lines.

Run from repository root with GUI dependencies (also psutil on Windows),
in a fresh process per trial. Peak RSS includes startup but excludes project
creation. Latency ends at a synchronous grab, timer gaps include deferred work.
    python -m scripts.benchmark_desktop_preview --rows 2048 --columns 8192
"""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np


def prepare(root, shape):
    from mygpr.interfaces.backend import MyGPRBackend

    backend = MyGPRBackend.create_default(max_workers=1)
    checks = {}
    try:
        project = backend.projects.create_project(root / 'project', name='Synthetic')
        rng = np.random.default_rng(342)
        for line in ('L01', 'L02'):
            matrix = rng.standard_normal(shape, dtype=np.float32)
            checks[line] = {
                'sha256': hashlib.sha256(matrix).hexdigest(),
                'levels': np.percentile(matrix.astype(np.float64), [2., 98.]).tolist(),
            }
            backend.projects.save_line_dataset(project.project_id, line, matrix, length_m=120)
        (root / 'checks.json').write_text(json.dumps(checks))
    finally:
        backend.shutdown()


def peak_mib():
    if sys.platform == 'win32':
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
    import resource
    divisor = 2**20 if sys.platform == 'darwin' else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 1)


def measure(root, shape):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtTest import QTest
    from app_qt import QApplication, MyGPRMainWindow, apply_theme, constants, ui_font

    checks = json.loads((root / 'checks.json').read_text())
    app = QApplication([])
    app.setApplicationName('MyGPR')
    app.setStyle('Fusion')
    app.setFont(ui_font(constants.FONT_SIZE_BODY))
    apply_theme(constants.THEME_LIGHT)
    window = MyGPRMainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    window.show()
    window.ensure_pages_ready()
    processing = window.pages['processingInterface']
    project = window.pages['projectInterface']
    controller = window.project_controller
    ready, errors, ticks = [], [], []
    controller.dataset_preview_ready.connect(lambda b: ready.append(b.title))
    controller.open_failed.connect(errors.append)
    controller.preview_failed.connect(errors.append)
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(perf_counter()))

    def wait_for(predicate):
        deadline = perf_counter() + 90
        while not predicate():
            if errors or perf_counter() > deadline:
                raise RuntimeError((errors, ready))
            QTest.qWait(5)

    try:
        wait_for(lambda: window._backend_ready)
        QTest.qWait(500)
        for i, line in enumerate(('L01', 'L02', 'L01')):
            ready.clear()
            timer.start(10)
            ticks[:] = [perf_counter()]
            if i == 0:
                controller.open_project(str(root / 'project'))
            else:
                project.line_selected.emit(line)
            wait_for(lambda: ready)
            if i == 0:
                window.switchTo(processing)
            wait_for(lambda: processing._workspace.primary_view().isVisible())
            view = processing._workspace.primary_view()
            if view.grab().isNull():
                raise RuntimeError('Processing preview is not visible')
            elapsed = perf_counter() - ticks[0]
            QTest.qWait(150)  # Include deferred viewport-level updates in timer gaps.
            timer.stop()
            ticks.append(perf_counter())
            if view._matrix.shape != shape or hashlib.sha256(view._matrix).hexdigest() != checks[line]['sha256']:
                raise ValueError(f'Unexpected data for {line}')
            np.testing.assert_allclose(view._image_item.levels, checks[line]['levels'],
                                       rtol=1e-14, atol=1e-14)
            print(json.dumps(dict(
                line=line, shape=shape, ms=round(elapsed * 1000, 1),
                max_gap_ms=round(max(np.diff(ticks)) * 1000, 1),
                peak_mib=peak_mib(),
                levels=view._image_item.levels.tolist())), flush=True)
    finally:
        window.close()
        QTest.qWait(50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=1024)
    parser.add_argument('--columns', type=int, default=8192)
    args = parser.parse_args()
    shape = (args.rows, args.columns)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ.update(QT_QPA_PLATFORM='offscreen', LOCALAPPDATA=tmp,
                          MYGPR_RUNTIME_ROOT=tmp, MYGPR_LOG_DIR=str(root / 'logs'),
                          MYGPR_SETTINGS_FILE=str(root / 'settings.json'))
        # Keep fixture construction out of the GUI process high-water mark.
        process = multiprocessing.get_context('spawn').Process(target=prepare, args=(root, shape))
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f'Project preparation exited with {process.exitcode}')
        measure(root, shape)


if __name__ == '__main__':
    main()
