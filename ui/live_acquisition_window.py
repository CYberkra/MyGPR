"""Project-free display and processing of one live acquisition session."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QListWidget, QListWidgetItem, QMainWindow, QScrollArea,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)
from qfluentwidgets import BodyLabel, CaptionLabel, ComboBox, PrimaryPushButton, PushButton

from ui.controllers.backend_controller import BackendController, friendly_error_message, run_command
from ui.desktop_backend_facade import (
    live_capture_reader, live_raw_preview, method_catalog, pipeline_from_dicts,
    submit_live_processing,
)
from ui.widgets.bscan_view import BScanView
from ui.widgets.param_form import ParamForm


class _ReadSignals(QObject):
    finished = pyqtSignal(object, object, str)


class _ReadLiveCapture:
    def __init__(self, reader, previous, signals):
        self.reader = reader
        self.previous = previous
        self.signals = signals

    def execute(self):
        try:
            snapshot = self.reader.read()
            preview = (live_raw_preview(snapshot)
                       if snapshot is not self.previous and snapshot.matrix.size else None)
            self.signals.finished.emit(snapshot, preview, "")
        except FileNotFoundError as exc:
            if self.previous is not None and not self.reader.is_available:
                cached = replace(self.previous, state="finished", message="实时会话已关闭，保留已接收数据")
                self.signals.finished.emit(cached, None, "")
            else:
                self.signals.finished.emit(None, None, friendly_error_message(exc))
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self.signals.finished.emit(None, None, friendly_error_message(exc))


class _LiveSteps(QWidget):
    applied = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._methods = method_catalog()
        self._steps = {}
        self._serial = 0
        self._time_step_ns = 0.0
        self._method = ComboBox(self)
        for entry in self._methods:
            self._method.addItem(entry.display_name, userData=entry.method_id)
        add = PushButton("添加", self)
        add.clicked.connect(self._add)
        selector = QHBoxLayout()
        selector.addWidget(self._method, 1)
        selector.addWidget(add)

        self._list = QListWidget(self)
        self._list.setAccessibleName("实时处理步骤")
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.currentItemChanged.connect(self._select)
        remove = PushButton("移除所选步骤", self)
        remove.clicked.connect(self._remove)
        self._form = ParamForm(self)
        self._form.sig_changed.connect(self._store)
        editor = QScrollArea(self)
        editor.setWidgetResizable(True)
        editor.setFrameShape(QScrollArea.Shape.NoFrame)
        editor.setWidget(self._form)
        self._apply = PrimaryPushButton("应用处理", self)
        self._apply.clicked.connect(self._emit_steps)
        self._apply.setEnabled(False)

        layout = QVBoxLayout(self)
        layout.addWidget(BodyLabel("处理步骤", self))
        layout.addLayout(selector)
        layout.addWidget(self._list, 1)
        layout.addWidget(remove)
        layout.addWidget(editor, 2)
        layout.addWidget(self._apply)

    def set_ready(self, ready):
        self._apply.setEnabled(ready)

    def set_time_step(self, time_step_ns):
        if time_step_ns == self._time_step_ns:
            return
        self._time_step_ns = time_step_ns
        self._select(self._list.currentItem(), None)

    def _add(self):
        index = self._method.currentIndex()
        if not 0 <= index < len(self._methods):
            return
        entry = self._methods[index]
        self._serial += 1
        self._steps[self._serial] = (entry, {})
        item = QListWidgetItem(entry.display_name)
        item.setData(Qt.ItemDataRole.UserRole, self._serial)
        self._list.addItem(item)
        self._list.setCurrentItem(item)

    def _select(self, current, _previous):
        if current is None:
            self._form.set_schema(())
            return
        entry, values = self._steps[current.data(Qt.ItemDataRole.UserRole)]
        self._form.blockSignals(True)
        try:
            self._form.set_schema(entry.parameter_schema)
            self._form.set_values(self._parameters(entry, values))
        finally:
            self._form.blockSignals(False)

    def _parameters(self, entry, values):
        params = {item["name"]: item["default"] for item in entry.parameter_schema if "default" in item}
        if entry.method_id == "time_to_depth" and self._time_step_ns > 0:
            params["dt"] = self._time_step_ns
        params.update(values)
        return params

    def _store(self):
        item = self._list.currentItem()
        if item is not None:
            key = item.data(Qt.ItemDataRole.UserRole)
            self._steps[key] = (self._steps[key][0], self._form.values())

    def _remove(self):
        row = self._list.currentRow()
        if row >= 0:
            item = self._list.takeItem(row)
            self._steps.pop(item.data(Qt.ItemDataRole.UserRole))

    def _emit_steps(self):
        self._store()
        choices = [self._steps[self._list.item(row).data(Qt.ItemDataRole.UserRole)]
                   for row in range(self._list.count())]
        self.applied.emit(pipeline_from_dicts([
            {"method_id": entry.method_id, "params": self._parameters(entry, values), "label": entry.display_name}
            for entry, values in choices
        ], name="实时处理"))


class LiveAcquisitionWindow(QMainWindow):
    """Refresh raw and processed B-scans independently while acquisition continues."""

    def __init__(self, session: Path):
        super().__init__()
        self.setWindowTitle("MyGPR · 实时处理")
        self.resize(1200, 760)
        self._reader = live_capture_reader(session)
        self._reading = False
        self._closing = False
        self._snapshot = None
        self._pipeline = None
        self._generation = 0
        self._job = None
        self._last_requested = None
        self._last_submit = 0.0
        self._result_drawn = False
        self._signals = _ReadSignals()
        self._signals.finished.connect(self._on_read_finished)

        self._status = BodyLabel("等待本轮采集数据…", self)
        self._processing_status = CaptionLabel("", self)
        self._raw = BScanView(self)
        self._result = BScanView(self)
        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._raw, "原始 B-scan")
        self._tabs.addTab(self._result, "处理结果")
        self._tabs.setTabEnabled(1, False)
        self._steps = _LiveSteps(self)
        self._steps.applied.connect(self._apply_pipeline)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        split.addWidget(self._tabs)
        split.addWidget(self._steps)
        split.setSizes([850, 300])
        split.setStretchFactor(0, 1)
        body = QWidget(self)
        layout = QVBoxLayout(body)
        layout.addWidget(self._status)
        layout.addWidget(split, 1)
        layout.addWidget(self._processing_status)
        self.setCentralWidget(body)

        self._backend = BackendController(self)
        self._backend.backend_ready.connect(self._on_backend_ready)
        self._backend.backend_failed.connect(self._processing_status.setText)
        self._backend.start(max_workers=1)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(180)
        self._tick()

    def _tick(self):
        if not self._reading and not self._closing:
            snap = self._snapshot
            if snap is None or snap.state == "recording":
                self._reading = True
                run_command(_ReadLiveCapture(self._reader, snap, self._signals), name="mygpr-live-read")
        self._maybe_process()

    def _on_read_finished(self, snapshot, preview, error):
        self._reading = False
        if self._closing:
            return
        if error:
            self._status.setText(f"实时连接异常 · {error}")
            return
        self._snapshot = snapshot
        label = {"recording": "采集中", "finished": "采集结束", "failed": "实时流已中止"}[snapshot.state]
        suffix = (f" · 当前显示第 {snapshot.first_trace}–{snapshot.total_traces} 道"
                  if snapshot.total_traces else " · 等待第一道")
        if snapshot.message:
            suffix += f" · {snapshot.message}"
        source = "模拟采集 · " if snapshot.simulation else ""
        self._status.setText(f"{source}{label} · 已接收 {snapshot.total_traces} 道{suffix}")
        if preview is not None:
            self._raw.set_bundle(preview)
        self._set_ready()
        self._maybe_process()

    def _on_backend_ready(self):
        self._backend.job_bridge.job_completed.connect(self._on_job_finished)
        self._set_ready()
        self._maybe_process()

    def _set_ready(self):
        if self._snapshot is not None:
            self._steps.set_time_step(self._snapshot.header["time_step_s"] * 1e9)
        self._steps.set_ready(bool(self._backend.is_ready and self._snapshot is not None
                                   and self._snapshot.total_traces))

    def _apply_pipeline(self, pipeline):
        self._generation += 1
        self._last_requested = None
        self._pipeline = pipeline if pipeline.steps else None
        self._result_drawn = False
        self._tabs.setCurrentIndex(0)
        self._tabs.setTabEnabled(1, False)
        if self._job is not None:
            self._backend.job_bridge.cancel(self._job[0])
        self._processing_status.setText("等待处理结果…" if self._pipeline else "")
        self._maybe_process()

    def _maybe_process(self):
        snapshot = self._snapshot
        if (self._closing or self._job is not None or not self._backend.is_ready
                or self._pipeline is None or snapshot is None or not snapshot.total_traces):
            return
        key = (self._generation, snapshot.total_traces)
        if self._last_requested == key or time.monotonic() - self._last_submit < 0.32:
            return
        self._last_requested = key
        self._last_submit = time.monotonic()
        try:
            job_id = submit_live_processing(self._backend.backend, snapshot, self._pipeline)
        except (RuntimeError, ValueError) as exc:
            self._processing_status.setText(friendly_error_message(exc))
            return
        self._job = (job_id, self._generation, snapshot.first_trace, snapshot.total_traces)
        self._processing_status.setText(f"正在处理第 {snapshot.first_trace}–{snapshot.total_traces} 道…")
        self._backend.job_bridge.watch(job_id, "实时处理")

    def _on_job_finished(self, job_id, ok, message, preview):
        if self._closing or self._job is None or self._job[0] != job_id:
            return
        _, generation, first, last = self._job
        self._job = None
        if generation == self._generation:
            if ok and preview is not None:
                self._result.set_bundle(preview)
                self._tabs.setTabEnabled(1, True)
                if not self._result_drawn:
                    self._tabs.setCurrentIndex(1)
                    self._result_drawn = True
                self._processing_status.setText(f"已处理第 {first}–{last} 道")
            else:
                self._processing_status.setText(message or "实时处理失败")
        self._maybe_process()

    def closeEvent(self, event):
        if self._closing:
            super().closeEvent(event)
            return
        self._closing = True
        self._timer.stop()
        if self._job is not None:
            self._backend.job_bridge.cancel(self._job[0])
        # A pending reader only retains the signal object and in-memory data.
        # Do not let it invoke a window being torn down.
        self._signals.finished.disconnect(self._on_read_finished)
        self._backend.shutdown()
        super().closeEvent(event)
