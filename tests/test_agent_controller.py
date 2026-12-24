"""Qt delivery guards for Agent cancellation and late worker replies."""
from __future__ import annotations

from types import SimpleNamespace
import threading
import time

import pytest

pytest.importorskip("PyQt6")  # 后端 CI（无 Qt）自动跳过

from PyQt6.QtTest import QSignalSpy

from ui.controllers.agent_controller import AgentController


def test_refresh_context_delivers_open_project_options(qapp, monkeypatch):
    contexts = [SimpleNamespace(project_id="p1", name="项目一", lines=())]
    monkeypatch.setattr(
        "ui.controllers.agent_controller.agent_project_options", lambda _backend: contexts)
    controller = AgentController()
    controller.set_backend(SimpleNamespace(backend=object()))
    ready = QSignalSpy(controller.contexts_ready)
    failed = QSignalSpy(controller.context_failed)
    controller.refresh_context()
    # Pump Qt events while allowing the Python worker to run; also accept a
    # result that arrived before the first event-loop iteration.
    deadline = time.monotonic() + 2
    while not ready and not failed and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.001)
    assert len(ready) == 1, f"context refresh failed or timed out: {list(failed)}"
    assert ready[0][0] == contexts
    assert len(failed) == 0
    controller.shutdown()


def test_cancelled_agent_request_cannot_deliver_late_plan(qapp, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_plan(*_args, **kwargs):
        started.set()
        release.wait(2)
        finished.set()
        return SimpleNamespace(project_id="old-project")

    monkeypatch.setattr("ui.controllers.agent_controller.generate_agent_plan", slow_plan)
    controller = AgentController()
    controller.set_backend(SimpleNamespace(backend=object()))
    ready = QSignalSpy(controller.plan_ready)
    failed = QSignalSpy(controller.plan_failed)
    cancelled = QSignalSpy(controller.cancelled)
    controller.analyze("old-project", "old-line", "", "抑制背景")
    assert started.wait(2)
    controller.cancel()
    release.set()
    assert finished.wait(2)
    qapp.processEvents()
    assert len(cancelled) == 1
    assert len(ready) == 0
    assert len(failed) == 0
    controller.shutdown()
