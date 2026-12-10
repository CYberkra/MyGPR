"""Asynchronous, generation-guarded commands for the Agent workspace."""
from __future__ import annotations

import threading

from PyQt6.QtCore import QObject, pyqtSignal

from ui.controllers.backend_controller import friendly_error_message, run_command
from ui.desktop_backend_facade import agent_project_options, generate_agent_plan


class AgentController(QObject):
    contexts_ready = pyqtSignal(list)
    context_failed = pyqtSignal(str)
    busy_changed = pyqtSignal(bool)
    progress_changed = pyqtSignal(str)
    plan_ready = pyqtSignal(object)
    plan_failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    log_message = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._backend_controller = None
        self._request_generation = 0
        self._context_generation = 0
        self._cancel_event: threading.Event | None = None
        self._busy = False
        self._shutdown = False

    def set_backend(self, backend_controller) -> None:
        self._backend_controller = backend_controller

    def _backend(self):
        return getattr(self._backend_controller, "backend", None)

    def _set_busy(self, busy: bool) -> None:
        busy = bool(busy)
        if busy != self._busy:
            self._busy = busy
            self.busy_changed.emit(busy)

    def _is_current(self, generation: int, cancel_event: threading.Event) -> bool:
        return (not self._shutdown and generation == self._request_generation
                and not cancel_event.is_set())

    def refresh_context(self) -> None:
        if self._shutdown:
            return
        self._context_generation += 1
        generation = self._context_generation
        run_command(
            _AgentContextCommand(self, generation),
            name="mygpr-agent-context",
        )

    def analyze(
        self,
        project_id: str,
        line_id: str,
        artifact_id: str,
        requirement: str,
    ) -> None:
        if self._shutdown or self._busy:
            return
        if self._backend() is None:
            self.plan_failed.emit("后端尚未就绪，请稍后再试")
            return
        self._request_generation += 1
        generation = self._request_generation
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        self._set_busy(True)
        run_command(
            _AgentPlanCommand(
                self, generation, project_id, line_id, artifact_id,
                requirement, cancel_event,
            ),
            name="mygpr-agent-plan",
        )

    def cancel(self) -> None:
        if not self._busy:
            return
        self._request_generation += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._cancel_event = None
        self._set_busy(False)
        self.cancelled.emit()

    def shutdown(self) -> None:
        self._shutdown = True
        self._context_generation += 1
        self.cancel()


class _AgentContextCommand:
    __slots__ = ("_controller", "_generation")

    def __init__(self, controller: AgentController, generation: int) -> None:
        self._controller = controller
        self._generation = generation

    def execute(self) -> None:
        controller = self._controller
        backend = controller._backend()
        if backend is None:
            if controller._context_generation == self._generation and not controller._shutdown:
                controller.context_failed.emit("后端尚未就绪")
            return
        try:
            contexts = list(agent_project_options(backend))
        except Exception as exc:  # noqa: BLE001 - worker failures return through Qt
            if controller._context_generation == self._generation and not controller._shutdown:
                controller.context_failed.emit(friendly_error_message(exc))
        else:
            if controller._context_generation == self._generation and not controller._shutdown:
                controller.contexts_ready.emit(contexts)


class _AgentPlanCommand:
    __slots__ = (
        "_controller", "_generation", "_project_id", "_line_id",
        "_artifact_id", "_requirement", "_cancel_event",
    )

    def __init__(
        self,
        controller: AgentController,
        generation: int,
        project_id: str,
        line_id: str,
        artifact_id: str,
        requirement: str,
        cancel_event: threading.Event,
    ) -> None:
        self._controller = controller
        self._generation = generation
        self._project_id = str(project_id)
        self._line_id = str(line_id)
        self._artifact_id = str(artifact_id)
        self._requirement = str(requirement)
        self._cancel_event = cancel_event

    def _progress(self, message: str) -> None:
        if self._controller._is_current(self._generation, self._cancel_event):
            self._controller.progress_changed.emit(message)

    def execute(self) -> None:
        controller = self._controller
        backend = controller._backend()
        if backend is None:
            if controller._is_current(self._generation, self._cancel_event):
                controller._set_busy(False)
                controller.plan_failed.emit("后端尚未就绪，请稍后再试")
            return
        try:
            plan = generate_agent_plan(
                backend,
                self._project_id,
                self._line_id,
                self._artifact_id,
                self._requirement,
                cancel_event=self._cancel_event,
                progress_callback=self._progress,
            )
        except Exception as exc:  # noqa: BLE001 - worker failures return through Qt
            if controller._is_current(self._generation, self._cancel_event):
                controller._set_busy(False)
                controller.plan_failed.emit(friendly_error_message(exc))
        else:
            if controller._is_current(self._generation, self._cancel_event):
                controller._set_busy(False)
                controller.plan_ready.emit(plan)


__all__ = ["AgentController"]
