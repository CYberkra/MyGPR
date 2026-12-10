"""Kimi Code subscription bridge prototype using the official local CLI.

This adapter sends text only, pins the Kimi Code managed model, disables all
agent tools, runs from an empty temporary workspace, and removes sessions
created in that workspace through the official ACP session API.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import TextIO

from mygpr.infrastructure.agents.kimi_code_subscription import (
    build_kimi_code_environment,
    ensure_kimi_code_home,
    find_kimi_code_cli,
    inspect_kimi_code_subscription,
)


KIMI_CODE_MODEL = "kimi-code/kimi-for-coding"
_MAX_PROMPT_CHARS = 16_384
_MAX_RESPONSE_CHARS = 65_536
_AGENT_FILE = """---
name: mygpr-subscription-bridge
description: Text-only response profile for the MyGPR local bridge.
tools: []
subagents: []
---
Return a concise text response. Do not inspect or access local files.
"""
class KimiCodeCliError(RuntimeError):
    """The local Kimi Code CLI could not complete a safe text-only request."""


class KimiCodeCancelled(KimiCodeCliError):
    """The caller cancelled a Kimi request."""


class KimiCodeSessionCleanupError(KimiCodeCliError):
    """A Kimi session may remain in the local CLI history."""

    def __init__(self) -> None:
        super().__init__(
            "Kimi 本地会话可能仍保留；请在 Kimi Code CLI 会话记录中检查后再继续使用 Agent。"
        )


class _KimiProcessNotStarted(KimiCodeCliError):
    """The CLI never started, so it could not have created a session."""


@dataclass(frozen=True, slots=True)
class KimiCodeResponse:
    text: str
    session_id: str | None
    model: str = KIMI_CODE_MODEL


def _normalize_path(value: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(value)))


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, Mapping) and item.get("type") == "text"
        )
    return ""


def _is_tool_event(event: Mapping[str, object]) -> bool:
    if event.get("role") == "tool":
        return True
    if event.get("tool_calls") or event.get("tool_call") or event.get("tool_result"):
        return True
    event_type = str(event.get("type", "")).casefold()
    return "tool_call" in event_type or "tool_result" in event_type


def _read_lines(stream: TextIO, destination: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            destination.put(line)
    finally:
        destination.put(None)


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            taskkill = shutil.which("taskkill")
            if taskkill:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.run(
                    [taskkill, "/PID", str(process.pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=flags,
                )
            if process.poll() is None:
                process.kill()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        if process.poll() is None:
            process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
        process.wait(timeout=5)


class _AcpClient:
    """Small newline-delimited JSON-RPC client for Kimi's documented ACP API."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
        timeout_seconds: float,
    ) -> None:
        kwargs: dict[str, object] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": dict(environment),
        }
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            kwargs["start_new_session"] = True
        try:
            self._process = subprocess.Popen([*command, "acp"], **kwargs)
        except OSError as exc:
            raise KimiCodeCliError("无法启动 Kimi ACP，会话清理未能完成") from exc
        self._timeout_seconds = max(0.1, float(timeout_seconds))
        self._next_id = 1
        self._lines: queue.Queue[str | None] = queue.Queue()
        assert self._process.stdout is not None
        self._reader = threading.Thread(
            target=_read_lines,
            args=(self._process.stdout, self._lines),
            daemon=True,
            name="mygpr-kimi-acp-reader",
        )
        self._reader.start()

    def request(self, method: str, params: Mapping[str, object]) -> Mapping[str, object]:
        request_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params)})
        deadline = time.monotonic() + self._timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise KimiCodeCliError(f"Kimi ACP 请求超时：{method}")
            try:
                line = self._lines.get(timeout=min(0.25, remaining))
            except queue.Empty:
                if self._process.poll() is not None:
                    raise KimiCodeCliError(f"Kimi ACP 提前退出：{method}")
                continue
            if line is None:
                raise KimiCodeCliError(f"Kimi ACP 通道提前关闭：{method}")
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KimiCodeCliError("Kimi ACP 返回了无效 JSON-RPC 消息") from exc
            if not isinstance(message, Mapping) or message.get("id") != request_id:
                continue
            error = message.get("error")
            if error:
                code = error.get("code") if isinstance(error, Mapping) else "unknown"
                raise KimiCodeCliError(f"Kimi ACP 请求失败：{method} ({code})")
            result = message.get("result")
            if not isinstance(result, Mapping):
                raise KimiCodeCliError(f"Kimi ACP 响应格式无效：{method}")
            return result

    def notify(self, method: str, params: Mapping[str, object] | None = None) -> None:
        message: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params:
            message["params"] = dict(params)
        self._send(message)

    def _send(self, message: Mapping[str, object]) -> None:
        if self._process.poll() is not None or self._process.stdin is None:
            raise KimiCodeCliError("Kimi ACP 已退出")
        try:
            self._process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
        except OSError as exc:
            raise KimiCodeCliError("无法向 Kimi ACP 发送请求") from exc

    def close(self) -> None:
        process = self._process
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError as exc:
                raise KimiCodeCliError("无法关闭 Kimi ACP 输入通道") from exc
        try:
            return_code = process.wait(timeout=10)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_tree(process)
            raise KimiCodeCliError("Kimi ACP 未能在关闭输入后退出") from exc
        self._reader.join(timeout=2)
        if return_code != 0:
            raise KimiCodeCliError(f"Kimi ACP 退出码异常：{return_code}")


class KimiCodeCliBridge:
    """Invoke the user's Kimi Code subscription via the official CLI.

    This synchronous prototype is intended to run on a worker thread. It does
    not pass MyGPR project paths or data, and it never accepts a model or
    provider override from the caller. The CLI still runs with the user's OS
    permissions and may run user-level hooks/plugins from its own config.
    """

    def __init__(
        self,
        executable: str | Sequence[str] | None = None,
        *,
        home: str | os.PathLike[str] | None = None,
        timeout_seconds: float = 120.0,
        cleanup_timeout_seconds: float = 10.0,
    ) -> None:
        self._home = Path(home) if home is not None else None
        if executable is None:
            self._command: tuple[str, ...] | None = None
        elif isinstance(executable, str):
            self._command = (executable,)
        else:
            self._command = tuple(str(part) for part in executable)
            if not self._command:
                raise ValueError("executable must not be empty")
        self._timeout_seconds = max(0.1, float(timeout_seconds))
        self._cleanup_timeout_seconds = max(0.1, float(cleanup_timeout_seconds))

    def run(
        self,
        prompt: str,
        *,
        cancel_event: threading.Event | None = None,
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> KimiCodeResponse:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if "\0" in prompt:
            raise ValueError("prompt must not contain NUL characters")
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError(f"prompt must not exceed {_MAX_PROMPT_CHARS} characters")
        if cancel_event is not None and cancel_event.is_set():
            raise KimiCodeCancelled("Kimi 请求在启动前已取消")
        command = self._resolve_command()
        profile = ensure_kimi_code_home(self._home)
        status = inspect_kimi_code_subscription(profile)
        if status.configuration_error:
            raise KimiCodeCliError(
                "MyGPR 的 Kimi 配置无效或不是官方订阅路由；请在设置中重新登录。"
            )
        if not status.oauth_configured:
            raise KimiCodeCliError("Kimi Code 订阅尚未登录，请先在设置中完成官方登录。")
        if KIMI_CODE_MODEL not in status.models:
            raise KimiCodeCliError(
                "当前订阅配置未提供 MyGPR 固定模型；请重新登录以刷新模型配置。"
            )
        environment = build_kimi_code_environment(home=profile)
        environment["KIMI_CODE_BACKGROUND_KEEP_ALIVE_ON_EXIT"] = "0"
        environment["KIMI_CODE_BACKGROUND_PRINT_BACKGROUND_MODE"] = "exit"
        with tempfile.TemporaryDirectory(prefix="mygpr-kimi-bridge-") as temp_name:
            workspace = Path(temp_name).resolve()
            agent_file = workspace / "agent.md"
            skills_dir = workspace / "skills"
            skills_dir.mkdir()
            agent_file.write_text(_AGENT_FILE, encoding="utf-8")
            primary_error: BaseException | None = None
            response_parts: list[str] = []
            session_id: str | None = None
            try:
                session_id, response_parts = self._invoke(
                    command,
                    environment,
                    workspace,
                    agent_file,
                    skills_dir,
                    prompt,
                    cancel_event,
                    on_text_chunk,
                )
            except BaseException as exc:
                primary_error = exc
            if not isinstance(primary_error, _KimiProcessNotStarted):
                try:
                    self._delete_sessions_for_workspace(command, environment, workspace)
                except BaseException as exc:
                    raise KimiCodeSessionCleanupError() from exc
            if primary_error is not None:
                raise primary_error
            return KimiCodeResponse("".join(response_parts), session_id)

    def _resolve_command(self) -> tuple[str, ...]:
        if self._command is not None:
            first = self._command[0]
            if Path(first).is_file() or shutil.which(first):
                return self._command
            raise KimiCodeCliError("未找到 Kimi Code CLI，请先安装并完成官方订阅登录。")
        executable = find_kimi_code_cli()
        if not executable:
            raise KimiCodeCliError("未找到 Kimi Code CLI，请先安装并完成官方订阅登录。")
        return (executable,)

    def _start_cli_process(
        self,
        command: Sequence[str],
        environment: Mapping[str, str],
        workspace: Path,
        agent_file: Path,
        skills_dir: Path,
        prompt: str,
    ) -> tuple[subprocess.Popen[str], queue.Queue[str | None], threading.Thread]:
        argv = [
            *command,
            "--output-format", "stream-json",
            "--model", KIMI_CODE_MODEL,
            "--agent-file", str(agent_file),
            "--skills-dir", str(skills_dir),
            # Kimi Code CLI 2.9.1 accepts print-mode prompts only as argv.
            # Keep this bridge text-only and cap prompt size; revisit if a
            # supported stdin/file prompt interface becomes available.
            "-p", prompt,
        ]
        kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "cwd": str(workspace),
            "env": dict(environment),
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(argv, **kwargs)
        except OSError as exc:
            raise _KimiProcessNotStarted("无法启动 Kimi Code CLI") from exc
        assert process.stdout is not None
        lines: queue.Queue[str | None] = queue.Queue()
        reader = threading.Thread(
            target=_read_lines,
            args=(process.stdout, lines),
            daemon=True,
            name="mygpr-kimi-cli-reader",
        )
        reader.start()
        return process, lines, reader

    def _invoke(
        self,
        command: Sequence[str],
        environment: Mapping[str, str],
        workspace: Path,
        agent_file: Path,
        skills_dir: Path,
        prompt: str,
        cancel_event: threading.Event | None,
        on_text_chunk: Callable[[str], None] | None,
    ) -> tuple[str | None, list[str]]:
        process, lines, reader = self._start_cli_process(
            command, environment, workspace, agent_file, skills_dir, prompt)
        try:
            deadline = time.monotonic() + self._timeout_seconds
            session_id: str | None = None
            response_parts: list[str] = []
            response_chars = 0
            stdout_closed = False
            while not stdout_closed:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_tree(process)
                    raise KimiCodeCancelled("Kimi 请求已取消")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_process_tree(process)
                    raise KimiCodeCliError("Kimi 请求超时")
                try:
                    line = lines.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    if process.poll() is not None and reader.is_alive() is False:
                        stdout_closed = True
                    continue
                if line is None:
                    stdout_closed = True
                    continue
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise KimiCodeCliError("Kimi CLI 返回了无效的 stream-json 事件") from exc
                if not isinstance(event, Mapping):
                    raise KimiCodeCliError("Kimi CLI 返回了无效的 stream-json 事件")
                if _is_tool_event(event):
                    raise KimiCodeCliError("Kimi CLI 尝试调用工具；本次请求已按无工具策略中止")
                if event.get("type") == "session.resume_hint":
                    value = event.get("session_id")
                    session_id = str(value) if value else session_id
                    continue
                if str(event.get("type", "")).casefold() in {"error", "session.error"}:
                    raise KimiCodeCliError("Kimi CLI 返回请求错误")
                if event.get("role") == "assistant":
                    chunk = _extract_text(event.get("content"))
                    if chunk:
                        if response_chars + len(chunk) > _MAX_RESPONSE_CHARS:
                            raise KimiCodeCliError("Kimi CLI 回复超过桥接器的本地长度上限")
                        response_parts.append(chunk)
                        response_chars += len(chunk)
                        if on_text_chunk is not None:
                            on_text_chunk(chunk)
            try:
                return_code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                _terminate_process_tree(process)
                raise KimiCodeCliError("Kimi CLI 在输出结束后未按时退出") from exc
            reader.join(timeout=2)
            if return_code != 0:
                raise KimiCodeCliError(f"Kimi CLI 退出码异常：{return_code}；请检查官方登录与订阅用量。")
            if not "".join(response_parts).strip():
                raise KimiCodeCliError("Kimi CLI 未返回文本回复")
            return session_id, response_parts
        except BaseException:
            if process.poll() is None:
                _terminate_process_tree(process)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
            reader.join(timeout=2)

    def _delete_sessions_for_workspace(
        self,
        command: Sequence[str],
        environment: Mapping[str, str],
        workspace: Path,
    ) -> None:
        client = _AcpClient(
            command,
            environment=environment,
            timeout_seconds=self._cleanup_timeout_seconds,
        )
        primary_error: BaseException | None = None
        try:
            initialized = client.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientInfo": {"name": "MyGPR", "version": "agent-bridge-prototype"},
                    "clientCapabilities": {},
                },
            )
            capabilities = initialized.get("agentCapabilities", {})
            session_capabilities = (
                capabilities.get("sessionCapabilities", {})
                if isinstance(capabilities, Mapping)
                else {}
            )
            if not isinstance(session_capabilities, Mapping):
                session_capabilities = {}
            if "list" not in session_capabilities or "delete" not in session_capabilities:
                raise KimiCodeCliError("当前 Kimi ACP 未声明会话列举和删除能力")
            client.notify("notifications/initialized")
            session_ids = self._list_session_ids(client, workspace)
            for session_id in session_ids:
                client.request("session/delete", {"sessionId": session_id})
            remaining = self._list_session_ids(client, workspace)
            if remaining:
                raise KimiCodeCliError("Kimi ACP 删除后仍发现本次工作目录的会话")
        except BaseException as exc:
            primary_error = exc
        try:
            client.close()
        except BaseException as exc:
            if primary_error is None:
                primary_error = exc
        if primary_error is not None:
            raise primary_error

    @staticmethod
    def _list_session_ids(client: _AcpClient, workspace: Path) -> list[str]:
        expected_cwd = _normalize_path(workspace)
        cursor: str | None = None
        seen_cursors: set[str] = set()
        found: list[str] = []
        while True:
            params: dict[str, object] = {"cwd": str(workspace)}
            if cursor:
                if cursor in seen_cursors:
                    raise KimiCodeCliError("Kimi ACP session/list 返回重复分页游标")
                seen_cursors.add(cursor)
                params["cursor"] = cursor
            result = client.request("session/list", params)
            sessions = result.get("sessions")
            if not isinstance(sessions, list):
                raise KimiCodeCliError("Kimi ACP session/list 响应缺少 sessions")
            for item in sessions:
                if not isinstance(item, Mapping):
                    raise KimiCodeCliError("Kimi ACP session/list 含无效会话记录")
                session_cwd = item.get("cwd")
                session_id = item.get("sessionId")
                if not session_cwd or not session_id:
                    raise KimiCodeCliError("Kimi ACP 会话记录缺少 cwd 或 sessionId")
                if _normalize_path(str(session_cwd)) != expected_cwd:
                    raise KimiCodeCliError("Kimi ACP 忽略工作目录过滤；为避免误删，停止清理")
                found.append(str(session_id))
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                return found
            if not isinstance(next_cursor, str):
                raise KimiCodeCliError("Kimi ACP session/list 返回无效分页游标")
            cursor = next_cursor


__all__ = [
    "KIMI_CODE_MODEL",
    "KimiCodeCancelled",
    "KimiCodeCliBridge",
    "KimiCodeCliError",
    "KimiCodeResponse",
    "KimiCodeSessionCleanupError",
]
