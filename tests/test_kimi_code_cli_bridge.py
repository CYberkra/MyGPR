import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

import pytest

from mygpr.infrastructure.agents.kimi_code_cli import (
    KIMI_CODE_MODEL,
    KimiCodeCancelled,
    KimiCodeCliBridge,
    KimiCodeCliError,
    KimiCodeSessionCleanupError,
)


FAKE_KIMI = r'''
import json
import os
from pathlib import Path
import sys
import time

home = Path(os.environ["KIMI_CODE_HOME"])
home.mkdir(parents=True, exist_ok=True)
state_path = home / "fake-sessions.json"
observed_path = home / "fake-observed.json"

def read_state():
    return json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

def write_state(state):
    state_path.write_text(json.dumps(state), encoding="utf-8")

def emit(value):
    print(json.dumps(value), flush=True)

if sys.argv[1] == "acp":
    for line in sys.stdin:
        request = json.loads(line)
        method, request_id = request.get("method"), request.get("id")
        params = request.get("params") or {}
        result = {}
        error = None
        if method == "initialize":
            result = {"agentCapabilities": {"sessionCapabilities": {"list": {}, "delete": {}}}}
        elif method == "session/list":
            sessions = read_state()
            result = {"sessions": [
                {"sessionId": sid, "cwd": item["cwd"]}
                for sid, item in sessions.items()
                if item["cwd"] == params.get("cwd")
            ]}
        elif method == "session/delete":
            sessions = read_state()
            sid = params.get("sessionId")
            if sessions.get(sid, {}).get("refuse_delete"):
                error = {"code": -32000, "message": "deletion refused"}
            else:
                sessions.pop(sid, None)
                write_state(sessions)
        elif method == "notifications/initialized":
            continue
        else:
            error = {"code": -32601, "message": "unknown method"}
        if request_id is not None:
            response = {"jsonrpc": "2.0", "id": request_id}
            response["error" if error else "result"] = error if error else result
            emit(response)
    raise SystemExit(0)

if sys.argv[1] == "acp":
    raise SystemExit("ACP dispatch should have happened above")
if "-p" not in sys.argv:
    raise SystemExit(2)

args = sys.argv[1:]
agent_file = Path(args[args.index("--agent-file") + 1])
prompt = args[args.index("-p") + 1]
session_id = "fake-session-1"
sessions = read_state()
sessions[session_id] = {"cwd": os.getcwd(), "refuse_delete": prompt == "no-delete"}
write_state(sessions)
observed_path.write_text(json.dumps({
    "args": args,
    "agent": agent_file.read_text(encoding="utf-8"),
    "cwd": os.getcwd(),
    "home": os.environ["KIMI_CODE_HOME"],
    "blocked_env": sorted(key for key in os.environ if key.startswith("KIMI_MODEL_") or key in {
        "KIMI_API_KEY", "KIMI_BASE_URL", "KIMI_CODE_BASE_URL", "KIMI_CODE_OAUTH_HOST",
        "KIMI_OAUTH_HOST", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CUSTOM_API_SECRET",
    }),
}), encoding="utf-8")

if prompt == "hold":
    emit({"role": "assistant", "content": "partial"})
    emit({"type": "session.resume_hint", "session_id": session_id})
    (home / "fake-started").write_text("ready", encoding="utf-8")
    time.sleep(60)
elif prompt == "tool-call":
    emit({"type": "session.resume_hint", "session_id": session_id})
    emit({"role": "assistant", "tool_calls": [{"function": {"name": "Shell"}}]})
else:
    emit({"role": "assistant", "content": "KIMI_BRIDGE_OK"})
    emit({"type": "session.resume_hint", "session_id": session_id})
'''


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_kimi.py"
    script.write_text(FAKE_KIMI, encoding="utf-8")
    home = tmp_path / "kimi-home"
    home.mkdir()
    (home / "config.toml").write_text(f'''
[providers."managed:kimi-code"]
type = "kimi"
base_url = "https://api.kimi.com/coding/v1"
api_key = ""
oauth = {{ storage = "file", key = "oauth/kimi-code" }}

[models."{KIMI_CODE_MODEL}"]
provider = "managed:kimi-code"
model = "kimi-for-coding"
''', encoding="utf-8")
    (home / "credentials").mkdir()
    (home / "credentials" / "kimi-code.json").write_text("not read", encoding="utf-8")
    # A parent/global profile must never redirect a product request away from
    # the MyGPR profile used by the settings-page login.
    monkeypatch.setenv("KIMI_CODE_HOME", str(tmp_path / "unrelated-global-home"))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setenv("KIMI_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("KIMI_BASE_URL", "https://api-key-route.invalid")
    monkeypatch.setenv("KIMI_CODE_BASE_URL", "https://override.invalid")
    monkeypatch.setenv("KIMI_CODE_OAUTH_HOST", "https://override.invalid")
    monkeypatch.setenv("KIMI_MODEL_NAME", "api-key-model")
    monkeypatch.setenv("KIMI_MODEL_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("CUSTOM_API_SECRET", "must-not-be-forwarded")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-be-forwarded")
    return KimiCodeCliBridge(
        executable=(sys.executable, str(script)),
        home=home,
        timeout_seconds=10,
    )


def _fake_state(tmp_path):
    state = tmp_path / "kimi-home" / "fake-sessions.json"
    return json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}


def test_subscription_route_is_isolated_streamed_and_session_deleted(fake_cli, tmp_path):
    chunks = []

    result = fake_cli.run("hello", on_text_chunk=chunks.append)

    observed = json.loads((tmp_path / "kimi-home" / "fake-observed.json").read_text(encoding="utf-8"))
    assert result.text == "KIMI_BRIDGE_OK"
    assert result.session_id == "fake-session-1"
    assert result.model == KIMI_CODE_MODEL
    assert chunks == ["KIMI_BRIDGE_OK"]
    assert observed["cwd"] != str(tmp_path)
    assert Path(observed["home"]) == tmp_path / "kimi-home"
    assert observed["blocked_env"] == []
    assert "tools: []" in observed["agent"].splitlines()
    assert "subagents: []" in observed["agent"]
    assert observed["args"][observed["args"].index("--model") + 1] == KIMI_CODE_MODEL
    assert observed["args"][observed["args"].index("-p") + 1] == "hello"
    assert _fake_state(tmp_path) == {}


def test_cancelled_run_deletes_session_before_return(fake_cli, tmp_path):
    cancel = threading.Event()
    outcomes = queue.Queue()

    def run():
        try:
            outcomes.put(fake_cli.run("hold", cancel_event=cancel))
        except BaseException as exc:
            outcomes.put(exc)

    worker = threading.Thread(target=run)
    worker.start()
    started = tmp_path / "kimi-home" / "fake-started"
    deadline = time.monotonic() + 5
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert started.exists()
    cancel.set()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert isinstance(outcomes.get_nowait(), KimiCodeCancelled)
    assert _fake_state(tmp_path) == {}


def test_pre_cancelled_request_does_not_launch_provider(fake_cli, tmp_path):
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(KimiCodeCancelled, match="启动前"):
        fake_cli.run("hello", cancel_event=cancel)

    assert not (tmp_path / "kimi-home" / "fake-observed.json").exists()
    assert _fake_state(tmp_path) == {}


def test_any_tool_event_fails_closed_and_still_deletes_session(fake_cli, tmp_path):
    with pytest.raises(KimiCodeCliError, match="工具"):
        fake_cli.run("tool-call")

    assert _fake_state(tmp_path) == {}


def test_cleanup_failure_is_reported_without_claiming_success(fake_cli):
    with pytest.raises(KimiCodeSessionCleanupError, match="本地会话可能仍保留"):
        fake_cli.run("no-delete")



def test_signed_out_profile_fails_before_launching_the_cli(tmp_path):
    script = tmp_path / "fake_kimi.py"
    script.write_text(FAKE_KIMI, encoding="utf-8")
    home = tmp_path / "signed-out-home"
    bridge = KimiCodeCliBridge(executable=(sys.executable, str(script)), home=home)

    with pytest.raises(KimiCodeCliError, match="尚未登录"):
        bridge.run("hello")

    assert not (home / "fake-observed.json").exists()
