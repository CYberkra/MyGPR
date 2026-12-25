"""Agent Copilot drawer empty, ready, card rendering and stale-input states."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")  # 后端 CI（无 Qt）自动跳过

from PyQt6.QtTest import QSignalSpy

from ui.desktop_backend_dtos import (
    UiAgentArtifactOption,
    UiAgentDataSummary,
    UiAgentLineOption,
    UiAgentPlan,
    UiAgentPlanStep,
    UiAgentProjectOption,
)
from ui.pages.agent_page import AgentPage


def _status(connected=True):
    return SimpleNamespace(
        executable="kimi", configuration_error="", oauth_configured=connected)


def _project():
    return UiAgentProjectOption(
        "p1", "项目一", (UiAgentLineOption(
            "l1", "测线一", (UiAgentArtifactOption("a1", "去背景成果"),)),))


def test_agent_page_empty_state_does_not_start_requests(qapp, monkeypatch):
    monkeypatch.setattr("ui.pages.agent_page.kimi_code_subscription_status", lambda: _status())
    page = AgentPage()
    page.set_projects([])
    assert page._project_combo.text() == "未打开项目"
    assert page._line_combo.text() == "暂无测线"
    assert page.selection() == ("", "", "")
    requested = QSignalSpy(page.analysis_requested)
    assert not page._analyze_button.isEnabled()
    page._request_analysis()
    assert len(requested) == 0
    page.close()


def test_agent_page_displays_validated_plan_and_marks_old_input(qapp, monkeypatch):
    monkeypatch.setattr("ui.pages.agent_page.kimi_code_subscription_status", lambda: _status())
    page = AgentPage()
    page.set_projects([_project()])
    assert page.selection() == ("p1", "l1", "")
    assert page._project_combo.text() != "未打开项目"
    assert page._line_combo.text() != "暂无测线"
    page._requirement.setPlainText("抑制漂移")
    assert page._analyze_button.isEnabled()
    values = {
        "sample_count": 100, "trace_count": 20, "analyzed_samples": 100,
        "analyzed_traces": 20, "time_sampling_ns": 0.1, "trace_interval_m": 0.2,
        "nan_ratio": 0.0, "inf_ratio": 0.0, "zero_trace_ratio": 0.0,
        "low_energy_trace_ratio": 0.0, "late_early_energy_ratio": 0.5,
        "adjacent_trace_similarity": 0.8, "background_strength_ratio": 0.4,
        "local_warnings": ["重复警告"],
    }
    plan = UiAgentPlan(
        "p1", "l1", "", "version", "digest", "先校正漂移。",
        (UiAgentPlanStep("dewow", {"window": 31}, "低频基线需要校正。"),),
        ("重复警告", "尚未验证处理效果。"), UiAgentDataSummary(values), "fake")
    assert page._metrics_box.isHidden() and page._steps_box.isHidden()
    page.set_plan(plan)
    assert not page._metrics_box.isHidden() and not page._steps_box.isHidden()
    assert not page._warnings.isHidden()
    assert len(page._step_cards) == 1
    assert page._step_cards[0].method_id == "dewow"
    assert page._warnings.toPlainText().count("重复警告") == 1
    assert "尚未执行" in page._state.text()
    page.resize(360, 720)
    page.show()
    qapp.processEvents()
    page.apply_theme(True)
    page.apply_theme(False)
    page._input_combo.setCurrentIndex(1)
    assert "旧方案" in page._state.text()
    assert not page._apply_all_btn.isEnabled()
    assert not page._step_cards[0]._apply_button.isEnabled()
    step_spy = QSignalSpy(page.apply_step_requested)
    all_spy = QSignalSpy(page.apply_all_requested)
    page._emit_apply_step("dewow", {"window": 31})
    page._emit_apply_all()
    assert len(step_spy) == len(all_spy) == 0
    page._input_combo.setCurrentIndex(0)
    assert page.applicable_plan() is None
    page.close()


def test_agent_drawer_close_and_cancel_signals(qapp, monkeypatch):
    monkeypatch.setattr("ui.pages.agent_page.kimi_code_subscription_status", lambda: _status())
    page = AgentPage()
    page.set_close_button_visible(True)
    closed = QSignalSpy(page.close_requested)
    cancelled = QSignalSpy(page.cancel_requested)
    page._close_button.click()
    assert len(closed) == 1
    page.set_busy(True)
    assert page._cancel_button.isVisibleTo(page)
    page._cancel_button.click()
    assert len(cancelled) == 1
    page.close()


def test_agent_page_emits_apply_step_and_apply_all_signals(qapp, monkeypatch):
    monkeypatch.setattr("ui.pages.agent_page.kimi_code_subscription_status", lambda: _status())
    page = AgentPage()
    page.set_projects([_project()])
    values = {
        "sample_count": 100, "trace_count": 20, "analyzed_samples": 100,
        "analyzed_traces": 20, "time_sampling_ns": 0.1, "trace_interval_m": 0.2,
        "nan_ratio": 0.0, "inf_ratio": 0.0, "zero_trace_ratio": 0.0,
        "low_energy_trace_ratio": 0.0, "late_early_energy_ratio": 0.5,
        "adjacent_trace_similarity": 0.8, "background_strength_ratio": 0.4,
        "local_warnings": [],
    }
    plan = UiAgentPlan(
        "p1", "l1", "", "version", "digest", "先去漂移再滤波。",
        (
            UiAgentPlanStep("dewow", {"window": 31}, "校正低频漂移。"),
            UiAgentPlanStep("bandpass", {"low_mhz": 80, "high_mhz": 600}, "压制带外噪声。"),
        ),
        (), UiAgentDataSummary(values), "fake")
    page.set_plan(plan)
    assert not page._apply_all_btn.isHidden()

    step_spy = QSignalSpy(page.apply_step_requested)
    all_spy = QSignalSpy(page.apply_all_requested)
    page._step_cards[0]._apply_button.click()
    assert len(step_spy) == 1
    assert step_spy[0] == ["l1", "dewow", {"window": 31}]
    assert page._step_cards[0]._apply_button.text() == "加入"

    page._apply_all_btn.click()
    assert len(all_spy) == 1
    assert all_spy[0] == [
        "l1",
        [("dewow", {"window": 31}), ("bandpass", {"low_mhz": 80, "high_mhz": 600})],
    ]
    assert page._apply_all_btn.text() == "全部加入处理链"

    page.apply_step_requested.connect(lambda *_: page.confirm_apply())
    page.apply_all_requested.connect(lambda *_: page.confirm_apply())
    page._step_cards[0]._apply_button.click()
    assert page._step_cards[0]._apply_button.text() == "✓ 已加入"
    page._apply_all_btn.click()
    assert page._apply_all_btn.text() == "✓ 已全部加入"

    page.set_busy(True)
    page.set_busy(False)
    assert page._step_cards[0]._apply_button.text() == "加入"
    assert page._apply_all_btn.text() == "全部加入处理链"
    assert page.applicable_plan() is None
    assert not page._apply_all_btn.isEnabled()
    page.close()


@pytest.mark.parametrize("project,line,artifact,editable,steps,accepted", [
    ("p1", "l1", "a1", True, [("dewow", {"window": 31})], True),
    ("p2", "l1", "a1", True, [("dewow", {})], False),
    ("p1", "l2", "a1", True, [("dewow", {})], False),
    ("p1", "l1", "", True, [("dewow", {})], False),
    ("p1", "l1", "a1", False, [("dewow", {})], False),
    ("p1", "l1", "a1", True, [("dewow", {}), ("unknown", {})], False),
])
def test_agent_steps_append_only_to_matching_editable_draft(project, line, artifact, editable, steps, accepted):
    from ui.pages.processing_steps import ProcessingSteps

    added = []
    checkpoints = []
    draft = SimpleNamespace(
        _project_id="p1", _line_id="l1", _input_artifact_id=lambda: "a1",
        _can_edit_chain=lambda: editable, _methods_by_id={"dewow": {}},
        _push_undo_snapshot=lambda: checkpoints.append(True),
        _add_method_to_pipeline=lambda method, params, *, record_undo: added.append((method, params, record_undo)),
    )
    assert ProcessingSteps.append_agent_steps(draft, project, line, artifact, steps) is accepted
    assert added == ([(method, params, False) for method, params in steps] if accepted else [])
    assert checkpoints == ([True] if accepted else [])
