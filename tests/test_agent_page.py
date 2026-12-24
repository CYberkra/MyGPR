"""Agent workspace empty, ready and stale-input presentation states."""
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
    assert page._metrics.isHidden() and page._steps.isHidden()
    page.set_plan(plan)
    assert not page._metrics.isHidden() and not page._steps.isHidden()
    assert not page._warnings.isHidden()
    page.resize(1100, 590)
    page.show()
    qapp.processEvents()
    assert page._metrics.verticalScrollBar().maximum() == 0
    assert page._result_scroll.verticalScrollBar().maximum() == 0
    page.resize(960, 415)
    qapp.processEvents()
    assert page._metrics.geometry().bottom() < page._plan_summary.y()
    assert page._plan_summary.geometry().bottom() < page._steps.y()
    assert page._steps.geometry().bottom() < page._warnings.y()
    assert page._result_scroll.verticalScrollBar().maximum() > 0
    assert page._steps.rowCount() == 1
    assert page._warnings.toPlainText().count("重复警告") == 1
    assert "尚未执行" in page._state.text()
    page._input_combo.setCurrentIndex(1)
    assert "旧方案" in page._state.text()
    page.close()
