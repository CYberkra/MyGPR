# -*- coding: utf-8 -*-
"""UI Round 1-3 regression tests (static QSS contracts + Qt behavioral checks)."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _agent_status():
    return SimpleNamespace(executable="kimi", configuration_error="", oauth_configured=True)


def _agent_project():
    from ui.desktop_backend_dtos import (
        UiAgentArtifactOption,
        UiAgentLineOption,
        UiAgentProjectOption,
    )
    return UiAgentProjectOption(
        "p1", "项目一", (UiAgentLineOption(
            "l1", "测线一", (UiAgentArtifactOption("a1", "去背景成果"),)),))


def _agent_plan(method_id: str = "dewow"):
    from ui.desktop_backend_dtos import UiAgentDataSummary, UiAgentPlan, UiAgentPlanStep
    values = {
        "sample_count": 100, "trace_count": 20, "analyzed_samples": 100,
        "analyzed_traces": 20, "time_sampling_ns": 0.1, "trace_interval_m": 0.2,
        "nan_ratio": 0.0, "inf_ratio": 0.0, "zero_trace_ratio": 0.0,
        "low_energy_trace_ratio": 0.0, "late_early_energy_ratio": 0.5,
        "adjacent_trace_similarity": 0.8, "background_strength_ratio": 0.4,
        "local_warnings": [],
    }
    return UiAgentPlan(
        "p1", "l1", "", "version", "digest", "示例方案。",
        (UiAgentPlanStep(method_id, {"window": 31}, "校正低频漂移。"),),
        (), UiAgentDataSummary(values), "fake")


@pytest.mark.ui
@pytest.mark.static_contract
def test_no_raw_font_mono_stack_tuple_in_qss_sources() -> None:
    """Prevent interpolating constants.FONT_MONO_STACK tuple directly into CSS font-family."""
    for rel_path in ('ui/main_window.py', 'ui/theme_qss.py'):
        source = (_REPO_ROOT / rel_path).read_text(encoding='utf-8')
        assert 'font-family: {constants.FONT_MONO_STACK}' not in source, (
            f'{rel_path} must use mono_font_families_qss() instead of raw tuple interpolation'
        )


@pytest.mark.ui
@pytest.mark.static_contract
def test_new_project_dialog_uses_pt_font_size_token() -> None:
    """Ensure main_window new-project dialog no longer hardcodes font-size: 12px."""
    source = (_REPO_ROOT / 'ui/main_window.py').read_text(encoding='utf-8')
    assert "'font-size: 12px;'" not in source


@pytest.mark.ui
@pytest.mark.static_contract
def test_main_window_stops_agent_drawer_anim_on_close() -> None:
    """Verify closeEvent stops any running Agent drawer animation before teardown."""
    source = (_REPO_ROOT / 'ui/main_window.py').read_text(encoding='utf-8')
    close_idx = source.index('def closeEvent(')
    close_body = source[close_idx:]
    assert '_agent_drawer_anim' in close_body
    assert 'drawer_anim.stop()' in close_body


@pytest.mark.ui
@pytest.mark.gui
def test_theme_qss_reuses_mono_font_families_helper(qapp) -> None:
    """Ensure theme_qss emits quoted monospace families matching theme_helpers."""
    pytest.importorskip('qfluentwidgets')
    from ui.theme_helpers import mono_font_families_qss
    from ui.theme_qss import build_role_qss

    expected = f'font-family: {mono_font_families_qss()};'
    for dark in (False, True):
        qss = build_role_qss(dark)
        assert expected in qss
        assert "font-family: ('" not in qss


@pytest.mark.ui
@pytest.mark.gui
def test_chain_strip_pill_anim_is_owned_by_strip(qapp) -> None:
    """Verify ChainStrip's sliding pill QPropertyAnimation is parented to prevent leaks."""
    pytest.importorskip('qfluentwidgets')
    from ui.widgets.chain_strip import ChainStrip

    strip = ChainStrip()
    try:
        assert strip._pill_anim.parent() is strip
    finally:
        strip.close()


@pytest.mark.ui
@pytest.mark.gui
def test_agent_page_resets_apply_all_and_stops_timers_on_plan_change(qapp, monkeypatch) -> None:
    """Verify transient apply feedback and card timers reset cleanly on new plan or clear."""
    pytest.importorskip('qfluentwidgets')
    from ui.pages.agent_page import AgentPage

    monkeypatch.setattr('ui.pages.agent_page.kimi_code_subscription_status', _agent_status)
    page = AgentPage()
    try:
        page.set_projects([_agent_project()])
        page.apply_all_requested.connect(lambda *_: page.confirm_apply())
        page.apply_step_requested.connect(lambda *_: page.confirm_apply())
        page.set_plan(_agent_plan('dewow'))

        page._apply_all_btn.click()
        assert page._apply_all_btn.text() == '✓ 已全部加入'
        assert page._apply_all_reset_timer.isActive()

        card = page._step_cards[0]
        card._apply_button.click()
        assert card._apply_reset_timer.isActive()

        page.set_plan(_agent_plan('bandpass'))
        assert page._apply_all_btn.text() == '全部加入处理链'
        assert not page._apply_all_reset_timer.isActive()
        assert not card._apply_reset_timer.isActive()

        page._apply_all_btn.click()
        assert page._apply_all_reset_timer.isActive()
        page._clear_result('已清空')
        assert page._apply_all_btn.text() == '全部加入处理链'
        assert not page._apply_all_reset_timer.isActive()
    finally:
        page.close()


@pytest.mark.ui
@pytest.mark.gui
def test_param_form_fallback_logs_warning_on_editor_error(qapp, monkeypatch, caplog) -> None:
    """Verify ParamForm degrades gracefully and logs a warning when row build fails."""
    pytest.importorskip('qfluentwidgets')
    from ui.widgets.param_form import ParamForm

    form = ParamForm()

    def _boom(_item):
        raise ValueError('bad schema')

    monkeypatch.setattr(form, '_build_editor_row', _boom)
    with caplog.at_level(logging.WARNING, logger='ui.widgets.param_form'):
        form.set_schema([{'name': 'broken', 'label': '异常项', 'type': 'float', 'default': 1.0}])

    assert 'broken' not in form._editors
    assert any('broken' in rec.getMessage() and 'bad schema' in rec.getMessage()
               for rec in caplog.records)


@pytest.mark.ui
@pytest.mark.gui
def test_project_path_preview_updates_without_creating_file(qapp, tmp_path) -> None:
    pytest.importorskip('qfluentwidgets')
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QDialog, QFormLayout
    from qfluentwidgets import LineEdit
    from ui.main_window import MyGPRMainWindow

    dialog = QDialog()
    form = QFormLayout(dialog)
    root_edit = LineEdit(dialog)
    name_edit = LineEdit(dialog)
    error = MyGPRMainWindow._new_project_error_label(dialog)
    MyGPRMainWindow._add_project_path_preview(dialog, form, root_edit, name_edit, error)
    label = form.itemAt(0, QFormLayout.ItemRole.FieldRole).widget()
    assert label.textFormat() == Qt.TextFormat.PlainText
    root_edit.setText(str(tmp_path))
    name_edit.setText('example')
    assert str(tmp_path / 'example') in label.text()
    assert not (tmp_path / 'example').exists()
    (tmp_path / 'existing').mkdir()
    name_edit.setText('existing')
    assert '目标路径已存在' in label.text()
    dialog.close()
