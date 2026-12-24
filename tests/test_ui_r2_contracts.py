# -*- coding: utf-8 -*-
"""UI Round 1 & 2 regression contracts (QSS font tokens, animation & timer lifetimes)."""
from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [pytest.mark.ui, pytest.mark.static_contract]

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_raw_font_mono_stack_tuple_in_qss_sources() -> None:
    """Prevent interpolating constants.FONT_MONO_STACK tuple directly into CSS font-family."""
    for rel_path in ('ui/main_window.py', 'ui/pages/interpretation_analysis.py', 'ui/theme_qss.py'):
        source = (_REPO_ROOT / rel_path).read_text(encoding='utf-8')
        assert 'font-family: {constants.FONT_MONO_STACK}' not in source, (
            f'{rel_path} must use mono_font_families_qss() instead of raw tuple interpolation'
        )


def test_theme_qss_reuses_mono_font_families_helper() -> None:
    """Ensure theme_qss delegates monospace font-family quoting to theme_helpers."""
    pytest.importorskip('PyQt6')
    pytest.importorskip('qfluentwidgets')
    from ui.theme_helpers import mono_font_families_qss
    from ui.theme_qss import build_role_qss

    expected = f'font-family: {mono_font_families_qss()};'
    for dark in (False, True):
        qss = build_role_qss(dark)
        assert expected in qss
        assert "font-family: ('" not in qss


def test_new_project_dialog_uses_pt_font_size_token() -> None:
    """Ensure main_window new-project dialog no longer hardcodes font-size: 12px."""
    source = (_REPO_ROOT / 'ui/main_window.py').read_text(encoding='utf-8')
    assert "'font-size: 12px;'" not in source


def test_chain_strip_pill_anim_is_parented_and_closed_safely() -> None:
    """Verify QPropertyAnimation for the sliding pill is owned by ChainStrip."""
    source = (_REPO_ROOT / 'ui/widgets/chain_strip.py').read_text(encoding='utf-8')
    assert "QPropertyAnimation(self._pill, b'geometry', self)" in source


def test_main_window_stops_agent_drawer_anim_on_close() -> None:
    """Verify closeEvent stops any running Agent drawer animation before teardown."""
    source = (_REPO_ROOT / 'ui/main_window.py').read_text(encoding='utf-8')
    close_idx = source.index('def closeEvent(')
    close_body = source[close_idx:]
    assert '_agent_drawer_anim' in close_body
    assert 'drawer_anim.stop()' in close_body


def test_agent_page_resets_apply_all_button_and_stops_card_timers() -> None:
    """Verify AgentPage resets transient apply feedback on new plan or clear."""
    source = (_REPO_ROOT / 'ui/pages/agent_page.py').read_text(encoding='utf-8')
    assert 'def _reset_apply_all_button(' in source
    assert source.count('self._reset_apply_all_button()') >= 2
    assert 'getattr(card, "_apply_reset_timer", None)' in source


def test_cscan_and_param_form_log_caught_exceptions() -> None:
    """Verify silent exception fallbacks emit warning logs."""
    for rel_path in ('ui/pages/spatial_cscan.py', 'ui/widgets/param_form.py'):
        source = (_REPO_ROOT / rel_path).read_text(encoding='utf-8')
        assert 'logger = logging.getLogger(__name__)' in source
        assert 'logger.warning(' in source
