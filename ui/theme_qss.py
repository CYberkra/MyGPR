# -*- coding: utf-8 -*-
"""Declarative role-based QSS theme compiler (single source from design_tokens).

New and refactored widgets attach ``setProperty('uiRole', ...)`` or ``objectName``
instead of scattering inline ``setStyleSheet(f'...')`` blocks across UI files.
"""
from __future__ import annotations

from ui import constants
from ui.design_tokens import radius, rgba, tokens
from ui.theme_helpers import mono_font_families_qss


def build_role_qss(dark: bool) -> str:
    """Compile global declarative QSS rules for the Graphite & Honey-Apricot theme."""
    t = tokens(dark)
    r_sm = radius('sm')
    r_md = radius('md')
    r_lg = radius('lg')
    mono = mono_font_families_qss()
    accent_soft = rgba('primary', 0.14 if dark else 0.10, dark)
    warn_soft = rgba('warning', 0.12 if dark else 0.08, dark)
    warn_line = rgba('warning', 0.35, dark)
    return f"""
/* ---------- Shared Surface Roles ---------- */
QFrame[uiRole="card"], QWidget[uiRole="card"] {{
    background: {t['surface_card']};
    border: 1px solid {t['border_default']};
    border-radius: {r_lg}px;
}}
QFrame[uiRole="subtle-box"] {{
    background: {t['bg_subtle']};
    border: 1px solid {t['border_default']};
    border-radius: {r_md}px;
}}
QLabel[uiRole="mono-value"] {{
    font-family: {mono};
    font-size: {constants.FONT_SIZE_SECONDARY}pt;
    color: {t['text_primary']};
    background: transparent;
}}
QLabel[uiRole="mono-pill"] {{
    font-family: {mono};
    font-size: {constants.FONT_SIZE_SECONDARY}pt;
    color: {t['text_accent']};
    background: {accent_soft};
    border-radius: {r_sm}px;
    padding: 3px 6px;
}}
QLabel[uiRole="warning-callout"], QPlainTextEdit[uiRole="warning-callout"] {{
    background: {warn_soft};
    border: 1px solid {warn_line};
    border-radius: {r_md}px;
    color: {t['text_primary']};
}}
"""


__all__ = ['build_role_qss']
