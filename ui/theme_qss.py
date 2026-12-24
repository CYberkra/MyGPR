# -*- coding: utf-8 -*-
"""Declarative role-based QSS theme compiler (single source from design_tokens).

New and refactored widgets attach ``setProperty('uiRole', ...)`` or ``objectName``
instead of scattering inline ``setStyleSheet(f'...')`` blocks across UI files.
"""
from __future__ import annotations

from ui import constants
from ui.design_tokens import radius, rgba, tokens


def build_role_qss(dark: bool) -> str:
    """Compile global declarative QSS rules for the Graphite & Honey-Apricot theme."""
    t = tokens(dark)
    r_sm = radius('sm')
    r_md = radius('md')
    r_lg = radius('lg')
    mono = ', '.join(f'"{f}"' if ' ' in f else f for f in constants.FONT_MONO_STACK)
    accent_soft = rgba('primary', 0.14 if dark else 0.10, dark)
    accent_line = rgba('primary', 0.45, dark)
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
    color: {t['primary']};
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

/* ---------- IDE Left Activity Bar ---------- */
QWidget#ideActivityBar {{
    background: {t['bg_surface']};
    border-right: 1px solid {t['border_default']};
}}
QToolButton[uiRole="activity-btn"] {{
    background: transparent;
    border: 1px solid transparent;
    border-left: 2px solid transparent;
    border-radius: {r_md}px;
    color: {t['text_muted']};
}}
QToolButton[uiRole="activity-btn"]:hover {{
    background: {t['bg_subtle']};
    color: {t['text_primary']};
}}
QToolButton[uiRole="activity-btn"]:checked {{
    background: {accent_soft};
    border-left: 2px solid {t['primary']};
    border-color: {accent_line};
    color: {t['primary']};
}}
"""


__all__ = ['build_role_qss']
