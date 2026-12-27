# -*- coding: utf-8 -*-
"""设计令牌层（Design Tokens）——视觉数值的唯一事实来源。

三层结构（design-ui-designer 方法论，折算到 Qt）：

1. **原始值层**：色阶（蜜杏 / 石墨中性 / 语义色），无语义，不直接引用；
2. **语义层**：``tokens(dark)`` 返回语义键 → 色值，组件只引用这一层；
3. **组件层**：``palette(dark)`` 给具体控件族的调色板（图表 / 覆盖层 /
   原生表格 / 页签条），由语义层派生。

Qt 没有 CSS 变量，令牌以 **Python 常量 + 查表函数** 落地：组件在
``apply_theme`` 或构建 QSS 时经 :func:`color` / :func:`rgba` 取值，禁止
在 widget 里写死十六进制或 rgba 字面量。

**深色模式只覆盖语义层**——换主题若需要重写组件，说明令牌层设计错了。

迁移说明：本模块由 ``ui.theme_helpers.control_palette`` 上移而来，是它的
唯一实现（theme_helpers 侧改为转发，保持旧 API 不变）。
"""
from __future__ import annotations

from typing import Any

from ui import constants

# ============================================================ 1. 原始值层
# 品牌/强调色阶（石墨 + 蜜杏：与 mygpr_logo.png 无人机滑坡剖面图标统一）
_APRICOT = {
    50: '#fdf4ed', 100: '#fae5d5', 300: '#f5b88a', 400: '#f09a5e',
    500: '#d97236', 600: '#b8561e', 700: '#9c4616', 900: '#4a2410',
}

# ============================================================ 2. 语义层
# 键名统一 snake_case；深浅两套**键集必须一致**（新增键要两侧同时加，
# 有测试守着，见 tests/test_design_tokens.py）。

_LIGHT: dict[str, str] = {
    # 背景（暖纸石分层，用明度差而非纯靠 1px 边框切碎）
    'bg_surface': '#f7f6f3',
    'surface_card': '#ffffff',
    'bg_subtle': '#efeeea',
    'bg_muted': '#e6e4dd',
    'plot_background': '#fcfcfb',
    'plot_foreground': '#4a515c',
    # 文字（对比度实测见 tests/test_design_tokens.py）
    'text_primary': '#1f2328',
    'text_secondary': '#495059',
    'text_muted': '#636973',
    'text_inverse': '#ffffff',
    # Small labels need more contrast than a solid button on tinted tracks.
    'text_accent': _APRICOT[700],
    # 强调（primary 与 constants.ACCENT_SOLID 同值，WCAG AA 4.79:1）
    'primary': constants.ACCENT[0],
    'primary_hover': _APRICOT[700],
    'primary_active': _APRICOT[900],
    'primary_subtle': _APRICOT[50],
    'primary_border': constants.ACCENT[0],
    # 描边
    'border_default': '#e1ddd5',
    'border_strong': '#6c727c',
    'border_focus': _APRICOT[600],
}

_DARK: dict[str, str] = {
    # 背景（统一石墨色温，告别冷青灰与暖炭灰混杂）
    'bg_surface': '#1b1e22',
    'surface_card': '#2d2e32',
    'bg_subtle': '#24272c',
    'bg_muted': '#34383e',
    'plot_background': '#111316',
    'plot_foreground': '#adb6c2',
    'text_primary': '#eceef2',
    'text_secondary': '#c2c9d3',
    'text_muted': '#a4acb8',
    'text_inverse': '#141618',
    'text_accent': _APRICOT[300],
    # 暗底取更高明度的蜜杏色（对 #1b1e22 对比度 7.56:1）
    'primary': constants.ACCENT[1],
    'primary_hover': _APRICOT[300],
    'primary_active': _APRICOT[100],
    'primary_subtle': _APRICOT[900],
    'primary_border': _APRICOT[400],
    'border_default': '#393d43',
    'border_strong': '#7f8997',
    'border_focus': _APRICOT[400],
}

# 语义状态色由 constants.STATUS_COLORS 派生（保持单源，不重复定义）
_STATUS_KEYS = ('success', 'warning', 'error', 'info')

# ============================================================ 非颜色令牌
RADIUS = {'none': 0, 'sm': 4, 'md': 6, 'lg': 8, 'xl': 12, 'pill': 9999}
DURATION = {'fast': 150, 'normal': 300, 'slow': 500}      # ms


def tokens(dark: bool) -> dict[str, str]:
    """语义令牌表（深浅同键集），含由 STATUS_COLORS 派生的状态色。"""
    base = dict(_DARK if dark else _LIGHT)
    for key in _STATUS_KEYS:
        light, dark_value = constants.STATUS_COLORS[key]
        base[key] = dark_value if dark else light
    base['secondary'] = constants.STATUS_COLORS['secondary'][1 if dark else 0]
    base['disabled'] = constants.STATUS_COLORS['disabled'][1 if dark else 0]
    return base


def _current_dark() -> bool:
    """当前是否深色主题（延迟导入，避免与 theme_helpers 模块级循环）。"""
    from ui.theme_helpers import isDarkTheme
    return bool(isDarkTheme())


def color(name: str, dark: bool | None = None) -> str:
    """取语义色值；``dark=None`` 时跟随当前主题。"""
    return tokens(_current_dark() if dark is None else dark)[name]


def rgba(name: str, alpha: float, dark: bool | None = None) -> str:
    """语义色的半透明形式（``rgba(r, g, b, a)``，Qt 的 alpha 为 0–255）。

    组件写 QSS 需要淡底/淡描边时用本函数，勿手抄 ``rgba(59,130,246,0.06)``
    这类字面量——那正是"改强调色要改六处"的根因。
    """
    return _rgba_hex(color(name, dark), alpha)


def _rgba_hex(hex_color: str, alpha: float) -> str:
    """``#rrggbb`` + 0–1 透明度 → ``rgba(r, g, b, a)``。"""
    value = hex_color.lstrip('#')
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f'rgba({r}, {g}, {b}, {round(alpha * 255)})'


def radius(name: str = 'md') -> int:
    """圆角（px）。"""
    return RADIUS[name]


def duration(name: str = 'normal') -> int:
    """动效时长（ms）：fast 150 / normal 300 / slow 500。"""
    return DURATION[name]


def focus_border(dark: bool | None = None) -> str:
    """键盘焦点环的描边（2px border_focus，WCAG 2.4.7 / 非文本 ≥3:1）。

    组件用 QSS ``#id:focus{border:2px solid <本值>}`` 挂载——Qt 的
    ``outline`` 支持有限，直接用 border 更稳（见 chain_strip._chip_qss）。
    """
    return color('border_focus', dark)


# ============================================================ 3. 组件层
def palette(dark: bool) -> dict[str, Any]:
    """控件族调色板（图表 / 覆盖层 / 原生表格 / 页签条），由语义层派生。

    原 ``ui.theme_helpers.control_palette`` 的实现上移至此；键名保持不变，
    旧调用方零改动。
    """
    t = tokens(dark)
    if dark:
        return {
            'plot_bg': t['plot_background'], 'plot_fg': t['plot_foreground'],
            'surface': t['bg_surface'], 'border': t['border_default'],
            'hover': t['bg_muted'], 'button_bg': t['bg_subtle'],
            'button_text': t['text_primary'],
            'panel_bg': _rgba_hex(t['surface_card'], 0.86),
            'panel_border': _rgba_hex(t['text_primary'], 0.14),
            'text': t['text_primary'],
            'table_base': t['bg_surface'], 'table_text': t['text_primary'],
            'table_border': t['border_default'], 'table_header_bg': t['bg_subtle'],
            'table_grid': t['border_default'], 'selection': constants.ACCENT_SOLID,
            'nav_line': _rgba_hex(t['text_primary'], 0.08),
            'nav_track': _rgba_hex(t['text_primary'], 0.05),
        }
    return {
        'plot_bg': t['plot_background'], 'plot_fg': t['plot_foreground'],
        'surface': t['bg_surface'], 'border': t['border_default'],
        'hover': t['bg_muted'], 'button_bg': t['surface_card'],
        'button_text': t['text_primary'],
        'panel_bg': _rgba_hex(t['surface_card'], 0.90),
        'panel_border': _rgba_hex(t['text_primary'], 0.14),
        'text': t['text_primary'],
        'table_base': t['bg_surface'], 'table_text': t['text_primary'],
        'table_border': t['border_default'], 'table_header_bg': t['bg_subtle'],
        'table_grid': t['bg_muted'], 'selection': constants.ACCENT_SOLID,
        'nav_line': _rgba_hex(t['text_primary'], 0.07),
        'nav_track': _rgba_hex(t['text_primary'], 0.04),
    }


__all__ = ['tokens', 'color', 'rgba', 'radius', 'duration',
           'focus_border', 'palette', 'RADIUS', 'DURATION']
