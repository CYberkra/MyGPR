# -*- coding: utf-8 -*-
"""主题辅助与 qfluentwidgets 猴补丁（复刻 style_spec §2.9，模块导入即生效）。

- ``apply_theme()``：全局深浅主题切换 + pyqtgraph 同步换肤；
- ``log_panel_qss()``：日志面板三套配色 QSS（style_spec §1.2/§2.5 精确值）；
- ComboBoxMenu 猴补丁：修复下拉菜单「透明边框」——
  ``hBoxLayout.setContentsMargins(0,0,0,0)`` 去边距、
  ``view.setGraphicsEffect(None)`` 去阴影、
  给 ``#comboListWidget`` 加实色 1px 边框（深色 ``rgb(100,100,100)`` / 浅色 ``rgb(200,200,200)``）。
"""
import gc
from functools import wraps
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import (QApplication, QAbstractItemView, QSplitter, QSplitterHandle,
                             QStyleFactory, QTabBar, QTabWidget)
from qfluentwidgets import RoundMenu, Theme, isDarkTheme, setTheme
from qfluentwidgets.components.widgets.combo_box import ComboBoxMenu

from ui import constants
from ui.fluent_style_lifetime import patch_dynamic_style_lifetime

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QLabel   # 仅 make_badge 返回注解用

_combo_patch_applied = False
_light_palette = None
_dark_palette = None


def patch_round_menu_style_lifetime() -> None:
    """Keep Fluent's private Fusion base alive through native menu destruction.

    Fluent 1.11.2 creates a parentless style inside RoundMenu.__init__. SIP
    finalization can delete it before an action whose removal makes the live
    QMenu query sizeHint again (Qt 6.11). The later menu.style() is a QSS proxy;
    capture the factory-created base at the original constructor's setStyle.
    """
    original_init = RoundMenu.__init__
    if getattr(original_init, '_mygpr_owned_menu_style', False):
        return

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        missing = object()
        previous = self.__dict__.get('setStyle', missing)
        set_style = self.setStyle

        def set_private_style(style):
            set_style(style)
            app = QApplication.instance()
            if (style is not None and style.parent() is None and style.objectName().lower() == 'fusion'
                    and (app is None or style is not app.style())):
                style.setParent(self)

        self.setStyle = set_private_style
        try:
            original_init(self, *args, **kwargs)
        finally:
            if previous is missing:
                del self.setStyle
            else:
                self.setStyle = previous

    initialize._mygpr_owned_menu_style = True
    RoundMenu.__init__ = initialize


def _get_light_palette() -> QPalette:
    """浅色 palette：取 Fusion 标准 palette（与系统深浅模式无关，恒为浅色）。

    注意：``standardPalette()`` 的 resolveMask 为 0，Qt6 会把它视作
    "默认 palette"，在系统深色模式下自动替换成系统深色 palette。
    这里逐角色显式 ``setColor`` 填上 resolve 位，将其标记为应用自定义
    palette，防止被系统深色模式覆盖。
    """
    global _light_palette
    if _light_palette is None:
        style = QStyleFactory.create('fusion')
        p = QPalette(style.standardPalette())
        for role in (QPalette.ColorRole.Window, QPalette.ColorRole.WindowText,
                     QPalette.ColorRole.Base, QPalette.ColorRole.AlternateBase,
                     QPalette.ColorRole.Text, QPalette.ColorRole.Button,
                     QPalette.ColorRole.ButtonText, QPalette.ColorRole.ToolTipBase,
                     QPalette.ColorRole.ToolTipText,
                     QPalette.ColorRole.PlaceholderText,
                     QPalette.ColorRole.Highlight,
                     QPalette.ColorRole.HighlightedText, QPalette.ColorRole.Link):
            p.setColor(role, p.color(role))
        _light_palette = p
    return _light_palette


def _get_dark_palette() -> QPalette:
    """深色 palette：手工构造，保证系统浅色模式下深色主题依然正确。

    Qt6 在 Windows 深色系统模式下会自动给应用套深色 palette，导致浅色
    应用主题里原生控件（QTableWidget/QListWidget/QSpinBox 等）仍然深色；
    反之系统浅色模式 + 应用深色主题时原生控件又是浅色。显式 setPalette
    让原生控件始终跟随应用主题，与系统模式解耦。
    """
    global _dark_palette
    if _dark_palette is None:
        p = QPalette()
        from ui.design_tokens import tokens
        semantic = tokens(True)
        window = QColor(semantic['bg_subtle'])
        base = QColor(semantic['bg_surface'])
        text = QColor(semantic['text_primary'])
        disabled = QColor(127, 127, 127)
        highlight = QColor(constants.ACCENT_SOLID)
        p.setColor(QPalette.ColorRole.Window, window)
        p.setColor(QPalette.ColorRole.WindowText, text)
        p.setColor(QPalette.ColorRole.Base, base)
        p.setColor(QPalette.ColorRole.AlternateBase, window)
        p.setColor(QPalette.ColorRole.Text, text)
        p.setColor(QPalette.ColorRole.Button, window)
        p.setColor(QPalette.ColorRole.ButtonText, text)
        p.setColor(QPalette.ColorRole.ToolTipBase, base)
        p.setColor(QPalette.ColorRole.ToolTipText, text)
        p.setColor(QPalette.ColorRole.PlaceholderText, disabled)
        p.setColor(QPalette.ColorRole.Highlight, highlight)
        p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        p.setColor(QPalette.ColorRole.Link, highlight)
        p.setColor(QPalette.ColorGroup.Disabled,
                   QPalette.ColorRole.WindowText, disabled)
        p.setColor(QPalette.ColorGroup.Disabled,
                   QPalette.ColorRole.Text, disabled)
        p.setColor(QPalette.ColorGroup.Disabled,
                   QPalette.ColorRole.ButtonText, disabled)
        _dark_palette = p
    return _dark_palette


def patch_combo_box_menu() -> None:
    """ComboBoxMenu 透明边框修复（幂等，模块导入即调用一次）。"""
    global _combo_patch_applied
    if _combo_patch_applied:
        return
    _combo_patch_applied = True

    _original_init = ComboBoxMenu.__init__

    def _patched_init(self, parent=None):
        _original_init(self, parent)
        # 去边距（避免透明缝）
        self.hBoxLayout.setContentsMargins(0, 0, 0, 0)
        # 去阴影（阴影区域在无边距时会透出底色）
        self.view.setGraphicsEffect(None)
        # 实色 1px 边框（深色 rgb(100,100,100) / 浅色 rgb(200,200,200)）
        border = 'rgb(100,100,100)' if isDarkTheme() else 'rgb(200,200,200)'
        self.view.setStyleSheet(
            f'#comboListWidget {{ border: 1px solid {border}; }}')

    ComboBoxMenu.__init__ = _patched_init


def control_palette(dark: bool) -> dict:
    """主题感知控件调色板（按钮/工具条/覆盖层/表格底色单源）。

    收敛自 bscan_view 维护的第二套深浅调色板（surface/border/hover/
    button_bg/button_text + 地图浮动覆盖层面板色），并把
    :func:`native_views_qss` 的表格配色并入同一来源。键：

    - 图表/工具条：``plot_bg``/``plot_fg``/``surface``/``border``/
      ``hover``/``button_bg``/``button_text``；
    - 浮动覆盖层（地图图例/缩放面板/坐标读出）：``panel_bg``/
      ``panel_border``/``text``；
    - 原生 item view（QTableWidget 等 QSS）：``table_base``/``table_text``/
      ``table_border``/``table_header_bg``/``table_grid``/``selection``；
    - 顶部页签条（主窗口）：``nav_line``/``nav_track``。

    实现已上移至 :mod:`ui.design_tokens`（视觉数值的唯一事实来源），此处
    仅转发，保持旧调用方零改动。
    """
    from ui.design_tokens import palette
    return palette(dark)



def status_color(key: str) -> str:
    """语义状态文字色（随主题查表）：success/warning/error/info/secondary/disabled。

    新代码置文字色一律走本函数，勿直接用 constants.COLOR_* 裸常量
    （深色主题下固定浅灰/浅色值对比度不足或刺眼）。hint/次要说明用
    ``'secondary'``（WCAG AA 达标），``'disabled'`` 仅限真禁用控件。
    """
    light, dark = constants.STATUS_COLORS[key]
    return dark if isDarkTheme() else light


def accent_color() -> str:
    """强调色（随主题）：选中态文字/线条/链接用；实色块底用 ACCENT_SOLID。"""
    light, dark = constants.ACCENT
    return dark if isDarkTheme() else light


def hint_qss(key: str = 'secondary') -> str:
    """辅助说明文字 QSS 单源：语义色 + SECONDARY 字号（随主题查表）。

    供 :func:`ui.page_scaffold.make_hint` 与运行期动态改色的 hint 使用；
    主题切换后须重设（HintLabel.apply_theme 已自动处理）。
    """
    return (f'color: {status_color(key)}; '
            f'font-size: {constants.FONT_SIZE_SECONDARY}pt;')


def ui_font(size_pt: int, weight: 'QFont.Weight | None' = None) -> QFont:
    """带回退链的 UI 字体工厂（P2-5）。

    QFont 单值构造只认 ``FONT_FAMILY`` 首选族，Windows 缺该族时直接落到
    Qt 自动替换；显式 ``setFamilies`` 让 Qt 按 token 栈逐族匹配。新代码
    一律经本工厂创建字体，勿再手写 ``QFont(constants.FONT_FAMILY, ...)``。
    """
    font = QFont(constants.FONT_FAMILY, size_pt)
    font.setFamilies(list(constants.FONT_FAMILY_STACK))
    if weight is not None:
        font.setWeight(weight)
    return font


def font_families_qss() -> str:
    """QSS ``font-family`` 值单源：token 栈加引号 + ``sans-serif`` 关键字兜底。

    CSS 关键字不加引号；族名含空格必须带引号。dock_panel 等手写 QSS
    的场景一律引用本函数，勿再写死单族。
    """
    quoted = ', '.join(f'"{name}"' for name in constants.FONT_FAMILY_STACK)
    return f'{quoted}, sans-serif'


def mono_font_families_qss() -> str:
    """QSS 等宽字体 ``font-family`` 单源（日志、坐标读数、数值表）。"""
    parts = [f'"{name}"' if ' ' in name else name
             for name in constants.FONT_MONO_STACK]
    return ', '.join(parts)


def badge_colors(key: str) -> tuple:
    """药丸徽章配色 ``(文字色, 底色)``（随主题查表）。

    key 为语义键（success/warning/error/info/neutral）或 RTK 定位状态
    中文（经 constants.BADGE_STATUS_KEYS 映射）。浅色 = 彩字淡底；
    深色 = 白字彩底（淡底在深底上呈刺眼白块，参照任务中心徽章做法）。
    """
    key = constants.BADGE_STATUS_KEYS.get(key, key)
    light, dark = constants.BADGE_COLOR_SETS[key]
    return dark if isDarkTheme() else light


# 药丸徽章 QSS 模板（单源，两种变体）：
# - BADGE_QSS：白字 + 实色彩底（任务中心/方法浏览器；单 %s 占位底色，
#   ui.motion.animate_badge_color 依赖该单占位做正则回填，勿改双占位）；
# - BADGE_QSS_PAIR：彩字 + 淡彩底（随 badge_colors 色对，浅色主题用）。
# 字号统一 FONT_SIZE_SECONDARY（9pt = 原 12px 等值）。
_BADGE_QSS_BODY = ('QLabel { padding: 2px 10px; border-radius: 10px; '
                   f'font-size: {constants.FONT_SIZE_SECONDARY}pt; '
                   'font-weight: bold; ')
BADGE_QSS = _BADGE_QSS_BODY + 'color: #ffffff; background-color: %s; }'
BADGE_QSS_PAIR = _BADGE_QSS_BODY + 'color: %s; background-color: %s; }'


def badge_qss_pair(text_color: str, bg: str) -> str:
    """药丸徽章样式（彩字淡底变体，配 badge_colors() 色对）。"""
    return BADGE_QSS_PAIR % (text_color, bg)


def make_badge(text: str, color_key: str) -> 'QLabel':
    """状态药丸徽章（浅色彩字淡底 / 深色白字彩底，随主题查表）。"""
    from PyQt6.QtWidgets import QLabel
    badge = QLabel(text)
    badge.setStyleSheet(badge_qss_pair(*badge_colors(color_key)))
    return badge


def native_views_qss(dark: bool) -> str:
    """Stable native-view rules; colors resolve from the explicit widget palette.

    Changing application QSS repolishes every widget, including hidden plots.
    Keep these rules invariant and refresh only native views on a theme change.
    Widget-specific QSS retains precedence and is never replaced here.
    """
    del dark  # Kept for callers using the historical signature.
    return (
        'QTableWidget, QTableView, QListWidget, QListView, QTreeWidget,'
        ' QTreeView {'
        ' background-color: palette(base); color: palette(text);'
        ' border: 1px solid palette(mid); gridline-color: palette(midlight);'
        ' selection-background-color: palette(highlight); selection-color: #ffffff;'
        ' }'
        'QHeaderView::section {'
        ' background-color: palette(alternate-base); color: palette(text);'
        ' border: none;'
        ' border-bottom: 1px solid palette(mid);'
        ' padding: 6px 10px; font-weight: 600;'
        ' }'
        'QTableCornerButton::section {'
        ' background-color: palette(alternate-base); border: none;'
        ' border-bottom: 1px solid palette(mid);'
        ' }'
        'QTabWidget::pane {'
        ' border: 1px solid palette(mid); background: palette(base);'
        ' }'
        'QTabBar::tab {'
        ' background: palette(alternate-base); color: palette(text); padding: 6px 12px;'
        ' border: none; border-bottom: 2px solid transparent;'
        ' }'
        'QTabBar::tab:selected {'
        ' background: palette(base); border-bottom: 2px solid palette(link);'
        ' }'
        'QTabBar::tab:disabled {'
        ' color: palette(text);'
        ' }'
        'QSplitter::handle { background: palette(mid); }'
        'QSplitter::handle:hover, QSplitter::handle:pressed { background: palette(link); }'
        'QTabBar::tab:hover:!selected { background: palette(midlight); }'
        'QScrollBar { background: transparent; border: none; }'
        'QScrollBar:vertical { width: 14px; margin: 2px 0; }'
        'QScrollBar:horizontal { height: 14px; margin: 0 2px; }'
        'QScrollBar::handle { background: rgba(125,130,139,155); border-radius: 3px; }'
        'QScrollBar::handle:vertical { margin: 0 4px; min-height: 26px; }'
        'QScrollBar::handle:horizontal { margin: 4px 0; min-width: 26px; }'
        'QScrollBar::handle:hover, QScrollBar::handle:pressed { background: palette(link); }'
        'QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }'
        'QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; border: none; }'
        'QListWidget[checkList="true"] { border-radius: 7px; padding: 3px; }'
        'QListWidget[checkList="true"]::item { min-height: 27px; padding: 2px 5px; }'
        'QListWidget[checkList="true"]::item:hover:!selected { background: palette(midlight); }'
    )


def _native_view_palette(dark: bool) -> QPalette:
    """Bind native-view roles to the same semantic colors as before."""
    palette = QPalette(_get_dark_palette() if dark else _get_light_palette())
    colors = control_palette(dark)
    from ui.design_tokens import tokens
    semantic = tokens(dark)
    for role, value in (
        (QPalette.ColorRole.Base, colors['table_base']),
        (QPalette.ColorRole.Text, colors['table_text']),
        (QPalette.ColorRole.AlternateBase, colors['table_header_bg']),
        (QPalette.ColorRole.Mid, colors['table_border']),
        (QPalette.ColorRole.Midlight, colors['table_grid']),
        (QPalette.ColorRole.Highlight, colors['selection']),
        (QPalette.ColorRole.Link, semantic['primary']),
    ):
        palette.setColor(role, QColor(value))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(semantic['text_muted']))
    return palette


def _refresh_native_view(widget, palette: QPalette) -> None:
    widget.setPalette(palette)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class _NativePaletteOnShow(QObject):
    """Keep one observer per application, without retaining hidden views."""

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Show:
            widget.removeEventFilter(self)
            _refresh_native_view(widget, QApplication.palette())
        return False


def _refresh_native_view_palettes(app: QApplication, palette: QPalette) -> None:
    """QSS caches resolved palettes; refresh only matching native controls.

    Application.setPalette alone leaves existing QSS views in the old colors.
    Explicit palette + local polish fixes that without reapplying global QSS.
    New widgets inherit the current application palette and the stable rules.
    """
    pending = getattr(app, '_mygpr_native_palette', None)
    if pending is None:
        pending = app._mygpr_native_palette = _NativePaletteOnShow(app)
    for widget in app.allWidgets():
        if (not isinstance(widget, (QAbstractItemView, QTabBar, QTabWidget, QSplitter, QSplitterHandle))
                and not widget.inherits('QTableCornerButton')):
            continue
        if widget.isVisible():
            _refresh_native_view(widget, palette)
        else:
            widget.installEventFilter(pending)


# 已应用主题状态（None = 尚未应用）。启动链 main() 在窗口树为空时先
# apply_theme 一次（palette/QSS 成本极低），MyGPRMainWindow._init_state
# 回放同主题时经此状态短路——旧行为重复 setTheme + app.setStyleSheet 会
# 对已建好的几百个控件 re-polish（实测 ~1.1s，是启动耗时大头之一）。
_applied_dark: bool | None = None


def apply_theme(theme: str) -> None:
    """应用主题：setTheme + 强调色统一 + pyqtgraph 语义背景 + palette + 原生控件 QSS。

    强调色由 constants.ACCENT_SOLID 和 Fluent 的明暗变体统一管理。

    幂等：目标主题与已应用主题一致、**且 qfluentwidgets 当前实际主题也一致**
    时直接返回（重复的全局样式重算对大控件树是秒级开销）。需要强制重放时
    先置 ``theme_helpers._applied_dark = None``。

    为什么短路要同时校验 ``isDarkTheme()``：``_applied_dark`` 只记录「本函数
    上次把主题设成了什么」，无法反映外部对主题的改动。第三方代码（或历史
    脚本）直接调 ``qfluentwidgets.setTheme()`` 后，``_applied_dark`` 会与实际
    状态脱节；此时若只信 ``_applied_dark``，本函数会误判为「已经是目标主题」
    而跳过，导致 palette / pyqtgraph 背景 / 原生控件 QSS 全部停留在旧主题。
    这是一种静默失效——界面看起来"应用了主题"，实际三层基础设施没跟上。
    """
    global _applied_dark
    if isinstance(theme, Theme):
        dark = theme == Theme.DARK
    else:
        # 主题字符串协议兼容：应用层传中文（'深色主题'），脚本/测试曾传
        # 'dark'——此前静默判 False 走浅色（真机"深色主题"从未生效过的坑）
        t = str(theme).strip()
        dark = t in ('dark', '深色主题', '深色')
    if _applied_dark is not None and dark == _applied_dark \
            and isDarkTheme() == dark:
        return
    from qfluentwidgets import qconfig, setThemeColor
    from PyQt6.QtGui import QColor
    accent = QColor(constants.ACCENT_SOLID)
    # Fluent 1.11 snapshots a WeakKeyDictionary in updateStyleSheet. Avoid a
    # cyclic GC mutating it mid-iteration, without doing a full heap collection
    # on every click. Restore the caller's GC policy even if a style fails.
    collect_automatically = gc.isenabled()
    if collect_automatically:
        gc.disable()
    try:
        if qconfig.themeColor.value != accent:
            setThemeColor(accent, lazy=True)
        setTheme(Theme.DARK if dark else Theme.LIGHT, lazy=True)
    finally:
        if collect_automatically:
            gc.enable()
    # 美术打磨 A（2026-09-27）：绘图区背景融入主题——深色近黑蓝调 /
    # 浅色纸白，替代纯 'k'/'w'（灰圈显旧）；前景同步降一档对比
    plot_palette = control_palette(dark)
    pg.setConfigOption('background', plot_palette['plot_bg'])
    pg.setConfigOption('foreground', plot_palette['plot_fg'])
    # 抗锯齿（pyqtgraph 默认关闭）：曲线与文字边缘明显更平滑。该 hint 作用于
    # GraphicsView 的矢量绘制，B-Scan 等 ImageItem 走图像绘制路径不受影响，
    # 但多 GB 真实数据下的实际帧率仍需在 Windows 目标机验收。
    pg.setConfigOption('antialias', True)
    # 原生控件（表格/列表/下拉框等）显式跟随应用主题，不受系统深浅模式影响
    app = QApplication.instance()
    if app is not None:
        palette = _native_view_palette(dark)
        app.setPalette(palette)
        qss = native_views_qss(dark)
        if app.styleSheet() != qss:
            app.setStyleSheet(qss)
        _refresh_native_view_palettes(app, palette)
    _applied_dark = dark


def log_panel_qss(variant: str = 'terminal') -> str:
    """日志面板 QSS（style_spec §2.5 逐字值）。

    :param variant: ``'terminal'`` 初始深底 / ``'dark'`` 深色主题 / ``'light'`` 浅色主题。
    """
    bg, fg, border = {
        'terminal': constants.LOG_QSS_TERMINAL,   # #2b2b2b / #e0e0e0 / #404040
        'dark': constants.LOG_QSS_DARK,           # #1e1e1e / #e0e0e0 / #333
        'light': constants.LOG_QSS_LIGHT,         # #f5f5f5 / #333 / #ddd
    }[variant]
    return (
        'QTextEdit {'
        f' background-color: {bg};'
        f' color: {fg};'
        f' border: 1px solid {border};'
        ' border-radius: 6px;'
        ' padding: 6px 8px;'
        f' font-family: {mono_font_families_qss()};'
        f' font-size: {constants.FONT_SIZE_SECONDARY}pt;'
        ' }'
    )


# 模块导入即生效（style_spec §2.9 / §7.4-9）
patch_dynamic_style_lifetime()
patch_round_menu_style_lifetime()
patch_combo_box_menu()
