# -*- coding: utf-8 -*-
"""MyGPR Qt 前端 UI 常量（唯一来源，无运行时依赖）。

对应 SPEC §2 [A1]：窗口尺寸 / 默认项 / 状态色 / 徽章色对。
颜色值逐字复刻 style_spec §1.2。

路径类常量（LOG_DIR）委托 ``core.app_paths`` 统一来源（策略迁移豁免），
避免 Windows 下 GUI 日志（~/MyGPR/logs）与 core 事件/崩溃日志
（%LOCALAPPDATA%/MyGPR/output/logs）分家。
"""
import os

from core.app_paths import get_logs_dir as _core_get_logs_dir

# ---------------------------------------------------------------- 窗口
APP_NAME = 'MyGPR 探地雷达数据处理软件'
WINDOW_WIDTH = 1450
WINDOW_HEIGHT = 850
WINDOW_MIN_WIDTH = 1200
WINDOW_MIN_HEIGHT = 700
# 顶部横排页签条（Pivot，替代竖导航；竖导航已退役，NAV_EXPAND_WIDTH 随之移除）
NAV_TOP_BAR_HEIGHT = 40
SPLASH_DURATION_MS = 600

# 右侧全局折叠面板（style_spec §2.5）
PANEL_MAX_WIDTH = 380
PANEL_MIN_HEIGHT = 400
PANEL_ANIM_DURATION_MS = 220
FOLD_BUTTON_WIDTH = 18
FOLD_BUTTON_HEIGHT = 60

# 左侧常驻文件树面板（主窗口 widgetLayout 内容区首位插入，顶部页签条之下全高）
FILE_TREE_PANEL_WIDTH = 320
FILE_TREE_HEADER_HEIGHT = 44

# 底部输出面板（OutputPanel：日志/任务，横贯页面区下方）
OUTPUT_PANEL_HEIGHT = 160
OUTPUT_PANEL_HEADER_HEIGHT = 30
OUTPUT_PANEL_BTN_SIZE = (24, 24)

# DockPanel 统一细条宽度（左右坞共用；FILE_TREE_COLLAPSED_WIDTH 保留别名）
DOCK_COLLAPSED_WIDTH = 32
FILE_TREE_COLLAPSED_WIDTH = DOCK_COLLAPSED_WIDTH

# ---------------------------------------------------------------- 字体 / 间距
# 字体回退链（P2-5）：YaHei UI 的数字/拉丁字形比 YaHei 更紧凑，与数值密集的
# GPR 数据更搭；PingFang SC / Noto Sans SC 兜底 macOS / Linux（Windows 上
# 查不到自动跳过，无副作用）。QFont 走 setFamilies 栈（theme_helpers.ui_font），
# QSS 走 font_families_qss() 的逗号串（追加 sans-serif 关键字兜底）。
FONT_FAMILY_STACK = ('Microsoft YaHei UI', 'Microsoft YaHei',
                     'PingFang SC', 'Noto Sans SC')
FONT_FAMILY = FONT_FAMILY_STACK[0]   # 兼容别名：QFont 单值构造等场景
FONT_MONO_STACK = ('JetBrains Mono', 'Cascadia Mono', 'Consolas',
                   'Courier New', 'monospace')
# 字号层级（唯一来源，QSS 一律引用 token、禁止 px 字面量）：
# 辅助说明（图表轴刻度）= 徽章/hint < 正文/表单标签 < 分区标题 < 副标题 < 页级标题。
# 注：1pt = 4/3 px @96dpi，9pt 即 12px——原 11px/12px/13px px 字面量已全部
# 收敛到 SECONDARY/BODY 档（11px→9pt 提升可读性，12px→9pt 等值，13px→10pt）。
FONT_SIZE_CAPTION = 9    # 辅助说明、图表轴刻度
FONT_SIZE_SECONDARY = 9  # hint / 徽章 / 次要说明（QSS 用，随主题查色）
FONT_SIZE_BODY = 10      # 正文与表单标签（全局默认，见 app_qt.py）
FONT_SIZE_SECTION = 12   # 卡片/分组标题（配 Bold）
FONT_SIZE_SUBTITLE = 15  # 次级页面标题 / 弹窗标题
FONT_SIZE_TITLE = 16     # 页级大标题

# 间距 4pt 网格（唯一刻度；布局一律取档位值，不再自造奇数间距）。
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24
PAGE_SPACING = SPACE_4           # 16（原 15）
PAGE_MARGINS = (SPACE_6,) * 2 + (SPACE_6,) * 2   # 24（原 20）
CARD_SPACING = SPACE_3           # 12（原 10）
CARD_MARGINS = (SPACE_4,) * 2 + (SPACE_4,) * 2   # 16（原 15）
PANEL_SPACING = SPACE_2          # 8（原 6）
PANEL_MARGINS = (SPACE_2,) * 2 + (SPACE_2,) * 2  # 8（原 6）

# ---------------------------------------------------------------- 工具钮尺寸
# 视图工具条/坞面板上的图标小钮统一度量（原 28×28 / 28×24 / 30×30 / 24×24
# 各写各的，同一视觉层级却不齐）。带文字的钮用 BTN_HEIGHT 保底行高、
# 宽度随内容；纯图标钮用方形 TOOL_BTN_SIZE。
TOOL_BTN_ICON_SIZE = 14          # 图标像素边长（工具铃/折叠钮共用）
TOOL_BTN_ICON = (TOOL_BTN_ICON_SIZE, TOOL_BTN_ICON_SIZE)   # QSize 形参用
TOOL_BTN_SIZE = (36, 36)         # 方形图标钮 (w, h)
TOOL_BTN_COMPACT = (32, 32)      # 窄条内图标钮（垂直空间紧张时）
BTN_HEIGHT = 28                  # 带文字按钮的保底高度

# ---------------------------------------------------------------- 页面骨架（布局统一轮）
# 侧栏宽度两档：工具栏（方法库/测线列表/标注工具）与表单栏（参数/导入/项目信息）。
# 历史上 320/340/400/460 各页各值，统一后一律经 CollapsiblePanel 可折叠。
SIDE_TOOL_WIDTH = 320
SIDE_FORM_WIDTH = 360
# 单列表单页（设置/交付）限宽居中列：宽屏下卡片不再全宽拉满留右侧空带
FORM_COLUMN_MAX_WIDTH = 760
# 表单行标签列统一最小宽（容纳六个汉字+冒号）：跨卡片值列起点对齐
FORM_LABEL_MIN_WIDTH = 112
# 预览区（B-Scan/地图等主视图）最小高度统一档；解释页主画布例外（工作区，更高）
PREVIEW_MIN_HEIGHT = 300

# ---------------------------------------------------------------- 状态色（style_spec §1.2）
# 浅色值 + 深色变体（(浅色, 深色) 成对）。深色变体沿用 LOG_COLOR_* 的
# "同色相高亮度"原则（#111316/#1b1e22 系石墨深底对比度）；新代码须经
# ui.theme_helpers.status_color()/badge_colors() 按主题查表，
# 以下裸常量仅作兼容别名保留。
# secondary：辅助说明/hint 专用（均达 WCAG AA 4.5:1）；disabled 仅限真禁用控件文字。
STATUS_COLORS = {
    'success': ('#15803d', '#46d388'),
    'warning': ('#a65c08', '#f4b860'),
    'error': ('#c22e2e', '#f07178'),
    'info': ('#1f5f8b', '#7ab3e8'),
    'secondary': ('#5f6672', '#9ca5b2'),
    'disabled': ('#9ca3af', '#7f8997'),
}

# 强调色（石墨 + 蜜杏品牌体系：与 UAV 滑坡剖面图标统一）。
# 浅色 #b8561e 对白底对比度 4.79:1（达 WCAG AA ≥ 4.5:1）；
# 深色取高亮度蜜杏 #f09a5e，对 #1b1e22 对比度 7.56:1。
ACCENT = ('#b8561e', '#f09a5e')
ACCENT_SOLID = '#b8561e'

COLOR_SUCCESS = STATUS_COLORS['success'][0]
COLOR_WARNING = STATUS_COLORS['warning'][0]
COLOR_ERROR = STATUS_COLORS['error'][0]
COLOR_INFO = STATUS_COLORS['info'][0]
COLOR_DISABLED = STATUS_COLORS['disabled'][0]

# 徽章配色对（文字色, 底色）：浅色 = 彩字淡底；深色 = 白字彩底。
BADGE_COLOR_SETS = {
    'success': (('#15803d', '#edf9f2'), ('#ffffff', '#15803d')),
    'warning': (('#a65c08', '#fdf5ea'), ('#ffffff', '#a65c08')),
    'info': (('#1f5f8b', '#edf5fa'), ('#ffffff', '#1f5f8b')),
    'error': (('#c22e2e', '#fdf0f0'), ('#ffffff', '#b91c1c')),
    'neutral': (('#5f6672', '#eeece7'), ('#eceef2', '#474f59')),
}

# RTK 定位状态 → 徽章语义键
BADGE_STATUS_KEYS = {
    '未定位': 'neutral',
    '单点定位': 'warning',
    'RTK浮点解': 'info',
    'RTK固定解': 'success',
}

# 兼容别名：逐字保留 style_spec §1.2 浅色徽章配色对（按中文状态键）。
BADGE_COLOR_PAIRS = {
    status: BADGE_COLOR_SETS[key][0]
    for status, key in BADGE_STATUS_KEYS.items()
}

# ---------------------------------------------------------------- 日志（style_spec §1.2/§2.5）
LOG_COLOR_ERROR = '#f07178'    # ← 石墨深底柔红
LOG_COLOR_WARNING = '#f4b860'  # ← 石墨深底琥珀
LOG_COLOR_SUCCESS = '#46d388'  # ← 石墨深底翠绿
LOG_COLOR_INFO = '#7ab3e8'     # ← 石墨深底钢蓝

# 日志面板 QSS 三套配色（bg / fg / border）
LOG_QSS_TERMINAL = ('#111316', '#eceef2', '#30363e')   # 深色仪器底
LOG_QSS_DARK = ('#111316', '#eceef2', '#30363e')
LOG_QSS_LIGHT = ('#f2f1ee', '#1f2328', '#e1ddd5')      # 暖纸石浅底

# ---------------------------------------------------------------- 图表/可视化
# 测线颜色循环：克制的科研色板（以蜜杏色为首，避免高饱和 tab10 老气感）。
CHART_TRACK_COLORS = ('#c86428', '#2a7b9b', '#3f8f5b', '#b8423f', '#7a5fa6',
                      '#8c6239', '#c4638c', '#636973', '#9d8a22', '#1d8a8e')
CHART_TRACK_DEFAULT = CHART_TRACK_COLORS[0]
# 解释标注高亮（与蜜杏品牌体系同族）
CHART_OVERLAY_COLOR = '#f09a5e'

# pyqtgraph 轴刻度与网格（图表观感统一单源）
CHART_TICK_FONT_SIZE = FONT_SIZE_CAPTION
CHART_TICK_LENGTH = -4
CHART_GRID_ALPHA_LIGHT = 0.28
CHART_GRID_ALPHA_DARK = 0.18

# ---------------------------------------------------------------- 日志文件（style_spec §5.4）
DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024   # 10MB
DEFAULT_LOG_BACKUP_COUNT = 5
LOG_DIR = _core_get_logs_dir()   # 与 core.app_paths.get_logs_dir() 统一（单源）

# ---------------------------------------------------------------- 默认项
DEFAULT_DIELECTRIC = 9.0
PREVIEW_MAX_SAMPLES = 900
PREVIEW_MAX_TRACES = 1800
MAX_WORKERS = 2
DEFAULT_PROJECT_ROOT = os.path.join(os.path.expanduser('~'), 'Documents', 'MyGPRProjects')
RECENT_PROJECTS_MAX = 10

# B-Scan 颜色映射九项（SPEC §1 / style_spec §2.9），默认 seismic
COLORMAPS = ['seismic', 'hot', 'jet', 'gray', 'viridis', 'plasma',
             'inferno', 'magma', 'cividis']
DEFAULT_COLORMAP = 'seismic'

BSCAN_GAIN_MODES = ('off', 'sec', 'tvg', 'piecewise_tvg', 'agc')
# Editable nodes follow the full sampling axis. The start node is fixed at 0 dB.
BSCAN_TVG_NODES = (
    (0.33, 'bscan_tvg_33_db', 8.0),
    (0.67, 'bscan_tvg_67_db', 16.0),
    (1.0, 'bscan_tvg_100_db', 24.0),
)
BSCAN_TVG_NODE_RANGE = (0.0, 60.0)
BSCAN_AGC_WINDOW_DEFAULT = 21
BSCAN_AGC_WINDOW_RANGE = (3, 301)
BSCAN_AGC_MAX_DB_DEFAULT = 18.0
BSCAN_AGC_MAX_DB_RANGE = (0.0, 60.0)
BSCAN_AGC_KEYS = ('bscan_agc_window', 'bscan_agc_max_db')
BSCAN_GAIN_KEYS = ('bscan_gain_mode', 'bscan_gain_alpha', 'bscan_tvg_db', 'bscan_tvg_power',
                  *(key for _, key, _ in BSCAN_TVG_NODES), *BSCAN_AGC_KEYS)

THEME_LIGHT = '浅色主题'
THEME_DARK = '深色主题'
EFFECTS_FULL = 'full'
EFFECTS_LIGHT = 'light'
EFFECTS_MINIMAL = 'minimal'
EFFECTS_MODES = (EFFECTS_MINIMAL, EFFECTS_LIGHT, EFFECTS_FULL)
DEFAULT_EFFECTS_MODE = EFFECTS_LIGHT


def normalize_effects_mode(mode: object) -> str:
    return mode if isinstance(mode, str) and mode in EFFECTS_MODES else DEFAULT_EFFECTS_MODE

# ---------------------------------------------------------------- 路径
UI_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCES_DIR = os.path.join(UI_DIR, 'resources')
APP_ICON_PATH = os.path.join(RESOURCES_DIR, 'mygpr_logo.png')
SETTINGS_DIR = os.path.join(os.path.expanduser('~'), 'MyGPR', 'config')
SETTINGS_FILE = os.path.join(SETTINGS_DIR, 'settings.json')
