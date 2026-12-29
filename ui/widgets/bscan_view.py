"""BScanView — B-Scan 图像显示控件（SPEC §5.1）。

性能纪律（style_spec §1 / §3.3）：
- 预分配 ImageItem 复用，setImage 不重建
- matrix 约定为 (samples, traces)，row-major 语义下零拷贝直接显示
  （x=道/列、y=采样/行；不再 .T，见 set_matrix 注释）
- ImageItem(axisOrder='row-major') + invertY(True)
- autoLevels=False + 显式 levels=(vmin, vmax)
- ColorBarItem 随行同步

轴单位（Phase1 能力包）：横轴 道↔距离 在 AxisItem 刻度文本层换算（索引
坐标系不动）；纵轴 采样轴↔海拔 是**两种不同的显示网格**——
- 采样轴模式：显示坐标 = 数据索引（x=道、y=采样点），与 pick/overlay/
  降采样换算的既有约定一致；
- 海拔模式：整幅剖面经 :func:`bscan_axes.build_elevation_view` 重采样到
  **共享绝对海拔网格**（每道按自己的地面高程下移，海拔 = 逐道地面高程 −
  深度），顶边即真实地貌，地表以上 NaN → 透明留白。此模式下显示纵坐标
  是「海拔网格行号」，_view_to_data/_data_to_view 负责行号↔采样点换算。
海拔 warp 带「同一份数据只算一次」缓存，且只作用于显示层，原始数据零变异。

十字光标读数：鼠标在图像区移动时显示十字线 + 左下角读数浮层
（道号/距起点/纵轴物理值/幅值；PreviewBundle 带 trace_axis_m /
sample_axis 时显示物理量，降采样数据附"原始约 N"），右键菜单可开关。

右键菜单（RoundMenu）：回到全览 / 全屏 / 缩放与比例子菜单 /
轴单位子菜单 / 色标子菜单 / 十字光标 / A-scan 跟随 / 显示模式 / 色阶设置 /
复制 / 导出 PNG。工具条已退役，全屏保留为图内右上角悬浮钮；全屏时
替换为回到全览与关闭全屏按钮，轴单位与比例策略走设置页与右键菜单。
接入时已 vb.setMenuEnabled(False) 关闭 pyqtgraph 原生英文菜单。
矩形缩放由右键「框选放大」启用一次性左键拖框，普通拖动仍平移；隐藏 pyqtgraph
自带的「A」自适应钮（其功能由右键菜单「回到全览」承担）。
"""


from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QKeySequence, QPainterPath, QShortcut
from PyQt6.QtWidgets import QVBoxLayout, QWidget

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QLabel
from qfluentwidgets import Action, FluentIcon as FIF, ToolButton

from ui import constants, design_tokens
from ui.desktop_backend_facade import compute_display_levels  # noqa: F401  (历史路径，tests 可能经此导入)
from ui.theme_helpers import control_palette, mono_font_families_qss
from ui.widgets.bscan_axes import (
    X_AXIS_MODES,
    Y_AXIS_MODES,
    IndexAxis,
    distance_available,
    distance_tick_strings,
    elevation_tick_strings,
    physical_time_ticks,
)
from ui.widgets.bscan_view_data import (BScanViewDataMixin, DEFAULT_P_LOW as DEFAULT_P_LOW, DEFAULT_P_HIGH as DEFAULT_P_HIGH, _restored_levels as _restored_levels)
from ui.widgets.bscan_view_fullscreen import BScanViewFullscreenMixin
from ui.widgets.bscan_time_window import BScanTimeWindowMixin
from ui.widgets.bscan_selection import BScanSelectionMixin
from ui.widgets.bscan_view_interaction import (BScanDisplayMode,
                                               BScanViewInteractionMixin)
from ui.widgets.bscan_view_interaction import (format_crosshair_readout
                                               as format_crosshair_readout)
from ui.widgets.empty_state import EmptyStateOverlay
from ui.widgets.bscan_marker_events import BScanMarkerEventsMixin
from ui.widgets.context_menus import bind_menu_keys
from ui.widgets.marker_pins import MarkerPins
from ui.widgets.pg_view_base import GraphicsViewBase, style_plot_item



class BScanView(BScanMarkerEventsMixin, BScanSelectionMixin, BScanTimeWindowMixin, BScanViewFullscreenMixin, BScanViewDataMixin, BScanViewInteractionMixin, GraphicsViewBase, QWidget):
    """B-Scan 剖面图像视图。

    缩放/导出/轴主题继承 GraphicsViewBase（pg_view_base）；
    比例策略（方形/铺满/1:1）为本类专属；右键菜单/拾取/十字光标/坐标
    映射在 :class:`BScanViewInteractionMixin`（2026-09-24 组件化拆分），
    显示模式枚举亦随迁（本模块 re-export）。

    信号:
        sig_point_picked(int, int): pick 模式下鼠标点击发射 (trace_index, sample_index)，
            统一为原始数据坐标（预览降采样时已换算）。
        sig_colormap_changed(str): 右键菜单切换色标时发射（宿主写回设置用）。
    """

    sig_marker_context_changed = pyqtSignal()
    sig_event_marker_selected = pyqtSignal(str)
    sig_point_picked = pyqtSignal(int, int)
    sig_colormap_changed = pyqtSignal(str)
    # 用户手动切换显示比例时发射（'free'/'square'/'cell'），页面据此持久化
    sig_aspect_changed = pyqtSignal(str)
    # 用户手动切换轴单位时发射（'trace'/'distance'、'sample'/'elevation'）
    sig_x_axis_changed = pyqtSignal(str)
    sig_y_axis_changed = pyqtSignal(str)
    sig_link_context_changed = pyqtSignal()
    # 用户手动改色阶（低/高百分位）时发射，供宿主写回设置
    sig_levels_changed = pyqtSignal(float, float)
    # 用户手动切换色标显隐时发射，供宿主写回设置
    sig_colorbar_visible_changed = pyqtSignal(bool)
    sig_qc_marks_visible_changed = pyqtSignal(bool)
    sig_acquisition_markers_availability_changed = pyqtSignal(bool)
    sig_acquisition_marker_selected = pyqtSignal(object)
    sig_display_settings_requested = pyqtSignal()
    # 用户手动切换显示增益（'off'/'sec'/'tvg'）时发射，供宿主写回设置
    sig_gain_changed = pyqtSignal(str)
    # TVG 参数（总增益 dB、弯度幂次）经滑条面板调整后持久化（关闭面板时发一次）
    sig_gain_params_changed = pyqtSignal(float, float)

    def __init__(self, parent=None, *, with_colorbar: bool = True,
                 default_aspect: str = 'free', default_x_axis: str = 'trace',
                 default_y_axis: str = 'sample',
                 default_levels: tuple | None = None):
        super().__init__(parent)
        self._canvas_menu_sections = []
        self._view_menu = None
        self._view_time_window = None
        self._view_selection = None
        self._selection_follows_levels = True
        self._global_display_preferences = {}
        self._pick_enabled = False
        self._image_shape = None  # (traces, samples) 显示坐标系尺寸
        # 显示比例策略：'free' 拉伸铺满（默认——实测占空比 85.9%，x/y 拉伸比
        # 1.09 几乎不畸变）/ 'square' 数据盒锁正方形（占空比仅 43.3%，且把
        # 4:1 的真实剖面压成 1:1、双曲线形状失真）/ 'cell' 数据格 1:1。
        # 旧默认 'square' 是"B-Scan 习惯比例"的想当然，实测两项指标都最差，
        # 2026-09-22 改默认为 'free'；其他比例可在全局显示设置中选择。
        self._aspect_mode = default_aspect if default_aspect in (
            'square', 'free', 'cell') else 'free'
        self._cmap_name = constants.DEFAULT_COLORMAP
        self._cmap = None
        # 轴单位（Phase1 能力包）：用户偏好 + 海拔换算数据
        self._x_axis = default_x_axis if default_x_axis in X_AXIS_MODES else 'trace'
        self._y_axis = default_y_axis if default_y_axis in Y_AXIS_MODES else 'sample'
        # 显示动态范围（百分位裁切）：全局显示设置调整，不改数据
        self._p_low, self._p_high = _restored_levels(default_levels)
        self._matrix = None               # 当前显示矩阵（供重算色阶/刷新用）
        self._level_cache = None
        # 图内标题开关：结果网格卡关闭（卡头已是唯一信息源，图内标题
        # 重复且占绘图面积，2026-09-27 美术打磨 B）；放大/全屏保持显示
        self._title_visible = True
        # 绝对色阶覆盖（统一色标模式用）：非 None 时 _apply_levels_to_render
        # 直接用它、跳过百分位换算——多卡共用同一 [vmin, vmax] 才可横向比较
        self._levels_override = None
        # 色标显隐偏好：与色标对象解耦（with_colorbar=False 的视图无色标，
        # 偏好仍记录，构造处若支持可后续兑现）
        self._colorbar_visible = True
        self._qc_marks_visible = True
        self._acquisition_markers_visible = True
        self._acquisition_markers_available = False
        self._marker_hover_index = None      # 悬浮中的标记下标（交互 mixin 用）
        # 显示增益：显示域逐行缩放（raw 一个字节不动）；增益后
        # 矩阵按 (矩阵身份, 模式+参数) 缓存复用。TVG 参数经滑条面板调整
        self._gain_mode = 'off'
        self._gain_alpha = 0.2
        self._gain_db = 24.0        # TVG 深端总增益（dB）
        self._gain_power = 1.0      # TVG 曲线弯度（幂次：1 线性，>1 集中深部）
        self._gain_segment_db = tuple(default for _, _, default in constants.BSCAN_TVG_NODES)
        self._gain_agc_window = constants.BSCAN_AGC_WINDOW_DEFAULT
        self._gain_agc_max_db = constants.BSCAN_AGC_MAX_DB_DEFAULT
        self._gain_cache = None
        self._envelope_cache = None
        self._contrast = 1.0
        # 全屏宿主（懒创建）+ 几何持久化回调（主窗口注入，避免 view 碰文件）
        self._fullscreen = None
        self._thumbnail_mode = False
        self._geometry_loader = None
        self._geometry_saver = None
        # A-scan 波形跟随浮窗（懒创建；Phase1 1.1）
        self._ascan_popup = None
        self._ascan_follow = False
        # 显示模式（Phase1 1.2）：灰度默认；wiggle/waveform 懒创建 path item
        self.display_mode = BScanDisplayMode.GRAYSCALE
        self._wiggle_item = None
        self._export_title = ''   # PNG 导出文件名用（数据身份，随数据更新）
        # 十字光标读数状态（PreviewBundle 物理轴元数据）
        self._init_axis_state()

        self._init_plot(with_colorbar)
        self._init_readout_overlay()
        self._init_selection()
        self._init_layout()

        # 空态引导浮层（评审 P0-1）：初始无数据即显示，数据到达隐藏
        self._empty_overlay = EmptyStateOverlay(
            self._glw, icon=FIF.PHOTO, title='暂无数据',
            hint='导入测线并选择数据后，此处预览雷达 B-Scan 剖面')
        self._set_axes_visible(False)

        self._glw.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        self._glw.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self._refresh_axis_state()
        from qfluentwidgets import isDarkTheme
        self.apply_theme(isDarkTheme())

    def _init_axis_state(self) -> None:
        """十字光标读数与海拔换算所需的物理轴元数据（无数据时全空）。"""
        self._crosshair_on = True
        self._trace_axis_m = None
        self._sample_axis = None
        self._sample_axis_label = ''
        self._trace_count = 0
        self._sample_count = 0
        self._trace_indices = None
        self._sample_indices = None
        self._ground_elevation_m = None   # 逐道地面高程（m，显示网格）
        self._depth_axis_m = None         # 地表以下深度（m，显示网格）
        # 海拔模式状态：当前显示的是否是 warp 后的矩阵 + 其海拔轴
        self._showing_elevation = False
        self._elev_axis = None            # 降序海拔轴（行 r ↔ elev_axis[r]）
        self._elev_cache = None           # (matrix, ground, depth, warped, axis)

    def _init_plot(self, with_colorbar: bool) -> None:
        """图形区：ImageItem 预分配复用 + 十字线 + 色标 + overlay 散点。"""
        self._glw = pg.GraphicsLayoutWidget(self)
        self._glw.installEventFilter(self)
        # 图内标题只承载数据身份（bundle.title，如"测线 L3"）；通用名称
        # "B-Scan图像"由卡头承担，不再双标题（评审 P1-4）。
        # 横/纵轴换成 IndexAxis：索引坐标不变，只在刻度文本层做单位换算
        self._bottom_axis = IndexAxis('bottom', self._convert_bottom_ticks, self._bottom_tick_values)
        self._left_axis = IndexAxis('left', self._convert_left_ticks, self._left_tick_values)
        self._plot = self._glw.addPlot(
            row=0, col=0,
            axisItems={'bottom': self._bottom_axis, 'left': self._left_axis})
        self._plot_item = self._plot   # GraphicsViewBase 约定属性
        self._plot.setLabel('bottom', '道数')
        self._plot.setLabel('left', '采样点')
        self._plot.invertY(True)
        self._plot.setMouseEnabled(x=True, y=True)
        # pyqtgraph 自带的「A」自适应钮（英文语境的 autoscaling）由右键
        # 菜单「回到全览」取代，这里直接隐藏避免两套入口
        self._plot.hideButtons()
        # 关闭英文右键菜单；框选由独立的一次性左键选择器提供。
        self._plot.vb.setMenuEnabled(False)

        # 预分配并复用
        self._image_item = pg.ImageItem(axisOrder='row-major', autoDownsample=False)
        self._image_item.setLevels((0.0, 1.0))
        self._plot.addItem(self._image_item)

        # 十字光标线（默认隐藏，鼠标进入图像区显示）
        self._vline = pg.InfiniteLine(angle=90, movable=False)
        self._hline = pg.InfiniteLine(angle=0, movable=False)
        for line in (self._vline, self._hline):
            line.setVisible(False)
            self._plot.addItem(line, ignoreBounds=True)

        self._colorbar = None
        if with_colorbar:
            # 瘦身：去掉竖排「幅度」label、刻度沿用图表字号——值条语义自明
            # （幅度由上下文与读数浮层表达），每图省 ~25px 宽还给画布。
            self._colorbar = pg.ColorBarItem(interactive=False)
            self._colorbar.setImageItem(self._image_item,
                                        insert_in=self._plot)
            self._colorbar.axis.setStyle(
                tickFont=QFont(constants.FONT_FAMILY, constants.CHART_TICK_FONT_SIZE))

        # overlay 标注散点（解释页）
        self._scatter = pg.ScatterPlotItem(
            size=8, pen=pg.mkPen((25, 25, 25, 190), width=1),
            brush=pg.mkBrush(constants.CHART_OVERLAY_COLOR))
        self._plot.addItem(self._scatter)

    def _ensure_colorbar(self) -> None:
        """动态补建色标（美术打磨后网格卡 with_colorbar=False，兑现
        「偏好仍记录，构造处若支持可后续兑现」的口子）：设置下发
        ``显示色标=True`` 时在位创建，插在 plot 右列（72px，与静态
        构造同位）。无数据也可建（ImageItem 构造期即存在）。"""
        if self._colorbar is not None:
            return
        self._colorbar = pg.ColorBarItem(interactive=False)
        self._colorbar.setImageItem(self._image_item, insert_in=self._plot)
        self._colorbar.axis.setStyle(tickFont=QFont(constants.FONT_FAMILY, constants.CHART_TICK_FONT_SIZE))
        self._colorbar.setVisible(self._colorbar_visible)
        self.set_colormap('seismic')

    @staticmethod
    def _compact_title_html(title: str) -> str:
        """图内标题 8pt 小字 + 超长截短（空间瘦身双保险）。

        - 8pt：标题行高约减半（pyqtgraph 默认字号太占纵向）；
        - 截短：**title 会参与 PlotItem 布局的列最小宽**（实测每字符
          ~4px @8pt），长成果名会把右侧色标列推出视口（444px 卡上
          30 字符即出界，实探针）；截到 20 字符（保头尾，中略）后
          窄栏双图也稳。调用方将空标题传为 None 以收起标题行。
        """
        text = str(title or '')
        if not text:
            return ''
        if len(text) > 20:
            text = text[:12] + '…' + text[-7:]
        text = (text.replace('&', '&amp;')
                .replace('<', '&lt;').replace('>', '&gt;'))
        # 显式主题色：不写 color 时 QLabel 富文本用调色板文字色，实测在
        # 浅色主题下 GraphicsView 内的白字几乎不可见（视觉验收抓到）
        from qfluentwidgets import isDarkTheme
        color = design_tokens.color('text_primary', isDarkTheme())
        return f'<span style="font-size:{constants.FONT_SIZE_CAPTION}pt;color:{color}">{text}</span>'

    def _init_readout_overlay(self) -> None:
        """十字光标读数浮层（左下角，石墨半透明等宽胶囊，深浅主题通用）。"""
        self._readout = QLabel(self)
        self._readout.setStyleSheet(
            'QLabel { background-color: rgba(20, 22, 24, 215); '
            'color: #eceef2; border: 1px solid rgba(255, 255, 255, 42); '
            f'border-radius: {design_tokens.radius("md")}px; padding: 6px 10px; '
            f'font-family: {mono_font_families_qss()}; '
            f'font-size: {constants.FONT_SIZE_SECONDARY}pt; '
            'line-height: 1.5; }')
        self._readout.setWordWrap(False)
        self._readout.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self._readout.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._readout.hide()
        # 读数文本 30ms 节流：移动中十字线即时跟手（setPos 便宜），
        # 文本 setText/adjustSize 触发布局合并到定时器刷新（首次出现即时）。
        self._readout_timer = QTimer(self)
        self._readout_timer.setSingleShot(True)
        self._readout_timer.setInterval(30)
        self._readout_timer.timeout.connect(self._flush_crosshair_readout)
        self._pending_readout = None   # (trace, sample, amplitude)

    def _init_layout(self) -> None:
        """图形区占满整控件（工具条已退役，能力分流右键菜单/悬浮钮）。

        缩放走右键与滚轮；全屏保留为图内右上角悬浮钮，异常道开关留在左上角。
        """
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._glw, 1)

        # 采集标记箭头：挂在 _glw 里的透明浮层，几何严格跟随 ViewBox。
        # 不参与布局，控件与绘图区高度零增量（2026-11-11 替代图内贴顶散点）
        self._marker_pins = MarkerPins(self._glw, self._plot, self._glw)
        self._marker_pins.sig_selection_changed.connect(self._on_marker_selected)
        self.init_marker_events(layout)

        self._fullscreen_in_toolbar = False
        self._fullscreen_btn = ToolButton(FIF.FULL_SCREEN, self)
        self._fullscreen_btn.setToolTip('全屏：在独立窗口中展开（Esc 退出）')
        self._fullscreen_btn.setFixedSize(*constants.TOOL_BTN_COMPACT)
        self._fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self._plot.vb.sigResized.connect(self._layout_fullscreen_controls)
        self._layout_fullscreen_controls()
        self._qc_marks_action = Action('显示异常道标记', self)
        self._qc_marks_action.setObjectName('showAnomalousTraceMarks')
        self._qc_marks_action.setCheckable(True)
        self._qc_marks_action.setChecked(True)
        self._qc_marks_action.setToolTip('红：统计候选、历史待审、已插补或输入整道全零；黄：局部时窗变化（不插补）。只控制显示，不重算。')
        self._qc_marks_action.triggered.connect(lambda visible: self.set_qc_marks_visible(visible, notify=True))
        self._fullscreen_shortcut = QShortcut(QKeySequence('F11'), self)
        self._fullscreen_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._fullscreen_shortcut.activated.connect(self.toggle_fullscreen)
        self._glw.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._canvas_shortcuts = bind_menu_keys(self._glw, self.show_canvas_menu)

    # ------------------------------------------------------------------ 轴单位
    def x_axis_mode(self) -> str:
        """横轴单位偏好：'trace' 道号 / 'distance' 里程 (m)。"""
        return self._x_axis

    def y_axis_mode(self) -> str:
        """纵轴单位偏好：'sample' 采样轴（时间/深度） / 'elevation' 海拔 (m)。"""
        return self._y_axis

    def effective_y_axis_mode(self) -> str:
        """实际生效的纵轴单位：偏好是海拔但 warp 没成立时回落 'sample'。

        以 ``_showing_elevation``（当前显示的是否是海拔网格矩阵）为准，
        而不是重新检查数据可用性——warp 是一次性结论，重查既慢又可能与
        已显示内容不一致。
        """
        if self._y_axis == 'elevation' and not self._showing_elevation:
            return 'sample'
        return self._y_axis

    def distance_available(self) -> bool:
        """横轴能否切成里程：需与显示矩阵等长的逐道里程轴。"""
        if self._image_shape is None:
            return False
        return distance_available(self._trace_axis_m, self._image_shape[0])

    def elevation_available(self) -> bool:
        """纵轴能否切成海拔：逐道地面高程（与道数等长）+ 深度轴齐备。"""
        if self._matrix is None:
            return False
        if self._showing_elevation:
            return True
        if self._ground_elevation_m is None or self._depth_axis_m is None:
            return False
        if not len(self._depth_axis_m):
            return False
        return len(self._ground_elevation_m) >= self._matrix.shape[1]

    def set_x_axis_mode(self, mode: str, *, notify: bool = False) -> None:
        """切换横轴单位（'trace' / 'distance'）；无里程轴时拒绝切到距离。

        :param notify: True 时发 sig_x_axis_changed（供页面写回设置）；
            恢复持久化阶段应传 False。
        """
        if mode not in X_AXIS_MODES:
            return
        if mode == 'distance' and not self.distance_available():
            return
        self._x_axis = mode
        self._apply_axis_modes()
        if notify:
            self.sig_x_axis_changed.emit(mode)

    def set_y_axis_mode(self, mode: str, *, notify: bool = False) -> None:
        """切换纵轴单位（'sample' / 'elevation'）；数据不支持时不接受海拔。

        接受后由 ``_apply_axis_modes`` 完成真正的换图（整幅 warp 到共享
        海拔网格）。偏好语义不变：只有当前数据确实不支持时才拒绝，
        支持与否由 ``elevation_available`` 判定。
        """
        if mode not in Y_AXIS_MODES:
            return
        if mode == 'elevation' and not self.elevation_available():
            return
        changed = mode != self._y_axis
        self._y_axis = mode
        if changed:
            self._clear_view_selection()
        self._apply_axis_modes()
        if changed:
            self._apply_levels_to_render()
        if notify:
            self.sig_y_axis_changed.emit(mode)

    def set_axis_modes(self, x_mode: str, y_mode: str, *,
                       notify: bool = False) -> None:
        """一次性恢复横/纵轴单位（二维为一处调用，避免中间态闪一下）。"""
        self.set_x_axis_mode(x_mode, notify=notify)
        self.set_y_axis_mode(y_mode, notify=notify)

    def _apply_axis_modes(self) -> None:
        """按当前单位刷新显示矩阵、轴标签与刻度文本（切换/来数据共用）。"""
        swapped = self._refresh_elevation_image()
        self._plot.setLabel('bottom', self._bottom_label())
        self.marker_strip.sync_axis_title()
        self._plot.setLabel('left', self._left_label())
        self._refresh_axis_state()
        if swapped:
            # 显示网格变了（海拔模式行数 ≠ 采样数）：按当前比例策略重铺，
            # 且波形纵坐标映射变了（行号↔海拔），非灰度模式要按新网格重画
            self._fit_current_mode()
            if self.display_mode is not BScanDisplayMode.GRAYSCALE:
                self._apply_display_mode(self.display_mode, reset_view=False)

    def _refresh_axis_state(self) -> None:
        """刷新刻度画面（轴标签保持调用方/set_bundle 的既有结论）。"""
        self._bottom_axis.invalidate()
        self._left_axis.invalidate()
        self._set_axes_visible(self._matrix is not None)

    def _bottom_label(self) -> str:
        if self._x_axis == 'distance' and self.distance_available():
            return '距离 (m)'
        columns = self._image_shape[0] if self._image_shape else 0
        if self._trace_count > columns > 0:
            return f'道号（全量 {self._trace_count} 道；预览 {columns} 列）'
        return '道数'

    def _trace_numbers_for_view(self):
        columns = self._image_shape[0] if self._image_shape else 0
        if not columns:
            return None
        if self._trace_indices is not None:
            return np.asarray(self._trace_indices, dtype=np.float64) + 1
        if self._trace_count > columns > 0:
            return np.linspace(1, self._trace_count, columns)
        return None

    def _bottom_tick_values(self, levels, min_val, max_val, _size):
        if self._x_axis == 'distance':
            return None
        axis = self._trace_numbers_for_view()
        if axis is None:
            return None
        return physical_time_ticks(axis, levels, min_val, max_val)

    def _left_label(self) -> str:
        """纵轴标签随单位变：采样轴用 bundle 的标签，海拔轴固定带单位。"""
        if self.effective_y_axis_mode() == 'elevation':
            return '海拔 (m)'
        return self._sample_axis_label or '采样点'

    def _convert_bottom_ticks(self, values, scale, spacing):
        """Keep pixel coordinates internal; label full-input trace numbers."""
        if self._x_axis == 'distance':
            return distance_tick_strings(values, self._trace_axis_m)
        axis = self._trace_numbers_for_view()
        if axis is None:
            return None
        return [f'{np.interp(value, np.arange(len(axis)) + 0.5, axis):.0f}'
                if 0 <= value <= len(axis) else '' for value in values]

    def _sample_axis_for_ticks(self):
        if self._matrix is None or self._showing_elevation or self._sample_axis is None:
            return None
        label = self._sample_axis_label.lower()
        if 'ns' not in label and '(m)' not in label.replace(' ', ''):
            return None
        axis = np.asarray(self._sample_axis, dtype=float)
        if (axis.ndim != 1 or len(axis) != self._matrix.shape[0] or len(axis) < 2
                or not np.isfinite(axis).all() or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))):
            return None
        return axis

    def _left_tick_values(self, levels, min_val, max_val, _size):
        axis = self._sample_axis_for_ticks()
        if axis is None:
            return None
        return physical_time_ticks(axis, levels, min_val, max_val)

    def _convert_left_ticks(self, values, scale, spacing):
        """纵轴刻度换算：海拔模式行号直接查共享海拔轴，否则回落默认。"""
        if not self._showing_elevation:
            axis = self._sample_axis_for_ticks()
            if axis is not None:
                import numpy as np
                return [f'{np.interp(value, np.arange(len(axis)) + 0.5, axis):.5g}'
                        if 0 <= value <= len(axis) else '' for value in values]
            return None
        return elevation_tick_strings(values, self._elev_axis)

    # ------------------------------------------------------------------ 缩放 / 导出
    def _export_grab_target(self):
        """PNG 导出/复制抓取目标：图形画布（不含悬浮钮与读数浮层）。"""
        return self._glw

    def _fit_view(self) -> None:
        self.fit_all()

    def fit_all(self) -> None:
        """Restore the full viewport with its current display aspect policy."""
        if self._image_shape is None:
            return
        self._clear_view_selection()
        self._fit_current_mode()
        self._apply_levels_to_render()

    def aspect_mode(self) -> str:
        """当前比例策略：'free' / 'square' / 'cell'。"""
        return self._aspect_mode

    def set_aspect_mode(self, mode: str, *, notify: bool = False) -> None:
        """按名切换比例策略（外部恢复持久化设置用）。

        :param notify: True 时发 sig_aspect_changed（供页面写回设置）；
            恢复阶段应传 False，避免"读设置→写设置"回环。
        """
        if mode == 'free':
            self.fit_to_data(notify=notify)
        elif mode == 'cell':
            self.reset_1to1(notify=notify)
        elif mode == 'square':
            self.fit_square(notify=notify)
        self._restore_view_time_window()

    def fit_to_data(self, *, notify: bool = True) -> None:
        """自适应窗口：显示全部数据（解除纵横锁定，拉伸铺满）。"""
        if notify:
            self._clear_view_selection()
        self._aspect_mode = 'free'
        self._plot.vb.setAspectLocked(False)
        self._plot.vb.autoRange(padding=0)
        if notify:
            self._apply_levels_to_render()
            self.sig_aspect_changed.emit('free')

    def fit_square(self, *, notify: bool = True) -> None:
        """近似方形显示：锁定纵横比，使数据包围盒在屏幕上接近正方形。

        pyqtgraph setAspectLocked 的 ratio 是「一个 x 单位在屏幕上的宽度 /
        一个 y 单位在屏幕上的高度」。数据盒宽 n_traces、高 n_samples，
        要让它显示为正方形：n_traces * ratio = n_samples → ratio = 高/宽。

        注意：本模式会把整个数据盒拉成正方形，与数据自身的长宽比无关——
        真实的 4:1 剖面会被横向压缩 4 倍，双曲线形状失真。仅作对照用，
        默认已改为 'free'（见 __init__ 注释）。
        """
        self._aspect_mode = 'square'
        if self._image_shape is None:
            self._plot.vb.setAspectLocked(False)
            self._plot.vb.autoRange()
        else:
            n_traces, n_samples = self._image_shape
            vb = self._plot.vb
            vb.setAspectLocked(False)
            vb.setRange(xRange=(0, n_traces), yRange=(0, n_samples),
                        padding=0.02)
            vb.setAspectLocked(
                True, ratio=float(n_samples) / max(float(n_traces), 1.0))
        if notify:
            self.sig_aspect_changed.emit('square')

    def reset_1to1(self, *, notify: bool = True) -> None:
        """恢复像素 1:1 显示（x/y 轴等比例）。"""
        self._aspect_mode = 'cell'
        if self._image_shape is None:
            self._plot.vb.setAspectLocked(False)
            self._plot.vb.autoRange()
        else:
            n_traces, n_samples = self._image_shape
            self._plot.vb.setRange(
                xRange=(0, n_traces), yRange=(0, n_samples), padding=0.0)
            self._plot.vb.setAspectLocked(True, ratio=1.0)
        if notify:
            self.sig_aspect_changed.emit('cell')

    def _fit_current_mode(self) -> None:
        """按当前比例策略铺满视野（新数据到达时调用，不重置用户选择）。

        notify=False：这是数据驱动重排，不是用户切换，不该触发持久化。
        """
        # 注意三个分支都直接置 _aspect_mode 后铺满，不重复发信号
        mode = self._aspect_mode
        if mode == 'free':
            self.fit_to_data(notify=False)
        elif mode == 'cell':
            self.reset_1to1(notify=False)
        else:
            self.fit_square(notify=False)
        self._restore_view_time_window()

    # ------------------------------------------------------------------ 其它
    def _set_axes_visible(self, visible: bool) -> None:
        # 缩略图模式下轴一律不画：set_matrix / _refresh_axis_state 会在数据
        # 到达时无条件要求 True，不在这里拦就会被重新打开。
        visible = visible and not self._thumbnail_mode
        for axis in ('bottom', 'left'):
            self._plot.showAxis(axis, visible)
        if self._colorbar is not None:
            self._colorbar.setVisible(visible and self._colorbar_visible)

    def clear(self) -> None:
        self._close_view_menu()
        self.set_acquisition_markers(())
        self.set_marker_view(None)
        self.set_qc_bad_mask(None)
        self.set_qc_local_mask(None)
        self._clear_view_selection()
        self._image_item.clear()
        # pyqtgraph 0.14 clears the input, but keeps the last QImage, its
        # optional ARGB buffers and the full index arrays for transparent pixels.
        # Drop these on explicit clear only. setImage/render rebuild them lazily.
        for name in ('qimage', '_displayBuffer', '_processingBuffer', '_imageNanLocations'):
            if getattr(self._image_item, name, None) is not None:
                setattr(self._image_item, name, None)
        self._scatter.setData([])
        self._image_shape = None
        self._matrix = None
        self._level_cache = None
        self._gain_cache = None
        self._envelope_cache = None
        if self._wiggle_item is not None:
            self._wiggle_item.setPath(QPainterPath())
            self._wiggle_item.hide()
        self._showing_elevation = False
        self._elev_axis = None
        self._elev_cache = None
        self._hide_crosshair()
        # 空态引导浮层（评审 P0-1）：替代原"只剩坐标轴 + 图内标题文案"
        self._export_title = ''
        self._plot.setTitle(None)
        self._refresh_axis_state()
        self._empty_overlay.setVisible(True)
        self._set_axes_visible(False)

    def set_acquisition_markers_visible(self, visible: bool) -> None:
        self._acquisition_markers_visible = bool(visible)
        for guide in self._event_guides:
            guide.setVisible(self._acquisition_markers_visible)
        if self._marker_view is not None:
            if visible:
                self.marker_strip.refresh_visibility()
            else:
                self.marker_strip.cancel_edit()
            self._marker_pins.hide()
            return
        self._marker_pins.setVisible(
            self._acquisition_markers_available and self._acquisition_markers_visible)

    def set_acquisition_markers(self, markers) -> None:
        """把采集标记画到绘图区下沿（只读副本；源记录永不修改）。

        Preview downsampling approximates horizontal positions between retained
        columns. The tooltip always gives the exact source row. Keep the last
        marker at the last pixel when the preview omits the source's final row.
        """
        grid = self._trace_indices
        if grid is None:
            grid = (np.arange(self._matrix.shape[1])
                    if self._matrix is not None else np.array([]))
        records, positions = [], []
        if len(grid):
            columns = np.arange(len(grid))
            for mark in (markers or ()):
                row = int(mark['trace_no'])
                records.append({
                    'trace_no': row,
                    'marker_type': str(mark.get('marker_type', 'general')),
                    'label': str(mark.get('label', '') or ''),
                })
                positions.append(float(np.interp(row - 1, grid, columns)) + 0.5)
        self._marker_pins.set_markers(records, positions)
        available = bool(records)
        self._marker_pins.setVisible(available and self._acquisition_markers_visible)
        if available != self._acquisition_markers_available:
            self._acquisition_markers_available = available
            self.sig_acquisition_markers_availability_changed.emit(available)

    def acquisition_marker_count(self) -> int:
        """当前渲染的采集标记数量（只读副本计数）。"""
        return self._marker_pins.marker_count()

    def acquisition_markers_shown(self) -> bool:
        """标记箭头当前是否可见（有标记且显示开关打开）。"""
        return self._marker_pins.shown()

    def acquisition_marker_positions(self) -> list[float]:
        """标记的显示坐标 x（列中心）；降采样预览下为近似值。"""
        return self._marker_pins.view_positions()

    def acquisition_marker_tooltip(self, index: int) -> str:
        """第 index 个标记的悬浮说明（道号为源文件行号）。"""
        return self._marker_pins.tooltip(index)

    # ------------------------------------------------------------------ 选中下游
    def _on_marker_selected(self, record) -> None:
        """``MarkerPins.sig_selection_changed`` 的订阅者：让选中真的产生作用。

        三件事：对外广播（页面层可据此同步其它面板）、把该道带进视野、
        A-scan 跟随已开启时把波形切到该道。此前这个信号无人订阅，选中
        只改箭头自己的画法，属于死 API。
        """
        self.sig_acquisition_marker_selected.emit(record)
        if record is None:
            return
        x = self._marker_pins.selected_view_position()
        if x is None:
            return
        self._reveal_marker(x)
        self._sync_ascan_to_marker(int(x))

    def _reveal_marker(self, x: float) -> None:
        """Bring an offscreen trace into the viewport without blank margins."""
        if self._image_shape is None:
            return
        vb = self._plot.vb
        xmin, xmax = vb.viewRange()[0]
        width = xmax - xmin
        if width <= 0 or xmin <= x <= xmax:
            return
        traces = self._image_shape[0]
        if not 0 <= x <= traces:
            return
        left = min(max(0., x - width / 2), max(0., traces - width))
        vb.setXRange(left, left + width, padding=0.)

    def _sync_ascan_to_marker(self, display_trace: int) -> None:
        """A-scan 跟随浮窗已开时，把波形切到选中标记所在的显示列。

        这里刻意不复用 ``_emit_point_picked``：那条路会发
        ``sig_point_picked``，选中只读标记不该往解释会话里加标注点。
        """
        if not (self._ascan_follow and self._ascan_popup is not None
                and self._matrix is not None):
            return
        image = np.asarray(self._matrix)
        if not (0 <= display_trace < image.shape[1]):
            return
        distance = (self._trace_axis_m[display_trace]
                    if self._trace_axis_m is not None
                    and display_trace < len(self._trace_axis_m) else None)
        source_trace = (int(self._trace_indices[display_trace])
                        if self._trace_indices is not None
                        and display_trace < len(self._trace_indices)
                        else display_trace)
        self._ascan_popup.show_trace(
            image[:, display_trace], trace_index=source_trace,
            distance_m=distance, axis=self._sample_axis,
            axis_label=self._sample_axis_label)

    def apply_theme(self, dark: bool) -> None:
        """深色 bg 'k'/文字 'w'；浅色 bg 'w'/文字 'k'；轴/色标/悬浮钮/十字光标同步。

        轴 pen/textPen/标签/标题走 pg_view_base.style_plot_item 统一循环；
        悬浮钮等控件配色走 control_palette 单源。
        """
        self._dark = bool(dark)
        palette = control_palette(dark)
        self._glw.setBackground(palette['plot_bg'])
        self._marker_pins.set_theme(dark)
        style_plot_item(
            self._plot, dark,
            colorbar_axis=(self._colorbar.axis
                           if self._colorbar is not None else None))
        self.marker_strip.sync_axis_title()
        self._refresh_control_palette(dark)
        # 十字光标：深色主题黄 / 浅色主题深红（图像与白底上均醒目）
        crosshair_pen = pg.mkPen(
            '#ffe135' if dark else '#c8000a',
            style=Qt.PenStyle.DashLine, width=1)
        self._vline.setPen(crosshair_pen)
        self._hline.setPen(crosshair_pen)

    def _refresh_control_palette(self, dark: bool) -> None:
        """悬浮钮配色（control_palette 单源，主题切换时重刷）。"""
        palette = control_palette(dark)
        # 悬浮钮：紧凑尺寸保留，颜色随主题（硬编码浅色会在深色下突兀）
        btn_qss = (
            f'ToolButton {{ background-color: {palette["button_bg"]}; '
            f'color: {palette["button_text"]}; '
            f'border: 1px solid {palette["border"]}; border-radius: 4px; '
            f'padding: 2px 8px; '
            f'font-size: {constants.FONT_SIZE_SECONDARY}pt; }}'
            f'ToolButton:hover {{ background-color: {palette["hover"]}; }}'
            f'ToolButton:focus {{ border: 1px solid {design_tokens.color("border_focus", dark)}; }}'
        )
        self._fullscreen_btn.setStyleSheet(btn_qss)
        for name in ('_fullscreen_fit_btn', '_fullscreen_close_btn'):
            button = getattr(self, name, None)
            if button is not None:
                button.setStyleSheet(btn_qss)
