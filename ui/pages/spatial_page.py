# -*- coding: utf-8 -*-
"""SpatialPage — 空间信息页（在线地图底图 + 高程剖面 + 三维轨迹）。

三栏 QHBoxLayout（模式照抄 processing_page）：
- 左栏 ScrollArea 固定 320px（可折叠）：卡片"测线"（多选勾选列表 + 颜色块）、
  卡片"底图"（瓦图源 ComboBox + 预下载按钮 + 进度）、卡片"投影信息"、
  卡片"三维显示"（**可折叠**，默认收起——六组控件只作用于 Trajectory3DView，
  切到非三维视图时一行都不生效却占左栏 28.8%，见 ``_build_view3d_card``）
- 中栏 stretch：无重复标题的视图卡片（SlimSegment 切换
  "平面地图 / 高程剖面 / 三维视图 / 深度切片"）
  + QStackedWidget（MapView / 高程剖面 PlotWidget / Trajectory3DView /
  DepthSliceView + 深度滑条 + 存为图层按钮）
  + 深度切片控制行（**仅"深度切片"段可见**，见 ``_sync_view_affordances``）
- 右栏 ScrollArea 固定 340px（可折叠）：卡片"测线详情" + "设为当前测线"

页面纯展示 + 发信号，不直接调 controller/backend。
"""
from __future__ import annotations

import logging
import math
from ui.pages.spatial_markers import SpatialMarkersMixin

import numpy as np
from PyQt6.QtCore import Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout, QListWidget, QStackedWidget, QVBoxLayout, QWidget,
)
from qfluentwidgets import (CaptionLabel, CheckBox, ComboBox, DoubleSpinBox,
                            PrimaryPushButton, PushButton,
                            Slider, SwitchButton)
from qfluentwidgets import FluentIcon as FIF

from ui import constants
from ui.geo_utils import coverage_statistics, format_distance, format_spacing
from ui.qt_defer import defer_call
from ui.spatial_view_sync import ViewSyncMixin
from ui.pages.spatial_context_menus import SpatialContextMenuMixin
from ui.pages.spatial_delivery import SpatialDeliveryMixin
from ui.pages.spatial_terrain import DemLoadSignals, SpatialTerrain
from ui.page_scaffold import (PanelStateMixin, make_card,
                              make_collapsible_column,
                              make_segment_card,
                              rebuild_check_list)
from ui.widgets.elevation_profile_view import ElevationProfileView
from ui.widgets.collapsible_card import make_collapsible_card
from ui.widgets.map_tiles import BASEMAP_LAYERS, DEFAULT_TILE_SOURCE
from ui.widgets.map_view import MapView
from ui.widgets.depth_slice_view import DepthSliceView
from ui.widgets.cscan_browser import CScanBrowseControls, CScanWorkspace
from ui.widgets.segment_tabs import SlimSegment
from ui.widgets.trajectory_3d_view import Trajectory3DView

logger = logging.getLogger(__name__)

# 中栏分段（SlimSegment routeKey）
_SEG_MAP = 'planMap'
_SEG_PROFILE = 'elevationProfile'
_SEG_3D = 'trajectory3d'
_SEG_DEPTH = 'depthSlice'
_SEG_CSCAN = 'cscanSlice'

# 测线颜色循环（matplotlib tab10）
_TRACK_COLORS = constants.CHART_TRACK_COLORS


def _color_icon(hex_color: str) -> QIcon:
    """12×12 纯色块图标（测线列表颜色标识）。"""
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(hex_color))
    return QIcon(pixmap)


class SpatialPage(SpatialMarkersMixin, SpatialContextMenuMixin, SpatialDeliveryMixin,
                  SpatialTerrain, ViewSyncMixin, PanelStateMixin, QWidget):
    """空间信息页面。"""

    current_line_requested = pyqtSignal(str)    # 设为当前测线（line_id）
    sensor_sync_requested = pyqtSignal(str)
    basemap_prefetch_requested = pyqtSignal()   # 预下载当前区域（页面内部已处理，供外部观测）
    depth_preview_requested = pyqtSignal(list, float)  # line_ids, cell_size_m
    save_depth_layer_requested = pyqtSignal(list, float)  # 存为图层（line_ids, cell_size_m）
    cscan_preview_invalidated = pyqtSignal()
    cscan_preview_requested = pyqtSignal(list, float, float, float, str, str)  # line_ids, slice_frac, window_frac, cell_size_m, mode, source_mode

    _PANEL_STATE_PREFIX = 'spatial'
    _AUTO_COLLAPSE_ORDER = ('right', 'left')

    def __init__(self, parent=None):
        super().__init__(parent)
        self._closed = False
        self._tracks = []            # 全量 SpatialTrack
        self._has_track_points = False
        self._tracks_by_id = {}
        self._lines_by_id = {}       # 测线记录（rtk_status 等）
        self._colors = {}            # line_id -> '#rrggbb'
        self._restoring_basemap = False
        self._last_auto_prefetch_key = None   # 自动预下载去重（包围盒+瓦图源）
        self._auto_prefetch_enabled = True     # 默认启用（受设置页开关控制，P2-4）
        self._dem_base_text = ''              # 本地 DEM 标签基础文本（覆盖提示拼接用）
        self._terrain_mode = 'online'         # 三维地形来源：online / estimated / local_dem
        self._restoring_terrain = False       # 恢复/程序化设置地形来源下拉时屏蔽信号
        self._depth_payload_line_ids = []     # 深度切片预览请求的 line_ids（存图层回发用）
        self._depth_cell_size_m = 1.0         # 深度切片网格 cell_size_m（存图层回发用）
        self._cscan_matrices = {}             # C 扫测线缓存 {line_id: 2D np.ndarray}
        self._cscan_meta = {}                 # C 扫物理轴元数据 {line_id: dict}
        self._cscan_env_cache = {}            # C 扫 Hilbert 包络缓存
        self._cscan_pending_key = None
        self._cscan_browse_lock_pending = False
        self._cscan_locked_levels = None      # C 扫锁定色标 (vmin, vmax)
        # 延后重绘：_refresh_views 只同步重绘可见视图，其余记在这里，
        # 切段/切页可见时由 _flush_dirty_view 补齐（见 _refresh_views 注释）
        self._dirty_views: set[str] = set()
        self._view_data = ([], {})            # (tracks, colors) 最近一次数据快照
        # 数据指纹去重（数据没变不重复 set_tracks）：状态与方法在 ViewSyncMixin
        self._init_view_sync()
        self._sm = None                       # 共享 SettingsManager（主窗口注入，唯一写者）
        self._dem_pool = QThreadPool(self)    # 本地 DEM 解析（大文件不冻结 GUI 线程）
        self._dem_pool.setMaxThreadCount(1)
        self._dem_load_signals = DemLoadSignals(self)
        self._dem_load_signals.finished.connect(self._on_dem_loaded)
        self._dem_load_generation = 0         # DEM 加载代次（旧任务回包丢弃）
        self._pending_dem_auto = False        # 在途 DEM 加载是否启动自动加载（失败处理不同）

        self._build_ui()
        self._connect_internal()
        self._update_track_empty_state()
        self._refresh_crs_card()
        self._refresh_detail()
        self._refresh_coverage_statistics()
        self._restore_state()

    # ============================================================ 设置注入
    def set_settings_manager(self, sm) -> None:
        """注入主窗口共享的 SettingsManager 并恢复页面状态。

        页面不再自行构造 SettingsManager：两页相继 save 曾互相覆盖
        （各自写"构造时快照合并后的全量 dict"），共享实例成为唯一写者后
        读-改-写竞态消除。未注入时页面保持默认状态、不写盘。
        """
        self._sm = sm
        self._restore_state()

    def _persist_setting(self, key: str, value) -> None:
        """写设置：共享实例为唯一写者；未注入（如单元测试）时静默跳过。"""
        sm = self._sm
        if sm is None:
            return
        sm.set(key, value)
        sm.save()

    # ============================================================ 面板状态
    def _restore_state(self) -> None:
        """恢复折叠状态 + 底图源选择（共享实例注入后生效；未注入不读盘）。"""
        self._restore_panel_state()
        sm = self._sm
        if sm is None or sm.get('spatial_right_collapsed') is None:
            self._right_panel.set_collapsed(True, animate=False)
        if sm is None:
            return
        source = str(sm.get('spatial_basemap_source', DEFAULT_TILE_SOURCE))
        if source not in BASEMAP_LAYERS:
            source = DEFAULT_TILE_SOURCE
        self._restoring_basemap = True
        try:
            index = self._basemap_combo.findData(source)
            if index >= 0:
                self._basemap_combo.setCurrentIndex(index)
            self._map_view.set_source(source)
        finally:
            self._restoring_basemap = False
        self._auto_load_dem()
        mode = str(sm.get('spatial_terrain_source', 'online') or 'online')
        if mode not in ('online', 'estimated', 'local_dem'):
            mode = 'online'
        if mode == 'local_dem' and not self._3d_dem_clear_btn.isEnabled():
            mode = 'online'   # 上次导入的 DEM 文件已丢失，回退在线下载
        self._set_terrain_mode(mode, persist=False)

    # ============================================================ UI 构建
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(8)
        self._build_spatial_header(root)

        columns = QHBoxLayout()
        columns.setSpacing(8)
        root.addLayout(columns, 1)

        self._build_left_column(columns)
        self._build_middle_column(columns)
        self._build_right_column(columns)

    def _build_left_column(self, columns: QHBoxLayout) -> None:
        """左栏（展开 320px，可折叠）：测线列表 / 底图 / 投影信息 / 三维显示。"""
        self._left_panel, left_layout = make_collapsible_column(
            'left', constants.SIDE_TOOL_WIDTH, parent=self)
        columns.addWidget(self._left_panel)

        lines_card, lines_layout = make_card('测线')
        self._line_list = QListWidget(lines_card)
        self._line_list.setMinimumHeight(180)
        lines_layout.addWidget(self._line_list, 1)
        left_layout.addWidget(lines_card, 1)

        basemap_card, basemap_layout = make_card('底图')
        source_row = QHBoxLayout()
        source_row.setSpacing(constants.CARD_SPACING)
        self._basemap_combo = ComboBox(basemap_card)
        for key, (display, _base, _overlay) in BASEMAP_LAYERS.items():
            self._basemap_combo.addItem(display, userData=key)
        source_row.addWidget(self._basemap_combo, 1)
        basemap_layout.addLayout(source_row)
        self._prefetch_btn = PushButton('预下载测线区域', basemap_card, FIF.DOWNLOAD)
        basemap_layout.addWidget(self._prefetch_btn)
        self._prefetch_view_btn = PushButton('下载当前范围底图', basemap_card)
        basemap_layout.addWidget(self._prefetch_view_btn)
        self._prefetch_label = CaptionLabel('', basemap_card)
        self._prefetch_label.setWordWrap(True)
        basemap_layout.addWidget(self._prefetch_label)
        left_layout.addWidget(basemap_card)

        crs_card, crs_layout = make_card('投影信息')
        self._crs_card = crs_card
        self._crs_label = CaptionLabel('', crs_card)
        self._crs_label.setWordWrap(True)
        crs_layout.addWidget(self._crs_label)
        left_layout.addWidget(crs_card)
        left_layout.addWidget(self._build_view3d_card())
        left_layout.addStretch(1)

    def _build_view3d_card(self) -> QWidget:
        """左栏「三维显示」卡：垂直夸张 / 贴地 / 影像 / 地形来源 / 本地 DEM。

        单独成方法而非并入 :meth:`_build_left_column`——它一行行堆的是五组
        独立设置（各有 tooltip 解释），混进左栏装配流里会把「摆控件」这件
        机械事淹没。

        **可折叠**（2026-10-06）：这五组控件全部只连 ``_3d_view``
        （见 ``_connect_internal``），在平面地图 / 高程剖面 / 深度切片视图下
        一行都不生效，却实测占左栏 260px = 28.8%。默认收成一行标题，切到
        三维视图时自动展开（``_switch_view``），也可手动点标题旁 chevron。

        折叠走 ``setVisible`` 而非重建控件，所以 ``DoubleSpinBox`` 的值与
        ``SwitchButton`` 的开关态天然保留——不需要额外持久化。
        """
        view3d_card, view3d_layout = make_collapsible_card(
            '三维显示', parent=self, collapsed=True)
        self._view3d_card = view3d_card
        exag_row = QHBoxLayout()
        exag_row.setSpacing(constants.CARD_SPACING)
        exag_label = CaptionLabel('垂直夸张:', view3d_card)
        exag_label.setMinimumWidth(60)
        exag_row.addWidget(exag_label)
        self._3d_exag_spin = DoubleSpinBox(view3d_card)
        self._3d_exag_spin.setRange(0.5, 5.0)
        self._3d_exag_spin.setSingleStep(0.5)
        self._3d_exag_spin.setValue(1.0)
        self._3d_exag_spin.setSuffix(' x')
        exag_row.addWidget(self._3d_exag_spin, 1)
        view3d_layout.addLayout(exag_row)
        drape_row = QHBoxLayout()
        drape_row.setSpacing(constants.CARD_SPACING)
        drape_label = CaptionLabel('测线贴地:', view3d_card)
        drape_label.setMinimumWidth(60)
        drape_label.setToolTip('开：测线高程从地形采样（抑制 RTK 高程噪声）；关：原始 GPS 高程')
        drape_row.addWidget(drape_label)
        self._3d_drape_switch = SwitchButton(view3d_card)
        drape_row.addWidget(self._3d_drape_switch, 1)
        view3d_layout.addLayout(drape_row)
        imagery_row = QHBoxLayout()
        imagery_row.setSpacing(constants.CARD_SPACING)
        imagery_label = CaptionLabel('影像贴图:', view3d_card)
        imagery_label.setMinimumWidth(60)
        imagery_label.setToolTip('开：地形表面贴卫星影像；关：高程色表')
        imagery_row.addWidget(imagery_label)
        self._3d_imagery_switch = SwitchButton(view3d_card)
        self._3d_imagery_switch.setChecked(True)
        imagery_row.addWidget(self._3d_imagery_switch, 1)
        view3d_layout.addLayout(imagery_row)
        fence_row = QHBoxLayout()
        fence_row.setSpacing(constants.CARD_SPACING)
        fence_label = CaptionLabel('B扫栅栏:', view3d_card)
        fence_label.setMinimumWidth(60)
        fence_label.setToolTip('开：在三维轨迹下方垂直悬挂 B-Scan 剖面幕布；关：仅显示测线轨迹')
        fence_row.addWidget(fence_label)
        self._3d_fence_switch = SwitchButton(view3d_card)
        self._3d_fence_switch.setChecked(True)
        fence_row.addWidget(self._3d_fence_switch, 1)
        view3d_layout.addLayout(fence_row)
        slice_row = QHBoxLayout()
        slice_row.setSpacing(constants.CARD_SPACING)
        slice_label = CaptionLabel('水平切片:', view3d_card)
        slice_label.setMinimumWidth(60)
        slice_label.setToolTip('开：将当前 C 扫水平切片同步投影到三维视图对应深度面')
        slice_row.addWidget(slice_label)
        self._3d_slice_switch = SwitchButton(view3d_card)
        self._3d_slice_switch.setChecked(True)
        slice_row.addWidget(self._3d_slice_switch, 1)
        view3d_layout.addLayout(slice_row)
        opacity_row = QHBoxLayout()
        opacity_row.setSpacing(constants.CARD_SPACING)
        opacity_label = CaptionLabel('栅栏透明:', view3d_card)
        opacity_label.setMinimumWidth(60)
        opacity_label.setToolTip('调节三维 B-Scan 栅栏幕布不透明度，便于透视交叉测线与水平切片')
        opacity_row.addWidget(opacity_label)
        self._3d_fence_opacity_slider = Slider(Qt.Orientation.Horizontal, view3d_card)
        self._3d_fence_opacity_slider.setRange(15, 100)
        self._3d_fence_opacity_slider.setValue(88)
        opacity_row.addWidget(self._3d_fence_opacity_slider, 1)
        self._3d_fence_opacity_label = CaptionLabel('88%', view3d_card)
        self._3d_fence_opacity_label.setMinimumWidth(34)
        opacity_row.addWidget(self._3d_fence_opacity_label)
        view3d_layout.addLayout(opacity_row)
        slice_pos_row = QHBoxLayout()
        slice_pos_row.setSpacing(constants.CARD_SPACING)
        slice_pos_label = CaptionLabel('切片层位:', view3d_card)
        slice_pos_label.setMinimumWidth(60)
        slice_pos_label.setToolTip('与 C 扫层位滑块双向同步，可在三维视图内直接上下扫水平切片')
        slice_pos_row.addWidget(slice_pos_label)
        self._3d_slice_slider = Slider(Qt.Orientation.Horizontal, view3d_card)
        self._3d_slice_slider.setRange(0, 100)
        self._3d_slice_slider.setValue(50)
        slice_pos_row.addWidget(self._3d_slice_slider, 1)
        self._3d_slice_value_label = CaptionLabel('50%', view3d_card)
        self._3d_slice_value_label.setMinimumWidth(34)
        slice_pos_row.addWidget(self._3d_slice_value_label)
        view3d_layout.addLayout(slice_pos_row)
        vmax_row = QHBoxLayout()
        vmax_row.setSpacing(constants.CARD_SPACING)
        vmax_label = CaptionLabel('统一色标:', view3d_card)
        vmax_label.setMinimumWidth(60)
        vmax_label.setToolTip('开：多条测线 B-Scan 栅栏共用全局 98 分位色标；关：各测线独立归一化')
        vmax_row.addWidget(vmax_label)
        self._3d_shared_vmax_switch = SwitchButton(view3d_card)
        self._3d_shared_vmax_switch.setChecked(True)
        vmax_row.addWidget(self._3d_shared_vmax_switch, 1)
        view3d_layout.addLayout(vmax_row)
        terrain_row = QHBoxLayout()
        terrain_row.setSpacing(constants.CARD_SPACING)
        terrain_label = CaptionLabel('地形来源:', view3d_card)
        terrain_label.setMinimumWidth(60)
        terrain_label.setToolTip(
            '在线下载：联网获取全球高程瓦片（默认）；\n'
            '测线数据估算：地表高程 = 轨迹海拔 − 离地高度，无需联网，仅为近似；\n'
            '本地 DEM：使用导入的 Global Mapper 等 XYZ 格网')
        terrain_row.addWidget(terrain_label)
        self._3d_terrain_combo = ComboBox(view3d_card)
        self._3d_terrain_combo.addItem('在线下载', userData='online')
        self._3d_terrain_combo.addItem('测线数据估算', userData='estimated')
        self._3d_terrain_combo.addItem('本地 DEM', userData='local_dem')
        terrain_row.addWidget(self._3d_terrain_combo, 1)
        view3d_layout.addLayout(terrain_row)
        dem_row = QHBoxLayout()
        dem_row.setSpacing(constants.CARD_SPACING)
        dem_label = CaptionLabel('本地 DEM:', view3d_card)
        dem_label.setMinimumWidth(60)
        dem_label.setToolTip(
            '导入 Global Mapper 等导出的 WGS84 经纬度 XYZ 格网，\n'
            '三维地形优先使用本地数据，不再在线下载高程')
        dem_row.addWidget(dem_label)
        self._3d_dem_btn = PushButton('导入…', view3d_card, FIF.FOLDER)
        dem_row.addWidget(self._3d_dem_btn)
        self._3d_dem_clear_btn = PushButton('清除', view3d_card, FIF.CLOSE)
        self._3d_dem_clear_btn.setEnabled(False)
        dem_row.addWidget(self._3d_dem_clear_btn)
        dem_row.addStretch(1)
        view3d_layout.addLayout(dem_row)
        self._3d_dem_label = CaptionLabel('', view3d_card)
        self._3d_dem_label.setWordWrap(True)
        view3d_layout.addWidget(self._3d_dem_label)
        return view3d_card

    def _build_middle_column(self, columns: QHBoxLayout) -> None:
        """中栏（stretch）：视图切换段控件 + 四视图栈 + 深度切片控制行。"""
        middle = QWidget(self)
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.setSpacing(constants.PAGE_SPACING)
        columns.addWidget(middle, 1)

        self._view_segment = SlimSegment(self)
        self._view_segment.addItem(
            _SEG_MAP, '平面地图', onClick=lambda: self._switch_view(_SEG_MAP))
        self._view_segment.addItem(
            _SEG_PROFILE, '航高剖面', onClick=lambda: self._switch_view(_SEG_PROFILE))
        self._view_segment.addItem(
            _SEG_3D, '三维视图', onClick=lambda: self._switch_view(_SEG_3D))
        self._view_segment.addItem(
            _SEG_DEPTH, '界面深度网格', onClick=lambda: self._switch_view(_SEG_DEPTH))
        self._view_segment.addItem(
            _SEG_CSCAN, 'C扫切片', onClick=lambda: self._switch_view(_SEG_CSCAN))
        self._view_segment.setCurrentItem(_SEG_MAP)
        view_card, view_layout = make_segment_card(
            '', self._view_segment, parent=self)

        view_layout.setContentsMargins(4, 4, 4, 4)
        view_layout.setSpacing(4)
        self._view_stack = QStackedWidget(view_card)
        self._map_view = MapView(view_card)
        self._map_view.sync_track_button.clicked.connect(self._request_missing_track_sync)
        self._map_view.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        self._profile_view = ElevationProfileView(view_card)
        self._profile_view.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        self._3d_view = Trajectory3DView(view_card)
        self._3d_view.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        self._depth_view = DepthSliceView(view_card)
        self._depth_view.setMinimumHeight(constants.PREVIEW_MIN_HEIGHT)
        self._cscan_view = DepthSliceView(
            view_card, empty_title='\u6682\u65e0 C \u626b\u5207\u7247',
            empty_hint='\u52fe\u9009\u6d4b\u7ebf\u5e76\u751f\u6210\u5207\u7247\u540e\u663e\u793a\u6570\u636e', stop_axis_at_tick=False)
        self._cscan_workspace = CScanWorkspace(self._cscan_view, view_card)
        self._view_stack.addWidget(self._map_view)
        self._view_stack.addWidget(self._profile_view)
        self._view_stack.addWidget(self._3d_view)
        self._view_stack.addWidget(self._depth_view)
        self._view_stack.addWidget(self._cscan_workspace)
        view_layout.addWidget(self._view_stack, 1)

        # 深度切片控制行：深度滑条（0.01m 步进，整数 ×100 映射）+ 数值 + 存为图层
        # 整行装进一个 QWidget 外壳（``_depth_row_widget``）：裸 QHBoxLayout
        # 没有 setVisible，无法随视图切换显隐（见 _sync_view_affordances）。
        self._depth_row_widget = QWidget(view_card)
        self._depth_row_widget.setObjectName('depthRow')
        self._depth_row_widget.setStyleSheet(
            'QWidget#depthRow { background-color: transparent; }')
        depth_row = QHBoxLayout(self._depth_row_widget)
        depth_row.setContentsMargins(0, 0, 0, 0)
        depth_row.setSpacing(constants.CARD_SPACING)
        self._depth_slider = Slider(Qt.Orientation.Horizontal,
                                    self._depth_row_widget)
        self._depth_slider.setRange(0, 0)
        self._depth_slider.setValue(0)
        self._depth_value_label = CaptionLabel('深度: --', self._depth_row_widget)
        self._depth_value_label.setMinimumWidth(96)
        self._depth_save_btn = PushButton('存为图层', self._depth_row_widget)
        self._depth_save_btn.setEnabled(False)
        self._depth_cell_spin = DoubleSpinBox(self._depth_row_widget)
        self._depth_cell_spin.setRange(0.05, 1000.0)
        self._depth_cell_spin.setDecimals(2)
        self._depth_cell_spin.setSingleStep(0.25)
        self._depth_cell_spin.setValue(1.0)
        self._depth_cell_spin.setSuffix(' m')
        self._depth_cell_spin.setToolTip('每个网格单元的边长')
        depth_row.addWidget(CaptionLabel('网格尺寸', self._depth_row_widget))
        depth_row.addWidget(self._depth_cell_spin)
        depth_row.addWidget(CaptionLabel('等深线', self._depth_row_widget))
        depth_row.addWidget(self._depth_slider, 1)
        depth_row.addWidget(self._depth_value_label)
        depth_row.addWidget(self._depth_save_btn)
        view_layout.addWidget(self._depth_row_widget)
        # 初始态：只有深度切片视图用得到它（默认段是平面地图）
        self._depth_row_widget.setVisible(False)

        # C 扫（水平时间/深度切片）控制行：网格尺寸 + 聚合 + 层位滑条 + 窗厚 + 刷新
        self._cscan_row_widget = QWidget(view_card)
        self._cscan_row_widget.setObjectName('cscanRow')
        self._cscan_row_widget.setStyleSheet(
            'QWidget#cscanRow { background-color: transparent; }')
        cscan_outer = QVBoxLayout(self._cscan_row_widget)
        cscan_outer.setContentsMargins(0, 0, 0, 0)
        cscan_outer.setSpacing(4)
        cscan_row1 = QHBoxLayout()
        cscan_row1.setContentsMargins(0, 0, 0, 0)
        cscan_row1.setSpacing(constants.CARD_SPACING)
        cscan_row2 = QHBoxLayout()
        cscan_row2.setContentsMargins(0, 0, 0, 0)
        cscan_row2.setSpacing(constants.CARD_SPACING)
        self._cscan_source_combo = ComboBox(self._cscan_row_widget)
        self._cscan_source_combo.addItem('最新产物', userData='latest_artifact')
        self._cscan_source_combo.addItem('原始测线', userData='raw')
        self._cscan_cell_spin = DoubleSpinBox(self._cscan_row_widget)
        self._cscan_cell_spin.setRange(0.1, 100.0)
        self._cscan_cell_spin.setDecimals(2)
        self._cscan_cell_spin.setSingleStep(0.25)
        self._cscan_cell_spin.setValue(1.0)
        self._cscan_cell_spin.setSuffix(' m')
        self._cscan_mode_combo = ComboBox(self._cscan_row_widget)
        for text, key in (('RMS 能量', 'rms'), ('最大振幅', 'max_abs'), ('平均绝对值', 'mean_abs')):
            self._cscan_mode_combo.addItem(text, userData=key)
        self._cscan_window_spin = DoubleSpinBox(self._cscan_row_widget)
        self._cscan_window_spin.setRange(1.0, 20.0)
        self._cscan_window_spin.setDecimals(1)
        self._cscan_window_spin.setSingleStep(1.0)
        self._cscan_window_spin.setValue(4.0)
        self._cscan_window_spin.setSuffix(' %')
        self._cscan_slider = Slider(Qt.Orientation.Horizontal, self._cscan_row_widget)
        self._cscan_slider.setRange(0, 100)
        self._cscan_slider.setValue(50)
        self._cscan_value_label = CaptionLabel('层位: 50%', self._cscan_row_widget)
        self._cscan_value_label.setMinimumWidth(128)
        self._cscan_refresh_btn = PushButton('生成切片', self._cscan_row_widget)
        self._cscan_env_chk = CheckBox('包络', self._cscan_row_widget)
        self._cscan_norm_chk = CheckBox('线均衡', self._cscan_row_widget)
        self._cscan_smooth_chk = CheckBox('去条带', self._cscan_row_widget)
        self._cscan_smooth_chk.setChecked(True)
        self._cscan_lock_chk = CheckBox('锁定色标', self._cscan_row_widget)
        cscan_row1.addWidget(CaptionLabel('来源', self._cscan_row_widget))
        cscan_row1.addWidget(self._cscan_source_combo)
        cscan_row1.addWidget(CaptionLabel('网格', self._cscan_row_widget))
        cscan_row1.addWidget(self._cscan_cell_spin)
        cscan_row1.addWidget(CaptionLabel('聚合', self._cscan_row_widget))
        cscan_row1.addWidget(self._cscan_mode_combo)
        cscan_row1.addWidget(CaptionLabel('窗厚', self._cscan_row_widget))
        cscan_row1.addWidget(self._cscan_window_spin)
        cscan_row1.addStretch(1)
        cscan_row1.addWidget(self._cscan_refresh_btn)
        cscan_row2.addWidget(CaptionLabel('层位', self._cscan_row_widget))
        cscan_row2.addWidget(self._cscan_slider, 1)
        cscan_row2.addWidget(self._cscan_value_label)
        cscan_row2.addWidget(self._cscan_env_chk)
        cscan_row2.addWidget(self._cscan_norm_chk)
        cscan_row2.addWidget(self._cscan_smooth_chk)
        cscan_row2.addWidget(self._cscan_lock_chk)
        cscan_outer.addLayout(cscan_row1)
        cscan_outer.addLayout(cscan_row2)
        self._cscan_browse_controls = CScanBrowseControls(self._cscan_slider, self._cscan_row_widget)
        cscan_outer.addWidget(self._cscan_browse_controls)
        view_layout.addWidget(self._cscan_row_widget)
        self._cscan_row_widget.setVisible(False)
        middle_layout.addWidget(view_card, 1)

    def _build_right_column(self, columns: QHBoxLayout) -> None:
        """右栏（展开 340px，可折叠）：测线详情 + 项目覆盖统计。

        两卡按内容高度贴顶排列，空白由末尾 stretch 统一推到栏底（2026-10-06
        由「各占一半高度」改回，原因见下方注释）。
        """
        self._right_panel, right_layout = make_collapsible_column(
            'right', constants.SIDE_FORM_WIDTH, parent=self)
        columns.addWidget(self._right_panel)
        right_layout = self._build_spatial_delivery(right_layout, _SEG_MAP)

        detail_card, detail_layout = make_card('测线详情')
        self._detail_card = detail_card
        from PyQt6.QtGui import QFont
        mono_val = QFont()
        mono_val.setFamilies(list(constants.FONT_MONO_STACK))
        mono_val.setPointSize(constants.FONT_SIZE_SECONDARY)
        self._detail_labels = {}
        for key, title in (('name', '名称'), ('traces', '道数'),
                           ('elevation', '高程范围'), ('rtk', 'RTK状态'),
                           ('crs', '坐标系')):
            row = QHBoxLayout()
            row.setSpacing(constants.CARD_SPACING)
            title_label = CaptionLabel(f'{title}:', detail_card)
            title_label.setMinimumWidth(70)
            row.addWidget(title_label)
            value_label = CaptionLabel('--', detail_card)
            value_label.setWordWrap(True)
            if key in ('traces', 'elevation'):
                value_label.setFont(mono_val)
            row.addWidget(value_label, 1)
            detail_layout.addLayout(row)
            self._detail_labels[key] = value_label
        self._set_current_btn = PrimaryPushButton(
            '设为当前测线', detail_card, FIF.ACCEPT)
        self._set_current_btn.setEnabled(False)
        detail_layout.addWidget(self._set_current_btn)

        coverage_card, coverage_layout = make_card('项目覆盖统计')
        self._coverage_card = coverage_card
        self._coverage_labels = {}
        for key, title in (('tracks', '含轨迹测线'), ('points', '轨迹点数'),
                           ('length', '总里程'), ('spacing', '平均点距')):
            row = QHBoxLayout()
            row.setSpacing(constants.CARD_SPACING)
            title_label = CaptionLabel(f'{title}:', coverage_card)
            title_label.setMinimumWidth(88)
            row.addWidget(title_label)
            value_label = CaptionLabel('--', coverage_card)
            value_label.setFont(mono_val)
            value_label.setWordWrap(True)
            row.addWidget(value_label, 1)
            coverage_layout.addLayout(row)
            self._coverage_labels[key] = value_label
        # 两卡按内容高度贴顶排列，空白统一由末尾 stretch 推到栏底。
        # 此前给两张卡各addWidget(card, 1) 平分高度，实测每卡 443px 而内容
        # 只有 172 / 147px —— 空白 61% / 67% 且被卡片边框切成两块，视觉上
        # 比「一整块底部留白」更像断裂（注释里担心的正是这个，但平分高度
        # 并没有解决它，只是把它均匀复制了两份）。
        right_layout.addWidget(detail_card)
        right_layout.addWidget(coverage_card)
        right_layout.addStretch(1)
    # ============================================================ 内部接线
    def _connect_internal(self) -> None:
        self._bind_line_context(_SEG_MAP)
        self._line_list.itemChanged.connect(self._on_line_check_changed)
        self._line_list.currentItemChanged.connect(self._on_line_selected)
        self._basemap_combo.currentIndexChanged.connect(self._on_basemap_changed)
        self._prefetch_btn.clicked.connect(self._on_prefetch_clicked)
        self._prefetch_view_btn.clicked.connect(self._on_prefetch_view_clicked)
        self._map_view.prefetch_progress.connect(self._on_prefetch_progress)
        self._set_current_btn.clicked.connect(self._on_set_current_clicked)
        self._3d_exag_spin.valueChanged.connect(
            self._3d_view.set_vertical_exaggeration)
        self._3d_drape_switch.checkedChanged.connect(
            self._3d_view.set_track_drape)
        self._3d_imagery_switch.checkedChanged.connect(
            self._3d_view.set_imagery_enabled)
        self._3d_fence_switch.checkedChanged.connect(
            self._3d_view.set_fence_visible)
        self._3d_slice_switch.checkedChanged.connect(
            self._3d_view.set_slice_visible)
        self._3d_fence_opacity_slider.valueChanged.connect(
            self._on_3d_fence_opacity_changed)
        self._3d_slice_slider.valueChanged.connect(
            self._on_3d_slice_slider_changed)
        self._3d_shared_vmax_switch.checkedChanged.connect(
            lambda _checked: self._sync_3d_fences_from_cscan())
        self._3d_terrain_combo.currentIndexChanged.connect(
            self._on_terrain_source_changed)
        self._3d_dem_btn.clicked.connect(self._on_import_dem_clicked)
        self._3d_dem_clear_btn.clicked.connect(self._on_clear_dem_clicked)
        self._3d_view.local_dem_notice.connect(self._on_dem_notice)
        self._depth_slider.valueChanged.connect(self._on_depth_slider_changed)
        self._depth_cell_spin.valueChanged.connect(self._on_depth_cell_changed)
        self._depth_save_btn.clicked.connect(self._on_save_depth_layer_clicked)
        self._cscan_source_combo.currentIndexChanged.connect(lambda _idx: self._request_cscan_preview())
        self._cscan_slider.valueChanged.connect(self._on_cscan_slider_changed)
        self._cscan_mode_combo.currentIndexChanged.connect(lambda _idx: self._recompute_cscan_slice())
        self._cscan_window_spin.valueChanged.connect(lambda _val: self._recompute_cscan_slice())
        self._cscan_cell_spin.valueChanged.connect(lambda _val: self._recompute_cscan_slice())
        self._cscan_refresh_btn.clicked.connect(self._request_cscan_preview)
        self._cscan_env_chk.stateChanged.connect(lambda _state: self._recompute_cscan_slice())
        self._cscan_norm_chk.stateChanged.connect(lambda _state: self._recompute_cscan_slice())
        self._cscan_smooth_chk.stateChanged.connect(lambda _state: self._recompute_cscan_slice())
        self._cscan_lock_chk.stateChanged.connect(self._on_cscan_lock_toggled)
        self._cscan_browse_controls.lock_requested.connect(self._lock_cscan_browse_levels)
        self._cscan_browse_controls.references_toggled.connect(self._cscan_workspace.set_references_visible)
        self._cscan_workspace.seek_requested.connect(self._cscan_browse_controls.seek)
        self._left_panel.sig_collapsed.connect(
            lambda collapsed: self._on_side_panel_collapsed('left', collapsed))
        self._right_panel.sig_collapsed.connect(
            lambda collapsed: self._on_side_panel_collapsed('right', collapsed))

    # ============================================================ 公共接口（供主窗口接线）
    def toggle_side_panels(self) -> None:
        """B-Scan 工具条「⤢ 铺满」：两栏都收起则展开、否则全部收起。"""
        collapse = not (self._left_panel.is_collapsed()
                        and self._right_panel.is_collapsed())
        self._left_panel.set_collapsed(collapse)
        self._right_panel.set_collapsed(collapse)

    def set_tracks(self, tracks: list) -> None:
        """空间轨迹列表（SpatialTrack，鸭子类型取属性）。"""
        previous_tracks = tuple(id(t) for t in self._checked_tracks())
        self._line_context.close()
        self._tracks = list(tracks or [])
        self._refresh_coverage_statistics()
        self._tracks_by_id = {}
        self._colors = {}
        for index, track in enumerate(self._tracks):
            line_id = str(getattr(track, 'line_id', '') or '')
            if not line_id:
                continue
            self._tracks_by_id[line_id] = track
            self._colors[line_id] = _TRACK_COLORS[index % len(_TRACK_COLORS)]

        # 重建勾选列表（默认全选，保持已有勾选状态）
        rebuild_check_list(
            self._line_list, self._tracks,
            key_fn=lambda track: str(getattr(track, 'line_id', '') or ''),
            text_fn=lambda track: (
                str(getattr(track, 'name', '') or '')
                or str(getattr(track, 'line_id', '') or '')),
            default_checked=True,
            icon_fn=lambda track: _color_icon(
                self._colors[str(getattr(track, 'line_id', '') or '')]))

        self._update_track_empty_state()

        self._refresh_views()
        self._refresh_detail()
        if previous_tracks != tuple(id(t) for t in self._checked_tracks()):
            self.clear_cscan_grid()
            if self._active_view_key() == _SEG_CSCAN:
                self._request_cscan_preview()
        # 轨迹就绪后自动预下载测线所在地理区域（延迟执行，等视图 fit 完成）
        self._defer(self._auto_prefetch_tracks, 800)

    def _defer(self, fn, delay_ms: int = 0) -> None:
        """owned 单发 QTimer（见 ui.qt_defer.defer_call）：页销毁回调失效。"""
        defer_call(self, fn, delay_ms)

    def set_lines(self, lines: list) -> None:
        """测线记录列表（取 line_id/name/rtk_status 等，鸭子类型）。"""
        self._lines_by_id = {}
        for line in lines or []:
            line_id = str(getattr(line, 'line_id', '') or '')
            if line_id:
                self._lines_by_id[line_id] = line
        self._update_track_empty_state()
        self._refresh_detail()

    def _update_track_empty_state(self) -> None:
        self._line_list.parentWidget().setVisible(self._has_track_points)
        self._prefetch_btn.setEnabled(self._has_track_points)
        self._prefetch_btn.setToolTip('' if self._has_track_points else '需要测线定位轨迹')
        if not self._lines_by_id and not self._tracks:
            message = '暂无测线'
        elif self._has_track_points and not self._checked_tracks():
            message = '未显示任何测线'
        else:
            line_id = next(iter(self._lines_by_id)) if len(self._lines_by_id) == 1 else ''
            message = f'{line_id} 缺少定位轨迹' if line_id else '测线缺少定位轨迹'
        self._map_view.set_empty_message(message, can_sync=self._can_offer_track_sync())

    def _can_offer_track_sync(self) -> bool:
        return bool(self._lines_by_id and not self._has_track_points and not self.delivery_tools._read_only)

    def _request_missing_track_sync(self) -> None:
        if self._can_offer_track_sync():
            line_id = self._selected_line_id()
            if not line_id and len(self._lines_by_id) == 1:
                line_id = next(iter(self._lines_by_id))
            self.sensor_sync_requested.emit(line_id)

    def set_depth_grid(self, payload: dict, line_ids: list,
                       cell_size_m: float) -> None:
        """接收界面深度切片预览 payload（interface_depth_preview 返回值）。

        line_ids/cell_size_m 为发起预览时的请求参数，"存为图层"时原样回发。
        载入视图 + 滑条范围（0.01m 步进，整数 ×100 映射）+ 默认切片取
        深度范围中值；有数据后启用"存为图层"。
        """
        matrix = payload.get('matrix') if isinstance(payload, dict) else None
        if matrix is None:
            self.clear_depth_grid()
            return
        # ⚠️ **先校验、后落地**（2026-10-07 P0-2修复）。原实现先 set_grid 写入
        # 视图，再读 depth_min_m/max_m：缺键时 float(None) 抛 TypeError，而
        # clear_depth_grid 在异常之后 —— 于是留下"矩阵是本次的、滑条 range 与
        # 存为图层按钮是上一次"的混合态，用户看不出任何异常。
        # 现在把全部标量解析与校验提到落地之前，任一不合法就整体拒绝。
        try:
            dmin = float(payload['depth_min_m'])
            dmax = float(payload['depth_max_m'])
            x_origin = float(payload['x_origin_m'])
            y_origin = float(payload['y_origin_m'])
            cell = float(cell_size_m or 1.0)
        except (KeyError, TypeError, ValueError):
            self.clear_depth_grid()
            return
        if not (math.isfinite(dmin) and math.isfinite(dmax)
                and math.isfinite(x_origin) and math.isfinite(y_origin)
                and math.isfinite(cell) and cell > 0.0):
            self.clear_depth_grid()
            return

        self._depth_payload_line_ids = [str(x) for x in line_ids or []]
        self._depth_cell_size_m = cell
        self._depth_cell_spin.blockSignals(True)
        self._depth_cell_spin.setValue(cell)
        self._depth_cell_spin.blockSignals(False)
        self._depth_view.set_grid(
            matrix,
            x_origin_m=x_origin,
            y_origin_m=y_origin,
            cell_size_m=cell,
            attribute=str(payload.get('attribute') or '界面深度切片'))
        lo, hi = int(round(dmin * 100.0)), int(round(dmax * 100.0))
        if hi <= lo:
            hi = lo + 1
        self._depth_slider.blockSignals(True)
        self._depth_slider.setRange(lo, hi)
        self._depth_slider.setValue((lo + hi) // 2)
        self._depth_slider.blockSignals(False)
        self._on_depth_slider_changed((lo + hi) // 2)
        self._depth_save_btn.setEnabled(True)

    def clear_depth_grid(self) -> None:
        """清空深度切片视图与控制状态（预览失败/项目切换时）。"""
        self._depth_payload_line_ids = []
        self._depth_view.clear_grid()
        self._depth_slider.blockSignals(True)
        self._depth_slider.setRange(0, 0)
        self._depth_slider.setValue(0)
        self._depth_slider.blockSignals(False)
        self._depth_value_label.setText('深度: --')
        self._depth_save_btn.setEnabled(False)

    def set_cscan_matrices(self, matrices_by_line: dict,
                           meta_by_line: dict | None = None) -> None:
        """缓存当前勾选测线的 2D 矩阵与物理轴元数据，并立即重算 C 扫切片。"""
        self._cscan_pending_key = None
        self._cscan_refresh_btn.setEnabled(True)
        self._cscan_matrices = dict(matrices_by_line or {})
        self._cscan_meta = dict(meta_by_line or {})
        self._cscan_env_cache = {}
        names = {str(t.line_id): str(getattr(t, 'name', '') or t.line_id)
                 for t in self._checked_tracks()}
        self._cscan_workspace.set_sources(self._cscan_matrices, self._cscan_meta, names)
        self._cscan_browse_controls.set_available(bool(self._cscan_matrices))
        self._sync_3d_fences_from_cscan()
        self._recompute_cscan_slice()

    def _estimate_line_depth_m(self, line_id: str) -> float:
        meta = self._cscan_meta.get(line_id) or {}
        depth_max = float(meta.get('depth_max_m') or 0.0)
        if math.isfinite(depth_max) and depth_max > 0.0:
            return depth_max
        total_ns = float(meta.get('total_time_ns') or 0.0)
        if math.isfinite(total_ns) and total_ns > 0.0:
            return total_ns * 0.05  # default v=0.10 m/ns -> z = 0.05 * t
        return 5.0

    def _on_3d_fence_opacity_changed(self, value: int) -> None:
        pct = int(max(15, min(100, int(value))))
        self._3d_fence_opacity_label.setText(f'{pct}%')
        self._3d_view.set_fence_opacity(pct / 100.0)

    def _on_3d_slice_slider_changed(self, value: int) -> None:
        val = int(value)
        self._3d_slice_value_label.setText(f'{val}%')
        if self._cscan_slider.value() != val:
            self._cscan_slider.setValue(val)

    def _sync_3d_fences_from_cscan(self) -> None:
        if not self._cscan_matrices:
            self._3d_view.clear_fences()
            return
        checked_ids = {str(t.line_id) for t in self._checked_tracks() if getattr(t, 'line_id', None)}
        active_items = [
            (str(lid), mat) for lid, mat in self._cscan_matrices.items()
            if (not checked_ids or str(lid) in checked_ids)
        ]
        if not active_items:
            self._3d_view.clear_fences()
            return
        shared_vmax = None
        if getattr(self, '_3d_shared_vmax_switch', None) is not None and self._3d_shared_vmax_switch.isChecked():
            samples = []
            for _lid, mat in active_items:
                arr = np.asarray(mat, dtype=np.float64)
                if arr.size == 0:
                    continue
                step = max(1, arr.size // 4096)
                flat = np.abs(arr.ravel()[::step])
                finite = flat[np.isfinite(flat)]
                if finite.size:
                    samples.append(finite)
            if samples:
                vmax_val = float(np.percentile(np.concatenate(samples), 98))
                if math.isfinite(vmax_val) and vmax_val > 1e-9:
                    shared_vmax = vmax_val
        fences = {}
        for line_id, mat in active_items:
            spec = {
                'matrix': mat,
                'depth_m': self._estimate_line_depth_m(line_id),
            }
            if shared_vmax is not None:
                spec['vmax'] = shared_vmax
            fences[line_id] = spec
        self._3d_view.set_bscan_fences(fences)

    def _estimate_3d_slice_elevation_m(self) -> float:
        base_z = float(self._3d_view._origin[2]) if getattr(self._3d_view, '_origin', None) is not None else 0.0
        depths = [self._estimate_line_depth_m(str(lid)) for lid in self._cscan_matrices]
        ref_depth = float(np.median(depths)) if depths else 5.0
        frac = float(self._cscan_slider.value()) / 100.0
        return base_z - frac * ref_depth

    def set_cscan_grid(self, payload: dict) -> None:
        """将计算好的 C 扫水平切片标量场送入视图渲染。"""
        matrix = payload.get('matrix') if isinstance(payload, dict) else None
        message = '\u5207\u7247\u7ed3\u679c\u65e0\u6548'
        try:
            matrix = np.asarray(matrix, dtype=float)
            x_origin = float(payload['x_origin_m'])
            y_origin = float(payload['y_origin_m'])
            cell = float(payload['cell_size_m'])
            if (matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).any()
                    or not all(map(math.isfinite, (x_origin, y_origin, cell))) or cell <= 0.0):
                raise ValueError('invalid render payload')
        except (KeyError, TypeError, ValueError, OverflowError):
            self._clear_cscan_display(message)
            return
        requested = len(self._checked_tracks())
        loaded = len(self._cscan_matrices)
        position = str(payload.get('position_label') or '\u76f8\u5bf9\u91c7\u6837\u4f4d\u7f6e')
        if requested and loaded < requested:
            position += f' [{loaded}/{requested}]'
        self._cscan_value_label.setText(position)
        self._cscan_value_label.setToolTip(f'\u5df2\u8bfb\u53d6 {loaded}/{requested} \u6761\u6d4b\u7ebf')
        self._cscan_view.set_grid(
            matrix,
            x_origin_m=x_origin,
            y_origin_m=y_origin,
            cell_size_m=cell,
            attribute=str(payload.get('attribute') or 'C 扫切片'))
        if self._cscan_locked_levels is not None:
            self._cscan_view._image.setLevels(self._cscan_locked_levels)
            self._cscan_view._colorbar.setLevels(self._cscan_locked_levels)
        if getattr(self, '_cscan_browse_lock_pending', False):
            self._lock_cscan_browse_levels()
        self._3d_view.set_horizontal_slice(payload, z_elevation_m=self._estimate_3d_slice_elevation_m())

    def _clear_cscan_display(self, message: str) -> None:
        # Empty/invalid slice is not a change of source; keep matrices and
        # settings so the user can immediately adjust its position.
        self._cscan_value_label.setText(message)
        self._cscan_value_label.setToolTip('')
        self._cscan_view.clear_grid()
        self._3d_view.clear_horizontal_slice()

    def clear_cscan_grid(self) -> None:
        """清空 C 扫视图（测线勾选变化或无数据时）。"""
        self._cscan_pending_key = None
        self._cscan_browse_lock_pending = False
        self._cscan_browse_controls.set_available(False)
        self._cscan_workspace.set_sources({}, {})
        self._3d_view.clear_fences()
        self._3d_view.clear_horizontal_slice()
        self._cscan_refresh_btn.setEnabled(True)
        self.cscan_preview_invalidated.emit()
        self._cscan_matrices = {}
        self._cscan_meta = {}
        self._cscan_env_cache = {}
        self._cscan_locked_levels = None
        if hasattr(self, '_cscan_lock_chk'):
            self._cscan_lock_chk.blockSignals(True)
            self._cscan_lock_chk.setChecked(False)
            self._cscan_lock_chk.blockSignals(False)
        self._clear_cscan_display(f'层位: {int(self._cscan_slider.value())}%')

    def _lock_cscan_browse_levels(self) -> None:
        # Keep a stable scale while stepping/playing. If the current slice has
        # no grid, capture the first valid one rather than an empty colorbar.
        if self._cscan_locked_levels is not None:
            self._cscan_browse_lock_pending = False
            return
        if self._cscan_view._matrix is None:
            self._cscan_browse_lock_pending = True
            return
        levels = self._cscan_view._image.getLevels()
        if levels is not None and len(levels) == 2 and all(map(math.isfinite, levels)):
            self._cscan_locked_levels = (float(levels[0]), float(levels[1]))
            self._cscan_lock_chk.setChecked(True)
            self._cscan_browse_lock_pending = False

    def _on_cscan_lock_toggled(self, _state=None) -> None:
        self._cscan_browse_lock_pending = False
        if self._cscan_lock_chk.isChecked():
            levels = self._cscan_view._image.getLevels()
            if levels is not None and len(levels) == 2:
                self._cscan_locked_levels = (float(levels[0]), float(levels[1]))
            else:
                self._cscan_locked_levels = None
        else:
            self._cscan_locked_levels = None
            self._recompute_cscan_slice()

    def _on_cscan_slider_changed(self, value: int) -> None:
        val = int(value)
        if hasattr(self, '_3d_slice_slider'):
            self._3d_slice_value_label.setText(f'{val}%')
            if self._3d_slice_slider.value() != val:
                self._3d_slice_slider.blockSignals(True)
                self._3d_slice_slider.setValue(val)
                self._3d_slice_slider.blockSignals(False)
        if not self._cscan_matrices and self._cscan_pending_key is None:
            self._cscan_value_label.setText(f'层位: {val}%')
        self._recompute_cscan_slice()

    def _request_cscan_preview(self) -> None:
        checked = [str(t.line_id) for t in self._checked_tracks()
                   if str(getattr(t, 'line_id', '') or '')]
        if not checked:
            self.clear_cscan_grid()
            return
        slice_frac = float(self._cscan_slider.value()) / 100.0
        window_frac = float(self._cscan_window_spin.value()) / 100.0
        cell = float(self._cscan_cell_spin.value())
        mode = str(self._cscan_mode_combo.currentData() or 'rms')
        source_mode = str(self._cscan_source_combo.currentData() or 'latest_artifact')
        key = (tuple(checked), source_mode)
        if self._cscan_pending_key == key:
            return
        self.clear_cscan_grid()
        self._cscan_pending_key = key
        self._cscan_refresh_btn.setEnabled(False)
        self._clear_cscan_display('\u6b63\u5728\u8bfb\u53d6\u6d4b\u7ebf\u2026')
        self.cscan_preview_requested.emit(
            checked, slice_frac, window_frac, cell, mode, source_mode)

    def _recompute_cscan_slice(self) -> None:
        if not self._cscan_matrices:
            return
        from ui.pages.spatial_cscan import (
            _common_time_window_ns, build_cscan_grid, compute_envelope, cscan_axis_compatible,
        )
        compatible = cscan_axis_compatible(self._cscan_meta)
        workspace = getattr(self, '_cscan_workspace', None)
        if workspace is not None:
            workspace.set_position(float(self._cscan_slider.value()) / 100.0,
                                   _common_time_window_ns(self._cscan_meta), compatible)
        if not compatible:
            self._clear_cscan_display('\u6d4b\u7ebf\u8f74\u7c7b\u578b\u4e0d\u4e00\u81f4\uff0c\u8bf7\u5206\u5f00\u9009\u62e9')
            return
        try:
            if self._cscan_env_chk.isChecked():
                source_mats = {}
                for lid, mat in self._cscan_matrices.items():
                    if lid not in self._cscan_env_cache:
                        self._cscan_env_cache[lid] = compute_envelope(mat)
                    source_mats[lid] = self._cscan_env_cache[lid]
            else:
                source_mats = self._cscan_matrices
            tracks = self._checked_tracks()
            payload = build_cscan_grid(
                tracks,
                source_mats,
                slice_frac=float(self._cscan_slider.value()) / 100.0,
                window_frac=float(self._cscan_window_spin.value()) / 100.0,
                cell_size_m=float(self._cscan_cell_spin.value()),
                mode=str(self._cscan_mode_combo.currentData() or 'rms'),
                meta_by_line=self._cscan_meta,
                normalize_lines=bool(self._cscan_norm_chk.isChecked()),
                smooth=bool(self._cscan_smooth_chk.isChecked()),
            )
            if payload is not None:
                self.set_cscan_grid(payload)
            else:
                self._clear_cscan_display('\u5f53\u524d\u5207\u7247\u65e0\u6709\u6548\u6570\u636e')
        except Exception:
            logger.exception('C-Scan view refresh failed')
            self._clear_cscan_display('\u5207\u7247\u5931\u8d25\uff0c\u53ef\u8c03\u6574\u53c2\u6570\u91cd\u8bd5')

    def apply_theme(self, dark: bool) -> None:
        """主题切换转发：地图 / 剖面 / 三维视图 / 深度切片 / C 扫切片 + 空态提示色。"""
        self._map_view.apply_theme(dark)
        self._profile_view.apply_theme(dark)
        self._3d_view.apply_theme(dark)
        self._depth_view.apply_theme(dark)
        self._cscan_workspace.apply_theme(dark)
        if hasattr(self, '_marker_overlay'):
            self._marker_overlay.apply_theme(dark)
        # 主题切换会重建视图内部条目，指纹作废：下次刷新必须重新灌数据
        self._views_applied.clear()
        # 空态 hint 颜色由 HintLabel.apply_theme 随主题自刷，无需手工重设

    # ============================================================ 内部逻辑
    def _selected_line_id(self) -> str:
        item = self._line_list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole) or '') if item else ''

    def _checked_tracks(self) -> list:
        """勾选中的测线轨迹（保持 set_tracks 顺序）。"""
        checked = set()
        for row in range(self._line_list.count()):
            item = self._line_list.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                checked.add(str(item.data(Qt.ItemDataRole.UserRole) or ''))
        return [track for track in self._tracks
                if str(getattr(track, 'line_id', '') or '') in checked]

    def _switch_view(self, route_key: str) -> None:
        if route_key != _SEG_CSCAN:
            self._cscan_browse_controls.stop()
        widget = {_SEG_MAP: self._map_view, _SEG_PROFILE: self._profile_view,
                  _SEG_3D: self._3d_view, _SEG_DEPTH: self._depth_view,
                  _SEG_CSCAN: self._cscan_workspace}.get(
            route_key, self._map_view)
        self._view_stack.setCurrentWidget(widget)
        self._sync_view_affordances(route_key)
        # 切到某分段才补齐它延后的重绘（_refresh_views 只重绘当时可见的视图）。
        # 延后一拍：先让分段切换 + 控件状态上屏，再执行可能上百毫秒的
        # set_tracks——同步执行会把「切段」这个动作本身卡成整窗无响应
        # （三维视图尤甚：GL 全量重建 130–470 ms，2026-10-08 用户反馈
        # 「每次点三维视图软件都会消失再出来」）。
        self._defer(lambda k=str(route_key): self._flush_if_current(k))
        if route_key == _SEG_DEPTH and not self._depth_payload_line_ids:
            # 首次切到深度切片段：自动以当前勾选测线请求一次预览
            checked = [str(t.line_id) for t in self._checked_tracks()]
            if checked:
                self.depth_preview_requested.emit(checked, float(self._depth_cell_spin.value()))
        elif route_key == _SEG_CSCAN and not self._cscan_matrices:
            self._request_cscan_preview()

    def _sync_view_affordances(self, route_key: str) -> None:
        """切段时同步「只属于某段」的界面附属件（2026-10-06）。

        两处此前恒显，实测都属于「在别的段里操作了但看不到效果」：

        - **深度切片控制行**（滑条 + 深度 + 存为图层）只操作 ``_depth_view``
          的等值线。在平面地图下拖它，屏幕不会有任何变化。改为仅
          ``_SEG_DEPTH`` 时可见，其余段隐藏。
        - **C 扫切片控制行**仅 ``_SEG_CSCAN`` 时可见。
        - **左栏三维显示卡**（折叠态）只操作 ``_3d_view``。切到三维视图时
          自动展开——否则用户看到的是一张收起的卡，得先意识到「要展开才能
          调设置」。切走时**不自动收起**：手动展开查看是主动行为，替他收掉
          会打断正在做的调参。
        """
        self._depth_row_widget.setVisible(route_key == _SEG_DEPTH)
        self._cscan_row_widget.setVisible(route_key == _SEG_CSCAN)
        if route_key == _SEG_3D and self._view3d_card.is_collapsed():
            self._view3d_card.set_collapsed(False, animate=True)

    def _refresh_views(self) -> None:
        """勾选集合变化 → 重绘视图。

        性能（关键）：**只同步重绘当前可见的那一个视图**，其余标记为
        脏、等真正切过去时再重绘。

        为什么要这样：四个视图都是 pyqtgraph/QOpenGL 画布，重绘 6 条测线
        / 10,394 个轨迹点实测合计约 0.9–1.3 秒（depth 640 / 3d 130–470 /
        map 380 / profile 15）。而「打开项目」会触发 `set_tracks` 两次
        （on_project_opened 与 on_lines_updated 各一次 `load_spatial_tracks`），
        合计把主线程独占 2 秒以上。用户此时正盯着**主页**，空间信息页
        根本不可见——为不可见的画布付 2 秒主线程代价，直接导致
        Windows 合成器长时间拿不到新帧，视觉上就是整窗「消失再出现」。

        可见性判定用「空间页本身可见 && 该视图是当前分段」双条件：
        页面不可见时连当前分段也不重绘，全部留给切页/切段时补齐。

        数据指纹去重（2026-10-08）：脏标记从「不在当前分段就记脏」改为
        「数据指纹和该视图上次成功灌入的一致就不记脏」。没有这层，切段
        永远触发全量 set_tracks——即使数据一字未变（切走即标脏、切回必
        重建），三维视图每次都白付 130–470 ms 的 GL 重建 + numpy 变换。
        """
        tracks = self._checked_tracks()
        self._update_track_empty_state()
        active = self._active_view_key()
        self._view_data = (tracks, self._colors)
        fingerprint = self._tracks_fingerprint(tracks, self._colors)
        for key, view in self._views().items():
            if key == active:
                self._apply_tracks_if_changed(
                    key, view, tracks, self._colors, fingerprint)
                if key == _SEG_MAP:
                    self._refresh_crs_card()
            elif self._views_applied.get(key) == fingerprint:
                # 该视图已是最新数据：不标脏（若此前被标过则撤销），
                # 切回时 flush 发现不脏 + 指纹一致，不会再重建
                self._dirty_views.discard(key)
            else:
                self._dirty_views.add(key)

    def _views(self) -> dict:
        """分段键 → 视图实例。"""
        return {_SEG_MAP: self._map_view, _SEG_PROFILE: self._profile_view,
                _SEG_3D: self._3d_view, _SEG_DEPTH: self._depth_view,
                _SEG_CSCAN: self._cscan_workspace}

    def _active_view_key(self) -> str:
        """当前可见视图的分段键；整页不可见时返回空串（全部延后）。"""
        if not self.isVisible():
            return ''
        current = self._view_stack.currentWidget()
        for key, view in self._views().items():
            if view is current:
                return key
        return ''

    def _flush_dirty_view(self, key: str) -> None:
        """把延后的重绘补齐（切段/切页可见时调用）。

        走 _apply_tracks_if_changed：若等待期间数据没变（指纹一致），
        灌入本身会被跳过——切段不再无条件付全量重建的代价。
        """
        if key not in self._dirty_views:
            return
        tracks, colors = getattr(self, '_view_data', ([], {}))
        view = self._views().get(key)
        self._dirty_views.discard(key)
        if view is None:
            return
        self._apply_tracks_if_changed(key, view, tracks, colors)
        if key == _SEG_MAP:
            self._refresh_crs_card()

    def showEvent(self, e) -> None:
        """页面重新可见 → 补齐延后的视图重绘（避免长期停留在旧数据）。

        延后一拍：切页动画/布局先上屏，重绘随后——与 _switch_view 同理，
        不在 show 事件里同步阻塞主线程。
        """
        super().showEvent(e)
        # 页面刚变可见，若空间页是当前页则补齐当前分段的脏视图
        key = self._active_view_key()
        if key:
            self._defer(lambda k=str(key): self._flush_if_current(k))

    def hideEvent(self, event) -> None:
        self._cscan_browse_controls.stop()
        super().hideEvent(event)

    def shutdown(self) -> None:
        self._cscan_browse_controls.stop()
        self.clear_cscan_grid()
        super().shutdown()

    def _refresh_crs_card(self) -> None:
        """投影信息卡：坐标系 / EPSG / 数据来源（按轨迹摘要汇总）。"""
        summaries = [info for info in self._map_view.track_summaries()
                     if np.any(np.isfinite(info['xs']) & np.isfinite(info['ys']))]
        self._crs_card.setVisible(bool(summaries))
        if not summaries:
            self._crs_label.clear()
            return
        lines = []
        for info in summaries:
            crs = info.get('crs') or '未标注'
            epsg = info.get('epsg')
            epsg_text = f'EPSG:{epsg}' if epsg is not None else 'EPSG 未识别'
            mapped_text = '已配准底图' if info.get('mapped') else '原始坐标（未配准底图）'
            source = info.get('source') or '未知来源'
            lines.append(
                f"{info.get('name') or info.get('line_id')}: {crs}（{epsg_text}，"
                f'{mapped_text}，{source}）')
        self._crs_label.setText('\n'.join(lines))

    def _refresh_detail(self) -> None:
        """测线详情卡：名称 / 道数 / 高程范围 / RTK状态 / 坐标系。"""
        line_id = self._selected_line_id()
        track = self._tracks_by_id.get(line_id)
        line = self._lines_by_id.get(line_id)
        labels = self._detail_labels
        self._detail_card.setVisible(track is not None or line is not None)
        self._sync_right_panel_visibility()
        if track is None and line is None:
            for label in labels.values():
                label.setText('--')
            self._set_current_btn.setEnabled(False)
            return
        name = str(getattr(track, 'name', '') or getattr(line, 'name', '') or line_id)
        points = list(getattr(track, 'points', ()) or ()) if track is not None else []
        trace_count = int(getattr(line, 'trace_count', 0) or 0) if line is not None else 0
        traces_text = str(trace_count or len(points) or '--')
        elevations = [float(getattr(p, 'elevation_m', 0.0))
                      for p in points if np.isfinite(float(getattr(p, 'elevation_m', 0.0)))]
        if elevations:
            elevation_text = f'{min(elevations):.2f} ~ {max(elevations):.2f} m'
        else:
            elevation_text = '--'
        rtk = str(getattr(line, 'rtk_status', '') or '--') if line is not None else '--'
        crs = str(getattr(track, 'coordinate_system', '') or '--') if track is not None else '--'
        labels['name'].setText(name)
        labels['traces'].setText(traces_text)
        labels['elevation'].setText(elevation_text)
        labels['rtk'].setText(rtk)
        labels['crs'].setText(crs)
        self._set_current_btn.setEnabled(bool(line_id))

    def _refresh_coverage_statistics(self) -> None:
        """Update the frontend-only project coverage summary from all tracks."""
        statistics = coverage_statistics(self._tracks)
        self._has_track_points = statistics['point_count'] > 0
        self._coverage_card.setVisible(self._has_track_points)
        self._sync_right_panel_visibility()
        labels = self._coverage_labels
        labels['tracks'].setText(f"{statistics['track_count']} 条")
        labels['points'].setText(f"{statistics['point_count']:,} 个")
        labels['length'].setText(format_distance(float(statistics['length_m'])))
        segments = int(statistics['segment_count'])
        if segments:
            spacing = float(statistics['length_m']) / segments
            labels['spacing'].setText(format_spacing(spacing))
        else:
            labels['spacing'].setText('--')

    def _sync_right_panel_visibility(self) -> None:
        self._right_panel.setVisible(self._spatial_results_btn.isChecked()
                                     or not self._detail_card.isHidden()
                                     or self._has_track_points)

    # ---------------- 槽
    def _on_line_check_changed(self, _item) -> None:
        """勾选集合变化 → 重绘视图，并让**深度场失效**（2026-10-07 P0-1）。

        原实现只调 ``_refresh_views()``，而它只做轨迹散点的重绘——既不碰
        ``_matrix`` / ``_depth_payload_line_ids``，也不重发预览请求。后果是
        **静默导出错误数据**：填入payload（line_ids=['L1','L2']）→ 取消勾选
        L2 → 深度视图仍是两条线合成的场，"存为图层"仍回发 ['L1','L2']。
        异步链本身的代次校验（``_dem_load_generation`` 那套）是对的，缺的
        是**这条路径根本没接入它**。

        修法：先清掉旧深度场（视图 + payload ids + "存为图层"一并失效，
        不留上一轮的残影），再以当前勾选重发预览请求。请求回来后仍走
        ``set_depth_grid`` 的既有校验（见该方法 P0-2 修复）。
        """
        self._refresh_views()
        self.clear_depth_grid()
        self.clear_cscan_grid()
        checked = [str(t.line_id) for t in self._checked_tracks() if
                   str(getattr(t, 'line_id', '') or '')]
        if checked:
            self.depth_preview_requested.emit(checked, float(self._depth_cell_spin.value()))
            if self._active_view_key() == _SEG_CSCAN:
                self._request_cscan_preview()

    def _on_line_selected(self, _current, _previous=None) -> None:
        self._refresh_detail()

    def _on_basemap_changed(self, index: int) -> None:
        if self._restoring_basemap:
            return
        source = str(self._basemap_combo.itemData(index) or DEFAULT_TILE_SOURCE)
        self._map_view.set_source(source)
        if hasattr(self, '_marker_overlay'):
            self._marker_overlay.set_rows(self._marker_overlay.rows)
        self._persist_setting('spatial_basemap_source', source)

    def _on_prefetch_clicked(self) -> None:
        if self._map_view.tracks_bbox_lonlat() is None:
            self._prefetch_label.setText('地图上没有可定位的测线')
            return
        queued = self._map_view.prefetch_tracks()
        if queued > 0:
            self._prefetch_label.setText(f'正在下载 {queued} 张瓦片…')
        else:
            self._prefetch_label.setText('测线区域瓦片已全部缓存')
        self.basemap_prefetch_requested.emit()

    def _auto_prefetch_tracks(self) -> None:
        """轨迹加载后自动下载测线所在地理区域（按 包围盒+瓦图源 去重）。

        只处理已配准轨迹；未配准（原始坐标）测线不触发下载。
        受设置项 auto_prefetch_basemap 控制（P2-4）。
        """
        if not self._auto_prefetch_enabled:
            return
        bbox = self._map_view.tracks_bbox_lonlat()
        if bbox is None:
            return
        key = (tuple(round(v, 5) for v in bbox), self._map_view.source_key())
        if key == self._last_auto_prefetch_key:
            return
        self._last_auto_prefetch_key = key
        queued = self._map_view.prefetch_tracks()
        if queued > 0:
            self._prefetch_label.setText(f'自动下载测线区域 {queued} 张瓦片…')

    def set_auto_prefetch_enabled(self, enabled: bool) -> None:
        """设置页开关：自动预下载底图是否启用（P2-4）。"""
        self._auto_prefetch_enabled = bool(enabled)

    def _on_prefetch_progress(self, done: int, total: int) -> None:
        if total <= 0:
            return
        done = min(int(done), int(total))
        if done >= total:
            self._prefetch_label.setText(f'预下载完成：{total} 张瓦片')
        else:
            self._prefetch_label.setText(f'正在下载 {done}/{total} 张瓦片…')
