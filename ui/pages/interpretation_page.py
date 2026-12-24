# -*- coding: utf-8 -*-
"""InterpretationPage — 界面解释标注（SPEC §6.6，UAV-GPR 解译工作流重设计）。

布局（保持既有美术风格：卡片 + 灰白底 + 圆角）：
- 顶部工具卡片（两行，防叠字）：
    行1 = 测线 / 数据（原始或成果）/ 开始标注 + 保存状态
    行2 = 自动追踪 / 吸附 / 平滑 | 撤销 / 重做 | 保存标注
- 主区左（stretch）：剖面标注卡片 = BScanView（pick 模式，点击追加点；
  overlay #fbbf24）。pick/overlay 均为原始数据坐标（BScanView 内部完成
  降采样坐标换算），与后端编辑会话坐标系一致。
- 主区右（可折叠侧栏，展开 SIDE_TOOL_WIDTH px）：
    标注点列表卡片 = 表格(#/道/采样点/时间ns/估计深度m) + 点数计数 +
    删除选中/清空（计数与按钮同行：计数居左、按钮居右）；
    深度换算卡片 = 介电常数 εr（默认 9.0），深度 = ½·c·t/√εr；
    速度分析卡片 = 绕射双曲线拟合（Phase 2.1）。

页面纯展示 + 发信号：内部维护当前点列，pick 点击追加并发 points_changed；
删除/清空同样通过 points_changed → 控制器 replace_points 写回会话。
会话未打开时编辑按钮、点列管理与 pick 前置禁用（P1-6），避免"点了才报错"。
"""

import math

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QHBoxLayout, QHeaderView, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    CaptionLabel, CardWidget, ComboBox, DoubleSpinBox, PrimaryPushButton,
    PushButton, TransparentPushButton,
)
from qfluentwidgets import FluentIcon as FIF

from ui import constants
from ui.icons import WorkbenchIcon
from ui.page_scaffold import (PanelStateMixin, make_card, make_collapsible_column,
                              make_hint, refill_combo)
from ui.widgets import BScanView, make_separator
from ui.widgets.object_context_menu import ObjectMenuBinding, object_action, object_menu

_OVERLAY_COLOR = constants.CHART_OVERLAY_COLOR   # 标注散点颜色（SPEC §6.6）
_C_M_PER_NS = 0.29979        # 真空光速 c (m/ns)


class InterpretationPage(PanelStateMixin, QWidget):
    """界面解释标注页面。"""

    _PANEL_STATE_PREFIX = 'interpretation'
    _AUTO_COLLAPSE_ORDER = ('right',)

    open_session_requested = pyqtSignal(str)  # artifact_id（''=原始数据）
    auto_trace_requested = pyqtSignal()
    snap_requested = pyqtSignal()
    smooth_requested = pyqtSignal()
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    save_requested = pyqtSignal(str)
    properties_requested = pyqtSignal(dict)
    zone_requested = pyqtSignal(dict)
    borehole_save_requested = pyqtSignal(dict)
    borehole_compare_requested = pyqtSignal(float)
    borehole_refresh_requested = pyqtSignal()
    dielectric_apply_requested = pyqtSignal(float)
    points_changed = pyqtSignal(list)      # 当前标注点列 [(trace, sample), ...]
    velocity_requested = pyqtSignal(list)  # 拾取点 [(trace, sample), ...] → 速度分析

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points = []           # [(trace_index, sample_index), ...] 原始数据坐标
        self._points_revision = 0
        self._bundle = None         # 当前预览 bundle（取时间轴做深度换算）
        self._busy = False
        self._velocity_running = False  # 提交后到回调前的在飞窗口，防重复提交
        self._session_active = False  # 会话未打开时禁用编辑按钮与 pick
        self._sm = None
        self._build_ui()
        self._connect_internal()
        self._points_context = ObjectMenuBinding(self, self._points_table, self._point_menu)
        # 初始即应用"未开会话"禁用态（P1-6），不依赖外部首次调用
        self._update_edit_enabled()
        self._restore_panel_state()

    # ============================================================ UI 构建
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(8)
        root.addWidget(self._build_tool_card())

        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_bscan_card(), 1)
        body.addWidget(self._build_side_column(), 0)
        root.addLayout(body, 1)

    def _build_tool_card(self) -> CardWidget:
        """顶部工具栏：单行紧凑工作台条（会话来源 | 编辑操作 | 状态 | 视图）。"""
        card, layout = make_card(parent=self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        bar.setSpacing(6)

        # ---- 会话来源（测线 / 数据版本 / 开始标注）
        line_label = CaptionLabel('测线:', card)
        bar.addWidget(line_label)
        self._line_label = CaptionLabel('--', card)
        self._line_label.setTextFormat(Qt.TextFormat.PlainText)
        self._line_label.setWordWrap(False)
        self._line_label.setMaximumWidth(140)
        self._line_label.setStyleSheet('font-weight: bold;')
        bar.addWidget(self._line_label)
        artifact_label = CaptionLabel('数据:', card)
        bar.addWidget(artifact_label)
        self._artifact_combo = ComboBox(card)
        self._artifact_combo.addItem('原始数据')
        self._artifact_combo.setCurrentIndex(0)
        self._artifact_combo.setMinimumWidth(120)
        self._artifact_combo.setMaximumWidth(200)
        self._artifact_combo.setToolTip('选择标注对象：原始数据或某个处理成果')
        bar.addWidget(self._artifact_combo)
        self._open_session_btn = PushButton('开始标注', card, FIF.EDIT)
        self._open_session_btn.setToolTip('开始后，在剖面上点击取点')
        self._session_source_id = None
        self._artifact_combo.currentIndexChanged.connect(self._sync_session_button)
        bar.addWidget(self._open_session_btn)
        bar.addWidget(make_separator(vertical=True))

        # ---- 编辑操作（追踪/吸附/平滑 | 撤销/重做 | 保存）
        self._edit_bar = QWidget(card)
        edit_row = QHBoxLayout(self._edit_bar)
        edit_row.setContentsMargins(0, 0, 0, 0)
        edit_row.setSpacing(4)
        self._auto_trace_btn = PushButton('自动追踪', card, FIF.SEARCH)
        self._auto_trace_btn.setToolTip('基于已有标注点自动追踪同相轴')
        self._snap_btn = PushButton('吸附', card, FIF.PIN)
        self._snap_btn.setToolTip('把标注点吸附到邻近信号极值位置')
        self._smooth_btn = PushButton('平滑', card)
        self._smooth_btn.setToolTip('对标注点列做滑动中值平滑')
        for btn in (self._auto_trace_btn, self._snap_btn, self._smooth_btn):
            edit_row.addWidget(btn)
        edit_row.addWidget(make_separator(vertical=True))
        self._undo_btn = PushButton('撤销', card, WorkbenchIcon.UNDO)
        self._redo_btn = PushButton('重做', card, WorkbenchIcon.REDO)
        edit_row.addWidget(self._undo_btn)
        edit_row.addWidget(self._redo_btn)
        edit_row.addWidget(make_separator(vertical=True))
        self._save_btn = PushButton('保存草稿', card, FIF.SAVE)
        self._save_btn.setToolTip('保存当前标注，不用于正式空间成果')
        edit_row.addWidget(self._save_btn)
        self._confirm_btn = PrimaryPushButton('保存并确认', card, FIF.ACCEPT)
        self._confirm_btn.setToolTip('至少两个有效点；确认后可生成正式空间成果')
        edit_row.addWidget(self._confirm_btn)
        bar.addWidget(self._edit_bar)

        bar.addStretch(1)
        self._session_status_label = make_hint('', parent=card)
        bar.addWidget(self._session_status_label)
        self._source_row = bar
        layout.addLayout(bar)
        return card

    def _build_bscan_card(self) -> CardWidget:
        """剖面标注卡片：BScanView（pick 模式 + overlay）。"""
        card, layout = make_card(parent=self)
        self._bscan = BScanView(card)
        self._bscan.set_title_visible(False)
        self._bscan.set_pick_enabled(False)  # 会话打开前禁用 pick（P1-6）
        from ui.widgets.marker_workspace_tools import MarkerWorkspaceTools
        self.marker_tools = MarkerWorkspaceTools(self._bscan, lambda: [self._bscan], lambda: self._bscan)
        self.marker_tools.connect_view(self._bscan)
        markers = TransparentPushButton('标记 ▾', card)
        markers.setFixedHeight(constants.TOOL_BTN_SIZE[1])
        markers.clicked.connect(lambda: self.marker_tools.menu(self._bscan, markers.mapToGlobal(markers.rect().bottomLeft())))
        self._source_row.addWidget(markers)
        self._source_row.addWidget(self._bscan.create_fullscreen_button(self))
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self._bscan, 1)
        return card

    def _build_side_column(self) -> QWidget:
        """右栏（展开 SIDE_TOOL_WIDTH px，可折叠）：标注点列表 + 深度换算 + 速度分析。"""
        self._right_panel, layout = make_collapsible_column(
            'right', constants.SIDE_TOOL_WIDTH, parent=self)
        panel = self._right_panel

        # ---------------- 标注点列表
        points_card, points_layout = make_card('标注点')

        self._points_table = QTableWidget(0, 5, points_card)
        self._points_table.setHorizontalHeaderLabels(
            ['#', '道', '采样点', '时间 / ns', '估深 / m'])
        self._points_table.verticalHeader().setVisible(False)
        self._points_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self._points_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self._points_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        table_header = self._points_table.horizontalHeader()
        table_header.setMinimumSectionSize(26)
        table_header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self._points_table.setMinimumHeight(180)
        from PyQt6.QtGui import QFont
        mono = QFont()
        mono.setFamilies(list(constants.FONT_MONO_STACK))
        mono.setPointSize(constants.FONT_SIZE_SECONDARY)
        self._points_table.setFont(mono)
        points_layout.addWidget(self._points_table, 1)

        # 点数计数与删除/清空同行：计数居左，按钮居右
        btn_row = QHBoxLayout()
        btn_row.setSpacing(constants.CARD_SPACING)
        self._points_count_label = make_hint('0 个点', parent=points_card)
        btn_row.addWidget(self._points_count_label)
        btn_row.addStretch(1)
        self._remove_point_btn = PushButton('删除选中', points_card, FIF.DELETE)
        self._remove_point_btn.setToolTip('删除列表中选中的标注点')
        self._clear_points_btn = PushButton('清空', points_card)
        self._clear_points_btn.setToolTip('清空全部标注点')
        btn_row.addWidget(self._remove_point_btn)
        btn_row.addWidget(self._clear_points_btn)
        points_layout.addLayout(btn_row)
        layout.addWidget(points_card, 1)
        from ui.pages.interpretation_tools import build_interpretation_tools
        build_interpretation_tools(self, layout)

        # ---------------- 深度换算
        depth_card, depth_layout = make_card('深度换算')
        diel_row = QHBoxLayout()
        diel_row.setSpacing(constants.CARD_SPACING)
        diel_label = CaptionLabel('介电常数 εr:', depth_card)
        diel_row.addWidget(diel_label)
        self._dielectric_spin = DoubleSpinBox(depth_card)
        self._dielectric_spin.setRange(1.0, 81.0)
        self._dielectric_spin.setDecimals(1)
        self._dielectric_spin.setSingleStep(0.5)
        self._dielectric_spin.setValue(constants.DEFAULT_DIELECTRIC)
        self._dielectric_spin.setToolTip(
            '深度 = ½ · c · t / √εr\n'
            '常见介质：空气≈1，干砂≈3-5，湿砂≈20-30，水≈81')
        diel_row.addWidget(self._dielectric_spin, 1)
        depth_layout.addLayout(diel_row)
        self._dielectric_apply_btn = PushButton('应用到测线速度模型', depth_card)
        self._dielectric_apply_btn.setToolTip('修改数值先只更新表格预览；点击后写入测线速度模型')
        self._dielectric_apply_btn.clicked.connect(
            lambda: self.dielectric_apply_requested.emit(self._dielectric_spin.value()))
        depth_layout.addWidget(self._dielectric_apply_btn)
        layout.addWidget(depth_card)

        # ---------------- 速度分析（Phase 2.1）
        velocity_card, velocity_layout = make_card('速度分析')
        self._velocity_btn = PushButton('拟合速度模型', velocity_card)
        self._velocity_btn.setToolTip(
            '用当前标注点拟合绕射双曲线：t² = A·x² + B·x + C ⇒ v = 2/√A\n'
            '需要 ≥3 个拾取点；结果写回测线速度模型并重算深度轴')
        self._velocity_btn.setEnabled(False)  # 会话打开且点数足够后启用
        velocity_layout.addWidget(self._velocity_btn)
        self._velocity_result_label = CaptionLabel('', velocity_card)
        self._velocity_result_label.setWordWrap(True)
        velocity_layout.addWidget(self._velocity_result_label)
        layout.addWidget(velocity_card)
        layout.addStretch(1)
        return panel

    # ============================================================ 内部接线
    def _connect_internal(self) -> None:
        self._open_session_btn.clicked.connect(self._on_open_session_clicked)
        self._auto_trace_btn.clicked.connect(self.auto_trace_requested)
        self._snap_btn.clicked.connect(self.snap_requested)
        self._smooth_btn.clicked.connect(self.smooth_requested)
        self._undo_btn.clicked.connect(self.undo_requested)
        self._redo_btn.clicked.connect(self.redo_requested)
        self._save_btn.clicked.connect(lambda: self.save_requested.emit('draft'))
        self._confirm_btn.clicked.connect(lambda: self.save_requested.emit('confirmed'))
        self._bscan.sig_point_picked.connect(self._on_point_picked)
        self._remove_point_btn.clicked.connect(self._on_remove_selected_point)
        self._clear_points_btn.clicked.connect(self._on_clear_points)
        self._dielectric_spin.valueChanged.connect(
            lambda _v: self._refresh_points_table())
        self._velocity_btn.clicked.connect(
            lambda: self.velocity_requested.emit(list(self._points)))
        self._right_panel.sig_collapsed.connect(
            lambda collapsed: self._on_side_panel_collapsed('right', collapsed))

    # ============================================================ 公共接口（供主窗口接线）
    def set_settings_manager(self, sm) -> None:
        self._sm = sm
        self._restore_panel_state()

    def set_bundle(self, bundle) -> None:
        """剖面预览 bundle → BScanView；同时缓存时间轴用于深度换算。

        None = 清空（P0-1：项目直切时协调器在新预览到达前清残留；
        BScanView.set_bundle 不接受 None，走 clear 等价清空）。
        """
        self._points_context.close()
        self._bundle = bundle
        if bundle is None:
            self._bscan.clear()
        else:
            self._bscan.set_bundle(bundle)
        self._refresh_points_table()

    def set_line_label(self, text: str) -> None:
        """当前测线标签（顶部工具卡片）。"""
        self._points_context.close()
        self._line_label.setText(text or '--')
        self._line_label.setToolTip(text or '')

    def set_artifacts(self, artifacts) -> None:
        """处理成果列表 → 数据下拉（原始数据 + 各成果）；保持旧选择，否则默认原始数据。"""
        def _artifact_id(artifact) -> str:
            return str(getattr(artifact, 'artifact_id', '') or '')

        refill_combo(
            self._artifact_combo,
            [a for a in (artifacts or []) if _artifact_id(a)],
            lambda a: f'成果: {str(getattr(a, "name", "") or _artifact_id(a))}',
            _artifact_id,
            previous_data=self._current_artifact_id(),
            prepend=(('原始数据', ''),))   # index 0 = 原始数据

    def set_session_info(self, text: str) -> None:
        """会话状态文案（顶部状态 CaptionLabel）。"""
        if self._session_status_label.text() == text:
            return
        self._session_status_label.setText(text)
        self._session_status_label.set_hint_key(
            'warning' if text == '有未保存的修改' else 'secondary')
        font = self._session_status_label.font()
        font.setBold(text == '有未保存的修改')
        self._session_status_label.setFont(font)

    def set_session_source(self, artifact_id: str) -> None:
        """Reflect an externally opened session in the source selector."""
        index = self._artifact_combo.findData(artifact_id)
        if artifact_id and index < 0:
            self._artifact_combo.addItem(f'成果: {artifact_id}', userData=artifact_id)
            index = self._artifact_combo.count() - 1
        self._artifact_combo.setCurrentIndex(max(0, index))
        self._session_source_id = artifact_id
        self._sync_session_button()

    def _sync_session_button(self):
        current = self._session_active and self._current_artifact_id() == self._session_source_id
        self._open_session_btn.setText('切换标注数据' if self._session_active else '开始标注')
        self._open_session_btn.setVisible(not current)

    def set_saved_status(self, status):
        labels = {'confirmed': '已确认', 'draft': '草稿已保存'}
        self.set_session_info(labels.get(status, ''))

    def set_annotation_metadata(self, annotation):
        self._annotation_name.setText(str(getattr(annotation, 'name', '') or ''))
        self._interface_type.setText(str(
            (getattr(annotation, 'edit_metadata', {}) or {}).get('interface_type', 'basal_interface')))
        self._confidence.setValue(float(getattr(annotation, 'confidence', 0.8) or 0.8))
        self._uncertainty.setValue(float(getattr(annotation, 'uncertainty_samples', 0.0) or 0.0))
        self._annotation_note.setText(str(getattr(annotation, 'note', '') or ''))

    def mark_unsaved(self):
        self.set_session_info('有未保存的修改')

    def _emit_properties(self):
        self.properties_requested.emit({
            'name': self._annotation_name.text().strip(),
            'interface_type': self._interface_type.text().strip(),
            'confidence': self._confidence.value(),
            'uncertainty_samples': self._uncertainty.value(),
            'note': self._annotation_note.text().strip(),
        })

    def _emit_zone(self):
        self.zone_requested.emit({
            'start_trace': self._zone_start.value(),
            'end_trace': self._zone_end.value(),
            'start_sample': self._zone_sample_start.value(),
            'end_sample': self._zone_sample_end.value(),
            'kind': self._zone_kind.currentData(),
            'note': self._zone_note.text().strip(),
        })

    def _emit_borehole(self):
        if self._borehole_id.text().strip():
            self.borehole_save_requested.emit({
                'borehole_id': self._borehole_id.text().strip(),
                'name': self._borehole_id.text().strip(),
                'trace_index': self._borehole_trace.value(),
                'basal_depth_m': self._borehole_depth.value(),
            })

    def set_borehole_comparisons(self, comparisons):
        lines = [
            f"{getattr(item, 'borehole_id', '')}：实测 {getattr(item, 'measured_depth_m', 0):.3f} m｜"
            f"解释 {getattr(item, 'interpreted_depth_m', 0):.3f} m｜"
            f"误差 {getattr(item, 'absolute_error_m', 0):.3f} m｜"
            f"{'通过' if getattr(item, 'passed', False) else '超限'}"
            for item in comparisons or []
        ]
        self._borehole_result_label.setPlainText('\n'.join(lines) if lines else '暂无钻孔对比结果')

    def set_points(self, points: list) -> None:
        """整列替换标注点（原始数据坐标）→ overlay（#fbbf24）+ 点列表。"""
        self._points = [(int(t), int(s)) for t, s in (points or [])]
        self._points_revision += 1
        self._points_context.close()
        self._bscan.set_overlay_points(self._points, _OVERLAY_COLOR)
        self._refresh_points_table()
        self._update_edit_enabled()

    def set_busy(self, busy: bool) -> None:
        """忙态：禁用全部操作按钮；会话状态由 set_session_active 控制。"""
        self._busy = bool(busy)
        self._open_session_btn.setEnabled(not self._busy)
        self._update_edit_enabled()

    def set_session_active(self, active: bool) -> None:
        """会话状态：未开会话禁用编辑按钮与 pick（P1-6），避免"点了才报错"。"""
        if self._session_active != bool(active):
            self._points_revision += 1
            self._points_context.close()
        self._session_active = bool(active)
        if not active:
            self._session_source_id = None
        self._sync_session_button()
        self._update_edit_enabled()

    # ============================================================ 内部逻辑
    def _on_open_session_clicked(self) -> None:
        """打开标注会话 → 携带当前数据选择（''=原始数据，否则为成果 artifact_id）。"""
        self.open_session_requested.emit(self._current_artifact_id())

    def _current_artifact_id(self) -> str:
        index = self._artifact_combo.currentIndex()
        if index <= 0:
            return ''
        return str(self._artifact_combo.itemData(index) or '')

    def _update_edit_enabled(self) -> None:
        enabled = self._session_active and not self._busy
        self._edit_bar.setVisible(self._session_active)
        self._right_panel.setVisible(self._session_active)
        for btn in (self._auto_trace_btn, self._snap_btn, self._smooth_btn,
                    self._undo_btn, self._redo_btn, self._save_btn, self._confirm_btn,
                    self._properties_btn, self._zone_btn, self._borehole_save_btn,
                    self._borehole_compare_btn, self._borehole_refresh_btn,
                    self._dielectric_apply_btn,
                    self._remove_point_btn, self._clear_points_btn):
            btn.setEnabled(enabled)
        # 速度分析还需 ≥3 个拾取点（双曲线 3 参数拟合下限）且不在飞
        self._velocity_btn.setEnabled(
            enabled and not self._velocity_running and len(self._points) >= 3)
        self._bscan.set_pick_enabled(enabled)

    def set_velocity_running(self, running: bool) -> None:
        """速度分析在飞态：提交后置 True，完成/失败回调置 False，防重复提交。"""
        self._velocity_running = bool(running)
        self._velocity_result_label.setText('拟合中…' if running else '')
        self._update_edit_enabled()

    def set_velocity_result(self, line_id: str, result: dict) -> None:
        """速度分析完成 → 卡片显示拟合证据（v/εr/x0/z0/RMSE）。"""
        self._velocity_running = False
        self._update_edit_enabled()
        body = (result or {}).get('evidence', {}).get('body', {}) \
            if isinstance(result, dict) else {}
        if not body:
            self._velocity_result_label.setText('没有可显示的拟合结果')
            return
        lines = [
            '测线: %s' % (line_id or '--'),
            '速度: %.4f m/ns (εr=%.2f)' % (
                float(body.get('v_m_ns', 0.0)),
                float(body.get('dielectric_constant', 0.0))),
            '绕射点: x=%.2f m, z=%.2f m' % (
                float(body.get('x0_m', 0.0)), float(body.get('z0_m', 0.0))),
            'RMSE: %.3f ns | 拾取点: %d' % (
                float(body.get('rmse_ns', 0.0)),
                int(body.get('pick_count', 0))),
        ]
        self._velocity_result_label.setText('\n'.join(lines))

    def set_velocity_failed(self, message: str) -> None:
        """速度分析失败 → 卡片显示错误；项目重置时清空结果。"""
        self._velocity_running = False
        self._update_edit_enabled()
        self._velocity_result_label.setText(
            ('拟合失败: %s' % message) if message else '')

    def _on_point_picked(self, trace: int, sample: int) -> None:
        """pick 点击追加点（原始数据坐标）→ overlay/列表末行增量插入 + points_changed。"""
        self._points.append((int(trace), int(sample)))
        self.mark_unsaved()
        self._points_revision += 1
        self._bscan.set_overlay_points(self._points, _OVERLAY_COLOR)
        self._append_points_row(len(self._points) - 1)
        self._update_edit_enabled()
        self.points_changed.emit(list(self._points))

    def _on_remove_selected_point(self) -> None:
        """删除列表选中行对应的标注点（局部删行 + 后续行号重排）。"""
        row = self._points_table.currentRow()
        if not (0 <= row < len(self._points)):
            return
        del self._points[row]
        table = self._points_table
        table.removeRow(row)
        for r in range(row, table.rowCount()):
            item = table.item(r, 0)
            if item is not None:
                item.setText(str(r + 1))
        self._points_count_label.setText('%d 个点' % len(self._points))
        self._emit_points_updated(table_updated=True)

    def _on_clear_points(self) -> None:
        """清空全部标注点。"""
        if not self._points:
            return
        self._points = []
        self._emit_points_updated()

    def _emit_points_updated(self, *, table_updated: bool = False) -> None:
        """点列变更统一出口：overlay + 表格 + 信号。

        table_updated=True 表示调用方已完成表格局部更新（单点删除），
        此处跳过整表重建。
        """
        self.mark_unsaved()
        self._points_revision += 1
        self._points_context.close()
        self._bscan.set_overlay_points(self._points, _OVERLAY_COLOR)
        if not table_updated:
            self._refresh_points_table()
        self._update_edit_enabled()
        self.points_changed.emit(list(self._points))

    def _point_menu(self, pos):
        """Capture a point/revision, never the table's old current row."""
        menu = object_menu(self)
        row = self._points_table.indexAt(pos).row()
        revision, bundle = self._points_revision, self._bundle
        source = self._current_artifact_id()
        line = self._line_label.text()
        point = self._points[row] if 0 <= row < len(self._points) else None

        def valid():
            return (revision == self._points_revision and bundle is self._bundle
                    and source == self._current_artifact_id()
                    and line == self._line_label.text()
                    and point is not None and 0 <= row < len(self._points)
                    and self._points[row] == point)

        if point is not None:
            values = self._point_row_values(row, *point)
            text = (f'测线\t{line}\n来源\t{source or "原始输入"}\n原始道索引\t{point[0]}\n原始采样索引\t{point[1]}\n'
                    + '\t'.join(str(v) for v in values))
            object_action(menu, 'locate-point', '在图像中定位',
                          lambda: self._locate_point(point) if valid() else None,
                          enabled=self._bscan._matrix is not None, reason='尚无可用剖面')
            object_action(menu, 'copy-point', '复制坐标与属性',
                          lambda: QApplication.clipboard().setText(text) if valid() else None)
            menu.addSeparator()
            enabled = self._session_active and not self._busy
            reason = '正在处理' if self._busy else '请先开始标注'

            def remove():
                if valid() and self._session_active and not self._busy:
                    self._points_table.selectRow(row)
                    self._on_remove_selected_point()

            object_action(menu, 'remove-point', '从当前解释移除', remove,
                          enabled=enabled, reason=reason)
        else:
            for command, label, button in (('undo', '撤销', self._undo_btn),
                                            ('redo', '重做', self._redo_btn),
                                            ('save-points', '保存标注', self._save_btn)):
                object_action(menu, command, label, button.click,
                              enabled=button.isEnabled(), reason='请先打开可编辑标注会话')
        return menu

    def _locate_point(self, point):
        trace, sample = self._bscan._data_to_view(*point)
        self._bscan._plot.vb.setRange(xRange=(trace - 10, trace + 10),
                                    yRange=(sample - 15, sample + 15), padding=0)

    # ---------------- 点列表与深度换算
    def _sample_time_ns(self, sample: int):
        """采样点 → 双程走时(ns)：优先用 bundle 时间轴（线性外推回原始坐标）。

        无时间轴（纯索引数据）时返回 None，表格对应列显示 '--'。
        """
        bundle = self._bundle
        if bundle is None:
            return None
        if 'ns' not in str(getattr(bundle, 'sample_axis_label', '') or '').lower():
            return None
        axis = getattr(bundle, 'sample_axis', None)
        if axis is None or len(axis) < 2:
            return None
        sample_count = int(getattr(bundle, 'sample_count', 0) or 0)
        if sample_count < 2:
            return None
        # 降采样轴近似线性：按原始样本序号在 [axis[0], axis[-1]] 上插值
        frac = min(max(sample / max(sample_count - 1, 1), 0.0), 1.0)
        return float(axis[0]) + frac * float(axis[-1] - axis[0])

    def _estimate_depth_m(self, time_ns: float):
        """双程走时(ns) → 估计深度(m)：d = ½·c·t/√εr。"""
        eps = float(self._dielectric_spin.value())
        if eps <= 0.0:
            return None
        return 0.5 * _C_M_PER_NS * float(time_ns) / math.sqrt(eps)

    def _point_row_values(self, index: int, trace: int, sample: int) -> tuple:
        """单行五列文本（# / 道 / 采样点 / 时间(ns) / 深度(m)）。"""
        time_ns = self._sample_time_ns(sample)
        depth_m = (self._estimate_depth_m(time_ns)
                   if time_ns is not None else None)
        return (
            str(index + 1),
            str(trace + 1),
            str(sample + 1),
            ('%.2f' % time_ns) if time_ns is not None else '--',
            ('%.3f' % depth_m) if depth_m is not None else '--',
        )

    def _append_points_row(self, index: int) -> None:
        """末行增量插入（拾取热路径）：O(1) 追加，不重建整张表。"""
        table = self._points_table
        trace, sample = self._points[index]
        row = table.rowCount()
        table.insertRow(row)
        for col, text in enumerate(self._point_row_values(index, trace, sample)):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, col, item)
        self._points_count_label.setText('%d 个点' % len(self._points))

    def _refresh_points_table(self) -> None:
        """整表重建（外部整列替换 / 介电常数变化 / 清空）。"""
        table = self._points_table
        table.blockSignals(True)
        table.setRowCount(0)
        for index, (trace, sample) in enumerate(self._points):
            row = table.rowCount()
            table.insertRow(row)
            for col, text in enumerate(
                    self._point_row_values(index, trace, sample)):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, col, item)
        table.blockSignals(False)
        self._points_count_label.setText('%d 个点' % len(self._points))
