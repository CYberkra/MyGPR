"""Agent Copilot drawer: compact, read-only data-aware processing plan assistant."""
from __future__ import annotations

import json

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon,
    IconWidget,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
    TransparentToolButton,
    isDarkTheme,
)

from ui import constants
from ui.design_tokens import color, radius, rgba
from ui.desktop_backend_facade import kimi_code_subscription_status
from ui.page_scaffold import style_transparent_scroll
from ui.qt_defer import defer_call
from ui.widgets.action_feedback import bind_rebound, flash_border
from ui.widgets.elided_caption import ElidedCaptionLabel
from ui.widgets.elided_combo import ElidedComboBox
from ui.widgets.survey_art import PlanTrace


class _StepCard(QFrame):
    """Single compact vertical step card for the Copilot drawer."""

    apply_requested = pyqtSignal(str, dict)

    def __init__(self, index: int, method_id: str, parameters: dict, params_json: str,
                 reason: str, dark: bool, parent=None):
        super().__init__(parent)
        self.setObjectName("agentStepCard")
        self.method_id = method_id
        self.parameters = dict(parameters)
        self.params_json = params_json
        self.reason = reason

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        head_row = QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.setSpacing(6)
        head = ElidedCaptionLabel(self)
        head.setObjectName("agentStepTitle")
        head.setText(f"{index:02d} · {method_id}")
        head.setAccessibleName(head.toolTip())
        title_font = head.font()
        title_font.setPointSize(constants.FONT_SIZE_BODY)
        title_font.setBold(True)
        head.setFont(title_font)
        head_row.addWidget(head, 1)
        self._apply_button = PushButton("加入", self)
        self._apply_button.setObjectName("agentStepApplyBtn")
        self._apply_button.setMinimumHeight(30)
        bind_rebound(self._apply_button)
        self._apply_button.setToolTip("将该步骤加入当前处理链")
        self._apply_reset_timer = QTimer(self)
        self._apply_reset_timer.setSingleShot(True)
        self._apply_reset_timer.timeout.connect(lambda: self._apply_button.setText("加入"))
        self._apply_button.clicked.connect(self._on_apply_clicked)
        head_row.addWidget(self._apply_button)
        layout.addLayout(head_row)

        params = CaptionLabel(params_json, self)
        params.setObjectName("agentStepParams")
        params.setTextFormat(Qt.TextFormat.PlainText)
        params.setWordWrap(True)
        params.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        params.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        mono = QFont()
        mono.setFamilies(list(constants.FONT_MONO_STACK))
        mono.setPointSize(constants.FONT_SIZE_SECONDARY)
        params.setFont(mono)
        params.setToolTip(params_json)
        layout.addWidget(params)

        if reason:
            desc = CaptionLabel(reason, self)
            desc.setObjectName("agentStepReason")
            desc.setTextFormat(Qt.TextFormat.PlainText)
            desc.setWordWrap(True)
            desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(desc)

        self.apply_theme(dark)

    def _on_apply_clicked(self) -> None:
        self.reset_apply_feedback()
        self.apply_requested.emit(self.method_id, dict(self.parameters))

    def reset_apply_feedback(self) -> None:
        self._apply_reset_timer.stop()
        self._apply_button.setText("加入")

    def show_applied(self) -> None:
        self._apply_button.setText("✓ 已加入")
        self._apply_reset_timer.start(1200)

    def apply_theme(self, dark: bool) -> None:
        self.setStyleSheet(
            f"QFrame#agentStepCard {{ background: {color('surface_card', dark)};"
            f" border: 1px solid {color('border_default', dark)};"
            f" border-radius: {radius('lg')}px; }}"
            f"QLabel#agentStepTitle {{ color: {color('text_primary', dark)}; background: transparent; }}"
            f"QLabel#agentStepParams {{ color: {color('text_accent', dark)};"
            f" background: {rgba('primary', 0.10 if dark else 0.07, dark)};"
            f" border-radius: {radius('sm')}px; padding: 3px 6px; }}"
            f"QLabel#agentStepReason {{ color: {color('text_secondary', dark)}; background: transparent; }}"
        )


class AgentPage(QWidget):
    """Copilot drawer widget: select context, enter goal, inspect validated Kimi plan."""

    _theme_refresh_children = True
    open_settings_requested = pyqtSignal()
    analysis_requested = pyqtSignal(str, str, str, str)
    cancel_requested = pyqtSignal()
    refresh_requested = pyqtSignal()
    close_requested = pyqtSignal()
    apply_step_requested = pyqtSignal(str, str, dict)
    apply_all_requested = pyqtSignal(str, list)

    def __init__(self, parent=None, *, defer_status=False):
        super().__init__(parent)
        self.setObjectName("agentCopilotDrawer")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._projects = []
        self._connected = False
        self._busy = False
        self._plan = None
        self._plan_stale = True
        self._dark = isDarkTheme()
        self._step_cards: list[_StepCard] = []
        self._pending_apply: _StepCard | bool | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 12)
        root.setSpacing(10)
        root.addLayout(self._build_header())
        self._query = QWidget(self)
        query_layout = QVBoxLayout(self._query)
        query_layout.setContentsMargins(0, 0, 0, 0)
        query_layout.setSpacing(10)
        query_layout.addLayout(self._build_context_strip())
        query_layout.addLayout(self._build_composer())
        root.addWidget(self._query)

        self._result_scroll = QScrollArea(self)
        self._result_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._result_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        style_transparent_scroll(self._result_scroll)
        results = self._build_result_feed(self._result_scroll)
        self._result_scroll.setWidget(results)
        results.setAutoFillBackground(False)
        self._result_scroll.viewport().setAutoFillBackground(False)
        root.addWidget(self._result_scroll, 1)

        self._connect_local_signals()
        if defer_status:
            # showEvent refreshes the local subscription before any action.
            self.apply_theme(self._dark)
            self._sync_enabled()
        else:
            self.refresh_status()

    # ============================================================ UI Build
    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        icon = IconWidget(FluentIcon.ROBOT, self)
        icon.setFixedSize(18, 18)
        row.addWidget(icon)
        title = StrongBodyLabel("Agent", self)
        title.setObjectName("agentWorkspaceTitle")
        row.addWidget(title)

        self._connection = CaptionLabel("未连接", self)
        self._connection.setObjectName("agentKimiConnectionStatus")
        row.addWidget(self._connection)
        row.addStretch(1)

        self._settings_button = TransparentToolButton(FluentIcon.SETTING, self)
        self._settings_button.setObjectName("agentOpenProviderSettings")
        self._settings_button.setFixedSize(*constants.OUTPUT_PANEL_BTN_SIZE)
        self._settings_button.setToolTip("管理 Kimi Code 连接")
        self._settings_button.setAccessibleName("管理连接")
        row.addWidget(self._settings_button)

        self._close_button = TransparentToolButton(FluentIcon.CLOSE, self)
        self._close_button.setObjectName("agentCloseDrawerButton")
        self._close_button.setFixedSize(*constants.OUTPUT_PANEL_BTN_SIZE)
        self._close_button.setToolTip("收起 Agent 抽屉 (Ctrl+Shift+A)")
        self._close_button.setAccessibleName("收起 Agent 抽屉")
        self._close_button.hide()
        row.addWidget(self._close_button)
        return row

    def _build_context_strip(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(6)

        row_top = QHBoxLayout()
        row_top.setSpacing(6)
        self._project_combo = ElidedComboBox(self)
        self._project_combo.setObjectName("agentProjectSelector")
        self._project_combo.setPlaceholderText("未打开项目")
        self._project_combo.setAccessibleName("项目")
        row_top.addWidget(self._project_combo, 1)

        self._line_combo = ElidedComboBox(self)
        self._line_combo.setObjectName("agentLineSelector")
        self._line_combo.setPlaceholderText("暂无测线")
        self._line_combo.setAccessibleName("测线")
        row_top.addWidget(self._line_combo, 1)
        box.addLayout(row_top)

        self._input_combo = ElidedComboBox(self)
        self._input_combo.setObjectName("agentInputSelector")
        self._input_combo.setPlaceholderText("选择数据来源")
        self._input_combo.setAccessibleName("输入")
        box.addWidget(self._input_combo)
        return box

    def _build_composer(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(6)

        self._requirement = PlainTextEdit(self)
        self._requirement.setObjectName("agentRequirementEditor")
        self._requirement.setAccessibleName("处理目标，Ctrl+Enter 分析")
        self._requirement.setPlaceholderText(
            "描述处理目标，例如：抑制背景和随机噪声，保留局部反射（Ctrl+Enter 分析）")
        self._requirement.setMinimumHeight(76)
        self._requirement.setMaximumHeight(102)
        box.addWidget(self._requirement)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self._analyze_button = PrimaryPushButton("分析方案", self, FluentIcon.ROBOT)
        self._analyze_button.setObjectName("agentAnalyzeButton")
        self._cancel_button = PushButton("取消", self)
        self._cancel_button.setObjectName("agentCancelButton")
        self._cancel_button.hide()
        actions.addWidget(self._analyze_button, 1)
        actions.addWidget(self._cancel_button)
        box.addLayout(actions)

        privacy = CaptionLabel("仅发送目标、匿名统计与算法目录；不传原始矩阵与坐标。", self)
        privacy.setObjectName("agentPrivacyHint")
        privacy.setWordWrap(True)
        box.addWidget(privacy)

        self._state = CaptionLabel("请先打开项目并选择测线。", self)
        self._state.setObjectName("agentWorkflowStatus")
        self._state.setTextFormat(Qt.TextFormat.PlainText)
        self._state.setWordWrap(True)
        box.addWidget(self._state)

        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self._requirement)
        shortcut.activated.connect(self._request_analysis)
        return box

    def _build_result_feed(self, parent) -> QWidget:
        panel = QWidget(parent)
        panel.setObjectName("agentResultFeed")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 4, 4)
        layout.setSpacing(10)

        self._empty_trace = PlanTrace(panel)
        layout.addWidget(self._empty_trace, 0, Qt.AlignmentFlag.AlignHCenter)

        self._plan_summary = BodyLabel("尚未生成方案。", panel)
        self._plan_summary.setObjectName("agentPlanSummary")
        self._plan_summary.setTextFormat(Qt.TextFormat.PlainText)
        self._plan_summary.setWordWrap(True)
        self._plan_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self._plan_summary)

        self._metrics_title = StrongBodyLabel("数据发现", panel)
        layout.addWidget(self._metrics_title)
        self._metrics_box = QFrame(panel)
        self._metrics_box.setObjectName("agentMetricsBox")
        self._metrics_grid = QGridLayout(self._metrics_box)
        self._metrics_grid.setContentsMargins(8, 6, 8, 6)
        self._metrics_grid.setHorizontalSpacing(10)
        self._metrics_grid.setVerticalSpacing(4)
        layout.addWidget(self._metrics_box)

        steps_header = QHBoxLayout()
        steps_header.setContentsMargins(0, 0, 0, 0)
        steps_header.setSpacing(6)
        self._steps_title = StrongBodyLabel("建议步骤", panel)
        steps_header.addWidget(self._steps_title, 1)
        self._apply_all_btn = PushButton("全部加入处理链", panel)
        self._apply_all_btn.setObjectName("agentApplyAllBtn")
        self._apply_all_btn.setMinimumHeight(30)
        self._apply_all_btn.setToolTip("将全部建议步骤按顺序加入当前处理链")
        self._apply_all_reset_timer = QTimer(self)
        self._apply_all_reset_timer.setSingleShot(True)
        self._apply_all_reset_timer.timeout.connect(self._reset_apply_all_feedback)
        steps_header.addWidget(self._apply_all_btn)
        layout.addLayout(steps_header)
        self._steps_box = QWidget(panel)
        self._steps_layout = QVBoxLayout(self._steps_box)
        self._steps_layout.setContentsMargins(0, 0, 0, 0)
        self._steps_layout.setSpacing(6)
        layout.addWidget(self._steps_box)

        self._warnings_title = StrongBodyLabel("警告与限制", panel)
        layout.addWidget(self._warnings_title)
        self._warnings = PlainTextEdit(panel)
        self._warnings.setObjectName("agentPlanWarnings")
        self._warnings.setReadOnly(True)
        self._warnings.setMinimumHeight(52)
        self._warnings.setMaximumHeight(96)
        layout.addWidget(self._warnings)

        layout.addStretch(1)
        self._result_fields = (
            self._metrics_title, self._metrics_box,
            self._steps_title, self._steps_box,
            self._warnings_title, self._warnings,
        )
        self._sync_result_visibility()
        return panel

    def _sync_result_visibility(self) -> None:
        has_plan = self._plan is not None
        self._empty_trace.setVisible(not has_plan)
        self._plan_summary.setAlignment(Qt.AlignmentFlag.AlignLeft if has_plan else Qt.AlignmentFlag.AlignCenter)
        token = 'text_primary' if has_plan else 'text_muted'
        self._plan_summary.setTextColor(color(token, False), color(token, True))
        for field in self._result_fields:
            field.setVisible(has_plan)
        self._apply_all_btn.setVisible(has_plan and bool(getattr(self._plan, "steps", ())))

    def _connect_local_signals(self) -> None:
        self._settings_button.clicked.connect(self.open_settings_requested)
        self._close_button.clicked.connect(self.close_requested)
        self._project_combo.currentIndexChanged.connect(self._project_changed)
        self._line_combo.currentIndexChanged.connect(self._line_changed)
        self._input_combo.currentIndexChanged.connect(self._input_changed)
        self._requirement.textChanged.connect(self._requirement_changed)
        self._analyze_button.clicked.connect(self._request_analysis)
        bind_rebound(self._analyze_button, self._settings_button, self._apply_all_btn)
        self._cancel_button.clicked.connect(self.cancel_requested)
        self._apply_all_btn.clicked.connect(self._emit_apply_all)

    # ============================================================ Public API
    def set_close_button_visible(self, visible: bool) -> None:
        self._close_button.setVisible(bool(visible))

    def apply_theme(self, dark: bool, *, refresh_views=True) -> None:
        self._dark = bool(dark)
        tone = 'success' if self._connected else 'text_muted'
        self.setStyleSheet(
            f"QWidget#agentCopilotDrawer {{ background: {color('bg_surface', dark)};"
            f" border-left: 1px solid {color('border_default', dark)}; }}"
            f"QLabel#agentWorkspaceTitle {{ color: {color('text_primary', dark)};"
            f" font-size: {constants.FONT_SIZE_BODY}pt; font-weight: 700; }}"
            f"QLabel#agentKimiConnectionStatus {{ color: {color(tone, dark)};"
            f" background: {rgba(tone, .10, dark)}; border-radius: 10px; padding: 2px 8px; }}"
            f"QLabel#agentPrivacyHint {{ color: {color('text_muted', dark)}; }}"
            f"QLabel#agentWorkflowStatus {{ color: {color('text_secondary', dark)}; }}"
            f"QFrame#agentMetricsBox {{ background: {color('bg_subtle', dark)};"
            f" border: 1px solid {color('border_default', dark)};"
            f" border-radius: {radius('md')}px; }}"
            f"QPlainTextEdit#agentPlanWarnings {{ background: {rgba('warning', 0.12 if dark else 0.08, dark)};"
            f" border: 1px solid {rgba('warning', 0.35, dark)};"
            f" border-radius: {radius('md')}px; color: {color('text_primary', dark)}; }}"
        )
        if refresh_views:
            for card in self._step_cards:
                card.apply_theme(self._dark)

    def refresh_status(self) -> None:
        status = kimi_code_subscription_status()
        if status.executable is None:
            text = "未安装"
        elif status.configuration_error:
            text = "配置异常"
        elif status.oauth_configured:
            text = "已登录"
        else:
            text = "未连接"
        self._connection.setText(text)
        self._connection.setToolTip(
            "本地登录状态不代表凭据仍然有效；请求时会验证订阅与网络。"
            if status.oauth_configured else "点击右侧设置图标配置 Kimi Code 连接")
        self._connected = bool(status.oauth_configured and not status.configuration_error)
        self._settings_button.setToolTip("管理连接" if self._connected else "连接 Kimi Code")
        self.apply_theme(self._dark)
        self._sync_enabled()

    def set_projects(self, projects: list) -> None:
        project_id, line_id, artifact_id = self.selection()
        self._projects = list(projects or [])
        self._project_combo.blockSignals(True)
        self._project_combo.clear()
        for project in self._projects:
            self._project_combo.addItem(project.name, userData=project.project_id)
        index = self._project_combo.findData(project_id)
        self._project_combo.setCurrentIndex(max(0, index) if self._projects else -1)
        self._project_combo.blockSignals(False)
        self._populate_lines(line_id, artifact_id)
        if not self._projects:
            self._clear_result("请先打开项目并选择测线。")
        elif self._plan is None:
            self._state.setText(
                "填写处理目标后即可生成只读方案。" if self.selection()[1]
                else "当前项目暂无可分析测线。")
        self._sync_enabled()

    def select_line(self, line_id: str) -> None:
        """Sync drawer selection to the active line without interrupting an active run."""
        if self._busy or not line_id:
            return
        index = self._line_combo.findData(line_id)
        if index >= 0 and index != self._line_combo.currentIndex():
            self._line_combo.setCurrentIndex(index)

    def _current_project(self):
        index = self._project_combo.currentIndex()
        return self._projects[index] if 0 <= index < len(self._projects) else None

    def _current_line(self):
        project = self._current_project()
        if project is None:
            return None
        index = self._line_combo.currentIndex()
        return project.lines[index] if 0 <= index < len(project.lines) else None

    def _populate_lines(self, line_id: str = "", artifact_id: str = "") -> None:
        project = self._current_project()
        self._line_combo.blockSignals(True)
        self._line_combo.clear()
        for line in project.lines if project is not None else ():
            self._line_combo.addItem(f"{line.line_id} · {line.name}", userData=line.line_id)
        index = self._line_combo.findData(line_id)
        self._line_combo.setCurrentIndex(max(0, index) if self._line_combo.count() else -1)
        self._line_combo.blockSignals(False)
        self._populate_inputs(artifact_id)

    def _populate_inputs(self, artifact_id: str = "") -> None:
        line = self._current_line()
        self._input_combo.blockSignals(True)
        self._input_combo.clear()
        self._input_combo.addItem("原始测线", "")
        for artifact in line.artifacts if line is not None else ():
            self._input_combo.addItem(artifact.name, userData=artifact.artifact_id)
        index = self._input_combo.findData(artifact_id)
        self._input_combo.setCurrentIndex(max(0, index))
        self._input_combo.blockSignals(False)

    def selection(self) -> tuple[str, str, str]:
        return (
            str(self._project_combo.currentData() or ""),
            str(self._line_combo.currentData() or ""),
            str(self._input_combo.currentData() or ""),
        )

    def _project_changed(self, _index: int) -> None:
        self._populate_lines()
        self._input_changed()

    def _line_changed(self, _index: int) -> None:
        self._populate_inputs()
        self._input_changed()

    def _input_changed(self, _index: int | None = None) -> None:
        if self._plan is not None:
            self._plan_stale = True
            self._state.setText("输入或需求已变化；当前展示的是旧方案，请重新生成。")
        self._sync_enabled()

    def _requirement_changed(self) -> None:
        self._input_changed()

    def _request_analysis(self) -> None:
        project_id, line_id, artifact_id = self.selection()
        requirement = self._requirement.toPlainText().strip()
        if not project_id or not line_id or not requirement:
            self._state.setText("请选择测线并填写处理目标。")
            return
        if not self._connected or self._busy:
            return
        self.analysis_requested.emit(project_id, line_id, artifact_id, requirement)

    def _sync_enabled(self) -> None:
        has_input = bool(self._project_combo.currentData() and self._line_combo.currentData())
        for widget in (self._project_combo, self._line_combo, self._input_combo, self._requirement):
            widget.setEnabled(not self._busy)
        self._analyze_button.setEnabled(
            not self._busy and self._connected and has_input
            and bool(self._requirement.toPlainText().strip()))
        self._cancel_button.setVisible(self._busy)
        enabled = self.applicable_plan() is not None
        self._apply_all_btn.setEnabled(enabled)
        for card in self._step_cards:
            card._apply_button.setEnabled(enabled)
            if not enabled:
                card.reset_apply_feedback()
        if not enabled:
            self._reset_apply_all_feedback()

    def set_busy(self, busy: bool) -> None:
        started = busy and not self._busy
        self._busy = bool(busy)
        if busy:
            self._plan_stale = True
        self._sync_enabled()
        if started:
            flash_border(self._requirement)
        if not busy:
            return
        self._state.setText(
            "正在重新分析；完成前保留旧方案供参考。"
            if self._plan is not None else "正在准备只读分析…")

    def set_progress(self, message: str) -> None:
        if self._busy:
            self._state.setText(message)

    def set_plan(self, plan) -> None:
        if (plan.project_id, plan.line_id, plan.artifact_id) != self.selection():
            self._state.setText("返回方案与当前输入不一致，已忽略。")
            return
        self._plan = plan
        self._plan_stale = False
        self._sync_result_visibility()
        self._result_scroll.verticalScrollBar().setValue(0)
        self._plan_summary.setText(plan.summary or "模型未提供额外概述。")
        self._populate_metrics(plan.data_summary.values)
        self._clear_step_cards()
        for row, step in enumerate(plan.steps, start=1):
            step_params = dict(step.parameters)
            params_json = json.dumps(step_params, ensure_ascii=False, sort_keys=True)
            card = _StepCard(row, step.method_id, step_params, params_json, step.reason, self._dark, self._steps_box)
            card.apply_requested.connect(self._emit_apply_step)
            self._steps_layout.addWidget(card)
            self._step_cards.append(card)
        warnings = dict.fromkeys(
            [*plan.data_summary.values.get("local_warnings", ()), *plan.warnings])
        self._warnings.setPlainText("\n".join(f"• {item}" for item in warnings) or "无额外警告。")
        self._sync_enabled()
        self._warnings_title.setVisible(bool(warnings))
        self._warnings.setVisible(bool(warnings))
        flash_border(self._metrics_box)
        self._state.setText(
            "方案已生成并通过本地校验；尚未执行。" if plan.steps else
            "未形成处理步骤；请查看警告后补充处理目标。")
        if self._query.parentWidget() is not self:
            defer_call(self, self._reveal_plan)

    def _reveal_plan(self):
        if self._plan and self._query.parentWidget() is not self:
            # Show the completion status and the first result, even if only
            # the first line of the summary happened to be in view.
            top = self._query.geometry().bottom() - self._state.height() - 8
            self._result_scroll.verticalScrollBar().setValue(max(0, top))

    def applicable_plan(self):
        """Only the current, validated proposal is allowed to edit a draft."""
        plan = self._plan
        if (plan is None or self._plan_stale or self._busy or not plan.steps
                or (plan.project_id, plan.line_id, plan.artifact_id) != self.selection()):
            return None
        return plan

    def _emit_apply_step(self, method_id: str, parameters: dict) -> None:
        plan = self.applicable_plan()
        if plan is None:
            return
        card = self.sender()
        self._pending_apply = card if isinstance(card, _StepCard) else None
        try:
            self.apply_step_requested.emit(plan.line_id, method_id, dict(parameters))
        finally:
            self._pending_apply = None

    def _emit_apply_all(self) -> None:
        self._reset_apply_all_feedback()
        plan = self.applicable_plan()
        if plan is None:
            return
        steps = [(step.method_id, dict(step.parameters)) for step in plan.steps]
        self._pending_apply = True
        try:
            self.apply_all_requested.emit(plan.line_id, steps)
        finally:
            self._pending_apply = None

    def _reset_apply_all_feedback(self) -> None:
        self._apply_all_reset_timer.stop()
        self._apply_all_btn.setText("全部加入处理链")

    def confirm_apply(self) -> None:
        """Acknowledge only after the main window accepts the editable draft."""
        if self.applicable_plan() is None:
            return
        pending = self._pending_apply
        if isinstance(pending, _StepCard) and pending in self._step_cards:
            pending.show_applied()
        elif pending is True:
            self._apply_all_btn.setText("✓ 已全部加入")
            self._apply_all_reset_timer.start(1200)

    def set_error(self, message: str) -> None:
        self._state.setText(f"生成失败：{message}")

    def set_cancelled(self) -> None:
        self._state.setText(
            "已取消；当前保留的是旧方案，请重新生成。"
            if self._plan is not None else "已取消。可调整输入或需求后重新生成。")

    def set_context_error(self, message: str) -> None:
        self._state.setText(f"无法读取项目选择：{message}")

    def _clear_step_cards(self) -> None:
        self._reset_apply_all_feedback()
        for card in self._step_cards:
            card.reset_apply_feedback()
            self._steps_layout.removeWidget(card)
            card.deleteLater()
        self._step_cards.clear()

    def _clear_metrics(self) -> None:
        while self._metrics_grid.count():
            item = self._metrics_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _clear_result(self, message: str) -> None:
        self._plan = None
        self._plan_stale = True
        self._sync_result_visibility()
        self._clear_metrics()
        self._clear_step_cards()
        self._plan_summary.setText("尚未生成方案。")
        self._warnings.clear()
        self._state.setText(message)

    @staticmethod
    def _number(values, key: str, suffix: str = "") -> str:
        value = values.get(key)
        return "不可用" if value is None else f"{value:.4g}{suffix}"

    def _populate_metrics(self, values) -> None:
        self._clear_metrics()
        finite_ratio = values["nan_ratio"] + values["inf_ratio"]
        metrics = [
            ("尺寸", f"{values['sample_count']}×{values['trace_count']}"),
            ("窗口", f"{values['analyzed_samples']}×{values['analyzed_traces']}"),
            ("采样", self._number(values, "time_sampling_ns", " ns")),
            ("道距", self._number(values, "trace_interval_m", " m")),
            ("NaN/Inf", f"{finite_ratio:.2%}"),
            ("零能量道", f"{values['zero_trace_ratio']:.2%}"),
            ("低能量道", f"{values['low_energy_trace_ratio']:.2%}"),
            ("晚/早能量", self._number(values, "late_early_energy_ratio")),
            ("道相似度", self._number(values, "adjacent_trace_similarity")),
            ("背景强度", self._number(values, "background_strength_ratio")),
        ]
        mono = QFont()
        mono.setFamilies(list(constants.FONT_MONO_STACK))
        mono.setPointSize(constants.FONT_SIZE_SECONDARY)
        fields = []
        widths = [0, 0, 0, 0]
        for index, (label_text, val_text) in enumerate(metrics):
            lbl = CaptionLabel(label_text, self._metrics_box)
            lbl.setToolTip(label_text)
            val = CaptionLabel(val_text, self._metrics_box)
            val.setFont(mono)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setToolTip(val_text)
            fields.append((lbl, val))
            for column, field in enumerate((lbl, val), start=2 * (index % 2)):
                widths[column] = max(widths[column], field.sizeHint().width())
        # Keep complete quantities, including units, when long dimensions
        # or a wider system font won't fit side by side in the 360px drawer.
        needed = (sum(widths) + 3 * self._metrics_grid.horizontalSpacing()
                  + self._metrics_grid.contentsMargins().left()
                  + self._metrics_grid.contentsMargins().right())
        pairs = 2 if needed <= 310 else 1
        for index, (lbl, val) in enumerate(fields):
            row, col_pair = divmod(index, pairs)
            base_col = col_pair * 2
            self._metrics_grid.addWidget(lbl, row, base_col)
            self._metrics_grid.addWidget(val, row, base_col + 1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # On a short desktop share the scroll area between the query and
        # results. Keep the connection and close buttons pinned in both modes.
        compact = event.size().height() < 440
        destination = self._result_scroll.widget() if compact else self
        if self._query.parentWidget() is destination:
            return
        focus = self.focusWidget()
        self._query.parentWidget().layout().removeWidget(self._query)
        destination.layout().insertWidget(0 if compact else 1, self._query)
        self._query.show()
        if focus is not None and self._query.isAncestorOf(focus):
            focus.setFocus(Qt.FocusReason.OtherFocusReason)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_status()
        self.refresh_requested.emit()


__all__ = ["AgentPage"]
