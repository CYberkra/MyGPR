"""Read-only Agent workspace for data-aware processing plan proposals."""
from __future__ import annotations

import json

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    FluentIcon,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
)

from ui import constants
from ui.desktop_backend_facade import kimi_code_subscription_status


class AgentPage(QWidget):
    """Select one persisted input and inspect a locally validated Kimi plan."""

    open_settings_requested = pyqtSignal()
    analysis_requested = pyqtSignal(str, str, str, str)
    cancel_requested = pyqtSignal()
    refresh_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._projects = []
        self._connected = False
        self._busy = False
        self._plan = None
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(constants.PANEL_SPACING)
        root.addLayout(self._build_header())
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_input_panel(splitter))
        self._result_scroll = QScrollArea(splitter)
        self._result_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._result_scroll.setWidgetResizable(True)
        self._result_scroll.viewport().setAutoFillBackground(False)
        self._result_scroll.setWidget(self._build_result_panel(self._result_scroll))
        self._result_scroll.widget().setAutoFillBackground(False)
        splitter.addWidget(self._result_scroll)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes((360, 760))
        root.addWidget(splitter, 1)
        self._connect_local_signals()
        self.refresh_status()
        self._sync_enabled()

    def _build_header(self):
        row = QHBoxLayout()
        title = StrongBodyLabel("Agent 处理规划", self)
        title.setObjectName("agentWorkspaceTitle")
        row.addWidget(title)
        row.addStretch(1)
        self._connection = CaptionLabel("Kimi Code · 未连接", self)
        self._connection.setObjectName("agentKimiConnectionStatus")
        row.addWidget(self._connection)
        self._settings_button = PushButton("管理连接", self, FluentIcon.SETTING)
        self._settings_button.setObjectName("agentOpenProviderSettings")
        row.addWidget(self._settings_button)
        return row

    def _build_input_panel(self, parent):
        panel = QWidget(parent)
        panel.setMinimumWidth(290)
        panel.setMaximumWidth(460)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 12, 0)
        layout.setSpacing(constants.CARD_SPACING)
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        self._project_combo = ComboBox(panel)
        self._project_combo.setObjectName("agentProjectSelector")
        self._line_combo = ComboBox(panel)
        self._line_combo.setObjectName("agentLineSelector")
        self._input_combo = ComboBox(panel)
        self._input_combo.setObjectName("agentInputSelector")
        self._project_combo.setPlaceholderText("未打开项目")
        self._line_combo.setPlaceholderText("暂无测线")
        for title, selector in (("项目", self._project_combo), ("测线", self._line_combo),
                                ("输入", self._input_combo)):
            label = BodyLabel(title, panel)
            label.setBuddy(selector)
            selector.setAccessibleName(title)
            form.addRow(label, selector)
        layout.addLayout(form)
        requirement_label = BodyLabel("处理目标", panel)
        layout.addWidget(requirement_label)
        self._requirement = PlainTextEdit(panel)
        self._requirement.setObjectName("agentRequirementEditor")
        self._requirement.setPlaceholderText(
            "例如：抑制背景和随机噪声，同时尽量保留局部反射；不要改变振幅的定量可比性。")
        self._requirement.setMinimumHeight(120)
        self._requirement.setMaximumHeight(180)
        layout.addWidget(self._requirement)
        privacy = CaptionLabel(
            "仅发送以上需求、匿名统计和算法目录；不发送雷达矩阵、项目标识、路径或坐标。", panel)
        privacy.setWordWrap(True)
        layout.addWidget(privacy)
        actions = QHBoxLayout()
        self._analyze_button = PrimaryPushButton(
            "分析并生成方案", panel, FluentIcon.ROBOT)
        self._analyze_button.setObjectName("agentAnalyzeButton")
        self._cancel_button = PushButton("取消", panel)
        self._cancel_button.setObjectName("agentCancelButton")
        self._cancel_button.hide()
        actions.addWidget(self._analyze_button, 1)
        actions.addWidget(self._cancel_button)
        layout.addLayout(actions)
        self._state = BodyLabel("请先打开项目并选择测线。", panel)
        self._state.setObjectName("agentWorkflowStatus")
        self._state.setWordWrap(True)
        layout.addWidget(self._state)
        layout.addStretch(1)
        return panel

    def _build_result_panel(self, parent):
        panel = QWidget(parent)
        panel.setMinimumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 0, 0, 0)
        layout.setSpacing(6)
        metrics_title = StrongBodyLabel("数据发现", panel)
        layout.addWidget(metrics_title)
        self._metrics = QTableWidget(0, 4, panel)
        self._metrics.setObjectName("agentDataMetrics")
        self._metrics.setHorizontalHeaderLabels(("指标", "值", "指标", "值"))
        self._metrics.verticalHeader().hide()
        self._metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._metrics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._metrics.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._metrics.setFixedHeight(180)
        self._metrics.verticalHeader().setMinimumSectionSize(
            self._metrics.fontMetrics().height() + 4)
        self._metrics.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._metrics)
        self._plan_summary = BodyLabel("尚未生成方案。", panel)
        self._plan_summary.setObjectName("agentPlanSummary")
        self._plan_summary.setTextFormat(Qt.TextFormat.PlainText)
        self._plan_summary.setWordWrap(True)
        layout.addWidget(self._plan_summary)
        steps_title = StrongBodyLabel("建议步骤", panel)
        layout.addWidget(steps_title)
        self._steps = QTableWidget(0, 4, panel)
        self._steps.setObjectName("agentPlanSteps")
        self._steps.setHorizontalHeaderLabels(("顺序", "方法", "参数", "理由"))
        self._steps.verticalHeader().hide()
        self._steps.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._steps.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._steps.setWordWrap(True)
        # QTableWidget's 192px size hint otherwise pushes warnings below the fold.
        self._steps.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self._steps.setMinimumHeight(88)
        header = self._steps.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._steps.setColumnWidth(2, 180)
        layout.addWidget(self._steps, 1)
        warnings_title = StrongBodyLabel("警告与限制", panel)
        layout.addWidget(warnings_title)
        self._warnings = PlainTextEdit(panel)
        self._warnings.setObjectName("agentPlanWarnings")
        self._warnings.setReadOnly(True)
        self._warnings.setMinimumHeight(54)
        self._warnings.setMaximumHeight(88)
        layout.addWidget(self._warnings)
        scope = CaptionLabel("方案仅供人工审查，本阶段不会自动执行或写入处理成果。", panel)
        scope.setWordWrap(True)
        layout.addWidget(scope)
        for table in (self._metrics, self._steps):
            table.horizontalHeader().setDefaultAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            table.setShowGrid(False)
            table.setAlternatingRowColors(True)
        self._result_fields = (metrics_title, self._metrics, steps_title,
                               self._steps, warnings_title, self._warnings)
        self._sync_result_visibility()
        return panel

    def _sync_result_visibility(self):
        has_plan = self._plan is not None
        for field in self._result_fields:
            field.setVisible(has_plan)
        self._plan_summary.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            if has_plan else Qt.AlignmentFlag.AlignCenter)
        layout = self._plan_summary.parentWidget().layout()
        layout.setStretch(layout.indexOf(self._plan_summary), 0 if has_plan else 1)

    def _connect_local_signals(self):
        self._settings_button.clicked.connect(self.open_settings_requested)
        self._project_combo.currentIndexChanged.connect(self._project_changed)
        self._line_combo.currentIndexChanged.connect(self._line_changed)
        self._input_combo.currentIndexChanged.connect(self._input_changed)
        self._requirement.textChanged.connect(self._requirement_changed)
        self._analyze_button.clicked.connect(self._request_analysis)
        self._cancel_button.clicked.connect(self.cancel_requested)

    def refresh_status(self) -> None:
        status = kimi_code_subscription_status()
        if status.executable is None:
            text = "Kimi Code · 未安装运行时"
        elif status.configuration_error:
            text = "Kimi Code · 配置异常"
        elif status.oauth_configured:
            text = "Kimi Code · 本地已登录"
        else:
            text = "Kimi Code · 未连接"
        self._connection.setText(text)
        self._connection.setToolTip(
            "本地登录状态不代表凭据仍然有效；请求时会验证订阅与网络。"
            if status.oauth_configured else "")
        self._connected = status.oauth_configured and not status.configuration_error
        self._settings_button.setText("管理连接" if self._connected else "连接 Kimi Code")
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
        self.analysis_requested.emit(project_id, line_id, artifact_id, requirement)

    def _sync_enabled(self) -> None:
        has_input = bool(self._project_combo.currentData() and self._line_combo.currentData())
        for widget in (self._project_combo, self._line_combo, self._input_combo, self._requirement):
            widget.setEnabled(not self._busy)
        self._analyze_button.setEnabled(
            not self._busy and self._connected and has_input
            and bool(self._requirement.toPlainText().strip()))
        self._cancel_button.setVisible(self._busy)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._sync_enabled()
        if not busy:
            return
        self._state.setText("正在准备只读分析…")
        if self._plan is not None:
            self._state.setText("正在重新分析；完成前保留旧方案供参考。")

    def set_progress(self, message: str) -> None:
        if self._busy:
            self._state.setText(message)

    def set_plan(self, plan) -> None:
        if (plan.project_id, plan.line_id, plan.artifact_id) != self.selection():
            self._state.setText("返回方案与当前输入不一致，已忽略。")
            return
        self._plan = plan
        self._sync_result_visibility()
        self._result_scroll.verticalScrollBar().setValue(0)
        self._plan_summary.setText(plan.summary or "模型未提供额外概述。")
        self._populate_metrics(plan.data_summary.values)
        self._steps.setRowCount(len(plan.steps))
        for row, step in enumerate(plan.steps):
            values = (
                str(row + 1), step.method_id,
                json.dumps(dict(step.parameters), ensure_ascii=False, sort_keys=True),
                step.reason,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self._steps.setItem(row, column, item)
        self._steps.resizeRowsToContents()
        warnings = dict.fromkeys(
            [*plan.data_summary.values.get("local_warnings", ()), *plan.warnings])
        self._warnings.setPlainText("\n".join(f"• {item}" for item in warnings) or "无额外警告。")
        self._state.setText(
            "方案已生成并通过本地校验；尚未执行。" if plan.steps else
            "未形成处理步骤；请查看警告后补充处理目标。")

    def set_error(self, message: str) -> None:
        self._state.setText(f"生成失败：{message}")

    def set_cancelled(self) -> None:
        self._state.setText("已取消。可调整输入或需求后重新生成。")
        if self._plan is not None:
            self._state.setText("已取消；当前保留的是旧方案，请重新生成。")

    def set_context_error(self, message: str) -> None:
        self._state.setText(f"无法读取项目选择：{message}")

    def _clear_result(self, message: str) -> None:
        self._plan = None
        self._sync_result_visibility()
        self._metrics.setRowCount(0)
        self._steps.setRowCount(0)
        self._plan_summary.setText("尚未生成方案。")
        self._warnings.clear()
        self._state.setText(message)

    @staticmethod
    def _number(values, key: str, suffix: str = "") -> str:
        value = values.get(key)
        return "不可用" if value is None else f"{value:.4g}{suffix}"

    def _populate_metrics(self, values) -> None:
        finite_ratio = values["nan_ratio"] + values["inf_ratio"]
        metrics = [
            ("数据尺寸", f"{values['sample_count']} × {values['trace_count']}"),
            ("分析窗口", f"{values['analyzed_samples']} × {values['analyzed_traces']}"),
            ("时间采样", self._number(values, "time_sampling_ns", " ns")),
            ("道间距", self._number(values, "trace_interval_m", " m")),
            ("NaN／Inf", f"{finite_ratio:.2%}"),
            ("零能量道", f"{values['zero_trace_ratio']:.2%}"),
            ("低能量道", f"{values['low_energy_trace_ratio']:.2%}"),
            ("晚／早能量", self._number(values, "late_early_energy_ratio")),
            ("相邻道相似度", self._number(values, "adjacent_trace_similarity")),
            ("背景强度", self._number(values, "background_strength_ratio")),
        ]
        self._metrics.setRowCount(5)
        for index, (label, value) in enumerate(metrics):
            row, pair = divmod(index, 2)
            label_column = pair * 2
            for column, text in enumerate((label, value), start=label_column):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self._metrics.setItem(row, column, item)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_status()
        self.refresh_requested.emit()


__all__ = ["AgentPage"]
