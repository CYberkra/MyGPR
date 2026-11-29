"""Processing workbench: saved result tabs, per-input drafts and frozen submissions."""
from collections.abc import Mapping
from copy import deepcopy
import json

from PyQt6.QtCore import QEasingCurve, Qt, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QDialog, QHBoxLayout, QScrollArea, QSplitter,
    QTabWidget, QTreeWidget, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    CaptionLabel, CheckBox, LineEdit, MessageBox,
    PrimaryPushButton, ProgressBar, PushButton, TransparentToolButton,
    isDarkTheme,
)
from qfluentwidgets import FluentIcon as FIF

from ui import constants, design_tokens
from ui.file_tree import artifact_parameters, artifact_direct_parent, artifact_step
from ui.file_tree import build_lineage_model as build_lineage_model  # explicit re-export
from ui.motion import animate_progress, animations_enabled
from ui.page_scaffold import make_form_row, refill_combo
from ui.widgets import PipelineList, clear_invalid
from ui.widgets.bscan_workspace import BScanWorkspace
from ui.widgets.bscan_layout_snapshot import persistent_layout
from ui.widgets.bscan_layout_merge import merge_line_layout
from ui.widgets.collapsible_card import make_collapsible_card
from ui.widgets.object_context_menu import ObjectMenuBinding
from ui.widgets.elided_caption import ElidedCaptionLabel
from ui.pages.processing_steps import ProcessingSteps
from ui.pages.processing_sidebar import ProcessingSidebar
from ui.pages.processing_menus import ProcessingMenus
from ui.pages.processing_chain_view import ProcessingChainView
from ui.pages.processing_comparison import LineComparison
from ui.pages.processing_selection import ProcessingSelection
from ui.pages.processing_gain_preview import ProcessingGainPreview
from ui.widgets.line_drag_combo import LineDragComboBox


class ProcessingPage(ProcessingGainPreview, ProcessingChainView, ProcessingSteps,
                     ProcessingSidebar, ProcessingMenus, ProcessingSelection, QWidget):
    gain_preview_requested = pyqtSignal(str, str, str, str, list)
    gain_preview_cancelled = pyqtSignal(str)
    run_requested = pyqtSignal(dict)
    batch_run_requested = pyqtSignal(dict)
    estimate_requested = pyqtSignal(dict)
    cancel_requested = pyqtSignal()
    autotune_requested = pyqtSignal(str, dict, str)
    line_changed = pyqtSignal(str)
    artifact_preview_requested = pyqtSignal(str)
    artifact_catalog_retry_requested = pyqtSignal(str)
    original_preview_requested = pyqtSignal()
    artifact_delete_requested = pyqtSignal(str, list)
    artifact_focus_requested = pyqtSignal(str, str)
    project_resources_toggled = pyqtSignal(bool)
    bscan_view_created = pyqtSignal(object)
    input_activated = pyqtSignal(str, str)
    comparison_preview_requested = pyqtSignal(str, str, str)
    comparison_artifacts_requested = pyqtSignal(str, str, str)
    comparison_artifact_preview_requested = pyqtSignal(str, str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._methods, self._methods_by_id, self._artifacts_by_id = [], {}, {}
        self._artifacts_loaded = False
        self._lines = []
        self._sources = {}
        self._drafts, self._draft_backups, self._layouts = {}, {}, {}
        self._project_id, self._line_id, self._selected_source_key = '', '', ''
        self._selected_revision, self._raw_revision = '', ''
        self._draft_edit_epoch = 0
        self._project_read_only = False
        self._running, self._autotune_running = False, False
        self._run_snapshot, self._completion_pending = None, None
        self._completed_artifact = ''
        self._activation_epoch, self._suspend, self._raw_opened = 0, False, False
        self._source_selected_this_line = False
        self._preview_requested = set()
        self._gain_preview_requests = {}
        self._selected_step = -1
        self._autotune_result = None
        self._autotune_pending_request = None
        self._sm, self._job_id, self._pending_layout = None, '', None
        self._pending_layout_comparison = False
        self._tools_width_animation = None
        self._tools_expanded_width = 300
        self._build_ui()
        self._comparison = LineComparison(self)
        self._layout_save_timer = QTimer(self)
        self._layout_save_timer.setSingleShot(True)
        self._layout_save_timer.setInterval(150)
        self._layout_save_timer.timeout.connect(self._save_session)
        self._connect_internal()
        self._refresh_ui()
        self.apply_theme(isDarkTheme())

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(6)
        header = QHBoxLayout()
        header.setSpacing(8)
        self._resources_btn = TransparentToolButton(FIF.FOLDER, self)
        self._tools_btn = TransparentToolButton(FIF.DEVELOPER_TOOLS, self)
        for button, text in ((self._resources_btn, '项目资源'), (self._tools_btn, '处理工具')):
            button.setCheckable(True)
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.setFixedSize(*constants.TOOL_BTN_SIZE)
            header.addWidget(button)
        self._tools_btn.setChecked(True)
        self._line_combo = LineDragComboBox(self)
        self._line_combo.setPlaceholderText('选择测线')
        self._line_combo.setMinimumWidth(100)
        self._line_combo.setMaximumWidth(160)
        header.addWidget(self._line_combo)
        header.addStretch(1)
        self._input_label = ElidedCaptionLabel(self)
        self._input_label.setText('输入 · 未选择数据')
        self._input_label.setMinimumWidth(self._input_label.fontMetrics().horizontalAdvance('输入 · 原始输入') + 8)
        self._input_label.setMaximumWidth(320)
        header.addWidget(self._input_label)
        self._source_path_btn = TransparentToolButton(FIF.HISTORY, self)
        self._source_path_btn.setCheckable(True)
        self._source_path_btn.setFixedSize(*constants.TOOL_BTN_SIZE)
        self._source_path_btn.setToolTip('查看处理记录')
        self._source_path_btn.setAccessibleName('查看处理记录')
        self._source_path_btn.toggled.connect(self._sync_chain_view)
        header.addWidget(self._source_path_btn)
        self._run_btn = PrimaryPushButton('运行处理', self, FIF.PLAY)
        self._cancel_btn = PushButton('取消任务', self, FIF.CANCEL)
        self._batch_btn = PushButton('批量应用…', self, FIF.PLAY)
        self._batch_btn.setToolTip('将当前处理链应用到多条测线的原始输入')
        header.addWidget(self._batch_btn)
        header.addWidget(self._run_btn)
        header.addWidget(self._cancel_btn)
        root.addLayout(header)
        self._body = QSplitter(Qt.Orientation.Horizontal, self)
        self._body.setChildrenCollapsible(False)
        self._tools_panel = QTabWidget(self._body)
        self._tools_panel.setObjectName('processingTools')
        self._tools_panel.setMinimumWidth(250)
        self._tools_panel.setMaximumWidth(360)
        self._tools_panel.setDocumentMode(True)
        chain_page = QWidget()
        chain_layout = QVBoxLayout(chain_page)
        chain_layout.setContentsMargins(8, 8, 8, 8)
        chain_layout.setSpacing(8)
        self._build_step_tools(chain_page, chain_layout)
        self._processing_options = QWidget(chain_page)
        options = QVBoxLayout(self._processing_options)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(8)
        chain_layout.addWidget(self._processing_options)
        self._lineage_tree = QTreeWidget(self._processing_options)
        self._lineage_tree.setHeaderHidden(True)
        self._lineage_tree.setIndentation(12)
        self._lineage_tree.setMinimumHeight(100)
        self._lineage_tree.setMaximumHeight(160)
        self._lineage_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        sources_header = QHBoxLayout()
        sources_header.addStretch(1)
        self._lineage_more_btn = TransparentToolButton(FIF.MORE, chain_page)
        self._lineage_more_btn.setToolTip('来源操作')
        self._lineage_more_btn.setAccessibleName('来源操作')
        sources_header.addWidget(self._lineage_more_btn)
        options.addLayout(sources_header)
        options.addWidget(self._lineage_tree)
        self._draft_menu_btn = TransparentToolButton(FIF.MORE, chain_page)
        self._draft_menu_btn.setToolTip('处理步骤操作')
        self._draft_menu_btn.setAccessibleName('处理步骤操作')
        self._pipeline_list = PipelineList(self)
        self._pipeline_list.hide()  # Internal step model; the editable chain is its only visible list.
        self._result_name_edit = LineEdit(chain_page)
        self._result_name_edit.setPlaceholderText('可选，留空自动命名')
        options.addLayout(make_form_row('结果名称', self._result_name_edit, parent=self._processing_options))
        self._execution_card, execution = make_collapsible_card('执行与资源', collapsed=True)
        self._save_intermediates_check = CheckBox('保存每步中间成果', self._execution_card)
        self._save_intermediates_check.setChecked(True)
        self._save_intermediates_check.setToolTip('默认保存并逐步展示每个处理结果；大测线可关闭以优先分块和降低资源占用')
        execution.addWidget(self._save_intermediates_check)
        self._estimate_btn = PushButton('估算运行资源', self._execution_card, FIF.SEARCH)
        execution.addWidget(self._estimate_btn)
        self._estimate_label = CaptionLabel('', self._execution_card)
        self._estimate_label.setWordWrap(True)
        execution.addWidget(self._estimate_label)
        options.addWidget(self._execution_card)
        self._autotune_card, tune = make_collapsible_card('自动调参', collapsed=True)
        self._autotune_method_label = CaptionLabel('', self._autotune_card)
        self._autotune_method_label.setWordWrap(True)
        self._autotune_method_label.setTextFormat(Qt.TextFormat.PlainText)
        tune.addWidget(self._autotune_method_label)
        self._autotune_btn = PushButton('开始调参', self._autotune_card)
        self._autotune_result_label = CaptionLabel('', self._autotune_card)
        self._autotune_result_label.setWordWrap(True)
        self._autotune_result_label.setTextFormat(Qt.TextFormat.PlainText)
        self._adopt_params_btn = PushButton('应用建议参数', self._autotune_card)
        self._adopt_params_btn.setEnabled(False)
        tune.addWidget(self._autotune_btn)
        tune.addWidget(self._autotune_result_label)
        tune.addWidget(self._adopt_params_btn)
        options.addWidget(self._autotune_card)
        chain_layout.addStretch(1)
        scroll = QScrollArea(self._tools_panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(chain_page)
        self._chain_scroll = scroll
        self._tools_panel.addTab(scroll, '处理')
        history_page = QWidget()
        history_layout = QVBoxLayout(history_page)
        history_layout.setContentsMargins(8, 8, 8, 8)
        history_header = QHBoxLayout()
        history_header.addStretch(1)
        self._history_more_btn = TransparentToolButton(FIF.MORE, history_page)
        self._history_more_btn.setToolTip('历史运行操作')
        self._history_more_btn.setAccessibleName('历史运行操作')
        history_header.addWidget(self._history_more_btn)
        history_layout.addLayout(history_header)
        self._history_tree = QTreeWidget(history_page)
        self._history_tree.setHeaderHidden(True)
        self._history_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        history_layout.addWidget(self._history_tree)
        self._tools_panel.addTab(history_page, '历史')
        center = QWidget(self._body)
        main = QVBoxLayout(center)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(4)
        self._build_chain_view(main)
        self._draft_revision_hint = CaptionLabel('', center)
        self._draft_revision_hint.setWordWrap(True)
        main.addWidget(self._draft_revision_hint)
        self._catalog_error_row = QWidget(center)
        catalog_error_layout = QHBoxLayout(self._catalog_error_row)
        catalog_error_layout.setContentsMargins(0, 0, 0, 0)
        self._catalog_error_label = CaptionLabel('', self._catalog_error_row)
        self._catalog_error_label.setWordWrap(True)
        self._catalog_error_label.setTextFormat(Qt.TextFormat.PlainText)
        self._catalog_retry_button = PushButton('重试成果列表', self._catalog_error_row)
        self._catalog_retry_button.clicked.connect(self._retry_artifact_catalog)
        catalog_error_layout.addWidget(self._catalog_error_label, 1)
        catalog_error_layout.addWidget(self._catalog_retry_button)
        self._catalog_error_row.hide()
        main.addWidget(self._catalog_error_row)
        self._workspace = BScanWorkspace(center)
        self._bscan_container = self._workspace
        main.addWidget(self._workspace, 1)
        self._body.setStretchFactor(0, 0)
        self._body.setStretchFactor(1, 1)
        self._body.setSizes([300, 850])
        root.addWidget(self._body, 1)
        progress = QHBoxLayout()
        self._progress_bar = ProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_label = CaptionLabel('', self)
        self._progress_label.setWordWrap(True)
        progress.addWidget(self._progress_bar, 1)
        progress.addWidget(self._progress_label, 2)
        self._progress_row_widget = QWidget(self)
        self._progress_row_widget.setLayout(progress)
        self._progress_row_widget.hide()
        root.addWidget(self._progress_row_widget)
        self._completion_btn = PushButton('查看新结果', self)
        self._completion_btn.hide()
        root.addWidget(self._completion_btn)

    def _apply_polish_theme(self, dark):
        t = design_tokens.tokens(dark)
        self._tools_panel.setStyleSheet(
            f'QTabWidget#processingTools::pane {{ border: 1px solid {t["border_default"]};'
            f' background: {t["bg_surface"]}; border-radius: 6px; }}'
            f'QTabBar::tab {{ background: transparent; color: {t["text_secondary"]};'
            ' padding: 6px 12px; border: none; border-bottom: 2px solid transparent; }'
            f'QTabBar::tab:selected {{ color: {t["text_primary"]};'
            f' border-bottom: 2px solid {t["primary"]}; }}')
        self._input_label.setStyleSheet(f'color: {t["text_secondary"]};')
        self._param_empty_hint.setStyleSheet(f'color: {t["text_muted"]};')
        self._method_browser.apply_theme(dark)
        self._draft_revision_hint.setStyleSheet(f'color: {t["warning"]};')
        self._chain_panel.setStyleSheet(
            f'QWidget#processingChainPanel {{ background: {t["bg_subtle"]};'
            f' border: 1px solid {t["border_default"]}; border-radius: 6px; }}')

    def _connect_internal(self):
        self._connect_chain_view()
        self._line_combo.currentIndexChanged.connect(self._on_line_combo_changed)
        self._pipeline_list.sig_step_selected.connect(self._on_step_selected)
        self._pipeline_list.sig_edit_requested.connect(self._open_step_editor)
        self._pipeline_list.sig_duplicate_requested.connect(self._duplicate_step)
        self._pipeline_list.sig_changed.connect(self._draft_changed)
        self._result_name_edit.textChanged.connect(self._draft_changed)
        self._run_btn.clicked.connect(self._on_run_clicked)
        self._batch_btn.clicked.connect(self._on_batch_clicked)
        self._estimate_btn.clicked.connect(self._on_estimate_clicked)
        self._save_intermediates_check.toggled.connect(self._invalidate_estimate)
        self._cancel_btn.clicked.connect(self.cancel_requested)
        self._workspace.active_changed.connect(self._activate_source)
        self._workspace.user_layout_interaction.connect(self._cancel_pending_layout)
        self._workspace.layout_changed.connect(self._schedule_layout_save)
        self._workspace.selection_step_allowed = self._selection_step_allowed
        self._workspace.selection_step_requested.connect(self._selection_to_step)
        self._workspace.source_activated_by_user.connect(self._activate_comparison_source)
        self._workspace.preview_requested.connect(self._request_preview)
        self._workspace.preview_retry_requested.connect(self.retry_preview)
        self._workspace.source_menu_actions = self._add_tab_source_actions
        self._workspace.view_created.connect(self.bscan_view_created)
        self._tools_btn.toggled.connect(self._toggle_tools)
        self._resources_btn.toggled.connect(self._toggle_resources)
        self._lineage_tree.itemClicked.connect(self._open_tree_item)
        self._history_tree.itemClicked.connect(self._open_tree_item)
        self._lineage_menu_binding = ObjectMenuBinding(self, self._lineage_tree,
            lambda pos: self._tree_menu(self._lineage_tree, pos))
        self._history_menu_binding = ObjectMenuBinding(self, self._history_tree,
            lambda pos: self._tree_menu(self._history_tree, pos))
        self._lineage_more_btn.clicked.connect(self._lineage_menu_binding.show_keyboard)
        self._history_more_btn.clicked.connect(self._history_menu_binding.show_keyboard)
        self._draft_menu_btn.clicked.connect(self._show_draft_menu)
        self._completion_btn.clicked.connect(self.show_latest_result)
        self._autotune_btn.clicked.connect(self._on_autotune_clicked)
        self._adopt_params_btn.clicked.connect(self._on_adopt_params)
        self._run_shortcut = QShortcut(QKeySequence('Ctrl+R'), self)
        self._run_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._run_shortcut.setAutoRepeat(False)
        self._run_shortcut.activated.connect(self._on_run_clicked)

    def _draft_key(self, source=None):
        key = self._selected_source_key if source is None else source
        revision = (self._selected_revision if source is None
                    else str(self._sources.get(key, {}).get('revision') or ''))
        return (self._project_id, self._line_id, key, revision)

    def _stash_draft(self):
        if self._suspend or not self._selected_source_key:
            return
        self._drafts[self._draft_key()] = deepcopy({
            **self.current_pipeline(), 'steps': self._pipeline_list.draft_steps(),
        })

    def _draft_changed(self, *_):
        if self._suspend:
            return
        self._invalidate_gain_previews()
        self._draft_edit_epoch += 1
        self._stash_draft()
        self._refresh_ui()
        self._save_session()

    def _draft_locked(self):
        return bool(self._running and self._run_snapshot and
                    self._run_snapshot['key'] == self._draft_key())

    def _activate_source(self, key):
        if self._suspend:
            return
        key = str(key or '')
        previous_comparison = self._comparison.active
        self._comparison.active = key if self._comparison.owns(key) else ''
        if self._comparison.active:
            if self._comparison.active != previous_comparison:
                self._activation_epoch += 1
                self._close_gain_previews()
            self._refresh_ui()
            return
        revision = str(self._sources.get(key, {}).get('revision') or '')
        if key != self._selected_source_key or revision != self._selected_revision:
            self._stash_draft()
            self._selected_source_key = key
            self._selected_revision = revision
            if key:
                self._source_selected_this_line = True
            self._activation_epoch += 1
            self._reset_step_tools()
            draft = self._drafts.get(self._draft_key(), {})
            self._suspend = True
            self._pipeline_list.set_steps(deepcopy(draft.get('steps') or []))
            self._result_name_edit.setText(str(draft.get('result_name') or ''))
            self._suspend = False
            self._on_step_selected(-1)
            if self._pipeline_list.count():
                self._pipeline_list.select_step(0)
        self._refresh_ui()
        self._save_session()
        self.input_activated.emit(self._line_id if self._selected_source_key else '', self._input_artifact_id())

    def _activate_comparison_source(self, key):
        # Only an explicit tab action supersedes a pending layout restore.
        self._cancel_pending_layout()
        if self._comparison.owns(str(key or '')):
            self._comparison.make_input(str(key))
        self._save_session()

    def _cancel_pending_layout(self):
        self._pending_layout = None
        self._pending_layout_comparison = False

    def _refresh_ui(self):
        source = self._sources.get(self._selected_source_key)
        self._input_label.setText('输入 · ' + (source['title'] if source else '未选择数据'))
        steps = self._pipeline_list.steps()
        error = str(source.get('error') or '') if source else ''
        valid = self._can_edit_chain() and any(s.get('enabled', True) for s in steps)
        self._run_btn.setEnabled(valid and not self._running)
        self._batch_btn.setEnabled(valid and not self._running and len(self._lines) > 0)
        self._estimate_btn.setEnabled(valid and not self._running)
        self._save_intermediates_check.setEnabled(not self._running and not self._project_read_only)
        self._run_btn.setText('运行中…' if self._running else '运行处理')
        self._run_btn.setToolTip('项目只读，无法提交处理任务' if self._project_read_only else
            ('输入读取失败，请重试预览：' + error) if error else
            '请选择处理输入并添加步骤' if not valid else '运行处理（Ctrl+R）')
        stale = any(k[:3] == self._draft_key()[:3] and k != self._draft_key()
                    and value.get('steps') for k, value in self._drafts.items())
        self._draft_revision_hint.setText('数据已更新，请重新添加处理步骤' if stale else '')
        self._draft_revision_hint.setVisible(stale)
        self._cancel_btn.setVisible(self._running)
        self._cancel_btn.setEnabled(self._running)
        for widget in (self._pipeline_list, self._result_name_edit):
            widget.setEnabled(self._can_edit_chain())
        self._sync_step_tools()
        self._sync_autotune()
        self._sync_chain_view()
        if self._comparison.active:
            self._run_btn.setEnabled(False)
            self._run_btn.setToolTip('在对比标签菜单中选择“设为处理输入”，或切回输入标签')
        self._run_shortcut.setEnabled(self._run_btn.isEnabled())

    def _sync_sources(self):
        sources = [dict(source, title=f'{self._comparison.label(self._line_id)} · 原始输入')
                   if source['key'] == 'original' and self._line_id else source
                   for source in self._sources.values()]
        sources = [dict(source, project_id=self._project_id, line_id=self._line_id)
                   for source in sources]
        comparisons = [dict(source, project_id=self._project_id)
                       for source in self._comparison.sources.values()]
        self._workspace.set_sources(sources + comparisons)

    def refresh_line_previews(self, line_id):
        """Invalidate and reload every cached source for the updated line."""
        line_id = str(line_id or '')
        if not line_id or not self._project_id:
            return
        resume_catalog = self._comparison.suspend_catalog_for_refresh(line_id)
        keys = []
        if line_id == self._line_id:
            self._close_gain_previews()
            for key, source in self._sources.items():
                source.update(bundle=None, error='')
                self._preview_requested.discard(str(source.get('artifact_id') or 'original'))
                keys.append(key)
        for key, source in self._comparison.sources.items():
            if source.get('line_id') == line_id:
                source.update(bundle=None, error='')
                self._comparison.pending.pop(key, None)
                keys.append(key)
        self._workspace._pending.difference_update(keys)
        self._sync_sources()
        for key in keys:
            self._request_preview(key)
        if resume_catalog:
            self._comparison.resume_catalog_after_refresh(line_id)

    def set_comparison_preview(self, project_id, line_id, token, bundle, error):
        self._comparison.deliver(project_id, line_id, token, bundle, error)

    def set_original_bundle(self, bundle):
        if bundle is None:
            self._sources.pop('original', None)
            self._sync_sources()
            self._refresh_ui()
            return
        self._sources['original'] = {'key': 'original', 'title': '原始输入', 'bundle': bundle,
                                     'artifact_id': '', 'revision': self._raw_revision}
        self._preview_requested.discard('original')
        self._sync_sources()
        self._maybe_open_initial_raw()
        self._restore_workspace()
        self._activate_source(self._workspace.active_key())

    def set_artifact_bundle(self, artifact_id, bundle):
        key = 'artifact:' + str(artifact_id)
        if key not in self._sources:
            return  # late preview from another/deleted context
        self._sources[key]['bundle'] = bundle
        self._sources[key].pop('error', None)
        self._preview_requested.discard(str(artifact_id))
        self._sync_sources()  # update existing views only; never reopen/activate
        self._refresh_ui()

    def set_original_revision(self, project_id, line_id, revision):
        if (str(project_id), str(line_id)) != (self._project_id, self._line_id):
            return
        revision = str(revision or '')
        if self._raw_revision != revision:
            self._close_gain_previews()
            self._raw_revision = revision
            self._refresh_ui()

    def set_preview_failure(self, project_id, line_id, artifact_id, message):
        """Only the matching saved source owns an asynchronous read failure."""
        if (str(project_id), str(line_id)) != (self._project_id, self._line_id):
            return
        aid = str(artifact_id or '')
        key = 'artifact:' + aid if aid else 'original'
        if key not in self._sources:
            if aid:
                return
            self._sources[key] = {'key': key, 'title': '原始输入', 'artifact_id': '',
                                  'revision': self._raw_revision, 'bundle': None}
        self._sources[key]['error'] = str(message or '无法读取数据')
        self._sources[key]['bundle'] = None
        self._preview_requested.discard(aid or 'original')
        self._sync_sources()  # error clears the workspace's in-flight request marker
        if not aid:
            self._maybe_open_initial_raw()
        self._refresh_ui()

    def _maybe_open_initial_raw(self):
        if self._raw_opened:
            return
        self._raw_opened = True
        if (not self._source_selected_this_line and self._pending_layout is None
                and not self._workspace.tab_keys()):
            self._workspace.open_source('original')

    def retry_preview(self, key):
        key = str(key)
        if self._comparison.owns(key):
            source = self._comparison.sources[key]
            return self._comparison.retry(key) if source.get('error') else False
        source = self._sources.get(key)
        if not source or not source.get('error'):
            return False
        source.pop('error', None)
        self._preview_requested.discard(str(source.get('artifact_id') or 'original'))
        self._sync_sources()
        self._request_preview(key)  # also works for an inactive source, without activation
        self._refresh_ui()
        return True

    def set_artifact_catalog_failure(self, project_id, line_id, message):
        if (str(project_id), str(line_id)) != (self._project_id, self._line_id):
            return
        self._catalog_error_label.setText('成果列表加载失败：' + str(message or '未知错误'))
        self._catalog_retry_button.setEnabled(True)
        self._catalog_error_row.show()

    def _retry_artifact_catalog(self):
        if not self._project_id or not self._line_id:
            return
        self._catalog_error_label.setText('正在重新加载成果列表…')
        self._catalog_retry_button.setEnabled(False)
        self.artifact_catalog_retry_requested.emit(self._line_id)

    def _clear_artifact_catalog_failure(self):
        self._catalog_error_row.hide()
        self._catalog_error_label.clear()
        self._catalog_retry_button.setEnabled(True)

    def _request_preview(self, key):
        if self._suspend:
            return
        if self._comparison.owns(key):
            self._comparison.request(key)
            return
        source = self._sources.get(str(key))
        aid = str(source.get('artifact_id') or '') if source else ''
        if aid and aid not in self._preview_requested:
            self._preview_requested.add(aid)
            self.artifact_preview_requested.emit(aid)
        elif source and not aid and 'original' not in self._preview_requested:
            self._preview_requested.add('original')
            self.original_preview_requested.emit()

    def close_artifact_tab(self, artifact_id):
        self._workspace.forget_source('artifact:' + str(artifact_id))

    def forget_artifact_preview(self, line_id, artifact_id):
        """Forget every view of one deleted artifact in its own line."""
        line_id, artifact_id = str(line_id), str(artifact_id)
        if line_id == self._line_id:
            self._sources.pop('artifact:' + artifact_id, None)
            self._artifacts_by_id.pop(artifact_id, None)
            self._preview_requested.discard(artifact_id)
            self.close_artifact_tab(artifact_id)
        self._comparison.invalidate_line(line_id)
        for key, source in list(self._comparison.sources.items()):
            if source.get('line_id') == line_id and source.get('artifact_id') == artifact_id:
                self._comparison.sources.pop(key)
                self._comparison.pending.pop(key, None)
                self._workspace.forget_source(key)
        self._sync_sources()

    def release_deleted_previews(self, plan):
        """Drop mmap/array references before the deletion worker touches files."""
        self._comparison.invalidate_deleted(plan)
        victims = []
        for key, source in list(self._sources.items()):
            affected = (plan.kind == 'project' or
                        (plan.kind == 'lines' and self._line_id in plan.targets) or
                        (plan.kind == 'artifacts' and self._line_id == plan.line_id
                         and source.get('artifact_id') in plan.targets))
            if affected:
                source['bundle'] = None
                victims.append(key)
        for key, source in list(self._comparison.sources.items()):
            affected = (plan.kind == 'project' or
                        (plan.kind == 'lines' and source.get('line_id') in plan.targets) or
                        (plan.kind == 'artifacts' and source.get('line_id') == plan.line_id
                         and source.get('artifact_id') in plan.targets))
            if affected:
                self._comparison.sources.pop(key)
                self._comparison.pending.pop(key, None)
                victims.append(key)
        for key in victims:
            self._workspace.forget_source(key)
            self._preview_requested.discard(str(self._sources.get(key, {}).get('artifact_id') or 'original'))
        self._sync_sources()

    def close_all_artifact_tabs(self):
        self._stash_draft()
        self._save_session()
        self._suspend = True
        for aid in self._artifacts_by_id:
            self._workspace.close_source('artifact:' + aid)
        self._suspend = False
        self._activate_source(self._workspace.active_key())

    def show_latest_result(self):
        if self._completed_artifact:
            self.select_artifact(self._completed_artifact)
            self._completion_btn.hide()

    def set_project_context(self, project_id):
        project_id = str(project_id or '')
        if project_id != self._project_id:
            self._stash_draft()
            self._save_session()
            self._comparison.reset()
            self._switch_line('')
            self._project_id = project_id
            self._project_read_only = False
            self._pending_layout = None

    def set_project_read_only(self, read_only):
        self._project_read_only = bool(read_only)
        self._refresh_ui()

    def set_line_label(self, text):
        line_id = str(text or '')
        self._set_line_combo_without_emit(line_id)
        if line_id != self._line_id:
            self._switch_line(line_id)

    def _switch_line(self, line_id):
        self._reset_step_tools()
        self._stash_draft()
        self._save_session()
        self._clear_artifact_catalog_failure()
        self._suspend = True
        self._sources, self._artifacts_by_id = {}, {}
        self._artifacts_loaded = False
        comparing = self._comparison.has_open()
        if comparing and line_id:
            self._sources['original'] = dict(key='original', title='原始输入',
                                              bundle=None, artifact_id='', revision='')
        self._line_id, self._selected_source_key = str(line_id), ''
        self._sync_sources()
        self._selected_revision, self._raw_revision = '', ''
        self._pipeline_list.set_steps([])
        self._result_name_edit.clear()
        self._preview_requested.clear()
        self._raw_opened = False
        self._source_selected_this_line = False
        self._activation_epoch += 1
        self._pending_layout = self._layouts.get((self._project_id, self._line_id))
        self._pending_layout_comparison = bool(comparing and self._pending_layout)
        self._suspend = False
        self._render_trees()
        if comparing and line_id:
            gid = next((gid for gid in self._workspace.group_ids()
                        if 'original' in self._workspace.tab_keys(gid)), None)
            self._workspace.open_source('original', gid)
            self._activate_source('original')
        self._refresh_ui()

    def _input_artifact_id(self):
        return self._selected_source_key.removeprefix('artifact:') if self._selected_source_key.startswith('artifact:') else ''

    def current_pipeline(self):
        return {'steps': self._pipeline_list.steps(), 'result_name': self._result_name_edit.text().strip(),
                'input_artifact_id': self._input_artifact_id(),
                'save_intermediates': self._save_intermediates_check.isChecked()}

    def set_running(self, running, job_id='', success=None):
        running = bool(running)
        if running and not self._running:
            self._stash_draft()
            self._run_snapshot = {'key': self._draft_key(), 'input_artifact_id': self._input_artifact_id(),
                'pipeline': deepcopy(self.current_pipeline()), 'epoch': self._activation_epoch,
                'artifacts': set(self._artifacts_by_id), 'activate': True}
            self._close_gain_previews()
            self._progress_bar.setValue(0)
            self._progress_label.setText('输入：' + self._input_label.text().removeprefix('输入：'))
        elif not running and self._running and self._run_snapshot:
            if success:
                snap = self._run_snapshot
                self._drafts[snap['key']] = {'steps': [], 'result_name': '', 'input_artifact_id': snap['input_artifact_id']}
                if snap['key'] == self._draft_key():
                    self._suspend = True
                    self._pipeline_list.set_steps([])
                    self._result_name_edit.clear()
                    self._suspend = False
                self._completion_pending = dict(snap)
            self._run_snapshot = None
        self._running, self._job_id = running, str(job_id or '')
        self._progress_row_widget.setVisible(running)
        self._refresh_ui()
        self._save_session()

    def set_run_result(self, job_id, artifact_id):
        """Use the job's actual output identity, rather than a newest-result guess."""
        if self._run_snapshot is not None and str(job_id) == self._job_id:
            self._run_snapshot['result_id'] = str(artifact_id or '')

    def hideEvent(self, event):
        if self._run_snapshot:
            self._run_snapshot['activate'] = False
        if self._tools_width_animation is not None:
            self._tools_width_animation.stop()
            self._tools_width_animation.deleteLater()
            self._tools_width_animation = None
            self._finish_tools_width(self._tools_btn.isChecked(), max(1, sum(self._body.sizes())))
        self._layout_save_timer.stop()
        self._save_session()
        super().hideEvent(event)

    def _on_run_clicked(self):
        if not self._running and self._run_btn.isEnabled() and not self._focus_pending_edit():
            clear_invalid(self._result_name_edit)
            self.run_requested.emit(deepcopy(self.current_pipeline()))

    def _on_batch_clicked(self):
        if self._running or self._project_read_only or self._focus_pending_edit():
            return
        steps = [step for step in self._pipeline_list.steps() if step.get('enabled', True)]
        if not steps:
            self._estimate_label.setText('请先添加至少一个启用步骤')
            return
        from ui.pages.processing_batch import BatchProcessingDialog
        dialog = BatchProcessingDialog(self._lines, steps, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.batch_run_requested.emit(dialog.payload())

    def _on_estimate_clicked(self):
        if self._focus_pending_edit():
            return
        if not any(step.get('enabled', True) for step in self._pipeline_list.steps()):
            self._estimate_label.setText('请先添加至少一个启用步骤')
            return
        self._estimate_label.setText('正在估算…')
        self.estimate_requested.emit(deepcopy(self.current_pipeline()))

    def _invalidate_estimate(self, *_args):
        self._estimate_label.setText('配置已变化，请重新估算')

    def set_estimate_result(self, estimate):
        def size(value):
            value = float(value or 0)
            return f'{value / 1024 ** 3:.2f} GB' if value >= 1024 ** 3 else f'{value / 1024 ** 2:.1f} MB'
        mode = '分块执行' if getattr(estimate, 'supports_chunking', False) else '整线加载'
        self._estimate_label.setText(
            f'{mode}｜预计峰值内存 {size(getattr(estimate, "memory_bytes", 0))}'
            f'｜临时磁盘 {size(getattr(estimate, "temporary_disk_bytes", 0))}'
        )
        self._estimate_label.setToolTip('\n'.join(getattr(estimate, 'notes', ()) or ()))

    def set_estimate_failed(self, message):
        self._estimate_label.setText(f'估算失败：{message}')

    def reconfigure_artifact(self, artifact_id):
        art = self._artifacts_by_id.get(str(artifact_id))
        if art is None:
            return False
        parent, step = artifact_direct_parent(art), artifact_step(art)
        if parent is None or not step:
            return False
        if not self.can_reconfigure_artifact(artifact_id):
            return False
        source = 'artifact:' + parent if parent else 'original'
        if source not in self._sources:
            return False
        if self._running and self._run_snapshot and self._run_snapshot['key'] == self._draft_key(source):
            return False
        method = str(step.get('method_id') or getattr(art, 'method_id', ''))
        new = [{'method_id': method, 'label': self._display_name(method),
                'params': deepcopy(step.get('params') or {}), 'enabled': True}]
        return self._replace_draft(source, new)

    def can_reconfigure_artifact(self, artifact_id):
        art = self._artifacts_by_id.get(str(artifact_id))
        if art is None or artifact_direct_parent(art) is None or not artifact_step(art):
            return False
        meta = artifact_parameters(art)
        index = int(meta.get('run_step_index') or 0)
        if index <= 1:
            return True
        previous = self._artifacts_by_id.get(artifact_direct_parent(art))
        pmeta = artifact_parameters(previous) if previous else {}
        return (pmeta.get('run_group_id') == meta.get('run_group_id')
                and int(pmeta.get('run_step_index') or 0) == index - 1)

    def _saved_run(self, group):
        members = [art for art in self._artifacts_by_id.values()
                   if artifact_parameters(art).get('run_group_id') == group]
        if not members:
            return None
        final = max(members, key=lambda art: int(artifact_parameters(art).get('run_step_index') or 0))
        meta = artifact_parameters(final)
        pipeline = meta.get('pipeline')
        if (meta.get('lineage_version') != 2 or 'run_input_artifact_id' not in meta
                or not pipeline or meta.get('artifact_kind') == 'intermediate'):
            return None
        source = 'artifact:' + str(meta['run_input_artifact_id']) if meta['run_input_artifact_id'] else 'original'
        if source not in self._sources or self._sources[source].get('error'):
            return None
        if self._running and self._run_snapshot and self._run_snapshot['key'] == self._draft_key(source):
            return None
        expected = str(meta.get('run_input_sha256') or '')
        actual = str(self._sources[source].get('revision') or '')
        if expected and actual and expected != actual:
            return None
        if not isinstance(pipeline, (list, tuple)) or not all(
                isinstance(step, Mapping) and step.get('method_id') for step in pipeline):
            return None
        steps = [{'method_id': str(step['method_id']), 'label': self._display_name(str(step['method_id'])),
                  'params': deepcopy(dict(step.get('params') or {})), 'enabled': bool(step.get('enabled', True))}
                 for step in pipeline]
        return source, steps, members, final

    def reconfigure_run(self, group):
        """Load the persisted whole run at its frozen input, including final-only runs."""
        saved = self._saved_run(str(group))
        return self._replace_draft(saved[0], saved[1]) if saved else False

    def load_job_configuration(self, context):
        """Return None until the submitted input's source list is available."""
        if self._project_read_only or self._draft_locked():
            return False
        artifact_id = context['input_artifact_id']
        source = f'artifact:{artifact_id}' if artifact_id else 'original'
        if source not in self._sources:
            return None
        if not self._replace_draft(source, context['steps']):
            return False
        self._result_name_edit.setText(context['result_name'])
        self._save_intermediates_check.setChecked(context['save_intermediates'])
        self._stash_draft()
        self._save_session()
        return True

    def _replace_draft(self, source, steps):
        if source not in self._sources:
            return False
        self._stash_draft()
        key = self._draft_key(source)
        old = self._drafts.get(key, {})
        if old.get('steps'):
            summary = '\n'.join(f'{i + 1}. {self._display_name(str(step.get("method_id") or ""))} '
                                + json.dumps(step.get('params') or {}, ensure_ascii=False, default=str)
                                for i, step in enumerate(steps))
            box = MessageBox('替换此输入的待执行草稿？',
                f'输入：{self._sources[source]["title"]}\n已有 {len(old["steps"])} 步；新配置 {len(steps)} 步：\n{summary}\n旧草稿可从草稿菜单恢复。', self.window())
            box.yesButton.setText('替换并保留备份')
            if box.exec() != QDialog.DialogCode.Accepted:
                return False
            if source not in self._sources or key != self._draft_key(source):
                return False
            self._draft_backups.setdefault(key, []).append(deepcopy(old))
        self._drafts[key] = {'steps': deepcopy(steps), 'result_name': ''}
        self._workspace.open_source(source)
        self._reset_step_tools()
        self._suspend = True
        self._pipeline_list.set_steps(deepcopy(steps))
        self._result_name_edit.clear()
        self._suspend = False
        self._tools_btn.setChecked(True)
        self._tools_panel.setCurrentIndex(0)
        if steps:
            self._pipeline_list.select_step(0)
        self._draft_changed()
        return True


    def has_line_session(self, line_id):
        layout = self._layouts.get((self._project_id, str(line_id))) or {}
        nodes = [layout.get('root') or {}]
        while nodes:
            node = nodes.pop()
            if node.get('type') == 'group' and node.get('tabs'):
                return True
            nodes.extend(node.get('children') or [])
        return False


    def _toggle_tools(self, visible):
        visible = bool(visible)
        if visible and self._resources_btn.isChecked():
            self._resources_btn.setChecked(False)
        if self._tools_width_animation is not None:
            self._tools_width_animation.stop()
            self._tools_width_animation.deleteLater()
            self._tools_width_animation = None
        sizes = self._body.sizes()
        total = max(1, sum(sizes))
        current = self._tools_panel.width() if self._tools_panel.isVisible() else 0
        if visible:
            target = self._tools_expanded_width
            self._tools_panel.setMinimumWidth(0)
            self._tools_panel.setMaximumWidth(16777215)
            self._tools_panel.show()
        else:
            if current > 0:
                self._tools_expanded_width = current
            target = 0
            self._tools_panel.setMinimumWidth(0)
            self._tools_panel.setMaximumWidth(16777215)
        if not animations_enabled() or not self.isVisible() or current == target:
            self._set_tools_width(target, total)
            self._finish_tools_width(visible, total)
            return
        animation = QVariantAnimation(self)
        animation.setDuration(180)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.setStartValue(int(current))
        animation.setEndValue(int(target))
        animation.valueChanged.connect(lambda value: self._set_tools_width(int(value), total))
        animation.finished.connect(lambda: self._finish_tools_width(visible, total))
        self._tools_width_animation = animation
        animation.start()

    def _set_tools_width(self, width, total):
        width = max(0, int(width))
        self._body.setSizes([width, max(1, total - width)])

    def _finish_tools_width(self, visible, total):
        self._tools_panel.setVisible(visible)
        self._tools_panel.setMinimumWidth(250)
        self._tools_panel.setMaximumWidth(360)
        self._set_tools_width(self._tools_expanded_width if visible else 0, total)
        if self._tools_width_animation is not None:
            self._tools_width_animation.deleteLater()
            self._tools_width_animation = None

    def _toggle_resources(self, visible):
        if visible:
            self._tools_btn.setChecked(False)
        self.project_resources_toggled.emit(bool(visible))

    def set_project_resources_visible(self, visible):
        """Mirror Ctrl+B and page-specific tree state without re-emitting the toggle."""
        self._resources_btn.blockSignals(True)
        self._resources_btn.setChecked(bool(visible))
        self._resources_btn.blockSignals(False)
        if visible:
            self._tools_btn.setChecked(False)

    def toggle_side_panels(self):
        self._tools_btn.setChecked(not self._tools_btn.isChecked())

    def set_colorbar_pref(self, visible):
        for view in self._workspace.all_views():
            view.set_colorbar_visible(bool(visible), notify=False)

    def apply_theme(self, dark):
        self._apply_polish_theme(dark)
        self._workspace.apply_theme(dark)

    def set_settings_manager(self, sm):
        self._sm = sm
        saved = sm.get('processing_workspace_sessions', {}) if sm else {}
        if not isinstance(saved, Mapping):
            return
        for record in saved.get('drafts', []):
            if isinstance(record, dict) and len(record.get('key', [])) in (3, 4):
                key = tuple(record['key'])
                self._drafts[key if len(key) == 4 else (*key, '')] = record.get('value') or {}
        for record in saved.get('layouts', []):
            if isinstance(record, dict) and len(record.get('key', [])) == 2:
                self._layouts[tuple(record['key'])] = record.get('value') or {}

    def _save_session(self):
        if self._suspend or not self._line_id:
            return
        if self._pending_layout is None:
            self._layouts[(self._project_id, self._line_id)] = persistent_layout(
                self._workspace.save_layout(), set(self._sources))
        if self._sm is not None:
            self._sm.set('processing_workspace_sessions', {
                'drafts': [{'key': list(k), 'value': v} for k, v in self._drafts.items()],
                'layouts': [{'key': list(k), 'value': v} for k, v in self._layouts.items()]})

    def _schedule_layout_save(self):
        if not self._suspend and self._pending_layout is None:
            self._layout_save_timer.start()

    def _restore_workspace(self):
        if self._pending_layout:
            wanted = self._pending_layout
            # Wait until all artifact metadata needed by the saved layout arrives.
            serialized = json.dumps(wanted, ensure_ascii=False)
            if 'original' in serialized and 'original' not in self._sources:
                return
            if 'artifact:' in serialized and not self._artifacts_loaded:
                return
            self._pending_layout = None
            self._raw_opened = True  # even an intentionally empty saved layout is authoritative
            if self._pending_layout_comparison and self._comparison.has_open():
                restored = merge_line_layout(self._workspace, wanted, set(self._sources),
                                             set(self._comparison.sources))
            else:
                restored = self._workspace.restore_layout(wanted)
            self._pending_layout_comparison = False
            if restored:
                self._activate_source(self._workspace.active_key())


    def set_progress(self, completed: int, total: int, message: str) -> None:
        """进度更新：total>0 按比例，否则按百分数；message 显示在进度条右侧。"""
        if total and total > 0:
            self._progress_bar.setRange(0, int(total))
            animate_progress(self._progress_bar,
                             min(int(completed), int(total)))
        else:
            self._progress_bar.setRange(0, 100)
            animate_progress(self._progress_bar,
                             max(0, min(int(completed), 100)))
        self._progress_label.setText(str(message or ''))
        self._progress_label.setToolTip(str(message or ''))

    def set_lines(self, lines: list) -> None:
        """测线列表 → 处理页测线选择下拉。

        显示去重：name 缺失或与 line_id 相同时只显示 line_id
        （否则出现「L01 L01」式拼接重复）。
        """

        self._lines = list(lines or [])

        def _line_display(line) -> str:
            line_id = str(getattr(line, 'line_id', '') or '').strip()
            name = str(getattr(line, 'name', '') or '').strip()
            if not name or name == line_id:
                return line_id
            return f"{line_id} {name}"

        refill_combo(
            self._line_combo, lines or [], _line_display,
            lambda line: str(getattr(line, 'line_id', '') or ''),
            previous_data=self._line_combo.currentData())
        self._comparison.set_lines(lines or [])

    def _set_line_combo_without_emit(self, line_id: str) -> None:
        index = self._line_combo.findData(str(line_id or ''))
        if index < 0:
            index = 0 if self._line_combo.count() else -1
        if index >= 0:
            self._line_combo.blockSignals(True)
            self._line_combo.setCurrentIndex(index)
            self._line_combo.blockSignals(False)

    def _on_line_combo_changed(self, index: int) -> None:
        if index >= 0:
            self.line_changed.emit(str(self._line_combo.itemData(index) or ''))
