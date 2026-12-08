# -*- coding: utf-8 -*-
"""ProjectChain — 项目/测线/成果/预览/导入/删除链 的子接线器。

域归属（PageCoordinator 拆分的三段之一）：
- 项目生命周期（打开/关闭/失败）与全页项目态重置；
- 测线/成果/预览扇出（lines_updated、line_selected、artifacts_updated、
  dataset/artifact 预览、预览失效）；
- 导入 / 预检 / 传感器同步；
- 成果删除链（后代闭包查询 → 级联确认框 → 提交删除）；
- 成果（交付）页与备份/恢复/报告链、空间页"设为当前测线"。

运行态（当前测线、导入后待选测线）的本类是唯一所有者；
处理域状态（velocity token 等）经 ``coordinator.processing`` 公共属性访问，
不得跨类读私有属性。

本模块不得创建 QWidget（与 controllers 同一纪律）；级联确认框
经 ``ui.dialogs.ask_artifact_delete`` 函数式 API（按需导入，保持本模块
无 Qt 依赖，可独立单测）。
"""
from __future__ import annotations

from ui import constants


class ProjectChain:
    """项目域跨页信号链；纯 Python 接线类，构造时拿 PageCoordinator 门面。"""

    def __init__(self, coordinator) -> None:
        self._co = coordinator
        self.current_line_id = ''         # 当前测线（项目/处理/解释页共用）
        self.pending_select_line_id = ''  # 导入完成后要选中的测线
        self.pending_focus_artifact = ''  # 文件树点成果：待选中预览的 artifact_id
        self._quality_focus = None
        self._pending_job_config = None
        # 空间轨迹加载去重（见 on_project_opened / on_lines_updated）：
        # 一次「打开项目」里两个槽都要"确保轨迹已加载"，此前各发一次
        # ``load_spatial_tracks()``，导致同一份轨迹被后端完整解析两遍
        # （实测 570–695 ms/次，是 open 链路最大的单项命令成本）。
        self._spatial_reload_pending = False
        self._spatial_preflight_pending = False
        # 上次真正发起重载时的测线集合；集合变化才需要重新解析轨迹
        self._spatial_reload_line_ids: tuple[str, ...] | None = None
        self._busy_sources: set[str] = set()
        self._active_job_ids: set[str] = set()
        self._restore_line_id = ''
        self._package_context_generation = 0

    # ============================================================ 信号注册
    def connect_all(self) -> None:
        """Connect project and spatial workspaces to the project and delivery controllers."""
        co = self._co
        home = co.page('homeInterface')
        project = co.page('projectInterface')
        spatial = co.page('spatialInterface')
        delivery = spatial.delivery_tools
        project.set_delivery_tools(delivery)

        # ---------------- 主页（SPEC §6.2）
        home.new_project_requested.connect(co.show_new_project_dialog)
        home.open_project_requested.connect(co.open_project_dialog)
        home.import_line_requested.connect(
            lambda: co.goto_page('projectInterface'))
        recent_signal = getattr(home, 'open_recent_project_requested', None)
        if hasattr(recent_signal, 'connect'):
            recent_signal.connect(self.on_open_recent_project)
        delete_signal = getattr(home, 'project_delete_requested', None)
        if hasattr(delete_signal, 'connect'):
            delete_signal.connect(self.on_project_delete_requested)
        for name, controller in (('project', co.project_controller),
                                 ('processing', co.processing_controller),
                                 ('interpretation', co.interpretation_controller),
                                 ('delivery', co.delivery_controller)):
            signal = getattr(controller, 'busy_changed', None)
            if hasattr(signal, 'connect'):
                signal.connect(lambda busy, source=name: self.set_operation_busy(source, busy))

        # ---------------- 项目页（SPEC §6.3）
        project.import_requested.connect(self.on_import_requested)
        invalidate = getattr(co.project_controller, 'invalidate_preflight', None)
        if callable(invalidate):
            for widget_name, signal_name in (('file_edit', 'textChanged'),
                                             ('line_id_edit', 'textChanged'),
                                             ('dielectric_spin', 'valueChanged')):
                signal = getattr(getattr(project, widget_name, None), signal_name, None)
                if hasattr(signal, 'connect'):
                    signal.connect(invalidate)
        project.sync_requested.connect(self.on_sync_requested)
        project.line_selected.connect(self.on_line_selected)
        project.line_process_requested.connect(self.on_line_process_requested)
        project.line_delete_requested.connect(self.on_line_delete_requested)
        project.artifact_preview_requested.connect(
            self.on_artifact_preview_requested)
        project.artifact_delete_requested.connect(
            self.on_artifact_delete_requested)
        project.close_project_requested.connect(self.on_close_project_requested)
        project.quality_check_requested.connect(self.on_quality_check_requested)
        project.quality_refresh_requested.connect(self.on_quality_refresh_requested)
        project.quality_location_requested.connect(self.on_quality_location_requested)
        processing = co.page('processingInterface')
        current_preview = getattr(processing, 'current_preview_changed', None)
        if hasattr(current_preview, 'connect'):
            current_preview.connect(self.on_processing_preview_changed)
        # 测线表右键"复制路径/打开所在文件夹"：异步路径查询回包缓存进页面
        pc0 = co.project_controller
        if pc0 is not None:
            pc0.line_source_path_ready.connect(project.set_line_source_path)
            report_signal = getattr(pc0, 'line_sensor_report_ready', None)
            report_setter = getattr(project, 'set_line_sensor_report', None)
            if hasattr(report_signal, 'connect') and callable(report_setter):
                report_signal.connect(report_setter)
            else:
                pc0.line_sensor_summary_ready.connect(project.set_line_sensor_summary)

        # ---------------- 左侧常驻文件树（与项目页测线表同一信号语义）
        tree = co.file_tree()
        if tree is not None:
            tree.line_selected.connect(self.on_line_selected)
            tree.line_process_requested.connect(self.on_line_process_requested)
            tree.line_delete_requested.connect(self.on_line_delete_requested)
            tree.processing_package_requested.connect(self.on_processing_package_requested)
            tree.delivery_focus_requested.connect(self.on_delivery_focus_requested)
            # 成果叶子点击 → 换线（如需）+ 跳处理页选中预览
            tree.artifact_focus_requested.connect(
                self.on_artifact_focus_requested)
            # 成果叶子右键「删除成果」→ 与项目页同一删除链路
            # （异步范围预检 → 确认 → 永久删除）
            tree.artifact_delete_requested.connect(
                lambda line_id, artifact_id:
                self.on_artifact_delete_requested(line_id, [artifact_id]))

        # ---------------- 空间信息页：设为当前测线（测线归属项目域）
        spatial.current_line_requested.connect(self.on_spatial_current_line)
        spatial.sensor_sync_requested.connect(self.on_spatial_sensor_sync)

        # ---------------- Spatial results and project delivery
        delivery.spatial_requested.connect(self.on_spatial_requested)
        delivery.spatial_export_requested.connect(self.on_spatial_export_requested)
        delivery.spatial_delete_requested.connect(self.on_spatial_delete_requested)
        delivery.spatial_current_requested.connect(self.on_spatial_current_requested)
        delivery.report_requested.connect(self.on_report_requested)
        delivery.backup_requested.connect(self.on_backup_requested)
        delivery.restore_requested.connect(self.on_restore_requested)

        # ---------------- 项目控制器 → 本链 / 页面
        pc = co.project_controller
        if pc is not None:
            deletion = getattr(pc, 'deletion', None)
            if deletion is not None:
                deletion.confirmation_requested.connect(self.on_deletion_confirmation)
                deletion.started.connect(self.on_deletion_started)
                deletion.finished.connect(self.on_deletion_finished)
            home_busy = getattr(home, 'set_busy', None)
            if callable(home_busy):
                pc.busy_changed.connect(home_busy)
            pc.project_opened.connect(self.on_project_opened)
            pc.project_closed.connect(self.on_project_closed)
            pc.open_failed.connect(self.on_open_failed)
            pc.lines_updated.connect(self.on_lines_updated)
            pc.artifacts_updated.connect(self.on_artifacts_updated)
            pc.preview_failed.connect(
                lambda msg: self._co.infobar('error', '成果预览失败', msg))
            pc.dataset_preview_ready.connect(self.on_dataset_preview)
            if hasattr(pc, "preview_context_failed"):
                pc.preview_context_failed.connect(self._quality_preview_failed)
            pc.artifact_preview_ready.connect(self.on_artifact_preview)
            if hasattr(pc, 'preview_context_invalidated'):
                pc.preview_context_invalidated.connect(self.on_preview_context_invalidated)
            else:
                pc.preview_invalidated.connect(self.on_preview_invalidated)
            pc.preflight_ready.connect(self.on_preflight_ready)
            pc.preflight_failed.connect(self.on_preflight_failed)
            pc.quality_reports_ready.connect(project.set_quality_reports)
            pc.project_metadata_ready.connect(project.set_project_metadata)
            pc.sensor_sync_result_ready.connect(project.set_sensor_sync_result)
            pc.spatial_tracks_ready.connect(spatial.set_tracks)
            pc.artifact_descendants_ready.connect(
                self.on_artifact_descendants_ready)
            pc.busy_changed.connect(project.set_busy)
            pc.busy_changed.connect(delivery.set_busy)
            pc.all_artifacts_updated.connect(delivery.set_artifacts)
            if tree is not None:
                pc.busy_changed.connect(tree.set_busy)
                # 文件树「成果」视图：全项目成果列表（与按线的 artifacts_updated 互补）
                pc.all_artifacts_updated.connect(tree.set_artifacts)

        dc = co.delivery_controller
        if dc is not None:
            dc.spatial_results_updated.connect(delivery.set_spatial_results)
            dc.spatial_preflight_ready.connect(self.on_spatial_preflight_ready)
            dc.report_generated.connect(self.on_report_generated)
            dc.processing_package_generated.connect(self.on_processing_package_generated)
            dc.report_list_updated.connect(delivery.set_report_packages)
            if tree is not None:
                # Resource tree and delivery controls share the same versions.
                dc.spatial_results_updated.connect(tree.set_spatial_results)
                dc.report_list_updated.connect(tree.set_reports)

        if hasattr(getattr(project, '_identity', None), 'rename_project_requested') and hasattr(pc, 'identity'):
            from ui.coordinator_identity import ProjectIdentityChain
            self._identity = ProjectIdentityChain(self, project, tree)

    # ============================================================ 项目生命周期
    def set_operation_busy(self, source: str, busy: bool) -> None:
        if busy:
            self._busy_sources.add(source)
        else:
            self._busy_sources.discard(source)

    def on_job_status(self, job_id: str, status: str) -> None:
        if str(status) in ('completed', 'failed', 'cancelled'):
            self._active_job_ids.discard(str(job_id))
        else:
            self._active_job_ids.add(str(job_id))

    def can_change_project(self) -> bool:
        co = self._co
        active = (self._busy_sources or self._active_job_ids
                  or co.processing.processing_job_id
                  or co.jobs.import_job_ids or co.jobs.spatial_job_ids)
        if active:
            co.infobar('warning', '项目正在使用中',
                       '请先等待当前任务完成，或在底部任务面板取消后再切换 / 关闭项目。')
            return False
        return self.confirm_interpretation_close()

    def confirm_interpretation_close(self) -> bool:
        """Do not silently discard the current annotation while changing context."""
        controller = getattr(self._co, 'interpretation_controller', None)
        check = getattr(controller, 'has_unsaved_changes', None)
        if not callable(check) or check() is not True:
            return True
        from ui.dialogs import ask_discard_interpretation
        return ask_discard_interpretation(
            self._co.page('interpretationInterface'), self.current_line_id)

    def on_open_recent_project(self, root: str) -> None:
        if not self.can_change_project():
            return
        if not self._co.backend_ready:
            self._co.infobar('warning', '打开项目', '后端尚未就绪，请稍后再试')
            return
        if self._co.project_controller is not None:
            self._co.project_controller.open_project(str(root))

    def on_close_project_requested(self) -> None:
        if not self.can_change_project():
            return
        if self._co.project_controller is not None and self._co.require_project():
            # The edit service keeps an in-memory session bound to this project.
            # Release it before the backend closes the project, otherwise a later
            # project open can retain stale annotation state.
            if self._co.interpretation_controller is not None:
                self._co.interpretation_controller.close_session()
            self._co.project_controller.close_current()

    def on_project_opened(self, summary) -> None:
        """project_opened → 主页卡片 + 项目页信息 + 最近项目 + 成果页刷新。"""
        self._package_context_generation += 1
        self._pending_job_config = None
        self._spatial_preflight_pending = False
        self._quality_focus = None
        co = self._co
        self._reset_interpretation()
        home = co.page('homeInterface')
        project = co.page('projectInterface')
        home.set_current_project(summary)
        project.set_project_info(summary)
        if co.file_tree() is not None:
            co.file_tree().set_project_info(summary)
        root = str(getattr(summary, 'root_path', '') or '')
        co.page('spatialInterface').delivery_tools.reset_project(
            root, read_only=bool(getattr(summary, 'read_only', False)))
        if root:
            co.settings.add_recent_project(root)
            names = co.settings.get('project_display_names', {})
            names = dict(names) if isinstance(names, dict) else {}
            names[root] = str(getattr(summary, 'name', '') or '')
            co.settings.set('project_display_names', names)
            co.settings.save()
        refresh = getattr(home, 'refresh_recents', None)
        if callable(refresh):
            refresh()
        self.current_line_id = ''
        self.update_line_labels()
        # 测线列表由 controller 在 project_opened 后自行 refresh_lines
        project_id = co.current_project_id()
        processing = co.page('processingInterface')
        context_setter = getattr(processing, 'set_project_context', None)
        if callable(context_setter):
            context_setter(str(project_id or ''))
        settings = getattr(co, 'settings', None)
        if settings is not None:
            last_lines = settings.get('ui/project_workspace/last_lines', {})
            if isinstance(last_lines, dict):
                self._restore_line_id = str(last_lines.get(str(project_id or root), '') or '')
        if co.delivery_controller is not None:
            co.delivery_controller.set_project_context(str(project_id or ''))
            if project_id:
                co.delivery_controller.refresh_spatial(project_id)
                co.delivery_controller.refresh_reports(project_id)
        # 空间信息页：项目打开后加载空间轨迹
        #
        # 去重（性能，见 __init__ 注释）：这里只**记意图**，不直接发起。
        # ``refresh_lines()`` 刚在上面被 controller 发起，其回包
        # ``on_lines_updated`` 紧随其后到达，由它统一发起一次加载。
        self._spatial_reload_pending = True
        self._spatial_reload_line_ids = None
        if co.project_controller is not None:
            co.project_controller.refresh_all_artifacts()  # 文件树「成果」视图
            co.project_controller.refresh_project_metadata()
        # A→B 直切：清空空间页残留的 A 项目深度切片与勾选态，
        # 否则非空 payload 守卫会压制 B 项目首次进入深度段的预览请求。
        spatial = co.page('spatialInterface')
        spatial.clear_depth_grid()
        # A→B 直切：B 项目首条预览回包到达前，清掉 A 项目残留画面，
        # 与 on_project_closed 的三页清空对称（P0-1）。新建/打开无测线
        # 项目时 lines_updated([]) 不触发新预览，不清则旧 B-Scan 永久残留。
        processing = co.page('processingInterface')
        home.set_preview_bundle(None)
        self._clear_settings_preview()
        processing.set_original_bundle(None)
        name = getattr(summary, 'name', '')
        co.infobar('success', '项目', f'项目已打开：{name}')
        co.log_message(f'SUCCESS 当前项目：{name}（{root}）')
        co.goto_page('projectInterface')

    def on_project_closed(self) -> None:
        """project_closed → 清空各页项目态并恢复无项目门控。"""
        self._package_context_generation += 1
        self._pending_job_config = None
        self._spatial_preflight_pending = False
        co = self._co
        if co.delivery_controller is not None:
            co.delivery_controller.set_project_context('')
        self._reset_interpretation()
        self.current_line_id = ''
        self._restore_line_id = ''
        # 关闭项目即重置轨迹去重态：否则重新打开**同一个**项目时，测线集合
        # 与上次相同 → 会被误判为"无需重载"，空间页停在空轨迹。
        self._spatial_reload_pending = False
        self._spatial_reload_line_ids = None
        home = co.page('homeInterface')
        project = co.page('projectInterface')
        processing = co.page('processingInterface')
        interpretation = co.page('interpretationInterface')
        delivery = co.page('spatialInterface').delivery_tools
        home.set_current_project(None)
        home.set_preview_bundle(None)
        self._clear_settings_preview()
        project.set_project_info(None)
        if co.file_tree() is not None:
            co.file_tree().set_project_info(None)
        project.set_lines([])
        project.set_artifacts([])
        context_setter = getattr(processing, 'set_project_context', None)
        if callable(context_setter):
            context_setter('')
        processing.set_line_label('')
        processing.set_original_bundle(None)
        processing.close_all_artifact_tabs()
        co.processing.velocity_token = None  # 关闭项目即失效当前提交代，迟到回调全部丢弃
        interpretation.set_line_label('')
        delivery.reset_project('')
        spatial = co.page('spatialInterface')
        spatial.set_tracks([])
        spatial.set_lines([])
        pc = co.project_controller
        if pc is not None:
            pc.invalidate_depth_previews()
        spatial.clear_depth_grid()
        co.goto_page('projectInterface')
        co.log_message('INFO 项目已关闭，相关页面恢复未打开项目状态')

    def on_open_failed(self, message: str) -> None:
        home = self._co.page('homeInterface')
        setter = getattr(home, 'set_startup_error', None)
        if callable(setter):
            setter(message)
        self._co.infobar('error', '项目', message)

    def _reset_interpretation(self) -> None:
        """Invalidate the old edit session before presenting a new data context."""
        co = self._co
        controller = getattr(co, 'interpretation_controller', None)
        if controller is not None:
            controller.close_session()
        co.processing.velocity_token = None
        page = co.page('interpretationInterface')
        page.set_session_active(False)
        page.set_session_info('')
        page.set_points([])
        page.set_bundle(None)
        page.set_artifacts([])
        page.set_velocity_failed('')

    # ============================================================ 测线 / 成果 / 预览
    def _set_settings_preview(self, bundle) -> None:
        settings = self._co.page('settingsInterface')
        setter = getattr(settings, 'set_preview_bundle', None)
        if callable(setter):
            setter(bundle)

    def _set_settings_original_preview(self, bundle) -> None:
        settings = self._co.page('settingsInterface')
        setter = getattr(settings, 'set_original_preview_bundle', None)
        if callable(setter):
            setter(bundle)

    def _clear_settings_preview(self) -> None:
        self._set_settings_preview(None)
        self._set_settings_original_preview(None)

    def on_processing_preview_changed(self, project_id, line_id, bundle) -> None:
        """Only the processing input in the active project and line owns the settings preview."""
        if (not self.current_line_id
                or str(project_id) != str(self._co.current_project_id() or '')
                or str(line_id) != self.current_line_id):
            return
        self._set_settings_preview(bundle)

    def update_line_labels(self) -> None:
        """当前测线标签：处理页 / 解释页 / 文件树共用。"""
        co = self._co
        co.page('processingInterface').set_line_label(self.current_line_id)
        co.page('interpretationInterface').set_line_label(self.current_line_id)
        if co.file_tree() is not None:
            co.file_tree().set_current_line(self.current_line_id)

    def invalidate_spatial_tracks(self) -> None:
        """A sensor update can change tracks without changing line IDs."""
        self._spatial_reload_pending = True

    def on_lines_updated(self, lines: list) -> None:
        """lines_updated → 项目页测线表（自动选中首行）+ 成果页/空间页测线多选。"""
        co = self._co
        lines = list(lines or [])
        available = {str(getattr(line, 'line_id', '') or '') for line in lines}
        removed_current = bool(self.current_line_id and self.current_line_id not in available)
        project = co.page('projectInterface')
        delivery = co.page('spatialInterface').delivery_tools
        spatial = co.page('spatialInterface')
        processing = co.page('processingInterface')
        project.set_lines(lines)
        # 先填下拉，再同步新导入测线；旧清单里查不到 L02 时会停在 L01。
        processing.set_lines(lines)
        # 预热右键菜单"复制路径"缓存：异步查询各测线源文件路径，
        # 回包经 line_source_path_ready → project.set_line_source_path 入缓存
        self._refresh_line_sources(lines)
        # 导入完成后：若记录了目标测线，选中并预览它
        pending = self.pending_select_line_id
        if pending:
            if project.select_line(pending):
                self.on_line_selected(pending, confirm_discard=not removed_current)
            self.pending_select_line_id = ''
        elif lines:
            # 保持用户当前测线；尚未选中时默认首条。
            restored = self._restore_line_id if self._restore_line_id in available else ''
            current = self.current_line_id if self.current_line_id in available else ''
            target = current or restored or str(getattr(lines[0], 'line_id', '') or '')
            if target and project.select_line(target):
                if target != self.current_line_id:
                    self.on_line_selected(target, confirm_discard=not removed_current)
        self._restore_line_id = ''
        delivery.set_lines(lines)
        spatial.set_lines(lines)
        if co.file_tree() is not None:
            co.file_tree().set_lines(lines)
        # 测线集合变化后空间轨迹同步重载（导入/同步完成均触发 lines_updated）。
        #
        # 去重（性能）：本槽在一次「打开项目」里紧随 on_project_opened 到达，
        # 此时测线集合并未变化，重跑一遍只是把同一份轨迹再解析一次
        # （570–695 ms）。故只在"确有待加载意图"或"测线集合与上次不同"
        # 时才真正发起——后者覆盖导入 / 同步完成等真实变更场景。
        if co.project_controller is not None:
            line_ids = tuple(
                str(getattr(line, 'line_id', '') or '') for line in (lines or ()))
            if self._spatial_reload_pending \
                    or line_ids != self._spatial_reload_line_ids:
                self._spatial_reload_line_ids = line_ids
                co.project_controller.load_spatial_tracks()
            self._spatial_reload_pending = False
        valid_ids = [str(getattr(line, 'line_id', '') or '') for line in lines]
        if self.current_line_id not in valid_ids:
            if valid_ids:
                self.on_line_selected(valid_ids[0], confirm_discard=not removed_current)
            else:
                self._reset_interpretation()
                self.current_line_id = ''
                self.update_line_labels()
                if co.project_controller is not None:
                    co.project_controller.invalidate_artifact_previews()
        if not lines:
            project.set_artifacts([])
            co.page('homeInterface').set_preview_bundle(None)
            processing.set_original_bundle(None)
            self._clear_settings_preview()
            processing.set_artifacts([])

    def _refresh_line_sources(self, lines) -> None:
        controller = self._co.project_controller
        if controller is None:
            return
        for line in lines:
            line_id = str(getattr(line, 'line_id', '') or '')
            if line_id:
                controller.line_source_path(line_id)
                if line_id == self.current_line_id:
                    controller.line_sensor_summary(line_id, int(getattr(line, 'trace_count', 0)))

    def on_line_selected(self, line_id: str, *, confirm_discard: bool = True) -> bool:
        """line_selected → 记录当前测线 + 预览 + 刷新成果列表。"""
        line_id = str(line_id or '')
        if not line_id:
            return False
        co = self._co
        if line_id != self.current_line_id:
            self._quality_focus = None
            self._pending_job_config = None
            if confirm_discard and not self.confirm_interpretation_close():
                project = co.page('projectInterface')
                project.select_line(self.current_line_id)
                self.update_line_labels()
                return False
            # 新测线回包到达前不保留旧测线图；无数据时仍显示理想剖面。
            self._clear_settings_preview()
            # ProcessingPage saves the full session before switching its context.
            # 在飞速度分析回调带旧测线，会被 line 守卫丢弃；
            # 同步失效 token 并复位解释页，避免新测线永久停留在"拟合中"
            self._reset_interpretation()
            # 在飞成果预览同理作废，防旧测线成果渲染进新测线"处理结果"；
            # 成果预览代数与测线预览独立，同测线重复选中不受影响
            if co.project_controller is not None:
                co.project_controller.invalidate_artifact_previews()
        self.current_line_id = line_id
        settings = getattr(co, 'settings', None)
        if settings is not None:
            last_lines = settings.get('ui/project_workspace/last_lines', {})
            if not isinstance(last_lines, dict):
                last_lines = {}
            last_lines = dict(last_lines)
            key = str(co.current_project_id() or '')
            if key:
                last_lines[key] = line_id
                settings.set('ui/project_workspace/last_lines', last_lines)
                settings.save()
        self.update_line_labels()
        # 反向同步项目页测线表选中（select_line 内部抑止回发，无双倍预览）
        project = co.page('projectInterface')
        if project is not None and hasattr(project, 'select_line'):
            project.select_line(line_id)
        has_session = getattr(co.page('processingInterface'), 'has_line_session', None)
        resume_setter = getattr(project, 'set_line_resume_available', None)
        if callable(has_session) and callable(resume_setter):
            resume_setter(line_id, bool(has_session(line_id)))
        if co.project_controller is not None:
            co.project_controller.preview_line(line_id)
            co.project_controller.line_sensor_summary(line_id)
            co.project_controller.refresh_artifacts(line_id)
        return True

    def on_line_process_requested(self, line_id: str) -> None:
        """项目页双击测线 → 设为当前测线并加载数据，跳转处理页。"""
        line_id = str(line_id or '')
        if not line_id:
            return
        if not self.on_line_selected(line_id):
            return
        processing = self._co.page('processingInterface')
        if not processing.has_line_session(line_id):
            processing.select_original()
        self._co.goto_page('processingInterface')
        self._co.infobar('info', '数据预览', f'正在加载测线 {line_id} …')

    def on_spatial_current_line(self, line_id: str) -> None:
        """空间信息页"设为当前测线" → 复用测线选择逻辑 + InfoBar 提示。"""
        line_id = str(line_id or '')
        if not line_id or line_id == self.current_line_id:
            return
        if not self.on_line_selected(line_id):
            return
        self._co.infobar('success', '空间信息', f'已设为当前测线：{line_id}')

    def on_spatial_sensor_sync(self, line_id: str) -> None:
        project = self._co.page('projectInterface')
        if not project._can_write() or (line_id and not self.on_line_selected(line_id)):
            return
        self._co.goto_page('projectInterface')
        if line_id:
            project.show_sensor_tool()

    def on_artifacts_updated(self, line_id: str, artifacts: list) -> None:
        """artifacts_updated → 项目页/处理页成果表；处理完成后自动预览最新成果。"""
        co = self._co
        # The tree contains every line, including deletion targets other than
        # the processing input. Refresh it before filtering current-page data.
        if co.project_controller is not None:
            co.project_controller.refresh_all_artifacts()
        if str(line_id) != self.current_line_id:
            return
        artifacts = list(artifacts or [])
        project = co.page('projectInterface')
        processing = co.page('processingInterface')
        interpretation = co.page('interpretationInterface')
        project.set_artifacts(artifacts)
        processing.set_artifacts(artifacts)
        interpretation.set_artifacts(artifacts)
        if self._pending_job_config and self._pending_job_config['input_artifact_id']:
            self._apply_job_configuration()
        # 文件树点成果的跨线场景：该线成果列表到达后完成选中 + 预览
        pending = self.pending_focus_artifact
        if pending:
            if processing.select_artifact(pending):
                self.pending_focus_artifact = ''
                if co.project_controller is not None:
                    co.project_controller.preview_artifact(
                        self.current_line_id, pending)
                return
        processing_chain = co.processing
        if processing_chain.preview_newest_artifact:
            processing_chain.preview_newest_artifact = False
            if artifacts and co.project_controller is not None:
                artifact_id = str(getattr(artifacts[0], 'artifact_id', '') or '')
                if artifact_id:
                    # 同步处理页成果下拉的选中项（静默），再预览
                    processing.select_artifact(artifact_id)
                    co.project_controller.preview_artifact(
                        self.current_line_id, artifact_id)

    def on_artifact_preview_requested(self, line_id: str, artifact_id: str) -> None:
        self.on_artifact_focus_requested(str(line_id), str(artifact_id))

    def on_artifact_focus_requested(self, line_id: str, artifact_id: str) -> None:
        """文件树「成果」叶子点击 → 换线（如需）+ 跳处理页选中并预览该成果。

        跨线时该线成果列表未到，select_artifact 会落空：记下
        ``pending_focus_artifact``，由 on_artifacts_updated 在列表到达后
        完成选中与预览（与导入后 pending_select_line_id 同一异步模式）。
        """
        line_id = str(line_id or '')
        artifact_id = str(artifact_id or '')
        co = self._co
        if not artifact_id or co.project_controller is None \
                or not co.require_project():
            return
        if line_id and line_id != self.current_line_id:
            if not self.on_line_selected(line_id):
                return
        self.pending_focus_artifact = artifact_id
        co.goto_page('processingInterface')
        processing = co.page('processingInterface')
        if processing.select_artifact(artifact_id):
            # 同线且列表已在：直接预览，无需等刷新
            self.pending_focus_artifact = ''
            co.project_controller.preview_artifact(
                line_id or self.current_line_id, artifact_id)

    def on_dataset_preview(self, bundle) -> None:
        """原始数据预览 → 主页 / 处理页 / 解释页；设置页跟随处理页当前输入。

        项目页不再接收 B-Scan 预览（2026-09-22 移除，见 ProjectPage 模块
        文档）：该页右列三卡纵向分割后预览区只有 ~198px 高，B-Scan 必被
        压扁；查看请走处理页/解释页。
        """
        co = self._co
        if not self.current_line_id:
            return  # late raw preview after the final line was removed
        co.page('homeInterface').set_preview_bundle(bundle)
        self._set_settings_original_preview(bundle)
        processing = co.page('processingInterface')
        processing.set_original_bundle(bundle)
        current_preview = getattr(processing, 'current_preview_changed', None)
        if not hasattr(current_preview, 'connect'):
            self._set_settings_preview(bundle)
        if self._pending_job_config and not self._pending_job_config['input_artifact_id']:
            self._apply_job_configuration()
        pending = self._quality_focus
        if pending and pending[:2] == (str(co.current_project_id()), str(self.current_line_id)):
            if processing._workspace.open_source('original'):
                processing._workspace.primary_view().focus_trace_range(pending[2], pending[3])
            self._quality_focus = None
        if co.processing.interpretation_uses_source(''):
            co.page('interpretationInterface').set_bundle(bundle)

    def on_artifact_preview(self, artifact_id: str, bundle) -> None:
        """成果预览 → 处理页对应 tab（tab 模型：artifact_id 定位数据源）。"""
        co = self._co
        processing = co.page('processingInterface')
        deliver = getattr(processing, 'set_focus_artifact_bundle', processing.set_artifact_bundle)
        if deliver(str(artifact_id), bundle) is False:
            return
        if co.processing.interpretation_uses_source(str(artifact_id)):
            co.page('interpretationInterface').set_bundle(bundle)

    def on_preview_invalidated(self, artifact_id: str = '') -> None:
        """当前预览的成果已被删除 → 关闭其 tab（窗口数随 tab 收敛）。"""
        processing = self._co.page('processingInterface')
        processing.close_artifact_tab(str(artifact_id or ''))

    def on_preview_context_invalidated(self, project_id: str, line_id: str, artifact_id: str) -> None:
        """Remove the deleted source without touching same-ID data on other lines."""
        if str(project_id) != str(self._co.current_project_id() or ''):
            return
        self._co.page('processingInterface').forget_artifact_preview(str(line_id), str(artifact_id))

    def on_project_delete_requested(self, root):
        if root and self.can_change_project():
            self._co.project_controller.deletion.request('project', root=str(root))

    def on_line_delete_requested(self, line_ids):
        if self._co.require_project() and self.can_change_project():
            self._co.project_controller.deletion.request('lines', line_ids)

    def on_artifact_delete_requested(self, line_id, artifact_ids):
        if self._co.require_project() and self.can_change_project():
            self._co.project_controller.deletion.request('artifacts', artifact_ids, line_id=str(line_id))

    def on_deletion_confirmation(self, plan):
        from ui.dialogs import ask_permanent_delete
        names = list(plan.names)
        tree = self._co.file_tree()
        if plan.kind == 'artifacts' and tree is not None:
            from ui.file_tree import artifact_tree_name
            for index, artifact_id in enumerate(plan.targets):
                artifact = tree._artifact(plan.line_id, artifact_id)
                if artifact is not None and index < len(names):
                    names[index] = artifact_tree_name(artifact)
        accepted = ask_permanent_delete(self._co.page('projectInterface'), plan, names=names)
        if accepted and plan.project_id == self._co.current_project_id():
            affected = (plan.kind == 'project' or
                        (plan.kind == 'lines' and self.current_line_id in plan.targets) or
                        (plan.kind == 'artifacts' and plan.line_id == self.current_line_id and
                         any(self._co.processing.interpretation_uses_source(a) for a in plan.targets)))
            if affected:
                self._reset_interpretation()
        self._co.project_controller.deletion.confirm(plan, accepted)

    def on_deletion_finished(self, plan, success, message):
        co = self._co
        co.infobar('success' if success else 'error', '永久删除', message)
        if plan is None:
            return
        if plan.kind == 'project' and success:
            home = co.page('homeInterface')
            home._remove_recent(plan.root)
            names = co.settings.get('project_display_names', {})
            if isinstance(names, dict) and plan.root in names:
                names = dict(names)
                names.pop(plan.root, None)
                co.settings.set('project_display_names', names)
                co.settings.save()
        elif plan.kind == 'spatial':
            co.delivery_controller.refresh_spatial(plan.project_id)

    def on_deletion_started(self, plan):
        if plan.project_id == self._co.current_project_id():
            self._co.page('processingInterface').release_deleted_previews(plan)

    def on_artifact_descendants_ready(self, line_id: str,
                                      descendants: list,
                                      names: dict) -> None:
        """后代闭包回包（GUI 线程）→ 级联确认框 → 确认后提交删除。"""
        descendants = [str(a) for a in (descendants or []) if a]
        if not descendants:
            return
        co = self._co
        pc = co.project_controller
        if pc is None or not co.require_project():
            return
        shown_names = [str(dict(names or {}).get(aid, aid[:8]))
                       for aid in descendants]
        # 对话框创建在 ui.dialogs（本模块纪律：不建 QWidget，按需导入）
        from ui.dialogs import ask_artifact_delete
        if ask_artifact_delete(co.page('projectInterface'), shown_names):
            pc.delete_artifacts(line_id, descendants)

    # ============================================================ 导入 / 预检 / 传感器同步
    def on_import_requested(self, payload: dict) -> None:
        """import_requested：preflight=True→预检；False→提交导入任务。"""
        if self._co.project_controller is None or not self._co.require_project():
            return
        payload = dict(payload or {})
        if not payload.get('preflight') and self._co.jobs.import_forms:
            self._co.infobar('warning', '导入进行中', '请等待当前导入完成')
            return
        line_id = str(payload.get('line_id', '') or 'L01')
        if payload.get('preflight'):
            self._co.project_controller.preflight_import(
                str(payload.get('source', '')),
                line_id,
                float(payload.get('dielectric', constants.DEFAULT_DIELECTRIC)))
            return
        sources = [str(item) for item in payload.get('sources') or [] if str(item)]
        if len(sources) > 1:
            job_id = self._co.project_controller.import_lines(sources, float(payload.get('dielectric', constants.DEFAULT_DIELECTRIC)))
            if job_id:
                self._co.jobs.import_job_ids.add(str(job_id))
                self._co.jobs.import_forms[str(job_id)] = self._co.page('projectInterface').file_edit.text()
                self._co.infobar('info', '批量导入', f'已提交 {len(sources)} 个文件；各文件独立预检和导入')
            return
        axis_options = ({'time_window_ns': payload['time_window_ns'],
                         'trace_interval_m': payload['trace_interval_m']}
                        if 'time_window_ns' in payload and 'trace_interval_m' in payload else {})
        job_id = self._co.project_controller.import_line(
            str(payload.get('source', '')),
            line_id,
            str(payload.get('name', '') or ''),
            float(payload.get('dielectric', constants.DEFAULT_DIELECTRIC)), **axis_options)
        if job_id:
            self._co.jobs.import_job_ids.add(str(job_id))
            self._co.jobs.import_forms[str(job_id)] = self._co.page('projectInterface').file_edit.text()
            self.pending_select_line_id = line_id
            self._co.infobar('info', '导入测线', '导入任务已提交，完成后会自动选中该测线')

    def on_quality_location_requested(self, line_id, start, stop):
        line_id = str(line_id)
        if line_id != self.current_line_id and not self.on_line_selected(line_id):
            return
        self._quality_focus = (str(self._co.current_project_id()), line_id, int(start), int(stop))
        self._co.project_controller.preview_line(line_id)
        self._co.goto_page('processingInterface')

    def _quality_preview_failed(self, project_id, line_id, artifact_id, _message):
        if not artifact_id and self._quality_focus and self._quality_focus[:2] == (str(project_id), str(line_id)):
            self._quality_focus = None
        if self._pending_job_config and not artifact_id and (
                self._pending_job_config['project_id'], self._pending_job_config['line_id']) == (
                    str(project_id), str(line_id)):
            self._pending_job_config = None

    def on_quality_check_requested(self, line_id: str) -> None:
        if self._co.project_controller is not None and self._co.require_project():
            self._co.project_controller.check_quality(str(line_id or ''))

    def on_quality_refresh_requested(self) -> None:
        if self._co.project_controller is not None and self._co.require_project():
            self._co.project_controller.refresh_quality_reports()

    def on_preflight_ready(self, result) -> None:
        """preflight_ready → 项目页预检结果区（鸭子类型取字段）。"""
        project = self._co.page('projectInterface')
        can_import = bool(getattr(result, 'can_import', False))
        message = str(getattr(result, 'message', '') or '')
        fmt = str(getattr(result, 'format_name', '') or '')
        kind = str(getattr(result, 'source_kind', '') or '')
        samples = int(getattr(result, 'sample_count', 0) or 0)
        traces = int(getattr(result, 'trace_count', 0) or 0)
        size = f'{samples} 采样点 × {traces} 道' if samples and traces else ''
        summary = ' · '.join(part for part in (kind or fmt, size) if part)
        parts = [part for part in (summary, message) if part]
        suggestions = [str(s) for s in (getattr(result, 'suggestions', ()) or ())]
        parts.extend(suggestions)
        project.set_preflight_result('\n'.join(parts) or '预检完成', can_import)

    def on_preflight_failed(self, message: str) -> None:
        self._co.page('projectInterface').set_preflight_result(
            f'预检失败: {message}', False)

    def on_sync_requested(self, payload: dict) -> None:
        if self._co.project_controller is None or not self._co.require_project():
            return
        payload = dict(payload or {})
        job_id = self._co.project_controller.sync_sensors(
            str(payload.get('line_id', '') or self.current_line_id),
            dict(payload.get('paths') or {}),
            dict(payload.get('settings') or {}))
        if job_id:
            self._co.jobs.import_job_ids.add(str(job_id))
            self._co.infobar('info', '传感器同步', '同步任务已提交')

    # ============================================================ 成果（交付）域
    def on_processing_package_requested(self, line_id: str, artifact_id: str = '') -> None:
        from pathlib import Path
        from ui.dialogs import choose_processing_package_path

        co = self._co
        if co.delivery_controller is None or not co.require_project():
            return
        project_id = co.current_project_id()
        generation = self._package_context_generation
        directory = co.settings.get('ui/processing_package_directory', '')
        path = choose_processing_package_path(
            co.page('projectInterface'), str(line_id), artifact_id=str(artifact_id),
            directory=directory if isinstance(directory, str) else '')
        # Native dialogs run a nested event loop; closing/reopening invalidates the target.
        if (not path or co.current_project_id() != project_id
                or generation != self._package_context_generation):
            return
        job_id = co.delivery_controller.export_processing_package(
            project_id, str(line_id), path, artifact_id=str(artifact_id))
        if job_id:
            co.settings.set('ui/processing_package_directory', str(Path(path).parent))
            co.settings.save()
            co.infobar('info', '处理结果打包', '已提交，可在底部任务面板查看进度或取消。')

    def on_processing_package_generated(self, result) -> None:
        warnings = tuple(getattr(result, 'warnings', ()) or ())
        text = str(result.archive_path)
        if warnings:
            text += '\n部分前序步骤未保存，详情见包内 manifest.json。'
        self._co.infobar('warning' if warnings else 'success', '处理结果包已保存', text)

    def on_delivery_focus_requested(self, kind, identity):
        co = self._co
        spatial = co.page('spatialInterface')
        if kind == 'spatial' and spatial.delivery_tools.focus_spatial_result(identity):
            co.goto_page('spatialInterface')
            spatial.open_spatial_result(identity)
        elif kind == 'report' and spatial.delivery_tools.open_report(identity):
            return
        else:
            co.infobar('warning', '查看成果', '所选成果当前不可用')

    def on_job_configuration_requested(self, context):
        co = self._co
        line_id = context['line_id']
        project = co.page('projectInterface')
        if not project.select_line(line_id):
            co.infobar('warning', '返回配置', '原测线当前不可用')
            return
        if not self.on_line_selected(line_id):
            return
        co.goto_page('processingInterface')
        processing = co.page('processingInterface')
        if processing.load_job_configuration(context) is None:
            self._pending_job_config = context

    def _apply_job_configuration(self):
        context, self._pending_job_config = self._pending_job_config, None
        co = self._co
        processing = co.page('processingInterface')
        if (context['project_id'], context['line_id']) != (str(co.current_project_id()), self.current_line_id):
            return
        if processing.isVisible() and processing.load_job_configuration(context) is None:
            co.infobar('warning', '返回配置', '原输入成果当前不可用')

    def on_spatial_requested(self, payload: dict) -> None:
        if self._co.delivery_controller is None or not self._co.require_project():
            return
        if self._spatial_preflight_pending or self._co.jobs.spatial_job_ids:
            self._co.infobar('warning', '空间成果', '请等待当前空间任务完成')
            return
        payload = dict(payload or {})
        self._spatial_preflight_pending = True
        self._co.delivery_controller.preflight_spatial(self._co.current_project_id(), payload)

    def on_spatial_preflight_ready(self, payload: dict, result: dict) -> None:
        self._spatial_preflight_pending = False
        requested = tuple(result.get('requested_line_ids') or ())
        usable = tuple(result.get('usable_line_ids') or ())
        if not result.get('passed') or (requested and set(requested) != set(usable)):
            selected = tuple(str(item) + '：' for item in (result.get('requested_line_ids') or []))
            details = list(result.get('errors') or []) + [str(item) for item in result.get('warnings') or []
                                                        if str(item).startswith(selected)]
            if result.get('passed'):
                details.insert(0, '部分测线不满足条件，请处理后重试或取消选择。')
            self._co.infobar('warning', '无法生成空间成果', '\n'.join(details), duration=10000)
            return
        job_id = self._co.delivery_controller.create_spatial(
            self._co.current_project_id(),
            str(payload.get('name', '') or '空间成果'),
            list(payload.get('line_ids') or []))
        if job_id:
            self._co.jobs.spatial_job_ids.add(str(job_id))
            self._co.infobar('info', '空间成果', '空间成果任务已提交')

    def on_spatial_export_requested(self, payload: dict) -> None:
        if self._co.delivery_controller is None or not self._co.require_project():
            return
        job_id = self._co.delivery_controller.export_spatial(
            self._co.current_project_id(), dict(payload or {}))
        if job_id:
            self._co.jobs.spatial_job_ids.add(str(job_id))
            self._co.infobar('info', '空间成果导出', '导出任务已提交')

    def on_spatial_delete_requested(self, result_id):
        if self._co.require_project() and self.can_change_project():
            self._co.project_controller.deletion.request('spatial', [str(result_id)])

    def on_spatial_current_requested(self, result_id: str) -> None:
        if self._co.delivery_controller is not None and self._co.require_project():
            self._co.delivery_controller.set_spatial_current(
                self._co.current_project_id(), str(result_id))

    def on_report_requested(self, payload: dict) -> None:
        if self._co.delivery_controller is None or not self._co.require_project():
            return
        payload = dict(payload or {})
        job_id = self._co.delivery_controller.generate_report(
            self._co.current_project_id(),
            str(payload.get('package_name', '') or ''),
            report_profile=dict(payload.get('report_profile') or {}))
        if job_id:
            self._co.infobar('info', '项目报告', '报告生成任务已提交')

    def on_report_generated(self, result) -> None:
        self._co.page('spatialInterface').delivery_tools.set_report_result(result)
        # 报告列表刷新（文件树「项目报告」组）；失败仅记日志，不影响主流程
        project_id = self._co.current_project_id()
        if project_id and self._co.delivery_controller is not None:
            self._co.delivery_controller.refresh_reports(project_id)

    def on_backup_requested(self, options: dict) -> None:
        if self._co.delivery_controller is None or not self._co.require_project():
            return
        dest = str(options.get('destination_dir', ''))
        if not dest:
            return
        job_id = self._co.delivery_controller.backup_project(
            self._co.current_project_id(), dest,
            incremental=bool(options.get('incremental', False)),
            retention_keep=options.get('retention_keep'),
        )
        if job_id:
            mode = '增量' if options.get('incremental') else '全量'
            self._co.infobar('info', '项目备份', f'{mode}备份任务已提交 → {dest}')

    def on_restore_requested(self, payload) -> None:
        co = self._co
        if not co.backend_ready:
            co.infobar('warning', '恢复备份', '后端尚未就绪，请稍后再试')
            return
        if co.delivery_controller is None or not self.can_change_project():
            return
        options = dict(payload) if isinstance(payload, dict) else {'archive_path': str(payload)}
        archive_path = str(options.get('archive_path') or '')
        if not archive_path:
            return
        dest_root = str(options.get('destination_root') or co.settings.get(
            'project_root', constants.DEFAULT_PROJECT_ROOT))
        job_id = co.delivery_controller.restore_project(
            archive_path, dest_root,
            project_dir_name=str(options.get('project_dir_name') or ''),
            open_after_restore=bool(options.get('open_after_restore', True)),
        )
        if job_id:
            co.infobar('info', '恢复备份', f'恢复为新项目，不覆盖当前项目 → {dest_root}')
