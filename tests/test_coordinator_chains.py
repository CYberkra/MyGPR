# -*- coding: utf-8 -*-
"""JobHub output-panel events and project navigation chains."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.page_coordinator import PageCoordinator  # noqa: E402

# ui.dialogs 依赖 PyQt6/qfluentwidgets/pyqtgraph；缺失时仅跳过删除链用例
_HAS_QT = all(
    importlib.util.find_spec(module) is not None
    for module in ('PyQt6', 'qfluentwidgets', 'pyqtgraph')
)
needs_qt = pytest.mark.skipif(not _HAS_QT, reason='ui.dialogs 需要 Qt 环境')


class _FakeSignal:
    """记录并手动触发的假信号。"""

    def __init__(self) -> None:
        self._slots: list = []

    def connect(self, slot) -> None:
        self._slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self._slots):
            slot(*args)


class _StubView:
    """三视图同构协议（upsert_job/set_status/update_progress/remove_inactive）。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def upsert_job(self, job_id: str, title: str) -> None:
        self.calls.append(('upsert_job', job_id, title))

    def set_status(self, job_id: str, status: str) -> None:
        self.calls.append(('set_status', job_id, status))

    def update_progress(self, job_id: str, completed: int, total: int,
                        message: str) -> None:
        self.calls.append(('update_progress', job_id, completed, total, message))

    def remove_inactive(self) -> None:
        self.calls.append(('remove_inactive',))

    def set_job_action(self, job_id, label):
        self.calls.append(('set_job_action', job_id, label))


class _StubPage:
    """记录方法调用的假页面（鸭子类型，未注入方法返回记录器）。"""

    def __init__(self, **methods) -> None:
        self.calls: list[tuple] = []
        for name, impl in methods.items():
            def _wrapped(*args, _impl=impl, _name=name, **kwargs):
                self.calls.append((_name, args))
                return _impl(*args, **kwargs)
            setattr(self, name, _wrapped)

    def __getattr__(self, name):
        def _record(*args, **kwargs):
            self.calls.append((name, args))
        return _record


class _StubBridge:
    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self._titles: dict[str, str] = {}

    def titles(self) -> dict[str, str]:
        return dict(self._titles)

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(str(job_id))


def _make_window(*, bridge=None, with_views=True):
    panel_view = _StubView()
    output_panel = _StubPage(job_table=lambda: panel_view) if with_views else None
    spatial = _StubPage()
    spatial.delivery_tools = _StubPage()
    pages = {
        'homeInterface': _StubPage(),
        'projectInterface': _StubPage(),
        'processingInterface': _StubPage(),
        'interpretationInterface': _StubPage(),
        'spatialInterface': spatial,
    }

    class _StubWindow:
        _backend_ready = True

        def __init__(self) -> None:
            self.infobars: list[tuple] = []
            self.logs: list[str] = []
            self.project_controller = _StubPage()
            self.processing_controller = _StubPage()
            self.interpretation_controller = None
            self.delivery_controller = None
            self.backend_controller = None
            self.output_panel = output_panel
            self.settings = None
            self._pages = pages
            self._bridge = bridge

        def _page(self, name):
            return self._pages.get(name)

        def _infobar(self, level, title, content, duration=None):
            self.infobars.append((level, title, content))

        def log_message(self, msg):
            self.logs.append(msg)

        def _goto_page(self, name):
            return None

        def _show_new_project_dialog(self):
            return None

        def _open_project_dialog(self):
            return None

        def _current_project_id(self):
            return 'P-001'

        def _require_project(self):
            return True

        def _require_line(self):
            return 'L01'

        def _job_bridge(self):
            return self._bridge

    window = _StubWindow()
    return window, pages, (panel_view,)


# ============================================================ JobHub 同构扇出
class TestJobHubFanOut:
    def test_status_upserts_in_output_panel(self):
        bridge = _StubBridge()
        bridge._titles['JOB-9'] = '导入测线 L01'
        window, _pages, views = _make_window(bridge=bridge)
        hub = PageCoordinator(window).jobs

        hub.on_status('JOB-9', 'running')

        for view in views:
            assert ('upsert_job', 'JOB-9', '导入测线 L01') in view.calls
            assert ('set_status', 'JOB-9', 'running') in view.calls

    def test_terminal_status_is_retained_in_output_panel(self):
        window, _pages, (panel_view,) = _make_window()
        hub = PageCoordinator(window).jobs
        hub.on_status('JOB-9', 'completed')
        assert panel_view.calls == [('upsert_job', 'JOB-9', 'JOB-9'),
                                    ('set_status', 'JOB-9', 'completed')]

    def test_progress_fans_out_and_forwards_processing_page(self):
        window, pages, views = _make_window()
        hub = PageCoordinator(window).jobs
        hub._co.processing.processing_job_id = 'JOB-1'

        hub.on_progress('JOB-1', 3, 10, '处理中')

        for view in views:
            assert ('update_progress', 'JOB-1', 3, 10, '处理中') in view.calls
        processing_calls = [c for c in pages['processingInterface'].calls]
        assert ('set_progress', (3, 10, '处理中')) in processing_calls

    def test_completed_import_refreshes_lines(self):
        window, _pages, views = _make_window()
        hub = PageCoordinator(window).jobs
        hub.import_job_ids.add('JOB-IMP')

        hub.on_completed('JOB-IMP', True, '完成', None)

        pc_calls = window.project_controller.calls
        assert ('refresh_lines', ()) in pc_calls
        assert hub._co.project._spatial_reload_pending is True
        hub.import_job_ids.discard('JOB-IMP')  # 不残留
        assert 'JOB-IMP' not in hub.import_job_ids
        for view in views:
            assert ('set_status', 'JOB-IMP', 'completed') in view.calls

    def test_completed_spatial_refreshes_delivery(self):
        window, _pages, _views = _make_window()
        coordinator = PageCoordinator(window)
        hub = coordinator.jobs
        hub.spatial_job_ids.add('JOB-SPA')
        coordinator._win.delivery_controller = _StubPage()

        hub.on_completed('JOB-SPA', True, '完成', None)

        dc_calls = window.delivery_controller.calls
        assert ('refresh_spatial', ('P-001',)) in dc_calls
        assert 'JOB-SPA' not in hub.spatial_job_ids

    def test_completed_processing_opens_exact_result_on_explicit_action(self):
        from unittest.mock import Mock

        window, _pages, (panel,) = _make_window()
        coordinator = PageCoordinator(window)
        hub = coordinator.jobs
        open_result = Mock()
        coordinator.project.on_artifact_focus_requested = open_result
        hub.register_processing('J', {'project_id': 'P-001', 'line_id': 'L02'})
        hub.on_completed('J', True, '完成', {'artifact_id': 'A2'})
        assert ('set_job_action', 'J', '查看结果') in panel.calls
        open_result.assert_not_called()
        hub.on_job_action('J')
        open_result.assert_called_once_with('L02', 'A2')
        window._current_project_id = lambda: 'other'
        hub.on_job_action('J')
        assert open_result.call_count == 1

    def test_failed_processing_job_does_not_double_infobar(self):
        """处理任务失败由 run_finished 单独弹窗：JobHub 不再重复 error。"""
        window, _pages, _views = _make_window()
        coordinator = PageCoordinator(window)
        coordinator.processing.processing_job_id = 'JOB-RUN'

        coordinator.jobs.on_completed('JOB-RUN', False, '爆炸', None)

        assert window.infobars == []
        assert any('JOB-RUN' in log for log in window.logs)

    def test_failed_other_job_shows_error_infobar(self):
        window, _pages, _views = _make_window()
        hub = PageCoordinator(window).jobs

        hub.on_completed('JOB-X', False, '失败', None)

        assert window.infobars[0][0] == 'error'

    @pytest.mark.parametrize('message', ['cancelled by operator', '任务已取消'])
    def test_cancelled_completion_keeps_terminal_status_without_failure_notice(self, message):
        window, _pages, views = _make_window()
        hub = PageCoordinator(window).jobs
        hub.on_status('JOB-CANCEL', 'cancelled')
        hub.on_completed('JOB-CANCEL', False, message, None)
        for view in views:
            states = [call[2] for call in view.calls if call[:2] == ('set_status', 'JOB-CANCEL')]
            assert states[-1] == 'cancelled'
        assert all(notice[0] != 'error' for notice in window.infobars)

    def test_cancel_marks_processing_request(self):
        bridge = _StubBridge()
        window, _pages, _views = _make_window(bridge=bridge)
        coordinator = PageCoordinator(window)
        coordinator.processing.processing_job_id = 'JOB-RUN'

        coordinator.jobs.on_cancel('JOB-RUN')

        assert coordinator.processing.processing_cancel_requested is True
        assert bridge.cancelled == ['JOB-RUN']

    def test_views_filter_none_widgets(self):
        window, _pages, _views = _make_window(with_views=False)
        hub = PageCoordinator(window).jobs
        # None 视图被过滤：不抛异常、扇出为空
        assert hub._views() == ()
        hub.on_status('JOB-9', 'running')


# ============================================================ JobHub prune 委派
class TestJobHubPrune:
    def test_prune_without_backend_warns(self):
        window, _pages, _views = _make_window()
        hub = PageCoordinator(window).jobs

        hub.on_prune_jobs()

        assert window.infobars[0][0] == 'warning'

    def test_prune_delegates_backend_controller(self):
        class _BackendController:
            def __init__(self) -> None:
                self.pruned = False

            def prune_jobs(self) -> bool:
                self.pruned = True
                return True

        window, _pages, _views = _make_window()
        backend_controller = _BackendController()
        window.backend_controller = backend_controller
        hub = PageCoordinator(window).jobs

        hub.on_prune_jobs()

        assert backend_controller.pruned is True
        assert window.infobars == []


# ============================================================ 成果删除链
@needs_qt
class TestArtifactDeleteChain:
    def test_delete_requested_queries_descendants(self):
        window, _pages, _views = _make_window()
        project = PageCoordinator(window).project
        from unittest.mock import MagicMock
        window.project_controller = MagicMock()
        project.can_change_project = lambda: True

        project.on_artifact_delete_requested('L01', ['a1', 'a2'])

        window.project_controller.deletion.request.assert_called_once_with('artifacts', ['a1', 'a2'], line_id='L01')

    def test_descendants_confirmed_submits_delete(self, monkeypatch):
        from ui import dialogs
        window, _pages, _views = _make_window()
        deleted: list[tuple] = []
        window.project_controller = _StubPage(
            delete_artifacts=lambda line_id, ids: deleted.append((line_id, list(ids))))
        monkeypatch.setattr(dialogs, 'ask_artifact_delete', lambda parent, names: True)
        project = PageCoordinator(window).project

        project.on_artifact_descendants_ready(
            'L01', ['a1', 'child-1'], {'a1': '成果A', 'child-1': '子成果'})

        assert deleted == [('L01', ['a1', 'child-1'])]

    def test_descendants_cancelled_skips_delete(self, monkeypatch):
        from ui import dialogs
        window, _pages, _views = _make_window()
        deleted: list[tuple] = []
        window.project_controller = _StubPage(
            delete_artifacts=lambda line_id, ids: deleted.append((line_id, list(ids))))
        monkeypatch.setattr(dialogs, 'ask_artifact_delete', lambda parent, names: False)
        project = PageCoordinator(window).project

        project.on_artifact_descendants_ready('L01', ['a1'], {})

        assert deleted == []

    def test_empty_descendants_noop(self, monkeypatch):
        from ui import dialogs
        asked: list[bool] = []
        window, _pages, _views = _make_window()
        monkeypatch.setattr(
            dialogs, 'ask_artifact_delete',
            lambda parent, names: asked.append(True) or True)
        project = PageCoordinator(window).project

        project.on_artifact_descendants_ready('L01', [], {})

        assert asked == []  # 空闭包不弹确认框


# ====================================================== 项目直切四页清空（P0-1）
class TestProjectSwitchClearsPreviews:
    """A→B 直切：on_project_opened 必须与 on_project_closed 对称地清空
    四页预览（主页 / 处理页原始 / 解释页剖面 / 设置页剖面）。

    回归背景：新建/打开无测线项目时 lines_updated([]) 不触发新预览，
    旧项目的 B-Scan 会永久残留在页面上。
    """

    @staticmethod
    def _summary():
        return type('_Summary', (), {
            'name': 'probe', 'root_path': '', 'read_only': False})()

    @staticmethod
    def _harness():
        window, pages, _views = _make_window()
        pages['settingsInterface'] = _StubPage()
        window.project_controller = _StubPage(
            refresh_all_artifacts=lambda: None,
            refresh_spatial=lambda *_a: None,
            refresh_reports=lambda *_a: None,
        )
        window.delivery_controller = _StubPage()
        return PageCoordinator(window).project, pages

    def test_opened_clears_four_pages(self):
        project, pages = self._harness()

        project.on_project_opened(self._summary())

        assert ('set_preview_bundle', (None,)) in pages['homeInterface'].calls
        assert ('set_original_bundle', (None,)) in \
            pages['processingInterface'].calls
        assert ('set_bundle', (None,)) in \
            pages['interpretationInterface'].calls
        assert ('set_preview_bundle', (None,)) in pages['settingsInterface'].calls

    def test_closed_clears_previews_unchanged(self):
        """回归锁：on_project_closed 清空工作区和设置页预览。"""
        project, pages = self._harness()

        project.on_project_closed()

        assert ('set_preview_bundle', (None,)) in pages['homeInterface'].calls
        assert ('set_original_bundle', (None,)) in \
            pages['processingInterface'].calls
        assert ('set_preview_bundle', (None,)) in pages['settingsInterface'].calls

    def test_opened_then_lines_updates_previews(self):
        """选定新测线后预览正常到达：on_dataset_preview 四页全量刷新。"""
        project, pages = self._harness()
        project.on_project_opened(self._summary())
        project.on_line_selected('L01')

        project.on_dataset_preview(object())

        home_calls = pages['homeInterface'].calls
        processing_calls = pages['processingInterface'].calls
        interpretation_calls = pages['interpretationInterface'].calls
        settings_calls = pages['settingsInterface'].calls
        assert any(name == 'set_preview_bundle' and args != (None,)
                   for name, args in home_calls)
        assert any(name == 'set_original_bundle' and args != (None,)
                   for name, args in processing_calls)
        assert any(name == 'set_bundle' and args != (None,)
                   for name, args in interpretation_calls)
        assert any(name == 'set_preview_bundle' and args != (None,)
                   for name, args in settings_calls)
        assert any(name == 'set_original_preview_bundle' and args != (None,)
                   for name, args in settings_calls)

    def test_line_change_clears_settings_preview_before_new_data(self):
        project, pages = self._harness()
        project.on_line_selected('L01')
        project.on_dataset_preview(object())
        settings = pages['settingsInterface']
        settings.calls.clear()

        project.on_line_selected('L02')

        assert settings.calls[:2] == [
            ('set_preview_bundle', (None,)),
            ('set_original_preview_bundle', (None,)),
        ]

    def test_no_lines_restores_ideal_settings_preview(self):
        project, pages = self._harness()
        project.on_line_selected('L01')
        project.on_dataset_preview(object())
        settings = pages['settingsInterface']
        settings.calls.clear()

        project.on_lines_updated([])

        assert ('set_preview_bundle', (None,)) in settings.calls
        assert ('set_original_preview_bundle', (None,)) in settings.calls

    def test_processing_selection_does_not_replace_original_preview(self):
        project, pages = self._harness()
        project.on_line_selected('L01')
        raw, processed = object(), object()
        project.on_dataset_preview(raw)
        settings = pages['settingsInterface']
        settings.calls.clear()

        project.on_processing_preview_changed('P-001', 'L01', processed)

        assert settings.calls == [('set_preview_bundle', (processed,))]

    def test_settings_preview_follows_current_processing_context_only(self):
        project, pages = self._harness()
        project.on_line_selected('L01')
        settings = pages['settingsInterface']
        settings.calls.clear()
        raw, processed = object(), object()

        project.on_processing_preview_changed('P-001', 'L01', processed)
        project.on_processing_preview_changed('P-001', 'L01', raw)

        assert settings.calls == [
            ('set_preview_bundle', (processed,)),
            ('set_preview_bundle', (raw,)),
        ]
        project.on_processing_preview_changed('P-001', 'L02', object())
        project.on_processing_preview_changed('OTHER', 'L01', object())
        project.current_line_id = ''
        project.on_processing_preview_changed('P-001', '', object())
        assert len(settings.calls) == 2


# ====================================================== 空间轨迹加载去重
class TestSpatialTrackLoadDedupe:
    """``load_spatial_tracks`` 在一次「打开项目」里必须只发起一次。

    回归背景（问题 1「打开项目后整窗闪一下」的贡献项）：
    ``on_project_opened`` 与 ``on_lines_updated`` 都调
    ``load_spatial_tracks()``，于是同一份轨迹被后端 worker **完整解析
    两遍**——实测该命令 570–695 ms/次，是 open 链路最大的单项成本。
    连续两次 ≥1.1 s 的主线程外占用让后端线程池持续争抢磁盘，主线程的
    重绘帧被推后，用户看到的就是整窗闪一下。

    去重引入了"该加载却没加载"的风险，故四个场景一并钉住。
    """

    @staticmethod
    def _lines(*ids):
        page = _StubPage()
        return [
            type('_Line', (), {'line_id': lid})() for lid in ids
        ], page

    @staticmethod
    def _summary():
        # root_path 留空：跳过 add_recent_project（本测试只关心轨迹加载去重，
        # _StubWindow.settings 为 None，不必为无关分支搭桩）
        return type('_Summary', (), {
            'name': 'probe', 'root_path': '', 'read_only': False})()

    def _harness(self):
        window, _pages, _views = _make_window()
        loads: list[int] = []
        window.project_controller = _StubPage(
            load_spatial_tracks=lambda: loads.append(1),
            refresh_all_artifacts=lambda: None,
            refresh_spatial=lambda *_a: None,
            refresh_reports=lambda *_a: None,
        )
        window.delivery_controller = _StubPage()
        return PageCoordinator(window).project, loads

    def test_open_project_loads_tracks_exactly_once(self):
        project, loads = self._harness()
        lines, _ = self._lines('L01', 'L02', 'L03')

        project.on_project_opened(self._summary())
        project.on_lines_updated(lines)

        assert len(loads) == 1, (
            f'一次打开项目应只加载一次轨迹，实际 {len(loads)} 次')

    def test_unchanged_line_set_does_not_reload(self):
        project, loads = self._harness()
        lines, _ = self._lines('L01', 'L02')

        project.on_project_opened(self._summary())
        project.on_lines_updated(lines)
        loads.clear()

        project.on_lines_updated(lines)      # 同一集合重复刷新

        assert loads == [], '测线集合未变时不应重新解析轨迹'

    def test_changed_line_set_reloads(self):
        project, loads = self._harness()
        lines, _ = self._lines('L01', 'L02')

        project.on_project_opened(self._summary())
        project.on_lines_updated(lines)
        loads.clear()

        project.on_lines_updated(lines + self._lines('L03')[0])

        assert len(loads) == 1, '导入新测线（集合变化）必须重新加载轨迹'

    def test_reopening_same_project_reloads(self):
        """关闭后重开同一项目：集合与上次相同，去重态必须已重置。

        否则会误判为"无需重载"，空间页停在空轨迹（静默数据缺失，
        比多花 600ms 严重得多）。
        """
        project, loads = self._harness()
        lines, _ = self._lines('L01', 'L02', 'L03')

        project.on_project_opened(self._summary())
        project.on_lines_updated(lines)
        project.on_project_closed()
        loads.clear()

        project.on_project_opened(self._summary())
        project.on_lines_updated(lines)

        assert len(loads) == 1, '重开同一项目必须重新加载轨迹'
