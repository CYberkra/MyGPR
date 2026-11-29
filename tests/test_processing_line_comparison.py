"""Cross-line comparisons never replace the selected processing input."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from ui.pages.processing_page import ProcessingPage


def bundle(value):
    return SimpleNamespace(matrix=np.full((30, 40), value, dtype='float32'),
        vmin=-value, vmax=value, title=str(value), sample_axis=np.arange(30)*2.,
        sample_axis_label='时间 (ns)')


def artifact(aid):
    return SimpleNamespace(artifact_id=aid, line_id='L01', name=aid, method_id='dewow',
        method_name='Dewow', status='success', created_at='2026-10-26T12:00:00',
        manifest={'params': {'lineage_version': 2, 'step_input_artifact_id': '',
            'run_input_artifact_id': '', 'run_group_id': aid, 'run_step_index': 1,
            'artifact_kind': 'processing', 'lineage': []}})


@pytest.fixture
def page(qapp):
    page = ProcessingPage()
    page.resize(1280, 720)
    page.set_project_context('P')
    page.set_lines([SimpleNamespace(line_id=k, name=k) for k in ('L01', 'L02', 'L03')])
    page.set_line_label('L01')
    page.set_original_bundle(bundle(1))
    page.show()
    qapp.processEvents()
    yield page
    page.close()
    page.deleteLater()
    qapp.processEvents()


def comparison(page):
    assert hasattr(page, '_comparison'), 'Cross-line comparison manager missing'
    return page._comparison


def requests(page):
    records = []
    page.comparison_preview_requested.connect(lambda *args: records.append(args))
    return records


def deliver_catalog(page, line_id, artifacts, error=''):
    manager = comparison(page)
    token = manager.catalog_intents[line_id]['token']
    manager.set_artifacts(page._project_id, line_id, token, artifacts, error)
    return token


def drop(page, line='L02', edge='right', group_id=None):
    manager = comparison(page)
    group = page._workspace.group_widget(group_id)
    target = group.view._glw.viewport()
    group_point = QPoint(group.width()-5, group.height()//2) if edge == 'right' else QPoint(group.width()//2, group.height()//2)
    point = target.mapFrom(group, group_point)
    mime = manager.mime_for_line(line)
    entered = QDragEnterEvent(point, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, entered)
    event = QDropEvent(QPointF(point), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, event)
    return event.isAccepted()


def test_real_drop_splits_and_targets_preview_without_switching_input(page, qapp):
    manager = comparison(page)
    pending = requests(page)
    original = page._workspace.primary_view()._matrix
    assert drop(page)
    assert len(page._workspace.views()) == 2
    assert page._line_id == 'L01' and page._selected_source_key == 'original'
    assert page._line_combo.currentData() == 'L01'
    assert len(pending) == 1 and pending[0][:2] == ('P', 'L02')
    manager.deliver(*pending[0], bundle(2), '')
    arrays = [view._matrix for view in page._workspace.views()]
    assert arrays[0] is original and np.all(arrays[1] == 2)
    assert 'L02' in page._workspace.tab_bar().tabText(0)
    page.line_changed.connect(page.set_line_label)
    page._workspace.source_activated_by_user.emit(page._workspace.active_key())
    page._pipeline_list.add_step('dewow', 'Dewow', {'window': 23})
    assert page._line_id == 'L02'
    assert page._selected_source_key == 'original'
    assert page._run_btn.isEnabled()


def test_repeat_drop_reuses_tab_and_center_adds_tab(page):
    manager = comparison(page)
    pending = requests(page)
    assert drop(page)
    manager.deliver(*pending[-1], bundle(2), '')
    assert drop(page)
    assert len(page._workspace.views()) == 2 and len(pending) == 1
    assert drop(page, 'L03', 'center')
    assert len(page._workspace.views()) == 2
    assert len(page._workspace.tab_keys()) == 2
    assert page._line_id == 'L01'


def test_repeat_drop_focuses_existing_reference_without_switching_input(page):
    assert drop(page, 'L02')
    workspace = page._workspace
    reference, reference_group = workspace.active_key(), workspace._active_group
    original_group = next(gid for gid in workspace.group_ids() if 'original' in workspace.tab_keys(gid))
    workspace.open_source('original', original_group)
    assert workspace._active_group != reference_group
    assert drop(page, 'L02', edge='center', group_id=original_group)
    assert workspace._active_group == reference_group and workspace.active_key() == reference
    assert page._line_id == 'L01' and page._selected_source_key == 'original'


def test_comparison_and_split_survive_switching_processing_line(page):
    manager = comparison(page)
    pending = requests(page)
    assert drop(page)
    reference = bundle(2)
    manager.deliver(*pending[-1], reference, '')
    page.set_line_label('L03')
    page.set_original_bundle(bundle(3))
    assert len(page._workspace.views()) == 2
    assert any(view._matrix is reference.matrix for view in page._workspace.views())
    assert any(np.all(view._matrix == 3) for view in page._workspace.views())
    assert page._line_id == 'L03'
    assert page._selected_source_key == 'original'
    assert page._workspace.active_key() == 'original'


def test_close_evicts_preview_and_stale_delivery_cannot_reopen_it(page):
    manager = comparison(page)
    pending = requests(page)
    assert drop(page)
    first = pending[-1]
    key = page._workspace.active_key()
    manager.deliver(*first, bundle(2), '')
    page._workspace.close_source(key)
    assert manager.sources[key].get('bundle') is None
    manager.deliver(*first, bundle(20), '')
    assert key not in [key for gid in page._workspace.group_ids() for key in page._workspace.tab_keys(gid)]
    assert page._workspace.reopen_closed() == key
    second = pending[-1]
    assert second != first
    manager.deliver(*first, bundle(20), '')
    assert page._workspace.primary_view()._matrix is None
    manager.deliver(*second, bundle(2), '')
    assert np.all(page._workspace.primary_view()._matrix == 2)


def test_project_roundtrip_and_deleted_lines_reject_old_payloads(page):
    manager = comparison(page)
    pending = requests(page)
    assert drop(page)
    first = pending[-1]
    page.set_project_context('Q')
    page.set_project_context('P')
    manager.deliver(*first, bundle(20), '')
    assert not manager.sources
    page.set_line_label('L01')
    page.set_original_bundle(bundle(1))
    assert drop(page)
    page.set_lines([SimpleNamespace(line_id='L01', name='L01')])
    manager.deliver(*pending[-1], bundle(20), '')
    assert not manager.sources
    assert len(page._workspace.views()) == 1


def test_error_is_owned_by_reference_retry_gets_a_new_request(page, qapp):
    manager = comparison(page)
    pending = requests(page)
    assert drop(page)
    first = pending[-1]
    manager.deliver(*first, None, '文件暂时不可读')
    assert '文件暂时不可读' in page._workspace.primary_view()._empty_overlay._hint_label.text()
    assert not page._sources['original'].get('error')
    group = page._workspace.group_widget()
    retry_button = group.status.retry
    qapp.processEvents()
    assert group.isVisible() and group.view.isVisible()
    assert retry_button.isVisible()
    QTest.mouseClick(retry_button, Qt.MouseButton.LeftButton)
    assert pending[-1] != first
    manager.deliver(*first, bundle(20), '')
    assert page._workspace.primary_view()._matrix is None
    manager.deliver(*pending[-1], bundle(2), '')
    assert np.all(page._workspace.primary_view()._matrix == 2)


def test_comparison_artifact_error_retry_button_requests_new_preview(page, qapp):
    manager = comparison(page)
    pending = []
    page.comparison_artifact_preview_requested.connect(lambda *args: pending.append(args))
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    artifact_key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    page._workspace.open_source(artifact_key)
    first = pending[-1]
    manager.deliver_artifact(*first, None, '文件暂时不可读')
    group = page._workspace.group_widget()
    retry_button = group.status.retry
    qapp.processEvents()
    assert group.isVisible() and group.view.isVisible()
    assert retry_button.isVisible()
    QTest.mouseClick(retry_button, Qt.MouseButton.LeftButton)
    assert len(pending) == 2 and pending[-1] != first
    assert pending[-1][:3] == ('P', 'L02', 'A')
    manager.deliver_artifact(*first, bundle(20), '')
    assert page._workspace.primary_view()._matrix is None
    manager.deliver_artifact(*pending[-1], bundle(2), '')
    assert np.all(page._workspace.primary_view()._matrix == 2)
    assert page._line_id == 'L01' and page._selected_source_key == 'original'


def test_explicit_make_input_is_required_and_reference_run_is_disabled(page):
    manager = comparison(page)
    emitted, pending = [], requests(page)
    page.run_requested.connect(emitted.append)
    assert drop(page)
    manager.deliver(*pending[-1], bundle(2), '')
    page._on_run_clicked()
    assert emitted == [] and page._selected_source_key == 'original'
    page.line_changed.connect(page.set_line_label)
    key = page._workspace.active_key()
    assert manager.make_input(key)
    assert page._line_id == 'L02'
    assert page._selected_source_key == 'original'


@pytest.mark.parametrize('drop_succeeds', [False, True])
def test_dragging_comparison_tab_does_not_select_it_as_input(page, qapp, monkeypatch, drop_succeeds):
    from ui.widgets import bscan_source_tabs

    assert drop(page)
    workspace = page._workspace
    source_group = workspace._active_group
    target_group = next(gid for gid in workspace.group_ids() if gid != source_group)
    bar = workspace.tab_bar(source_group)
    target = workspace.tab_bar(target_group)
    key = workspace.active_key()
    selected = []
    page.line_changed.connect(selected.append)
    page.line_changed.connect(page.set_line_label)

    class Drag:
        def __init__(self, parent):
            pass

        def setMimeData(self, mime):
            self.mime = mime

        def setPixmap(self, pixmap):
            pass

        def exec(self, action):
            assert page._line_id == 'L01' and page._selected_source_key == 'original'
            if drop_succeeds:
                point = QPoint(2, target.height() // 2)
                enter = QDragEnterEvent(point, Qt.DropAction.MoveAction, self.mime,
                                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                QApplication.sendEvent(target, enter)
                event = QDropEvent(QPointF(point), Qt.DropAction.MoveAction, self.mime,
                                   Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                QApplication.sendEvent(target, event)
                assert enter.isAccepted() and event.isAccepted()
                return Qt.DropAction.MoveAction
            return Qt.DropAction.IgnoreAction

    monkeypatch.setattr(bscan_source_tabs, 'QDrag', Drag)
    point = bar.tabRect(bar.currentIndex()).center()
    QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=point)
    assert selected == [] and page._line_id == 'L01'
    moved = QPointF(point.x() - 40, point.y())
    event = QMouseEvent(QEvent.Type.MouseMove, moved, Qt.MouseButton.NoButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(bar, event)
    if not drop_succeeds:
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=point)
    qapp.processEvents()
    assert selected == []
    assert page._line_id == 'L01' and page._selected_source_key == 'original'
    assert key in workspace.tab_keys(target_group if drop_succeeds else source_group)


def test_clicking_comparison_tab_still_selects_it_as_input(page):
    assert drop(page)
    page.line_changed.connect(page.set_line_label)
    bar = page._workspace.tab_bar()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(bar.currentIndex()).center())
    assert page._line_id == 'L02' and page._selected_source_key == 'original'


def test_dragging_inactive_result_preserves_input_but_click_selects_it(page, monkeypatch):
    from ui.widgets import bscan_source_tabs

    page.set_artifacts([artifact('A'), artifact('B')])
    page.select_artifact('A')
    page.set_artifact_bundle('A', bundle(2))
    page.select_artifact('B')
    page.set_artifact_bundle('B', bundle(3))
    page.select_artifact('A')
    workspace = page._workspace
    bar = workspace.tab_bar()
    index = workspace.tab_keys().index('artifact:B')
    point = bar.tabRect(index).center()
    drags = []

    class Drag:
        def __init__(self, parent):
            pass

        def setMimeData(self, mime):
            pass

        def setPixmap(self, pixmap):
            pass

        def exec(self, action):
            drags.append(True)
            assert page._selected_source_key == 'artifact:A'
            return Qt.DropAction.IgnoreAction

    monkeypatch.setattr(bscan_source_tabs, 'QDrag', Drag)
    QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=point)
    assert page._selected_source_key == 'artifact:A'
    # A preview or catalog update may synchronize the workspace mid-gesture.
    page._sync_sources()
    assert page._selected_source_key == 'artifact:A'
    assert workspace.active_key() == 'artifact:A'
    moved = QPointF(point.x() + 40, point.y())
    event = QMouseEvent(QEvent.Type.MouseMove, moved, Qt.MouseButton.NoButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(bar, event)
    QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=point)
    assert drags == [True] and page._selected_source_key == 'artifact:A'
    assert workspace.active_key() == 'artifact:A'
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=point)
    assert page._selected_source_key == 'artifact:B'
    assert workspace.active_key() == 'artifact:B'


def test_foreign_or_malformed_line_mime_is_rejected(page):
    from PyQt6.QtCore import QMimeData
    manager = comparison(page)
    other = ProcessingPage()
    try:
        other.set_project_context('P')
        other.set_lines([SimpleNamespace(line_id='L02', name='L02')])
        assert not manager.read_mime(other._comparison.mime_for_line('L02'))
        assert not manager.read_mime(QMimeData())
        assert not manager.mime_for_line('unknown').formats()
        import json
        from ui.pages.processing_comparison import MIME
        for invalid in ([], {}, 1, None):
            mime = QMimeData()
            mime.setData(MIME, json.dumps(dict(scope=manager.epoch, project='P', line=invalid)).encode())
            assert not manager.read_mime(mime)
    finally:
        other.close()


def test_local_window_and_color_follow_survive_comparison_tab_switch(page):
    from PyQt6.QtCore import QRectF
    manager, pending = comparison(page), requests(page)
    assert drop(page, edge='center')
    manager.deliver(*pending[-1], bundle(2), '')
    key = page._workspace.active_key()
    view = page._workspace.primary_view()
    view.set_view_selection(QRectF(4, 3, 10, 12))
    expected = view._plot.vb.viewRange()
    page._workspace.open_source('original')
    page._workspace.open_source(key)
    assert view._view_selection is not None
    np.testing.assert_allclose(view._plot.vb.viewRange(), expected)
    assert view._selection_follows_levels


def test_drag_current_line_from_result_does_not_change_processing_draft(page):
    page.set_artifacts([artifact('A')])
    page.select_artifact('A')
    page.set_artifact_bundle('A', bundle(5))
    page._pipeline_list.add_step('dewow', 'Dewow', {'window': 41})
    before = page.current_pipeline()
    pending = requests(page)
    assert drop(page, 'L01')
    assert page._selected_source_key == 'artifact:A'
    assert page.current_pipeline() == before
    assert len(page._workspace.views()) == 2
    assert pending[-1][:2] == ('P', 'L01')


def test_run_finishing_does_not_steal_comparison_focus(page):
    page._pipeline_list.add_step('dewow', 'Dewow', {'window': 41})
    page.set_running(True, 'job')
    page.set_run_result('job', 'new')
    assert drop(page)
    key = page._workspace.active_key()
    page.set_running(False, success=True)
    page.set_artifacts([artifact('new')])
    assert page._workspace.active_key() == key
    assert page._selected_source_key == 'original'
    assert page._completed_artifact == 'new'


def test_cross_line_drop_includes_raw_and_saved_processing_results(page):
    manager = comparison(page)
    assert drop(page, 'L02')
    deliver_catalog(page, 'L02', [artifact('A')])
    keys = page._workspace.tab_keys()
    assert any(key.startswith('compare:') and key.endswith(':raw') for key in keys)
    assert any(key.startswith('compare:') and key.endswith(':artifact:A') for key in keys)
    source = next(source for key, source in manager.sources.items() if key.endswith(':artifact:A'))
    assert source['presentation'].tab_title
    page._workspace.open_source(source['key'])
    token = manager.pending[source['key']]
    manager.deliver_artifact('P', 'L02', 'A', token, bundle(8), '')
    assert source['bundle'].matrix.max() == 8


def test_comparison_artifact_signal_preserves_project_line_and_object_payload(page):
    from ui.controllers.project_controller import ProjectController

    manager = comparison(page)
    assert drop(page, 'L02')
    controller = ProjectController()
    controller.comparison_artifacts_ready.connect(manager.set_artifacts)
    token = manager.catalog_intents['L02']['token']
    controller.comparison_artifacts_ready.emit('P', 'L02', token, [artifact('A')], '')
    assert any(key.endswith(':artifact:A') for key in manager.sources)
    controller.comparison_artifacts_ready.emit('Q', 'L02', token, [artifact('STALE')], '')
    assert not any(key.endswith(':artifact:STALE') for key in manager.sources)


def test_cross_line_artifact_can_become_processing_input(page):
    manager = comparison(page)
    assert drop(page, 'L02')
    deliver_catalog(page, 'L02', [artifact('A')])
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    focused = []
    page.artifact_focus_requested.connect(lambda *args: focused.append(args))
    assert manager.make_input(key)
    assert focused == [('L02', 'A')]


def test_late_catalog_after_anchor_close_does_not_reopen_or_steal_focus(page):
    manager = comparison(page)
    assert drop(page)
    token = manager.catalog_intents['L02']['token']
    raw = page._workspace.active_key()
    assert page._workspace.close_tab(raw)
    before = (page._workspace._active_group, page._workspace.active_key(), page._selected_source_key)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert not any(key.endswith(':artifact:A') for key in manager.sources)
    assert (page._workspace._active_group, page._workspace.active_key(), page._selected_source_key) == before


def test_catalog_follows_moved_anchor_without_changing_current_view(page):
    manager = comparison(page)
    assert drop(page)
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    token = manager.catalog_intents['L02']['token']
    assert workspace.add_source('original', origin, activate=False)
    moved = workspace.split_source(raw, 'bottom', origin)
    assert moved and moved != origin
    workspace.open_source('original', origin)
    before = (workspace._active_group, workspace.active_key(), page._selected_source_key)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert any(key.endswith(':artifact:A') for key in workspace.tab_keys(moved))
    assert workspace._group(moved).current_key() == raw
    assert (workspace._active_group, workspace.active_key(), page._selected_source_key) == before


def test_catalog_does_not_reopen_cached_artifact_closed_before_response(page):
    manager = comparison(page)
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    workspace = page._workspace
    raw, gid = workspace.active_key(), workspace._active_group
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    assert drop(page, 'L02')
    token = manager.catalog_intents['L02']['token']
    assert workspace.close_tab(key, gid)
    manager.set_artifacts('P', 'L02', token, [artifact('A'), artifact('B')], '')
    assert key not in workspace.tab_keys(gid)
    assert any(key.endswith(':artifact:B') for key in workspace.tab_keys(gid))
    assert workspace.active_key() == raw


def test_catalog_does_not_reopen_cached_artifact_moved_to_another_group(page):
    manager = comparison(page)
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    assert drop(page, 'L02')
    token = manager.catalog_intents['L02']['token']
    target = workspace.split_source(raw, 'right', origin, copy=True)
    assert workspace.move_source(key, target, origin)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert key not in workspace.tab_keys(origin)
    assert key in workspace.tab_keys(target)


def test_closing_cached_artifact_after_anchor_moves_does_not_reopen(page):
    manager = comparison(page)
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    assert drop(page, 'L02')
    token = manager.catalog_intents['L02']['token']
    target = workspace.split_source(raw, 'right', origin)
    assert target != origin
    assert workspace.close_tab(key, origin)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert key not in workspace.tab_keys(target)


def test_copied_anchor_close_only_cancels_intent_for_that_instance(page):
    manager = comparison(page)
    assert drop(page)
    workspace = page._workspace
    raw, original_group = workspace.active_key(), workspace._active_group
    token = manager.catalog_intents['L02']['token']
    copied_group = workspace.split_source(raw, 'right', original_group, copy=True)
    assert copied_group != original_group
    assert workspace.close_tab(raw, copied_group)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert any(key.endswith(':artifact:A') for key in workspace.tab_keys(original_group))


def test_moving_anchor_into_existing_copy_transfers_catalog_intent(page):
    manager = comparison(page)
    assert drop(page)
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    token = manager.catalog_intents['L02']['token']
    copy = workspace.split_source(raw, 'right', origin, copy=True)
    survivor = workspace.tab_instance(raw, copy)
    assert workspace.move_source(raw, copy, origin)
    assert manager.catalog_intents['L02']['anchor'] == survivor
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert any(key.endswith(':artifact:A') for key in workspace.tab_keys(copy))
    assert workspace._active_group == copy and workspace.active_key() == raw


def test_closing_failed_catalog_anchor_clears_remaining_copy_tooltip(page):
    manager = comparison(page)
    assert drop(page)
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    deliver_catalog(page, 'L02', [], '读取失败')
    copy = workspace.split_source(raw, 'right', origin, copy=True)
    assert workspace.close_tab(raw, origin)
    tabs = workspace.tab_bar(copy)
    assert '读取失败' not in tabs.tabToolTip(tabs.currentIndex())
    assert 'L02' not in manager.catalog_errors
    menu = workspace.create_context_menu(copy, raw)
    assert not any(action.data() == 'retry-catalog' for action in menu.actions())


def test_moved_anchor_closed_with_copy_remaining_cancels_only_its_intent(page):
    manager = comparison(page)
    assert drop(page)
    workspace = page._workspace
    raw, origin = workspace.active_key(), workspace._active_group
    token = manager.catalog_intents['L02']['token']
    copied = workspace.split_source(raw, 'right', origin, copy=True)
    assert workspace.add_source('original', origin, activate=False)
    moved = workspace.split_source(raw, 'bottom', origin)
    assert moved not in (origin, copied)
    assert workspace.close_tab(raw, moved)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert raw in workspace.tab_keys(copied)
    assert not any(key.endswith(':artifact:A') for key in manager.sources)


def test_catalog_new_revision_invalidates_old_artifact_preview(page):
    manager = comparison(page)
    pending = []
    page.comparison_artifact_preview_requested.connect(lambda *args: pending.append(args))
    assert drop(page)
    first = artifact('A')
    first.sha256 = 'revision-1'
    deliver_catalog(page, 'L02', [first])
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    page._workspace.open_source(key)
    old_preview = pending[-1]
    manager.deliver_artifact(*old_preview, bundle(2), '')
    assert drop(page)
    updated = artifact('A')
    updated.sha256 = 'revision-2'
    deliver_catalog(page, 'L02', [updated])
    assert manager.sources[key]['revision'] == 'revision-2'
    page._workspace.open_source(key)
    assert len(pending) >= 2 and pending[-1] != old_preview
    manager.deliver_artifact(*old_preview, bundle(20), '')
    assert manager.sources[key]['bundle'] is None
    manager.deliver_artifact(*pending[-1], bundle(3), '')
    assert np.all(manager.sources[key]['bundle'].matrix == 3)


def test_catalog_unknown_revision_reloads_existing_preview(page):
    manager = comparison(page)
    pending = []
    page.comparison_artifact_preview_requested.connect(lambda *args: pending.append(args))
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    page._workspace.open_source(key)
    first = pending[-1]
    manager.deliver_artifact(*first, bundle(2), '')
    assert drop(page)
    deliver_catalog(page, 'L02', [artifact('A')])
    assert manager.sources[key]['bundle'] is None
    page._workspace.open_source(key)
    assert pending[-1] != first


def test_catalog_failure_retry_rejects_stale_error_and_success(page):
    manager = comparison(page)
    calls = []
    page.comparison_artifacts_requested.connect(lambda *args: calls.append(args))
    assert drop(page)
    old = calls[-1]
    manager.set_artifacts(*old, [], '读取失败')
    raw = page._workspace.active_key()
    assert '读取失败' in manager.sources[raw]['tooltip']
    menu = page._workspace.create_context_menu(key=raw)
    retry = next(action for action in menu.actions() if action.data() == 'retry-catalog')
    retry.trigger()
    new = calls[-1]
    assert new != old
    manager.set_artifacts(*old, [artifact('STALE')], '')
    manager.set_artifacts(*old, [], '旧错误')
    assert 'L02' not in manager.catalog_errors
    assert not any(key.endswith(':artifact:STALE') for key in manager.sources)
    manager.set_artifacts(*new, [artifact('A')], '')
    assert any(key.endswith(':artifact:A') for key in manager.sources)


@pytest.mark.parametrize('kind', ['project', 'lines', 'artifacts'])
def test_catalog_invalidated_when_resource_deleted_before_listing(page, kind):
    manager = comparison(page)
    assert drop(page)
    token = manager.catalog_intents['L02']['token']
    plan = SimpleNamespace(project_id='P', kind=kind, line_id='L02',
                           targets=('L02',) if kind == 'lines' else ('A',))
    manager.invalidate_deleted(plan)
    manager.set_artifacts('P', 'L02', token, [artifact('A')], '')
    assert not any(key.endswith(':artifact:A') for key in manager.sources)


def test_catalog_reimport_and_reopen_same_project_reject_old_tokens(page):
    manager = comparison(page)
    assert drop(page)
    old = manager.catalog_intents['L02']['token']
    manager.invalidate_line('L02')
    assert drop(page)
    new = manager.catalog_intents['L02']['token']
    manager.set_artifacts('P', 'L02', old, [artifact('STALE')], '')
    assert not any(key.endswith(':artifact:STALE') for key in manager.sources)
    page.set_project_context('Q')
    page.set_project_context('P')
    page.set_line_label('L01')
    page.set_original_bundle(bundle(1))
    assert drop(page)
    manager.set_artifacts('P', 'L02', new, [artifact('STALE')], '')
    assert not any(key.endswith(':artifact:STALE') for key in manager.sources)


def test_line_refresh_restarts_pending_catalog_and_keeps_dismissals(page):
    manager = comparison(page)
    listings = []
    page.comparison_artifacts_requested.connect(lambda *args: listings.append(args))
    assert drop(page, 'L02')
    deliver_catalog(page, 'L02', [artifact('A')])
    raw, gid = page._workspace.active_key(), page._workspace._active_group
    key = next(key for key in manager.sources if key.endswith(':artifact:A'))
    assert drop(page, 'L02')
    old = listings[-1]
    assert page._workspace.close_tab(key, gid)
    page.refresh_line_previews('L02')
    new = listings[-1]
    assert new != old and new[:2] == old[:2]
    manager.set_artifacts(*old, [artifact('STALE')], '')
    assert not any(key.endswith(':artifact:STALE') for key in manager.sources)
    manager.set_artifacts(*new, [artifact('A'), artifact('B')], '')
    assert key not in page._workspace.tab_keys(gid)
    assert any(key.endswith(':artifact:B') for key in page._workspace.tab_keys(gid))
    assert page._workspace.active_key() == raw
