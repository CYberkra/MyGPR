"""Qt behavior contracts for the explicitly arranged B-scan workspace."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('PyQt6')

from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QSplitter, QTabBar, QVBoxLayout, QWidget

from ui.widgets.bscan_workspace import BScanWorkspace


def bundle(value=1, acquisition_markers=()):
    return SimpleNamespace(matrix=np.full((8, 6), value, np.float32),
                           vmin=0.0, vmax=float(value), title=str(value),
                           x_label='道数', y_label='采样点',
                           acquisition_markers=acquisition_markers)


def sources(*keys):
    return [dict(key=key, title=key, bundle=bundle(index + 1),
                 artifact_id='' if key == 'raw' else key)
            for index, key in enumerate(keys)]


@pytest.fixture
def workspace(qapp):
    widget = BScanWorkspace()
    widget.resize(900, 520)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def test_fullscreen_moves_out_of_plot_when_header_fits(workspace, monkeypatch):
    monkeypatch.setattr('ui.widgets.bscan_fullscreen.animations_enabled', lambda: False)
    workspace.set_sources(sources('raw'))
    workspace.open_source('raw')
    group = workspace.group_widget()
    assert group.fullscreen.isVisible() and group.view._fullscreen_btn.isHidden()
    QTest.mouseClick(group.fullscreen, Qt.MouseButton.LeftButton)
    try:
        assert group.view.is_fullscreen()
    finally:
        group.view.exit_fullscreen()
    workspace.resize(300, 300)
    assert group.width() == 300
    assert group.fullscreen.isHidden() and group.view._fullscreen_btn.isVisible()
    workspace.resize(600, 300)
    assert group.width() == 600
    assert group.fullscreen.isVisible() and group.view._fullscreen_btn.isHidden()


def action(menu, command):
    return next(a for a in menu.actions() if a.data() == command)


def test_tab_instances_survive_moves_and_close_independently(workspace):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    first = workspace.group_ids()[0]
    original = workspace.tab_instance('raw', first)
    second = workspace.split_source('raw', 'right', first, copy=True)
    duplicate = workspace.tab_instance('raw', second)
    assert original and duplicate and original != duplicate
    workspace.open_source('A', first)
    third = workspace.split_source('A', 'bottom', first)
    assert workspace.move_source('raw', third, first)
    assert workspace.locate_tab_instance(original) == ('raw', third)
    closed = []
    workspace.tab_instance_closed.connect(lambda *args: closed.append(args))
    assert workspace.close_tab('raw', third)
    assert closed == [(original, 'raw', third)]
    assert workspace.locate_tab_instance(duplicate) == ('raw', second)


def test_background_add_keeps_active_group_and_its_tab(workspace):
    workspace.set_sources(sources('raw', 'A', 'B'))
    workspace.open_source('raw')
    first = workspace.group_ids()[0]
    workspace.open_source('A')
    second = workspace.split_source('A', 'right')
    assert workspace.add_source('B', first, activate=False)
    assert workspace.active_key() == 'A'
    assert workspace.group_widget(first).current_key() == 'raw'
    assert workspace.group_widget(second).current_key() == 'A'
    assert 'B' in workspace.tab_keys(first)


def test_retry_button_is_visible_after_root_and_nested_splits(workspace, qapp):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    root_split = workspace.split_source('A', 'right', first)
    nested_split = workspace.split_source('B', 'bottom', first)
    requested = []
    workspace.preview_retry_requested.connect(requested.append)
    for group_id, key in ((root_split, 'A'), (nested_split, 'B')):
        group = workspace.group_widget(group_id)
        group.status.set_state('error', False)
        qapp.processEvents()
        assert group.parentWidget().isVisible()
        assert group.isVisible() and group.view.isVisible() and group.status.retry.isVisible()
        QTest.mouseClick(group.status.retry, Qt.MouseButton.LeftButton)
        assert requested[-1] == key


def test_keyboard_cycle_notifies_user_selection(workspace):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    workspace.open_source('A')
    selected = []
    workspace.source_activated_by_user.connect(selected.append)
    workspace.tab_bar().setFocus()
    QTest.keyClick(workspace.tab_bar(), Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
    assert workspace.active_key() == 'raw'
    assert selected == ['raw']


def test_arrow_key_notifies_user_selection_without_programmatic_activation(workspace):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    workspace.open_source('A')
    selected = []
    workspace.source_activated_by_user.connect(selected.append)
    workspace.tab_bar().setCurrentIndex(0)
    assert selected == []
    QTest.keyClick(workspace.tab_bar(), Qt.Key.Key_Right)
    assert workspace.active_key() == 'A'
    assert selected == ['A']


def test_tab_click_preserves_previous_view_state_and_settles_fullscreen(workspace, qapp, monkeypatch):
    monkeypatch.setattr('ui.widgets.bscan_fullscreen.animations_enabled', lambda: False)
    workspace.set_sources(sources('A', 'B'))
    workspace.open_source('A')
    workspace.open_source('B')
    workspace.open_source('A')
    view = workspace.primary_view()
    view.enter_fullscreen()
    assert view.is_fullscreen()
    qapp.processEvents()
    view._plot.vb.setRange(xRange=(2, 4), yRange=(1, 6), padding=0)
    bar = workspace.tab_bar()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(workspace.tab_keys().index('B')).center())
    assert not view.is_fullscreen()
    assert workspace.active_key() == 'B'
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(workspace.tab_keys().index('A')).center())
    qapp.processEvents()
    assert workspace.active_key() == 'A'
    np.testing.assert_allclose(view._plot.vb.viewRange(), [[2.0, 4.0], [1.0, 6.0]])


def test_close_button_preserves_native_close_signal_and_source_after_reorder(workspace):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    tabs = workspace.tab_bar()
    button = tabs.tabButton(0, QTabBar.ButtonPosition.RightSide)
    tabs.moveTab(0, 2)
    requested = []
    tabs.tabCloseRequested.connect(requested.append)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert requested == [2]
    assert workspace.tab_keys() == ['A', 'B']


def test_catalog_does_not_open_tabs_and_many_tabs_stay_in_one_group(workspace):
    workspace.set_sources(sources('raw', 'A', 'B', 'C', 'D', 'E'))
    assert workspace.tab_keys() == []
    assert workspace.active_key() == ''
    assert len(workspace.views()) == 1
    for key in ('raw', 'A', 'B', 'C', 'D', 'E'):
        workspace.open_source(key)
    assert workspace.tab_keys() == ['raw', 'A', 'B', 'C', 'D', 'E']
    assert len(workspace.views()) == 1
    assert len(workspace.all_views()) == 1
    assert not workspace.is_pinned('raw')


def test_moving_into_another_group_preserves_its_current_display_state(workspace):
    workspace.set_sources(sources('A', 'B'))
    workspace.open_source('A')
    origin = workspace.group_ids()[0]
    workspace.open_source('B')
    target = workspace.split_source('B', 'right')
    workspace.group_widget(target).view.set_colormap('gray')
    workspace.move_source('A', target, origin)
    workspace.open_source('B', target)
    assert workspace.primary_view()._cmap_name == 'gray'


def test_raw_and_all_other_tabs_close_without_reopening_on_catalog_refill(workspace):
    catalog = sources('raw', 'A')
    workspace.set_sources(catalog)
    closed = []
    workspace.source_closed.connect(closed.append)
    workspace.open_source('raw')
    workspace.open_source('A')
    workspace.close_source('raw')
    workspace.close_source('A')
    workspace.set_sources(catalog)
    assert closed == ['raw', 'A']
    assert workspace.active_key() == ''
    assert workspace.tab_keys() == []
    assert len(workspace.views()) == 1
    assert workspace.primary_view()._matrix is None


def test_async_refill_renders_only_visible_groups_without_stealing_focus(workspace):
    catalog = sources('raw', 'A', 'B')
    catalog[1]['bundle'] = None
    catalog[2]['bundle'] = None
    workspace.set_sources(catalog)
    requested, activated = [], []
    workspace.preview_requested.connect(requested.append)
    workspace.active_changed.connect(activated.append)
    workspace.open_source('A')
    workspace.open_source('raw')
    assert requested == ['A']
    replacement = bundle(7)
    catalog[1]['bundle'] = replacement
    workspace.set_sources(catalog)
    assert workspace.active_key() == 'raw'
    assert activated == ['A', 'raw']
    assert requested == ['A']
    workspace.open_source('A')
    assert workspace.primary_view()._matrix is replacement.matrix
    assert 'B' not in workspace.tab_keys()


def test_split_move_reorder_and_empty_group_collapse_share_matrix(workspace):
    catalog = sources('raw', 'A', 'B')
    workspace.set_sources(catalog)
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    second = workspace.split_source('B', 'right')
    assert workspace.group_ids() == [first, second]
    assert len(workspace.views()) == 2
    assert workspace.findChild(QSplitter) is not None
    assert workspace.tab_keys(first) == ['raw', 'A']
    workspace.move_source('raw', second, first, index=0)
    assert workspace.tab_keys(second) == ['raw', 'B']
    workspace.move_source('B', second, second, index=0)
    assert workspace.tab_keys(second) == ['B', 'raw']
    workspace.close_source('A')
    assert workspace.group_ids() == [second]
    assert len(workspace.views()) == 1
    workspace.open_source('B')
    assert workspace.primary_view()._matrix is catalog[2]['bundle'].matrix


def test_duplicate_views_have_independent_preferences_and_final_close_signal(workspace):
    workspace.set_sources(sources('A'))
    workspace.open_source('A')
    original = workspace.group_ids()[0]
    second = workspace.split_source('A', 'bottom', copy=True)
    first_view, second_view = workspace.views()
    first_view.set_display_levels(4, 92)
    second_view.set_display_levels(11, 81)
    assert first_view._matrix is second_view._matrix
    assert first_view.display_levels() != second_view.display_levels()
    closed = []
    workspace.source_closed.connect(closed.append)
    workspace.close_tab('A', second)
    assert closed == []
    assert workspace.group_ids() == [original]
    workspace.close_tab('A', original)
    assert closed == ['A']


def test_pin_close_ranges_and_reopen_use_stable_keys(workspace):
    workspace.set_sources(sources('raw', 'A', 'B', 'C'))
    for key in ('raw', 'A', 'B', 'C'):
        workspace.open_source(key)
    workspace.set_pinned('raw', True)
    workspace.set_pinned('B', True)
    assert not workspace.close_tab('raw')
    workspace.close_tabs('right', 'A')
    assert workspace.tab_keys() == ['raw', 'A', 'B']
    assert workspace.reopen_closed() == 'C'
    assert workspace.active_key() == 'C'
    workspace.close_tabs('others', 'A')
    assert workspace.tab_keys() == ['raw', 'A', 'B']
    workspace.close_tabs('unpinned')
    assert workspace.tab_keys() == ['raw', 'B']
    workspace.set_pinned('raw', False)
    assert workspace.close_tab('raw')
    workspace.close_source('B')  # Authoritative source removal also closes pinned views.
    assert workspace.tab_keys() == []


def test_layout_roundtrip_retains_nested_split_sizes_tabs_pins_and_view_state(workspace, qapp):
    catalog = sources('raw', 'A', 'B', 'C')
    workspace.set_sources(catalog)
    for key in ('raw', 'A', 'B', 'C'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    second = workspace.split_source('C', 'right')
    third = workspace.split_source('B', 'bottom', group_id=first)
    workspace.set_pinned('raw', True, first)
    workspace.open_source('A', first)
    workspace.views()[0].set_display_levels(7, 93)
    for splitter in workspace.findChildren(QSplitter):
        splitter.setSizes([200, 450])
    qapp.processEvents()
    state = json.loads(json.dumps(workspace.save_layout()))
    created = []
    workspace.view_created.connect(created.append)
    assert workspace.restore_layout(state)
    assert len(created) == 3
    assert workspace.group_ids() == [first, third, second]
    assert workspace.tab_keys(first) == ['raw', 'A']
    assert workspace.is_pinned('raw', first)
    assert workspace.active_key() == 'A'
    assert workspace.views()[0].display_levels() == (7.0, 93.0)
    assert workspace.save_layout()['root'] == state['root']


def test_public_display_state_roundtrip_preserves_json_contract(workspace):
    workspace.set_sources(sources('A'))
    workspace.open_source('A')
    view = workspace.primary_view()
    view.set_colormap('gray')
    view.set_display_levels(7, 91)
    view.set_contrast(1.4)
    view.set_gain('tvg', db=18, power=1.6)
    view._plot.vb.setRange(xRange=(2, 4), yRange=(1, 6), padding=0)
    state = json.loads(json.dumps(view.export_display_state()))
    assert 'matrix' not in state and 'bundle' not in state
    view.set_colormap('seismic')
    view.set_display_levels(2, 98)
    view.set_contrast(1.0)
    view.set_gain('off')
    view.restore_display_state(state)
    view.restore_display_state(state, viewport=True)
    assert view._cmap_name == 'gray'
    assert view.display_levels() == (7.0, 91.0)
    assert view._contrast == 1.4
    assert view.gain_mode() == 'tvg'
    assert view._gain_db == 18.0
    assert view._gain_power == 1.6
    assert view._plot.vb.viewRange() == [[2.0, 4.0], [1.0, 6.0]]


def test_restore_skips_removed_sources_and_does_not_fill_empty_layout(workspace):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('A')
    state = workspace.save_layout()
    workspace.set_sources(sources('raw'))
    assert workspace.restore_layout(state)
    assert workspace.tab_keys() == []
    assert workspace.active_key() == ''
    assert len(workspace.views()) == 1
    assert not workspace.restore_layout({'version': 999})


def test_tab_context_menu_never_activates_target_and_delegates_business_actions(workspace, qapp):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    workspace.open_source('A')
    from ui.widgets.object_context_menu import object_action

    requests = []

    def add_source_actions(menu, key, group_id, guard):
        object_action(menu, 'source-info', '参数与来源…', lambda: guard(lambda: requests.append((group_id, key))))

    workspace.source_menu_actions = add_source_actions
    menu = workspace.create_context_menu(key='raw')
    assert workspace.active_key() == 'A'
    action(menu, 'source-info').trigger()
    assert requests == [(workspace.group_ids()[0], 'raw')]
    assert workspace.active_key() == 'A'
    assert not any(a.data() in ('link-views', 'reset-layout') for a in menu.actions())
    action(menu, 'pin').trigger()
    pinned_menu = workspace.create_context_menu(key='raw')
    assert not action(pinned_menu, 'close').isEnabled()
    menu.close()
    menu.deleteLater()
    pinned_menu.deleteLater()
    qapp.processEvents()


def test_shortcuts_are_scoped_to_workspace_and_reopen_closed(workspace, qapp):
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.addWidget(workspace)
    editor = QLineEdit()
    layout.addWidget(editor)
    host.show()
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    workspace.open_source('A')
    editor.setFocus()
    qapp.processEvents()
    QTest.keyClick(editor, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
    assert workspace.active_key() == 'A'
    bar = workspace.tab_bar()
    bar.setFocus()
    qapp.processEvents()
    QTest.keyClick(bar, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)
    assert workspace.tab_keys() == ['raw']
    QTest.keyClick(bar, Qt.Key.Key_T,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    assert workspace.active_key() == 'A'
    workspace.setParent(None)
    host.close()


def deliver_drag(workspace, widget, key, origin, point, *, drop=True):
    mime = workspace.drag_mime_data(key, origin)
    enter = QDragEnterEvent(point, Qt.DropAction.MoveAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, enter)
    move = QDragMoveEvent(point, Qt.DropAction.MoveAction, mime,
                         Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, move)
    assert enter.isAccepted() and move.isAccepted()
    if drop:
        event = QDropEvent(QPointF(point), Qt.DropAction.MoveAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(widget, event)
        assert event.isAccepted()


def test_qt_drop_reorders_tabs_splits_at_edge_and_escape_cancels_hint(workspace, qapp):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    bar = workspace.tab_bar(first)
    deliver_drag(workspace, bar, 'B', first, QPoint(2, bar.height() // 2))
    assert workspace.tab_keys() == ['B', 'raw', 'A']
    group = workspace.group_widget(first)
    edge = QPoint(group.width() - 3, group.height() // 2)
    deliver_drag(workspace, group, 'A', first, edge, drop=False)
    assert workspace.drop_hint_visible()
    QApplication.sendEvent(bar, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                                         Qt.KeyboardModifier.NoModifier))
    for candidate in workspace._groups.values():
        candidate.hint_animation.setCurrentTime(100)
    qapp.processEvents()
    assert not workspace.drop_hint_visible()
    assert len(workspace.views()) == 1
    deliver_drag(workspace, group, 'A', first, edge)
    qapp.processEvents()
    assert len(workspace.views()) == 2
    assert workspace.tab_keys(workspace.group_ids()[1]) == ['A']
    for candidate in workspace._groups.values():
        candidate.hint_animation.setCurrentTime(100)
    qapp.processEvents()
    assert not workspace.drop_hint_visible()


def test_reset_layout_preserves_open_resources_pins_and_closed_history(workspace):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    workspace.set_pinned('raw', True)
    workspace.split_source('B', 'right')
    workspace.close_source('A')
    workspace.reset_layout()
    assert len(workspace.views()) == 1
    assert workspace.tab_keys() == ['raw', 'B']
    assert workspace.is_pinned('raw')
    assert workspace.active_key() == 'B'
    assert workspace.reopen_closed() == 'A'


def test_clicking_inactive_group_selects_only_clicked_tab_and_more_never_activates(workspace, qapp):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    second = workspace.split_source('B', 'right')
    assert workspace.active_key() == 'B'
    activated = []
    workspace.active_changed.connect(activated.append)
    first_group = workspace.group_widget(first)
    QTest.mouseClick(first_group.more, Qt.MouseButton.LeftButton)
    assert workspace.active_key() == 'B'
    assert activated == []
    workspace._close_menu()
    qapp.processEvents()
    bar = workspace.tab_bar(first)
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(workspace.tab_keys(first).index('raw')).center())
    assert workspace.active_key() == 'raw'
    assert activated == ['raw']
    assert workspace.tab_keys(second) == ['B']


def test_split_group_display_and_fit_buttons_target_only_their_own_view(workspace, monkeypatch):
    workspace.set_sources(sources('A', 'B'))
    workspace.open_source('A')
    workspace.open_source('B')
    first = workspace.group_ids()[0]
    second = workspace.split_source('B', 'right')
    first_group, second_group = workspace.group_widget(first), workspace.group_widget(second)
    fits = {first: [], second: []}
    monkeypatch.setattr(first_group.view, 'fit_all', lambda: fits[first].append(1))
    monkeypatch.setattr(second_group.view, 'fit_all', lambda: fits[second].append(1))
    second_group.fit_view.click()
    assert fits[second] == [1]
    assert fits[first] == []
    opened = []
    monkeypatch.setattr(first_group.view, 'show_display_menu', lambda _pos: opened.append(first))
    monkeypatch.setattr(second_group.view, 'show_display_menu', lambda _pos: opened.append(second))
    second_group.display_settings.click()
    assert opened == [second]


def test_acquisition_marker_menu_layout_and_toggle(workspace, qapp, monkeypatch):
    group = workspace.group_widget(workspace.group_ids()[0])
    header = group.display_settings.parentWidget().layout().itemAt(0).layout()
    assert header.indexOf(group.marker_menu) == header.indexOf(group.display_settings) - 1
    qapp.processEvents()
    assert group.marker_menu.geometry().center().y() == group.display_settings.geometry().center().y()
    marked_bundle = bundle(acquisition_markers=({'trace_no': 2, 'marker_type': 'general'},))
    workspace.set_sources([dict(key='A', title='A', bundle=marked_bundle)])
    workspace.open_source('A')
    assert group.view.acquisition_markers_shown()

    captured = []
    from ui.widgets import marker_workspace_tools
    monkeypatch.setattr(marker_workspace_tools, 'show_menu',
                        lambda menu, position: captured.append(menu))
    group.marker_menu.click()
    visibility = next(a for a in captured[-1].actions() if a.text() == '显示图上标记')
    assert visibility.isChecked()
    visibility.trigger()
    assert not group.view.acquisition_markers_shown()
    group.marker_menu.click()
    visibility = next(a for a in captured[-1].actions() if a.text() == '显示图上标记')
    assert not visibility.isChecked()
    visibility.trigger()
    assert group.view.acquisition_markers_shown()


def test_compact_group_keeps_display_and_fit_commands_reachable(workspace):
    from ui.widgets.context_menus import make_menu

    workspace.set_sources(sources('A'))
    workspace.open_source('A')
    group = workspace.group_widget()
    workspace.resize(250, 300)
    assert group.width() == 250
    assert group.fit_view.isHidden() and group.display_settings.isHidden()
    menu = workspace._populate_group_menu(make_menu(workspace), group)
    assert {'fit-all', 'view-display'} <= {action.data() for action in menu.actions()}
    menu.deleteLater()


def test_split_groups_toggle_acquisition_markers_independently(workspace, monkeypatch):
    marked_bundle = bundle(acquisition_markers=({'trace_no': 2, 'marker_type': 'general'},))
    workspace.set_sources([dict(key='A', title='A', bundle=marked_bundle)])
    workspace.open_source('A')
    workspace.split_source('A', 'right', copy=True)
    first, second = (workspace.group_widget(group_id) for group_id in workspace.group_ids())
    assert first.view.acquisition_markers_shown() and second.view.acquisition_markers_shown()

    captured = []
    from ui.widgets import marker_workspace_tools
    monkeypatch.setattr(marker_workspace_tools, 'show_menu',
                        lambda menu, position: captured.append(menu))

    def toggle(group):
        group.marker_menu.click()
        visibility = next(a for a in captured[-1].actions() if a.text() == '显示图上标记')
        visibility.trigger()

    toggle(first)
    assert not first.view.acquisition_markers_shown()
    assert second.view.acquisition_markers_shown()
    toggle(second)
    assert not first.view.acquisition_markers_shown()
    assert not second.view.acquisition_markers_shown()
    toggle(second)
    assert not first.view.acquisition_markers_shown()
    assert second.view.acquisition_markers_shown()


def test_merge_duplicate_source_preserves_pin_from_either_view(workspace):
    workspace.set_sources(sources('A'))
    workspace.open_source('A')
    second = workspace.split_source('A', 'right', copy=True)
    workspace.set_pinned('A', True, second)
    workspace.reset_layout()
    assert workspace.is_pinned('A')
    assert workspace.tab_keys() == ['A']


def test_error_state_and_catalog_removal_clear_missing_views_without_reopen(workspace):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    second = workspace.split_source('A', 'right')
    assert second == ''  # A has never been opened.
    workspace.open_source('A')
    workspace.split_source('A', 'right')
    workspace.set_sources([dict(key='A', title='A', bundle=None, error='文件不可读取')])
    assert workspace.tab_keys() == ['A']
    assert len(workspace.views()) == 1
    assert workspace.primary_view()._matrix is None
    assert workspace.primary_view()._empty_overlay._title_label.text() == '预览加载失败'
    workspace.close_source('A')
    workspace.set_sources(sources('raw', 'A'))
    assert workspace.active_key() == ''
    assert workspace.tab_keys() == []


def test_fluent_menu_keyboard_opens_submenu_and_executes_split(workspace, qapp):
    workspace.set_sources(sources('raw', 'A'))
    workspace.open_source('raw')
    workspace.open_source('A')
    workspace.show_context_menu(key='raw')
    menu = workspace._menu
    qapp.processEvents()
    QTest.keyClick(menu.view, Qt.Key.Key_Home)
    QTest.keyClick(menu.view, Qt.Key.Key_Down)  # pin
    QTest.keyClick(menu.view, Qt.Key.Key_Down)  # arrange submenu
    QTest.keyClick(menu.view, Qt.Key.Key_Right)
    submenu = next(m for m in menu._subMenus if m.title() == '分组布局')
    assert submenu.isVisible()
    QTest.keyClick(submenu.view, Qt.Key.Key_Down)  # split right
    QTest.keyClick(submenu.view, Qt.Key.Key_Return)
    assert len(workspace.views()) == 2
    assert workspace.active_key() == 'raw'


def test_real_splitter_handle_drag_resizes_groups_and_cross_group_drop_moves_tab(workspace, qapp):
    workspace.set_sources(sources('raw', 'A', 'B'))
    for key in ('raw', 'A', 'B'):
        workspace.open_source(key)
    first = workspace.group_ids()[0]
    second = workspace.split_source('B', 'right')
    qapp.processEvents()
    splitter = workspace.findChild(QSplitter)
    before = splitter.sizes()
    handle = splitter.handle(1)
    start = handle.rect().center()
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(handle, start + QPoint(80, 0))
    QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=start + QPoint(80, 0))
    qapp.processEvents()
    assert splitter.sizes()[0] > before[0]
    destination = workspace.group_widget(second)
    deliver_drag(workspace, destination, 'A', first, destination.rect().center())
    assert workspace.tab_keys(first) == ['raw']
    assert workspace.tab_keys(second) == ['B', 'A']
    assert workspace.active_key() == 'A'


def test_showing_workspace_keeps_saved_active_group(qapp):
    widget = BScanWorkspace()
    widget.set_sources(sources('raw', 'A'))
    widget.open_source('raw')
    widget.open_source('A')
    widget.split_source('A', 'right')
    assert widget.active_key() == 'A'
    widget.show()
    qapp.processEvents()
    assert widget.active_key() == 'A'
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
