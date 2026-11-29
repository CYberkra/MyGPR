"""Explicit B-scan tabs and splitter groups; source catalog never opens views.

Each group owns one reusable BScanView. Tabs and duplicated groups refer to the
same PreviewBundle; layout/closed-tab history contains only IDs and view state.
The host contributes source commands to the tab menu.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from uuid import uuid4

from PyQt6.QtCore import (
    QEasingCurve, QEvent, QMimeData, QPoint, QPropertyAnimation, QRect, QRectF, Qt, pyqtSignal,
)
from PyQt6.QtGui import QDrag, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QSplitter, QTabBar, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    FluentIcon as FIF, RoundMenu, Theme, ToolButton,
    TransparentPushButton, TransparentToolButton, isDarkTheme,
)

from ui import constants, motion
from ui.design_tokens import color, rgba
from ui.widgets.bscan_view import BScanView
from ui.widgets.bscan_preview_status import _PreviewStatus
from ui.widgets.context_menus import make_menu, show_menu
from ui.widgets.object_context_menu import object_action
from ui.widgets.bscan_link import compatible
from ui.widgets.bscan_workspace_link import BScanWorkspaceLink
from ui.widgets.bscan_source_tabs import _SourceTabBar


_MIME = 'application/x-mygpr-bscan-tab'
_EDGES = ('left', 'right', 'top', 'bottom')
_EDGE_NAMES = {'left': '左侧', 'right': '右侧', 'top': '上方', 'bottom': '下方'}


def _view_state(view: BScanView) -> dict:
    return view.export_display_state()


def _apply_view_state(view: BScanView, state: dict, *, viewport=False) -> None:
    view.restore_display_state(state, viewport=viewport)


class _ViewGroup(QWidget):
    def __init__(self, workspace, group_id):
        super().__init__(workspace)
        self.workspace, self.group_id = workspace, group_id
        self.setObjectName('bscanWorkspaceGroup')
        self.setMinimumSize(140, 150)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.pinned: set[str] = set()
        self.states: dict[str, dict] = {}
        self.instances: dict[str, str] = {}
        self.rendered_key = ''
        self.rendered_bundle = None
        self.tabs = _SourceTabBar(self)
        self.more = ToolButton(FIF.MORE, self)
        self.more.setFixedSize(28, 28)
        self.more.setToolTip('视图组操作')
        self.more.setAccessibleName('视图组操作')
        self.display_settings = TransparentToolButton(FIF.SETTING, self)
        self.display_settings.setFixedSize(*constants.TOOL_BTN_SIZE)
        self.display_settings.setToolTip('当前视图显示设置')
        self.display_settings.setAccessibleName('当前视图显示设置')
        self.fit_view = TransparentToolButton(FIF.FIT_PAGE, self)
        self.fit_view.setFixedSize(*constants.TOOL_BTN_SIZE)
        self.fit_view.setToolTip('适应全图')
        self.fit_view.setAccessibleName('适应全图')
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        header.setSpacing(2)
        header.addWidget(self.tabs, 1)
        self.marker_menu = TransparentPushButton('标记 ▾', self)
        self.marker_menu.setFixedHeight(constants.TOOL_BTN_SIZE[1])
        self.marker_menu.clicked.connect(lambda: workspace.marker_tools.menu(self.view, self.marker_menu.mapToGlobal(QPoint(0, self.marker_menu.height()))))
        header.addWidget(self.marker_menu)
        header.addWidget(self.display_settings)
        header.addWidget(self.fit_view)
        header.addWidget(self.more)
        self.view = BScanView(self)
        self.view.set_title_visible(False)
        self.display_settings.clicked.connect(lambda: self.view.show_display_menu(
            self.display_settings.mapToGlobal(self.display_settings.rect().bottomLeft())))
        self.fit_view.clicked.connect(lambda: self.view.fit_all())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.view, 1)
        self.status = _PreviewStatus(self)
        self.hint = QLabel(self)
        self.hint.setObjectName('bscanDropHint')
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hint_effect = QGraphicsOpacityEffect(self.hint)
        self.hint_effect.setOpacity(0.0)
        self.hint.setGraphicsEffect(self.hint_effect)
        self.hint_animation = QPropertyAnimation(self.hint_effect, b'opacity', self)
        self.hint_animation.setDuration(100)
        self.hint_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.hint_animation.finished.connect(self._finish_hint_fade)
        self.set_hint_visible(False)
        self.setFocusProxy(self.tabs)
        self.tabs.currentChanged.connect(lambda _index: workspace._current_changed(self))
        self.tabs.tabBarClicked.connect(lambda index: workspace._tab_clicked(self, index))
        self.tabs.tabMoved.connect(workspace._tab_moved)
        self.tabs.tabCloseRequested.connect(
            lambda index: workspace._user_close_tab(self.tabs.tabData(index), self.group_id))
        self.more.clicked.connect(lambda: workspace.show_group_menu(
            self, self.more.mapToGlobal(self.more.rect().bottomLeft())))
        for child in [self, *self.findChildren(QWidget)]:
            child.setAcceptDrops(True)
            child.installEventFilter(workspace)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().width() < 280
        self.display_settings.setVisible(not compact)
        self.fit_view.setVisible(not compact)

    def set_hint_visible(self, visible):
        self.hint_animation.stop()
        target = 1.0 if visible else 0.0
        if not motion.animations_enabled():
            self.hint_effect.setOpacity(target)
            self.hint.setVisible(visible)
            return
        if visible:
            self.hint.show()
            self.hint.raise_()
        self.hint_animation.setStartValue(self.hint_effect.opacity())
        self.hint_animation.setEndValue(target)
        self.hint_animation.start()

    def _finish_hint_fade(self):
        if self.hint_effect.opacity() <= 0.0:
            self.hint.hide()

    def keys(self):
        return [str(self.tabs.tabData(i)) for i in range(self.tabs.count())]

    def index_of(self, key):
        keys = self.keys()
        return keys.index(key) if key in keys else -1

    def current_key(self):
        return str(self.tabs.tabData(self.tabs.currentIndex()) or '')

    def capture(self):
        if self.rendered_key:
            self.states[self.rendered_key] = _view_state(self.view)


class BScanWorkspace(BScanWorkspaceLink, QWidget):
    active_changed = pyqtSignal(str)
    source_activated_by_user = pyqtSignal(str)
    source_closed = pyqtSignal(str)
    user_layout_interaction = pyqtSignal()
    tab_instance_closed = pyqtSignal(str, str, str)
    tab_instance_merged = pyqtSignal(str, str)
    tab_instance_moved = pyqtSignal(str, str, str, str)
    preview_requested = pyqtSignal(str)
    preview_retry_requested = pyqtSignal(str)
    view_created = pyqtSignal(object)
    layout_changed = pyqtSignal()
    selection_step_requested = pyqtSignal(str, str, str)
    _theme_refresh_children = True

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('bscanWorkspace')
        self._token = uuid4().hex
        self._sources: dict[str, dict] = {}
        self._groups: dict[str, _ViewGroup] = {}
        self._counter = 0
        self._mutating = 0
        self._pending: set[str] = set()
        self._closed: list[dict] = []
        self._active_group = ''
        self._last_active = ('', '')
        self._dark = isDarkTheme()
        self._menu = None
        self._link_enabled = False
        self._link_busy = False
        self._linked_cursor_source = ''
        self._linked_cursor_targets: set[str] = set()
        self._link_compatibility_cache: dict[tuple[str, str], bool] = {}
        self.selection_step_allowed = None
        self.source_menu_actions = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        from ui.widgets.marker_workspace_tools import MarkerWorkspaceTools
        self.marker_tools = MarkerWorkspaceTools(self, self.views, lambda: self._group().view if self._group() else None,
                                                 allow_processing=True)
        self._root = self._new_group()
        self._layout.addWidget(self._root)
        self._active_group = self._root.group_id
        self.setFocusProxy(self._root.tabs)
        self._shortcuts = []
        for key, slot in (
            ('Ctrl+W', self._close_active), ('Ctrl+Shift+T', self._user_reopen_closed),
            ('Ctrl+Tab', lambda: self._cycle_tab(1)),
            ('Ctrl+Shift+Tab', lambda: self._cycle_tab(-1)),
            ('Ctrl+Alt+Right', lambda: self._user_split_active('right')),
            ('Ctrl+Alt+Down', lambda: self._user_split_active('bottom')),
            ('Escape', self.cancel_drag),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
            self._shortcuts.append(shortcut)
        self._sync()

    @contextmanager
    def _change(self):
        self._mutating += 1
        try:
            yield
        finally:
            self._mutating -= 1
            if not self._mutating:
                self._sync()

    def _new_group(self, group_id=None):
        self._counter += 1
        group_id = group_id or f'group-{self._counter}'
        while group_id in self._groups:
            self._counter += 1
            group_id = f'group-{self._counter}'
        group = _ViewGroup(self, group_id)
        self._groups[group_id] = group
        self.marker_tools.connect_view(group.view)
        group.view._canvas_menu_sections.append(lambda menu, pos: self._add_selection_commands(group, menu, pos))
        group.view._plot.vb.sigRangeChanged.connect(lambda *_args: self._link_range(group))
        group.view._glw.scene().sigMouseMoved.connect(lambda pos: self._link_cursor(group, pos))
        group.view.sig_link_context_changed.connect(self._invalidate_link_context)
        self.view_created.emit(group.view)
        return group

    def _user_layout_action(self, action):
        self.user_layout_interaction.emit()
        return action()

    def _user_close_tab(self, key, group_id):
        group = self._group(group_id)
        if group is not None and key in group.keys() and key not in group.pinned:
            return self._user_layout_action(lambda: self.close_tab(key, group_id))
        return False

    def _user_reopen_closed(self):
        if any(record.get('key') in self._sources for record in self._closed):
            return self._user_layout_action(self.reopen_closed)
        return ''

    def _user_split_active(self, edge):
        group = self._group()
        if group is not None and len(group.keys()) > 1 and group.current_key():
            return self._user_layout_action(lambda: self.split_source(group.current_key(), edge, group.group_id))
        return ''

    def _tab_moved(self, *_args):
        if not self._mutating:
            self.user_layout_interaction.emit()
        self.layout_changed.emit()

    def _splitter_moved(self, *_args):
        if not self._mutating:
            self.user_layout_interaction.emit()
        self.layout_changed.emit()

    def set_sources(self, sources: list[dict]) -> None:
        """Refresh catalog by stable key; never activate or implicitly open tabs."""
        with self._change():
            updated = {str(source['key']): dict(source) for source in sources if source.get('key')}
            for group in self._groups.values():
                before = self._sources.get(group.current_key(), {})
                after = updated.get(group.current_key(), {})
                if any(before.get(field) != after.get(field) for field in ('project_id', 'line_id', 'revision')):
                    self._invalidate_link_context()
                    break
            self._sources = updated
            if self._menu is not None and self._menu.property('source_key') not in self._sources:
                self._close_menu()
            self._pending.intersection_update(self._sources)
            for key, source in self._sources.items():
                if source.get('bundle') is not None or source.get('error'):
                    self._pending.discard(key)
            for group in list(self._groups.values()):
                for key in list(group.keys()):
                    if key not in self._sources:
                        self.close_tab(key, group.group_id, force=True, remember=False)
            self._closed = [record for record in self._closed if record['key'] in self._sources]

    def group_ids(self) -> list[str]:
        def walk(node):
            if isinstance(node, _ViewGroup):
                return [node.group_id]
            return [gid for i in range(node.count()) for gid in walk(node.widget(i))]
        return walk(self._root)

    def _group(self, group_id=None):
        return self._groups.get(group_id or self._active_group)

    @staticmethod
    def _settle_group_fullscreen(group):
        if group is not None and group.view._fullscreen is not None:
            group.view.settle_fullscreen()

    def group_widget(self, group_id=None) -> QWidget:
        return self._group(group_id)

    def tab_bar(self, group_id=None) -> QTabBar:
        return self._group(group_id).tabs

    def tab_keys(self, group_id=None) -> list[str]:
        group = self._group(group_id)
        return group.keys() if group else []

    def active_key(self) -> str:
        group = self._group()
        return group.current_key() if group else ''

    def views(self) -> list[BScanView]:
        return [self._groups[gid].view for gid in self.group_ids() if gid in self._groups]

    def all_views(self) -> list[BScanView]:
        return self.views()

    def primary_view(self) -> BScanView:
        return self._group().view

    def tab_instance(self, key, group_id=None) -> str:
        group = self._group(group_id)
        return group.instances.get(key, '') if group else ''

    def locate_tab_instance(self, instance_id) -> tuple[str, str]:
        for group in self._groups.values():
            for key, value in group.instances.items():
                if value == instance_id:
                    return key, group.group_id
        return '', ''

    def add_source(self, key: str, group_id=None, *, activate=False) -> bool:
        if key not in self._sources:
            return False
        group = self._group(group_id)
        if group is None:
            return False
        if activate and key != group.current_key():
            self._settle_group_fullscreen(group)
        with self._change():
            group.capture()
            index = group.index_of(key)
            if index < 0:
                index = group.tabs.addTab(str(self._sources[key].get('title') or key))
                group.tabs.setTabData(index, key)
                group.instances[key] = uuid4().hex
            if activate:
                group.tabs.setCurrentIndex(index)
                self._active_group = group.group_id
        return True

    def open_source(self, key: str, group_id=None) -> bool:
        return self.add_source(key, group_id, activate=True)

    def _current_changed(self, group):
        if not self._mutating:
            self._settle_group_fullscreen(group)
            group.capture()
            self._active_group = group.group_id
            self._sync()

    def _activate_group(self, group):
        if group.group_id in self._groups and not self._mutating:
            self._active_group = group.group_id
            self._sync()

    def _tab_clicked(self, group, index):
        if index >= 0:
            group.tabs.setCurrentIndex(index)
            self._activate_group(group)
            self.source_activated_by_user.emit(group.current_key())

    def _sync(self):
        if self._active_group not in self._groups:
            self._active_group = self.group_ids()[0]
        for group in self._groups.values():
            for index, key in enumerate(group.keys()):
                source = self._sources.get(key, {})
                title = str(source.get('title') or key)
                group.tabs.setTabText(index, title)
                group.tabs.setTabToolTip(index, str(source.get('tooltip') or f'{title}\n{key}'))
                group.tabs.setTabIcon(index, FIF.PIN.icon() if key in group.pinned else QIcon())
                group.tabs.sync_close_button(index, key, title)
            group.tabs.sync_indicator(animate=False)
            self._render(group)
        self.apply_theme(self._dark, refresh_views=False)
        active = (self._active_group, self.active_key())
        if active != self._last_active:
            self._last_active = active
            self.active_changed.emit(active[1])
        if self.marker_tools.panel:
            self.marker_tools.sync_view(self._group().view)
        self.layout_changed.emit()

    def _render(self, group):
        key = group.current_key()
        source = self._sources.get(key, {})
        bundle = source.get('bundle')
        error = str(source.get('error') or '')
        group.status.set_state(error, bool(key and bundle is None and not error))
        changed = key != group.rendered_key
        if changed or bundle is not group.rendered_bundle or bundle is None:
            if changed or bundle is not group.rendered_bundle:
                self._invalidate_link_context()
            if changed:
                group.view.clear()
                _apply_view_state(group.view, group.states.get(key, {}))
            if bundle is not None:
                group.view.set_bundle(bundle)
                if changed:
                    _apply_view_state(group.view, group.states.get(key, {}), viewport=True)
            else:
                group.view.clear()
                empty = group.view._empty_overlay
                empty._title_label.setText('预览加载失败' if error else '预览尚未加载' if key else '空工作区')
                empty._hint_label.setText(error or ('正在请求此数据的 B-scan 预览' if key else
                                                  '从项目树或历史记录打开数据'))
            group.rendered_key, group.rendered_bundle = key, bundle
        if key and bundle is None and not source.get('error') and key not in self._pending:
            self._pending.add(key)
            self.preview_requested.emit(key)

    def is_pinned(self, key, group_id=None) -> bool:
        group = self._group(group_id)
        return bool(group and key in group.pinned)

    def set_pinned(self, key, pinned=True, group_id=None) -> bool:
        group = self._group(group_id)
        if group is None or key not in group.keys():
            return False
        if pinned:
            group.pinned.add(key)
        else:
            group.pinned.discard(key)
        self._sync()
        return True

    def close_tab(self, key, group_id=None, *, force=False, remember=True) -> bool:
        group = self._group(group_id)
        if group is None or key not in group.keys() or (key in group.pinned and not force):
            return False
        if key == group.current_key():
            self._settle_group_fullscreen(group)
        with self._change():
            group.capture()
            index = group.index_of(key)
            instance_id = group.instances.pop(key, '')
            if remember and key in self._sources:
                self._closed.append({'key': key, 'group_id': group.group_id, 'index': index,
                                     'pinned': key in group.pinned,
                                     'state': deepcopy(group.states.get(key, {}))})
                del self._closed[:-32]
            group.tabs.removeTab(index)
            group.states.pop(key, None)
            group.pinned.discard(key)
            self._remove_empty(group)
            self.tab_instance_closed.emit(instance_id, key, group.group_id)
            if not any(key in other.keys() for other in self._groups.values()):
                self._pending.discard(key)
                self.source_closed.emit(key)
        return True

    def close_source(self, key: str) -> None:
        """Authoritative removal closes every view, including user-pinned tabs."""
        with self._change():
            for gid in list(self.group_ids()):
                self.close_tab(key, gid, force=True)

    def forget_source(self, key: str) -> None:
        """Deleted resources cannot be resurrected through closed-tab history."""
        with self._change():
            for gid in list(self.group_ids()):
                self.close_tab(key, gid, force=True, remember=False)
            self._closed = [entry for entry in self._closed if entry['key'] != key]
            self._sources.pop(key, None)
            self._pending.discard(key)

    def close_tabs(self, scope='unpinned', key=None, group_id=None) -> None:
        group = self._group(group_id)
        if group is None:
            return
        key = key or group.current_key()
        keys = group.keys()
        if scope == 'right':
            keys = keys[keys.index(key) + 1:] if key in keys else []
        elif scope == 'others':
            keys = [candidate for candidate in keys if candidate != key]
        elif scope not in ('all', 'unpinned'):
            raise ValueError('Unknown tab close scope')
        with self._change():
            for candidate in keys:
                self.close_tab(candidate, group.group_id)

    def reopen_closed(self) -> str:
        while self._closed:
            record = self._closed.pop()
            key = record['key']
            if key not in self._sources:
                continue
            group = self._group(record['group_id']) or self._group()
            with self._change():
                group.states[key] = record['state']
                self.open_source(key, group.group_id)
                self.move_source(key, group.group_id, group.group_id, record['index'])
                if record['pinned']:
                    group.pinned.add(key)
            return key
        return ''

    def _split_group(self, target, new, edge):
        orientation = Qt.Orientation.Horizontal if edge in ('left', 'right') else Qt.Orientation.Vertical
        before = edge in ('left', 'top')
        parent = target.parentWidget()
        if isinstance(parent, QSplitter) and parent.orientation() == orientation:
            index = parent.indexOf(target)
            parent.insertWidget(index if before else index + 1, new)
            parent.setSizes([1] * parent.count())
        else:
            splitter = QSplitter(orientation, self)
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(5)
            splitter.splitterMoved.connect(self._splitter_moved)
            if isinstance(parent, QSplitter):
                parent.replaceWidget(parent.indexOf(target), splitter)
            else:
                self._layout.replaceWidget(target, splitter)
                self._root = splitter
            splitter.addWidget(new if before else target)
            splitter.addWidget(target if before else new)
            splitter.setSizes([1, 1])
        new.show()

    def split_source(self, key, edge='right', group_id=None, *, copy=False) -> str:
        """Move a tab to an edge group, or share the bundle with ``copy=True``."""
        if edge not in _EDGES:
            raise ValueError('edge must be left, right, top or bottom')
        origin = self._group(group_id)
        if origin is None or key not in origin.keys():
            return ''
        if len(origin.keys()) == 1 and not copy:
            return origin.group_id  # Moving the only tab cannot leave an empty split.
        self._settle_group_fullscreen(origin)
        with self._change():
            origin.capture()
            instance_id = origin.instances[key]
            new = self._new_group()
            self._split_group(origin, new, edge)
            new.states[key] = deepcopy(origin.states.get(key, {}))
            if key in origin.pinned:
                new.pinned.add(key)
            self.open_source(key, new.group_id)
            if not copy:
                new.instances[key] = instance_id
                self._detach_tab(origin, key)
                self.tab_instance_moved.emit(instance_id, key, origin.group_id, new.group_id)
            self._active_group = new.group_id
        return new.group_id

    def _detach_tab(self, group, key):
        group.tabs.removeTab(group.index_of(key))
        group.states.pop(key, None)
        group.instances.pop(key, None)
        group.pinned.discard(key)
        self._remove_empty(group)

    def move_source(self, key, target_group_id, source_group_id=None, index=None) -> bool:
        origin, target = self._group(source_group_id), self._group(target_group_id)
        if origin is None or target is None or key not in origin.keys():
            return False
        self._settle_group_fullscreen(origin)
        if target is not origin:
            self._settle_group_fullscreen(target)
        with self._change():
            origin.capture()
            old_index = origin.index_of(key)
            if origin is target:
                if index is not None:
                    target.tabs.moveTab(old_index, max(0, min(int(index), target.tabs.count() - 1)))
                target.tabs.setCurrentIndex(target.index_of(key))
            else:
                target.capture()
                instance_id = origin.instances[key]
                duplicate = key in target.keys()
                if key not in target.keys():
                    target.states[key] = deepcopy(origin.states.get(key, {}))
                    position = target.tabs.count() if index is None else max(0, min(int(index), target.tabs.count()))
                    tab_index = target.tabs.insertTab(position, str(self._sources[key].get('title') or key))
                    target.tabs.setTabData(tab_index, key)
                    target.instances[key] = instance_id
                if key in origin.pinned:
                    target.pinned.add(key)
                target.tabs.setCurrentIndex(target.index_of(key))
                self._detach_tab(origin, key)
                self.tab_instance_moved.emit(instance_id, key, origin.group_id, target.group_id)
                if duplicate:
                    self.tab_instance_merged.emit(instance_id, target.instances[key])
                    self.tab_instance_closed.emit(instance_id, key, origin.group_id)
            self._active_group = target.group_id
        return True

    def _remove_empty(self, group):
        if group.tabs.count() or len(self._groups) == 1:
            return
        self._invalidate_link_context()
        self._settle_group_fullscreen(group)
        parent = group.parentWidget()
        group.view.clear()
        self._groups.pop(group.group_id)
        group.setParent(None)
        group.deleteLater()
        while isinstance(parent, QSplitter) and parent.count() == 1:
            survivor = parent.widget(0)
            grandparent = parent.parentWidget()
            survivor.setParent(None)
            if isinstance(grandparent, QSplitter):
                grandparent.replaceWidget(grandparent.indexOf(parent), survivor)
            else:
                self._layout.replaceWidget(parent, survivor)
                self._root = survivor
            parent.setParent(None)
            parent.deleteLater()
            survivor.show()
            parent = grandparent

    def reset_layout(self) -> None:
        """Merge open tabs, preserving pins/history; never open a catalog item."""
        for group in self._groups.values():
            self._settle_group_fullscreen(group)
        active = self.active_key()
        active_state = _view_state(self.primary_view())
        with self._change():
            first = self.group_ids()[0]
            for gid in list(self.group_ids())[1:]:
                for key in list(self.tab_keys(gid)):
                    self.move_source(key, first, gid)
            self._active_group = first
            if active:
                self._groups[first].states[active] = active_state
                self._groups[first].rendered_key = ''
                self.open_source(active, first)

    def save_layout(self) -> dict:
        for group in self._groups.values():
            group.capture()

        def encode(node):
            if isinstance(node, _ViewGroup):
                return {'type': 'group', 'id': node.group_id, 'active': node.current_key(),
                        'tabs': [{'key': key, 'pinned': key in node.pinned,
                                  'state': deepcopy(node.states.get(key, {}))} for key in node.keys()]}
            return {'type': 'split', 'orientation': 'horizontal' if node.orientation() == Qt.Orientation.Horizontal else 'vertical',
                    'sizes': node.sizes(), 'children': [encode(node.widget(i)) for i in range(node.count())]}

        return {'version': 1, 'active_group': self._active_group, 'root': encode(self._root),
                'closed': deepcopy(self._closed)}

    def restore_layout(self, state: dict) -> bool:
        """Restore explicitly saved IDs. Missing resources stay closed."""
        seen = set()

        def validate(node, depth=0):
            if not isinstance(node, dict) or depth > 12:
                return False
            if node.get('type') == 'group':
                gid = node.get('id')
                if not isinstance(gid, str) or gid in seen or not isinstance(node.get('tabs'), list):
                    return False
                seen.add(gid)
                return len(seen) <= 64 and all(isinstance(t, dict) and isinstance(t.get('key'), str)
                                               and isinstance(t.get('state', {}), dict) for t in node['tabs'])
            children, sizes = node.get('children'), node.get('sizes')
            return (node.get('type') == 'split' and node.get('orientation') in ('horizontal', 'vertical')
                    and isinstance(children, list) and 2 <= len(children) <= 64
                    and isinstance(sizes, list) and len(sizes) == len(children)
                    and all(isinstance(v, int) and v >= 0 for v in sizes)
                    and all(validate(child, depth + 1) for child in children))

        if not isinstance(state, dict) or state.get('version') != 1 or not validate(state.get('root')):
            return False
        self._invalidate_link_context()
        for group in self._groups.values():
            self._settle_group_fullscreen(group)
        self._close_menu()
        with self._change():
            old_root = self._root
            self._layout.removeWidget(old_root)
            self._groups = {}

            def build(node):
                if node['type'] == 'group':
                    group = self._new_group(node['id'])
                    for tab in node['tabs']:
                        key = tab['key']
                        if key not in self._sources or key in group.keys():
                            continue
                        index = group.tabs.addTab(str(self._sources[key].get('title') or key))
                        group.tabs.setTabData(index, key)
                        group.instances[key] = uuid4().hex
                        group.states[key] = deepcopy(tab.get('state', {}))
                        if tab.get('pinned'):
                            group.pinned.add(key)
                    group.tabs.setCurrentIndex(max(0, group.index_of(node.get('active'))))
                    return group
                orientation = Qt.Orientation.Horizontal if node['orientation'] == 'horizontal' else Qt.Orientation.Vertical
                splitter = QSplitter(orientation, self)
                splitter.setChildrenCollapsible(False)
                splitter.setHandleWidth(5)
                splitter.splitterMoved.connect(self._splitter_moved)
                for child in node['children']:
                    splitter.addWidget(build(child))
                splitter.setSizes(node['sizes'])
                return splitter

            self._root = build(state['root'])
            self._layout.addWidget(self._root)
            old_root.hide()
            old_root.deleteLater()
            self._active_group = str(state.get('active_group', ''))
            closed = state.get('closed', [])
            self._closed = [deepcopy(record) for record in closed if isinstance(record, dict)
                            and record.get('key') in self._sources
                            and isinstance(record.get('group_id'), str)
                            and isinstance(record.get('index'), int)
                            and isinstance(record.get('state'), dict)
                            and isinstance(record.get('pinned'), bool)] if isinstance(closed, list) else []
            for group in list(self._groups.values()):
                self._remove_empty(group)
            self._root.show()
        return True

    def _close_active(self):
        group = self._command_group()
        self._user_close_tab(group.current_key(), group.group_id)

    def _command_group(self):
        widget = QApplication.focusWidget()
        while isinstance(widget, QWidget) and not isinstance(widget, _ViewGroup):
            widget = widget.parentWidget()
        return widget if isinstance(widget, _ViewGroup) and widget.group_id in self._groups else self._group()

    def _cycle_tab(self, direction):
        group = self._command_group()
        if group.tabs.count() > 1:
            group.tabs.setCurrentIndex((group.tabs.currentIndex() + direction) % group.tabs.count())
            self._activate_group(group)
            self.source_activated_by_user.emit(group.current_key())

    def create_context_menu(self, group_id=None, key=None) -> RoundMenu:
        """A tab menu owns one source and its view group."""
        group = self._group(group_id)
        menu = make_menu(self)
        if group is None:
            return menu
        gid = group.group_id
        key = group.current_key() if key is None else key
        if key not in group.keys():
            return self._populate_group_menu(menu, group)
        source = self._sources.get(key, {})
        identity = tuple(source.get(field) for field in ('project_id', 'line_id', 'revision'))

        def current(callback):
            live = self._sources.get(key, {})
            if (self._groups.get(gid) is group and key in group.keys()
                    and identity == tuple(live.get(field) for field in ('project_id', 'line_id', 'revision'))):
                callback()

        def add(parent, command, label, callback, **kwargs):
            return object_action(parent, command, label, lambda: current(callback), **kwargs)

        if self.source_menu_actions:
            self.source_menu_actions(menu, key, gid, current)
        else:
            add(menu, 'activate', '设为处理输入', lambda: self.open_source(key, gid))
        menu.addSeparator()
        pinned = self.is_pinned(key, gid)
        pin = add(menu, 'pin', '固定标签', lambda: self._user_layout_action(lambda: self.set_pinned(key, not pinned, gid)))
        pin.setCheckable(True)
        pin.setChecked(pinned)
        layout = RoundMenu('分组布局', menu)
        for edge, name in _EDGE_NAMES.items():
            add(layout, f'split-{edge}', f'拆分到{name}', lambda edge=edge: self._user_layout_action(lambda: self.split_source(key, edge, gid)),
                enabled=len(group.keys()) > 1, reason='当前组只有一个标签')
        add(layout, 'copy-right', '复制到右侧新组', lambda: self._user_layout_action(lambda: self.split_source(key, 'right', gid, copy=True)))
        for index, target in enumerate(self.group_ids(), 1):
            if target != gid:
                add(layout, f'move-{target}', f'移到视图组 {index}',
                    lambda target=target: self._user_layout_action(lambda: self.move_source(key, target, gid)))
        menu.addMenu(layout)
        add(menu, 'close', '关闭标签', lambda: self._user_close_tab(key, gid),
            enabled=not pinned, reason='请先取消固定')
        self._add_close_ranges(menu, group, key, add)
        return menu

    def _add_close_ranges(self, menu, group, key, add):
        keys = group.keys()
        ranges = RoundMenu('关闭范围', menu)
        for scope, label, candidates in (
            ('others', '关闭其他未固定标签', [k for k in keys if k != key]),
            ('right', '关闭右侧未固定标签', keys[keys.index(key) + 1:]),
        ):
            def close(scope=scope):
                if group.keys() == keys:
                    self._user_layout_action(lambda: self.close_tabs(scope, key, group.group_id))

            add(ranges, f'close-{scope}', label, close,
                enabled=any(k not in group.pinned for k in candidates))
        menu.addMenu(ranges)

    def _populate_group_menu(self, menu, group):
        gid = group.group_id
        keys = group.keys()
        if keys:
            opened = RoundMenu('本组已打开标签', menu)
            for key in keys:
                entry = object_action(opened, f'open-{key}', str(self._sources[key].get('title') or key),
                    lambda _checked=False, key=key: self.open_source(key, gid)
                    if self._groups.get(gid) is group and key in group.keys() else None)
                entry.setCheckable(True)
                entry.setChecked(key == group.current_key())
            menu.addMenu(opened)
        def compatible_view():
            return self._groups.get(gid) is group and any(
                compatible(group.view, target.view) for target in self._compatible_groups(group))
        link = object_action(menu, 'link-views', '联动同测线视图',
            lambda: self._set_link_enabled(not self._link_enabled) if self._link_enabled or compatible_view() else None,
            enabled=self._link_enabled or compatible_view(), reason='需兼容来源与物理轴')
        link.setCheckable(True)
        link.setChecked(self._link_enabled)
        if self._link_enabled and group.view._matrix is not None:
            candidates = self._compatible_groups(group)
            if any(target is not group and target.view._matrix is not None
                   and (target not in candidates or not compatible(group.view, target.view))
                   for target in self._groups.values()):
                object_action(menu, 'link-incompatible', '部分视图未联动', lambda: None,
                              enabled=False, reason='需同测线且道坐标和物理纵轴兼容')
        object_action(menu, 'close-unpinned', '关闭本组未固定标签',
                      lambda: self._user_layout_action(lambda: self.close_tabs('unpinned', group_id=gid)) if group.keys() == keys else None,
                      enabled=any(key not in group.pinned for key in keys))
        object_action(menu, 'reopen', '重新打开已关闭标签', self._user_reopen_closed, enabled=bool(self._closed))
        object_action(menu, 'reset-layout', '恢复为单组标签', lambda: self._user_layout_action(self.reset_layout),
                      enabled=len(self._groups) > 1)
        if group.fit_view.isHidden():
            menu.addSeparator()
            object_action(menu, 'fit-all', '适应全图', group.view.fit_all,
                          enabled=group.view._image_shape is not None)
            object_action(menu, 'view-display', '当前视图显示设置…', lambda: group.view.show_display_menu(
                group.more.mapToGlobal(group.more.rect().bottomLeft())))
        return menu

    def _add_selection_commands(self, group, menu, _scene_pos):
        view = group.view
        if not self.selection_step_allowed or view._view_selection is None:
            return
        gid, key = group.group_id, group.current_key()
        bundle = group.rendered_bundle
        revision = self._sources.get(key, {}).get('revision')
        selection = QRectF(view._view_selection)
        submenu = RoundMenu('将框选加入处理草稿', menu)
        allowed = self.selection_step_allowed(gid, key)
        for method, label in (('trace_cut', '测道裁剪'), ('trace_qc', '坏道标记'),
                              ('trace_cut_time', '道与时间裁剪')):
            requires_time = method == 'trace_cut_time'
            available = not requires_time or view.time_window_available()

            def submit(method=method, requires_time=requires_time):
                if (self._groups.get(gid) is group and group.current_key() == key
                        and group.rendered_bundle is bundle and view._view_selection == selection
                        and self._sources.get(key, {}).get('revision') == revision
                        and self.selection_step_allowed(gid, key)
                        and (not requires_time or view.time_window_available())):
                    self.selection_step_requested.emit(gid, key, method)

            object_action(submenu, method, label, submit, enabled=allowed and available,
                          reason='请选择当前输入并清空已有步骤' if not allowed else '需真实 ns 时间轴')
        menu.addMenu(submenu)

    def show_context_menu(self, group_id=None, key=None, global_pos=None):
        group = self._group(group_id)
        if group is not None:
            position = global_pos or group.tabs.mapToGlobal(QPoint(8, 28))
            self._present_workspace_menu(self.create_context_menu(group.group_id, key), position)

    def show_group_menu(self, group, position):
        self._present_workspace_menu(self._populate_group_menu(make_menu(self), group), position)

    def _present_workspace_menu(self, menu, position):
        self._close_menu()
        self._menu = menu
        menu.closedSignal.connect(lambda: setattr(self, '_menu', None) if self._menu is menu else None)
        show_menu(menu, position)

    def _close_menu(self):
        if self._menu is not None:
            self._menu.close()
            self._menu = None

    def drag_mime_data(self, key, group_id=None) -> QMimeData:
        mime = QMimeData()
        mime.setData(_MIME, json.dumps({'workspace': self._token,
                                     'group': group_id or self._active_group, 'key': key}).encode())
        return mime

    def _drag_source(self, mime):
        if not mime.hasFormat(_MIME):
            return None
        try:
            value = json.loads(bytes(mime.data(_MIME)))
            group = self._group(value.get('group'))
            if value.get('workspace') == self._token and group and value.get('key') in group.keys():
                return value
        except (ValueError, TypeError, AttributeError):
            pass
        return None

    def _drop_target(self, group, point):
        bar_point = group.tabs.mapFrom(group, point)
        if group.tabs.rect().contains(bar_point):
            index = group.tabs.tabAt(bar_point)
            if index < 0:
                index = group.tabs.count()
            elif bar_point.x() > group.tabs.tabRect(index).center().x():
                index += 1
            return 'tabs', index
        width, height = group.width(), group.height()
        threshold_x, threshold_y = min(64, width // 5), min(64, height // 5)
        if point.x() < threshold_x:
            return 'left', None
        if point.x() > width - threshold_x:
            return 'right', None
        if point.y() < threshold_y:
            return 'top', None
        if point.y() > height - threshold_y:
            return 'bottom', None
        return 'center', None

    def _show_hint(self, group, edge, index):
        for other in self._groups.values():
            other.set_hint_visible(False)
        rect = group.rect().adjusted(3, 3, -3, -3)
        if edge == 'tabs':
            x = (group.tabs.tabRect(index).left() if index < group.tabs.count()
                 else group.tabs.tabRect(group.tabs.count() - 1).right() + 1 if group.tabs.count() else 2)
            point = group.tabs.mapTo(group, QPoint(x, 0))
            rect = QRect(point.x(), point.y(), 4, group.tabs.height())
        elif edge in ('left', 'right'):
            rect.setWidth(rect.width() // 2)
            if edge == 'right':
                rect.moveRight(group.width() - 3)
        elif edge in ('top', 'bottom'):
            rect.setHeight(rect.height() // 2)
            if edge == 'bottom':
                rect.moveBottom(group.height() - 3)
        group.hint.setText('' if edge == 'tabs' else f'拆分到{_EDGE_NAMES[edge]}' if edge in _EDGES else '移入此视图组')
        group.hint.setGeometry(rect)
        group.set_hint_visible(True)
        group.hint.raise_()

    def drop_hint_visible(self) -> bool:
        return any(not group.hint.isHidden() for group in self._groups.values())

    def cancel_drag(self):
        for group in self._groups.values():
            group.set_hint_visible(False)
        QDrag.cancel()

    def eventFilter(self, watched, event):
        event_type = event.type()
        if event_type == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self.cancel_drag()
        group = watched
        while isinstance(group, QWidget) and not isinstance(group, _ViewGroup):
            group = group.parentWidget()
        if not isinstance(group, _ViewGroup) or group.group_id not in self._groups:
            return super().eventFilter(watched, event)
        if (event_type == QEvent.Type.Leave and watched is group.view._glw.viewport()
                and self._linked_cursor_source == group.group_id):
            self._clear_linked_cursor()
        if event_type == QEvent.Type.Resize and watched is group.view:
            group.status.layout()
        if (event_type == QEvent.Type.FocusIn and watched is group.tabs
                and event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                                       Qt.FocusReason.ShortcutFocusReason)):
            self._activate_group(group)
        if (event_type == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton
                and (watched is group.view or group.view.isAncestorOf(watched))):
            self.user_layout_interaction.emit()
            self._activate_group(group)
        if event_type in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop):
            source = self._drag_source(event.mimeData())
            if source is None:
                return super().eventFilter(watched, event)
            point = watched.mapTo(group, event.position().toPoint())
            edge, index = self._drop_target(group, point)
            origin = self._groups[source['group']]
            if edge in _EDGES and origin is group and len(origin.keys()) == 1:
                self.cancel_drag()
                event.ignore()
                return True
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
            if event_type == QEvent.Type.Drop:
                self.user_layout_interaction.emit()
                self.cancel_drag()
                if edge in _EDGES:
                    if origin is group:
                        self.split_source(source['key'], edge, origin.group_id)
                    else:
                        with self._change():
                            new = self._new_group()
                            self._split_group(group, new, edge)
                            self.move_source(source['key'], new.group_id, origin.group_id)
                else:
                    if origin is group and index is not None and origin.index_of(source['key']) < index:
                        index -= 1
                    self.move_source(source['key'], group.group_id, origin.group_id, index)
            else:
                self._show_hint(group, edge, index)
            return True
        if event_type == QEvent.Type.DragLeave:
            for candidate in self._groups.values():
                candidate.set_hint_visible(False)
        return super().eventFilter(watched, event)

    def apply_theme(self, dark, *, refresh_views=True):
        self._dark = bool(dark)
        tool_style = (
            'ToolButton{background:transparent;border:0;border-radius:4px;}'
            f'ToolButton:hover{{background:{color("bg_muted", dark)};}}'
            f'ToolButton:pressed{{background:{rgba("primary", .12, dark)};}}')
        for group in self._groups.values():
            group.more.setStyleSheet(tool_style)
            group.tabs.set_indicator_color(color('primary', dark))
            for index, key in enumerate(group.keys()):
                icon = FIF.PIN.icon(Theme.DARK if dark else Theme.LIGHT) if key in group.pinned else QIcon()
                group.tabs.setTabIcon(index, icon)
                close = group.tabs.tabButton(index, QTabBar.ButtonPosition.RightSide)
                if isinstance(close, ToolButton):
                    close.setStyleSheet(tool_style)
                    close.setIcon(FIF.CLOSE.icon(Theme.DARK if dark else Theme.LIGHT))
            border = (rgba('primary', .40, dark) if group.group_id == self._active_group
                      else color('border_default', dark))
            group.setStyleSheet(
                f'QWidget#bscanWorkspaceGroup {{background:{color("bg_surface", dark)};border:1px solid {border};}}'
                f'QTabBar#bscanWorkspaceTabs::tab {{background:{color("bg_subtle", dark)};color:{color("text_secondary", dark)};'
                'padding:5px 10px;min-width:64px;max-width:220px;border:0;'
                'border-top-left-radius:6px;border-top-right-radius:6px;}'
                f'QTabBar#bscanWorkspaceTabs::tab:selected {{background:{color("bg_surface", dark)};color:{color("text_primary", dark)};'
                'font-weight:600;}'
                f'QTabBar#bscanWorkspaceTabs::tab:!selected:hover {{background:{color("bg_muted", dark)};}}'
                f'QTabBar#bscanWorkspaceTabs:focus {{border-bottom:1px solid {color("border_focus", dark)};}}'
                'ToolButton{background:transparent;border:0;border-radius:4px;}'
                f'ToolButton:hover{{background:{color("bg_muted", dark)};}}'
                f'ToolButton:pressed{{background:{rgba("primary", .12, dark)};}}'
                f'QLabel#bscanDropHint {{background:{rgba("primary", .16, dark)};border:2px solid {color("primary", dark)};'
                f'color:{color("text_primary", dark)};}}')
            if refresh_views:
                group.view.apply_theme(dark)

    def hideEvent(self, event):
        self._close_menu()
        self.cancel_drag()
        self._set_link_enabled(False)
        super().hideEvent(event)


__all__ = ['BScanWorkspace']
