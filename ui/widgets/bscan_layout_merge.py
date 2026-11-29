"""Restore per-line tabs while retaining live comparison view instances."""
from copy import deepcopy

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QSplitter


def _validate_layout(node, seen, depth=0):
    if not isinstance(node, dict) or depth > 12:
        return False
    if node.get('type') == 'group':
        gid, tabs = node.get('id'), node.get('tabs')
        if not isinstance(gid, str) or gid in seen or not isinstance(tabs, list):
            return False
        seen.add(gid)
        return len(seen) <= 64 and all(
            isinstance(tab, dict) and isinstance(tab.get('key'), str)
            and isinstance(tab.get('state', {}), dict) for tab in tabs)
    children, sizes = node.get('children'), node.get('sizes')
    return (node.get('type') == 'split' and node.get('orientation') in ('horizontal', 'vertical')
            and isinstance(children, list) and 2 <= len(children) <= 64
            and isinstance(sizes, list) and len(sizes) == len(children)
            and all(isinstance(size, int) and size >= 0 for size in sizes)
            and all(_validate_layout(child, seen, depth + 1) for child in children))


def _comparison_groups(node, saved_ids, comparison_keys):
    if node['type'] == 'group':
        if node['id'] not in saved_ids and any(tab['key'] in comparison_keys for tab in node['tabs']):
            kept = deepcopy(node)
            kept['tabs'] = [tab for tab in kept['tabs'] if tab['key'] in comparison_keys]
            if kept.get('active') not in {tab['key'] for tab in kept['tabs']}:
                kept['active'] = kept['tabs'][0]['key']
            return kept
        return None
    children, sizes = [], []
    for child, size in zip(node['children'], node['sizes']):
        kept = _comparison_groups(child, saved_ids, comparison_keys)
        if kept is not None:
            children.append(kept)
            sizes.append(size)
    if not children:
        return None
    if len(children) == 1:
        return children[0]
    return dict(type='split', orientation=node['orientation'], children=children, sizes=sizes)


def _clear_ordinary_tabs(workspace, group, comparison_keys):
    group.capture()
    for key in list(group.keys()):
        if key not in comparison_keys:
            group.tabs.removeTab(group.index_of(key))
            group.states.pop(key, None)
            group.instances.pop(key, None)
            group.pinned.discard(key)
            workspace._pending.discard(key)
            if group.rendered_key == key:
                group.rendered_key = ''
                group.rendered_bundle = None
    group.setParent(None)


def merge_line_layout(workspace, state, allowed, comparison_keys):
    """Merge a saved ordinary layout into the live comparison workspace.

    Existing groups and comparison tab instances are reused so in-flight
    comparison requests and their anchor identities remain valid.
    """
    seen = set()
    if not isinstance(state, dict) or state.get('version') != 1 or not _validate_layout(state.get('root'), seen):
        return False

    live = workspace.save_layout()
    saved_ids = seen
    extra = _comparison_groups(live['root'], saved_ids, comparison_keys)
    root = deepcopy(state['root'])
    if extra:
        root = dict(type='split', orientation='horizontal', children=[root, extra], sizes=[1, 1])

    for group in workspace._groups.values():
        workspace._settle_group_fullscreen(group)

    with workspace._change():
        workspace._invalidate_link_context()
        old_root = workspace._root
        groups = dict(workspace._groups)
        workspace._layout.removeWidget(old_root)
        for group in groups.values():
            _clear_ordinary_tabs(workspace, group, comparison_keys)
        if isinstance(old_root, QSplitter):
            old_root.hide()
            old_root.deleteLater()

        used, splitters = set(), []

        def build(node):
            if node['type'] == 'group':
                gid = node['id']
                group = groups.get(gid) or workspace._new_group(gid)
                used.add(group.group_id)
                current = group.current_key()
                for tab in node['tabs']:
                    key = tab['key']
                    if key not in allowed or key not in workspace._sources or key in group.keys():
                        continue
                    workspace.add_source(key, group.group_id, activate=False)
                    group.states[key] = deepcopy(tab.get('state', {}))
                    if tab.get('pinned'):
                        group.pinned.add(key)
                desired = node.get('active') or current
                if group.index_of(desired) >= 0:
                    group.tabs.setCurrentIndex(group.index_of(desired))
                return group
            orientation = (Qt.Orientation.Horizontal if node['orientation'] == 'horizontal'
                           else Qt.Orientation.Vertical)
            splitter = QSplitter(orientation, workspace)
            splitters.append(splitter)
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(5)
            splitter.splitterMoved.connect(workspace._splitter_moved)
            for child in node['children']:
                splitter.addWidget(build(child))
            splitter.setSizes(node['sizes'])
            return splitter

        workspace._root = build(root)
        workspace._layout.addWidget(workspace._root)
        for gid, group in groups.items():
            if gid not in used:
                workspace._groups.pop(gid, None)
                group.deleteLater()
        desired_group = state.get('active_group')
        if desired_group in workspace._groups and workspace._groups[desired_group].current_key():
            workspace._active_group = desired_group
        elif workspace._active_group not in workspace._groups:
            workspace._active_group = next(iter(workspace._groups))
        workspace._closed = ([entry for entry in workspace._closed if entry.get('key') in comparison_keys]
                             + [deepcopy(entry) for entry in state.get('closed', [])
                                if isinstance(entry, dict) and entry.get('key') in allowed])[-32:]
        for group in list(workspace._groups.values()):
            workspace._remove_empty(group)
        workspace._root.show()
        for splitter in splitters:
            if splitter.parentWidget() is not None:
                splitter.show()
        for group in workspace._groups.values():
            group.show()
    return True
