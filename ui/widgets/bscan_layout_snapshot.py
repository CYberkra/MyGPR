"""Build a persistent workspace snapshot without session-only sources."""
from copy import deepcopy


def persistent_layout(layout: dict, allowed: set[str]) -> dict:
    snapshot = deepcopy(layout)
    original_group = snapshot.get('active_group', '')
    first_id = ''

    def keep(node):
        nonlocal first_id
        if node['type'] == 'group':
            first_id = first_id or node['id']
            node['tabs'] = [tab for tab in node['tabs'] if tab['key'] in allowed]
            if not node['tabs']:
                return None
            keys = [tab['key'] for tab in node['tabs']]
            if node.get('active') not in keys:
                node['active'] = keys[0]
            return node
        children, sizes = [], []
        for child, size in zip(node['children'], node['sizes']):
            retained = keep(child)
            if retained is not None:
                children.append(retained)
                sizes.append(size)
        if not children:
            return None
        if len(children) == 1:
            return children[0]
        node['children'], node['sizes'] = children, sizes
        return node

    root = keep(snapshot['root'])
    if root is None:
        root = {'type': 'group', 'id': first_id, 'active': '', 'tabs': []}
    snapshot['root'] = root
    groups = []

    def collect(node):
        if node['type'] == 'group':
            groups.append(node['id'])
        else:
            for child in node['children']:
                collect(child)

    collect(root)
    snapshot['active_group'] = original_group if original_group in groups else groups[0]
    snapshot['closed'] = [entry for entry in snapshot.get('closed', []) if entry.get('key') in allowed]
    return snapshot
