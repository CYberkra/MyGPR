"""Synchronize compatible B-scan workspace views."""

from ui.widgets.bscan_link import compatible, map_point, map_range


class BScanWorkspaceLink:
    def _invalidate_link_context(self):
        """Drop mappings whenever rendered data, source identity or axes change."""
        self._link_compatibility_cache.clear()
        self._clear_linked_cursor()

    def _clear_linked_cursor(self, *, except_group=None):
        """Hide only crosshairs drawn by the linked cursor, not a local one."""
        for group_id in self._linked_cursor_targets:
            group = self._groups.get(group_id)
            if group is not None and group is not except_group:
                group.view._hide_crosshair()
        self._linked_cursor_targets.clear()
        self._linked_cursor_source = ''

    def _compatible_groups(self, source):
        record = self._sources.get(source.current_key(), {})
        identity = (record.get('project_id'), record.get('line_id'))
        if not all(identity):
            return []
        return [group for group in self._groups.values() if group is not source and group.view._matrix is not None
                and (self._sources.get(group.current_key(), {}).get('project_id'),
                     self._sources.get(group.current_key(), {}).get('line_id')) == identity]

    def _set_link_enabled(self, enabled):
        self._link_enabled = bool(enabled)
        if not self._link_enabled:
            self._clear_linked_cursor()

    def _link_range(self, source):
        if not self._link_enabled or self._link_busy or source.view._image_shape is None:
            return
        # A zoom or pan changes the data under a stationary cursor.
        self._clear_linked_cursor()
        view = source.view
        (left, right), (top, bottom) = view._plot.vb.viewRange()
        width, height = view._image_shape
        left, right = max(0., left), min(float(width), right)
        top, bottom = max(0., top), min(float(height), bottom)
        self._link_busy = True
        try:
            for target in self._compatible_groups(source):
                mapped = map_range(view, target.view, ((left, right), (top, bottom)))
                if mapped is not None:
                    target.view._plot.vb.setRange(xRange=mapped[0], yRange=mapped[1], padding=0)
        finally:
            self._link_busy = False

    def _link_cursor(self, source, pos):
        if (self._groups.get(source.group_id) is not source or not self._link_enabled
                or source.view._matrix is None
                or not source.view._crosshair_on or source.view._selection_tool.active
                or not source.view._plot.sceneBoundingRect().contains(pos)):
            if self._linked_cursor_source == source.group_id:
                self._clear_linked_cursor()
            return
        if self._linked_cursor_source != source.group_id:
            self._clear_linked_cursor(except_group=source)
        self._linked_cursor_source = source.group_id
        point = source.view._plot.vb.mapSceneToView(pos)
        visible = set()
        for target in self._compatible_groups(source):
            if not target.view._crosshair_on:
                continue
            pair = (source.group_id, target.group_id)
            if pair not in self._link_compatibility_cache:
                self._link_compatibility_cache[pair] = compatible(source.view, target.view)
            if not self._link_compatibility_cache[pair]:
                continue
            mapped = map_point(source.view, target.view, point.x(), point.y())
            if mapped is None:
                continue
            target.view._vline.setPos(mapped[0])
            target.view._hline.setPos(mapped[1])
            target.view._vline.setVisible(True)
            target.view._hline.setVisible(True)
            visible.add(target.group_id)
        for group_id in self._linked_cursor_targets - visible:
            group = self._groups.get(group_id)
            if group is not None:
                group.view._hide_crosshair()
        self._linked_cursor_targets = visible
