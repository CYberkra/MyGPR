"""Project-scoped, read-only line previews, separate from processing drafts."""
import json
from uuid import uuid4

from PyQt6.QtCore import QMimeData, QObject
from ui.widgets.bscan_line_drop import BScanLineDrop
from ui.widgets.object_context_menu import object_action
from ui.result_presentation import describe_artifact

MIME = 'application/x-mygpr-line-reference'


class LineComparison(QObject):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.sources, self.pending, self.lines = {}, {}, {}
        self.catalog_intents = {}
        self.catalog_errors = {}
        self.active = ''
        self.epoch = uuid4().hex
        self.drop = BScanLineDrop(page._workspace, self)
        page._line_combo.mime_factory = self.mime_for_line
        page._line_combo.drag_finished.connect(self.drop.hide_hints)
        page._workspace.source_closed.connect(self.closed)
        page._workspace.tab_instance_closed.connect(self._tab_closed)
        page._workspace.tab_instance_merged.connect(self._tab_merged)
        page._workspace.tab_instance_moved.connect(self._tab_moved)

    def label(self, line_id):
        return self.lines.get(str(line_id), str(line_id))

    def reset(self):
        self.epoch = uuid4().hex
        self.sources.clear()
        self.pending.clear()
        self.catalog_intents.clear()
        self.catalog_errors.clear()
        self.active = ''
        self.drop.hide_hints()

    def set_lines(self, lines):
        self.lines = {str(getattr(line, 'line_id', '')): self._line_label(line) for line in lines}
        for line_id in set(self.catalog_intents) - set(self.lines):
            self.invalidate_line(line_id)
        for key in list(self.sources):
            if self.sources[key]['line_id'] not in self.lines:
                self.sources.pop(key)
                self.pending.pop(key, None)
            elif key.endswith(':raw'):
                self.sources[key]['title'] = f'{self.label(self.sources[key]["line_id"])} · 原始数据 · 对比'
        self.page._sync_sources()

    def restart_pending(self):
        workspace=self.page._workspace
        workspace._pending.difference_update(self.pending)
        self.pending.clear()
        workspace._sync()

    @staticmethod
    def _line_label(line):
        line_id, name = str(getattr(line, 'line_id', '')), str(getattr(line, 'name', '') or '')
        return line_id if not name or name == line_id else f'{line_id} {name}'

    def mime_for_line(self, line_id):
        mime = QMimeData()
        if self.page._project_id and line_id in self.lines:
            mime.setData(MIME, json.dumps({'scope': self.epoch, 'project': self.page._project_id,
                                        'line': line_id}).encode('utf-8'))
        return mime

    def read_mime(self, mime):
        if not mime.hasFormat(MIME) or len(mime.data(MIME)) > 4096:
            return ''
        try:
            data = json.loads(bytes(mime.data(MIME)))
        except (ValueError, UnicodeError):
            return ''
        if (isinstance(data, dict) and data.get('scope') == self.epoch
                and data.get('project') == self.page._project_id
                and isinstance(data.get('line'), str) and data['line'] in self.lines):
            return data['line']
        return ''

    def owns(self, key):
        return key in self.sources

    def has_open(self):
        workspace = self.page._workspace
        return any(key in self.sources for gid in workspace.group_ids() for key in workspace.tab_keys(gid))

    def open_line(self, line_id, group_id=None, edge='center', index=None):
        page, workspace = self.page, self.page._workspace
        if not page._project_id or line_id not in self.lines:
            return False
        key = f'compare:{self.epoch}:{line_id}:raw'
        if key not in self.sources:
            self.sources[key] = dict(key=key, title=f'{self.label(line_id)} · 原始数据 · 对比',
                line_id=line_id, bundle=None, comparison=True, artifact_id='')
            page._sync_sources()
        if key not in workspace._sources:
            return False
        target = workspace._group(group_id)
        if target is None:
            return False
        for gid in workspace.group_ids():
            if key in workspace.tab_keys(gid):
                target = workspace._group(gid)
                break
        with workspace._change():
            if key not in workspace.tab_keys(target.group_id):
                if edge in ('left', 'right', 'top', 'bottom'):
                    new = workspace._new_group()
                    workspace._split_group(target, new, edge)
                    target = new
                workspace.open_source(key, target.group_id)
                if index is not None:
                    workspace.move_source(key, target.group_id, target.group_id, index)
            else:
                workspace.open_source(key, target.group_id)
        anchor = workspace.tab_instance(key, target.group_id)
        if not anchor:
            return False
        self.catalog_intents[line_id] = {'anchor': anchor, 'token': '', 'dismissed': set(),
                                         'opened': {}, 'complete': False}
        self.catalog_errors.pop(line_id, None)
        self.catalog_intents[line_id]['opened'] = self.open_line_artifacts(line_id, target.group_id, set())
        self._request_catalog(line_id)
        return True

    def open_line_artifacts(self, line_id, group_id, dismissed):
        opened = {}
        for key, source in self.sources.items():
            if source['line_id'] == line_id and source.get('artifact_id') and key not in dismissed:
                if self.page._workspace.add_source(key, group_id, activate=False):
                    opened[key] = self.page._workspace.tab_instance(key, group_id)
        return opened

    def _request_catalog(self, line_id):
        intent = self.catalog_intents.get(line_id)
        if not intent:
            return False
        _key, group_id = self.page._workspace.locate_tab_instance(intent['anchor'])
        if not group_id:
            self.invalidate_line(line_id)
            return False
        token = uuid4().hex
        intent.update(token=token, complete=False)
        self.catalog_errors.pop(line_id, None)
        self._sync_catalog_error(line_id)
        self.page.comparison_artifacts_requested.emit(self.page._project_id, line_id, token)
        return True

    def retry_catalog(self, line_id):
        if line_id not in self.catalog_errors:
            return False
        return self._request_catalog(line_id)

    def _sync_catalog_error(self, line_id):
        error = self.catalog_errors.get(line_id, '')
        for source in self.sources.values():
            if source['line_id'] == line_id and not source.get('artifact_id'):
                title = str(source.get('title') or source.get('key') or '')
                source['tooltip'] = (f'{title}\n成果列表读取失败：{error}\n右键可重试成果列表'
                                     if error else title)
        self.page._sync_sources()

    def invalidate_line(self, line_id):
        line_id = str(line_id)
        self.catalog_intents.pop(line_id, None)
        self.catalog_errors.pop(line_id, None)
        for source in self.sources.values():
            if source['line_id'] == line_id and not source.get('artifact_id'):
                source['tooltip'] = str(source.get('title') or source.get('key') or '')
                workspace_source = self.page._workspace._sources.get(source['key'])
                if workspace_source is not None:
                    workspace_source['tooltip'] = source['tooltip']

    def suspend_catalog_for_refresh(self, line_id):
        """Supersede an in-flight listing while retaining its opening intent."""
        line_id = str(line_id)
        intent = self.catalog_intents.get(line_id)
        if intent and not intent['complete']:
            intent['token'] = ''
            return True
        self.invalidate_line(line_id)
        return False

    def resume_catalog_after_refresh(self, line_id):
        intent = self.catalog_intents.get(str(line_id))
        if not intent or intent['complete'] or intent['token']:
            return False
        return self._request_catalog(str(line_id))

    def invalidate_deleted(self, plan):
        if str(plan.project_id) != self.page._project_id:
            return
        if plan.kind == 'project':
            for line_id in list(self.catalog_intents):
                self.invalidate_line(line_id)
        elif plan.kind == 'lines':
            for line_id in plan.targets:
                self.invalidate_line(line_id)
        elif plan.kind == 'artifacts':
            self.invalidate_line(plan.line_id)

    def _tab_closed(self, instance_id, key, group_id):
        source = self.sources.get(key)
        if not source:
            return
        line_id = source['line_id']
        intent = self.catalog_intents.get(line_id)
        if not intent:
            return
        if instance_id == intent['anchor']:
            self.invalidate_line(line_id)
        elif source.get('artifact_id'):
            _anchor_key, anchor_group = self.page._workspace.locate_tab_instance(intent['anchor'])
            if group_id == anchor_group or intent['opened'].get(key) == instance_id:
                intent['dismissed'].add(key)

    def _tab_merged(self, old_id, new_id):
        for intent in self.catalog_intents.values():
            if intent['anchor'] == old_id:
                intent['anchor'] = new_id

    def _tab_moved(self, instance_id, key, _origin_group, _target_group):
        source = self.sources.get(key)
        if source and source.get('artifact_id'):
            intent = self.catalog_intents.get(source['line_id'])
            if intent and intent['opened'].get(key) == instance_id:
                intent['dismissed'].add(key)

    def set_artifacts(self, project_id, line_id, token, artifacts, error):
        if str(project_id) != self.page._project_id:
            return
        page = self.page
        line_id = str(line_id)
        intent = self.catalog_intents.get(line_id)
        if not intent or intent['token'] != str(token) or intent['complete']:
            return
        anchor_key, group_id = page._workspace.locate_tab_instance(intent['anchor'])
        if not group_id or anchor_key not in self.sources:
            self.invalidate_line(line_id)
            return
        if error:
            intent['token'] = ''
            self.catalog_errors[line_id] = str(error)
            self._sync_catalog_error(line_id)
            return
        intent['complete'] = True
        self.catalog_errors.pop(line_id, None)
        artifacts = list(artifacts or [])
        by_id = {str(getattr(item, 'artifact_id', '')): item for item in artifacts
                 if getattr(item, 'artifact_id', '')}
        for key, source in list(self.sources.items()):
            if (source['line_id'] == line_id and source.get('artifact_id')
                    and source['artifact_id'] not in by_id):
                self.sources.pop(key)
                self.pending.pop(key, None)
        for artifact in by_id.values():
            artifact_id = str(artifact.artifact_id)
            key = f'compare:{self.epoch}:{line_id}:artifact:{artifact_id}'
            presentation = describe_artifact(artifact, by_id)
            revision = str(getattr(artifact, 'sha256', '') or '')
            previous = self.sources.get(key, {})
            changed = bool(previous and (not revision or previous.get('revision', '') != revision))
            if changed:
                self.pending.pop(key, None)
                page._workspace._pending.discard(key)
            self.sources[key] = dict(
                key=key,
                title=f'{self.label(line_id)} · {presentation.tab_title} · 对比',
                line_id=line_id,
                artifact_id=artifact_id,
                presentation=presentation,
                revision=revision,
                bundle=None if changed else previous.get('bundle'),
                error='' if changed else previous.get('error', ''),
                comparison=True,
            )
        self._sync_catalog_error(line_id)
        self.open_line_artifacts(line_id, group_id, intent['dismissed'])

    def request(self, key):
        source = self.sources.get(key)
        if not source or key in self.pending:
            return
        token = uuid4().hex
        self.pending[key] = token
        if source.get('artifact_id'):
            self.page.comparison_artifact_preview_requested.emit(
                self.page._project_id, source['line_id'], source['artifact_id'], token)
        else:
            self.page.comparison_preview_requested.emit(self.page._project_id, source['line_id'], token)

    def deliver(self, project_id, line_id, token, bundle, error):
        if str(project_id) != self.page._project_id:
            return
        key = f'compare:{self.epoch}:{line_id}:raw'
        if key not in self.sources or self.pending.get(key) != token:
            return
        self.pending.pop(key)
        self.sources[key].update(bundle=bundle, error=str(error or ''))
        self.page._sync_sources()
        self.page._refresh_ui()

    def deliver_artifact(self, project_id, line_id, artifact_id, token, bundle, error):
        if str(project_id) != self.page._project_id:
            return
        key = f'compare:{self.epoch}:{line_id}:artifact:{artifact_id}'
        if key not in self.sources or self.pending.get(key) != token:
            return
        self.pending.pop(key)
        self.sources[key].update(bundle=bundle, error=str(error or ''))
        self.page._sync_sources()
        self.page._refresh_ui()

    def closed(self, key):
        if key in self.sources:
            self.pending.pop(key, None)
            self.sources[key].update(bundle=None, error='')
            if self.active == key:
                self.active = ''
            self.page._sync_sources()

    def retry(self, key):
        if key not in self.sources:
            return False
        self.pending.pop(key, None)
        self.sources[key].update(bundle=None, error='')
        self.page._sync_sources()
        self.request(key)
        return True

    def make_input(self, key):
        source = self.sources.get(key)
        if not source or source['line_id'] not in self.lines:
            return False
        line_id = source['line_id']
        artifact_id = str(source.get('artifact_id') or '')
        if artifact_id:
            self.page.artifact_focus_requested.emit(line_id, artifact_id)
            return True
        if line_id != self.page._line_id:
            self.page.line_changed.emit(line_id)
        if self.page._line_id != line_id:
            return False
        self.page.select_original()
        return True

    def add_menu_actions(self, menu, key, guard):
        epoch = self.epoch
        def current(callback):
            if self.epoch == epoch and key in self.sources:
                guard(lambda: callback(key))
        object_action(menu, 'activate', '设为处理输入', lambda: current(self.make_input))
        line_id = self.sources[key]['line_id']
        if line_id in self.catalog_errors:
            object_action(menu, 'retry-catalog', '重试成果列表', lambda: current(
                lambda _key: self.retry_catalog(line_id)))
        if self.sources[key].get('error'):
            object_action(menu, 'retry-preview', '重试预览', lambda: current(self.retry))
