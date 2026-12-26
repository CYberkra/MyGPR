"""Explicit marker draft editor; acceptance follows successful persistence."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
import json
from zoneinfo import ZoneInfo

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QScrollArea, QVBoxLayout, QWidget, QListWidget, QListWidgetItem,
)
from qfluentwidgets import SpinBox, isDarkTheme

from ui.desktop_backend_facade import EventInterval, MarkerAnchor, MarkerRecord, PURPOSES
from ui.widgets.marker_style import MarkerDisclosure, marker_form, marker_style, section_title


class MarkerEditor(QDialog):
    save_requested = pyqtSignal(object)

    def __init__(self, view, record, parent=None):
        super().__init__(parent)
        self.view, self.record = view, record
        self.setObjectName('markerEditor')
        self.setWindowTitle('事件区间' if isinstance(record, EventInterval) else '点标记')
        available = self.screen().availableGeometry()
        self.resize(min(400, available.width() - 32), min(680, available.height() - 48))
        self.setMinimumWidth(360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(12)
        scroll = QScrollArea(self)
        scroll.setObjectName('markerEditorScroll')
        scroll.setWidgetResizable(True)
        body = QWidget(scroll)
        body.setObjectName('markerEditorBody')
        sections = QVBoxLayout(body)
        sections.setContentsMargins(0, 0, 8, 0)
        sections.setSpacing(16)
        info = QWidget(body)
        form = marker_form(info)
        sections.addWidget(info)
        self.name = QLineEdit(record.name, body)
        self.purpose = QComboBox(body)
        self.purpose.setEditable(True)
        self.purpose.addItems(list(dict.fromkeys((*PURPOSES, *(row['purpose'] for row in view.rows)))))
        self.purpose.setCurrentText(record.purpose)
        self.evidence = QComboBox(body)
        self.evidence.setEditable(True)
        self.evidence.addItems(['现场记录', '既有资料', '雷达判读', '其他'])
        self.evidence.setCurrentText(record.evidence)
        self.note = QPlainTextEdit(record.note, body)
        self.note.setFixedHeight(72)
        self.excluded = QCheckBox('排除使用', body)
        self.excluded.setChecked(record.excluded)
        for title, widget in (('名称', self.name), ('用途', self.purpose), ('信息来源', self.evidence),
                              ('备注', self.note)):
            form.addRow(title, widget)
        sections.addWidget(section_title('范围' if isinstance(record, EventInterval) else '位置', body))
        bounds = QWidget(body)
        form = marker_form(bounds)
        sections.addWidget(bounds)
        self.source = QComboBox(body)
        self.source.addItem('原始采集', view.document.source_id)
        if view.target_id != view.document.source_id:
            self.source.addItem('当前成果', view.target_id)
        anchor = record.start if isinstance(record, EventInterval) else record.anchor
        basis = (record.start or record.end) if isinstance(record, EventInterval) else anchor
        source_id = basis.source_id if basis else (getattr(record, 'time_source_id', '') or view.target_id)
        if self.source.findData(source_id) < 0:
            self.source.addItem('历史来源（当前无法定位）', source_id)
        self.source.setCurrentIndex(self.source.findData(source_id))
        form.addRow('数据来源', self.source)
        self.start = self._spin(anchor)
        form.addRow('起始道' if isinstance(record, EventInterval) else '道号', self.start)
        self.start_ref = self.end_ref = None
        if isinstance(record, EventInterval):
            self._interval_controls(form, body, record)
        elif record.origin == 'acquisition':
            self.start.setEnabled(False)
            self.source.setEnabled(False)
        if isinstance(record, EventInterval):
            time = MarkerDisclosure('采集时刻', body, expanded=bool(record.time_start or record.time_end))
            time.form.addRow('开始', self.time_start)
            time.form.addRow('结束', self.time_end)
            sections.addWidget(time)
        links = MarkerDisclosure('关联解释', body, expanded=bool(record.links))
        self.links = self._links(links.body)
        links.form.addRow(self.links)
        if not self.links.count():
            links.form.addRow(QLabel('当前测线暂无解释对象', links.body))
            self.links.hide()
        sections.addWidget(links)
        provenance = MarkerDisclosure('来源与记录详情', body)
        details = self._details(view, record)
        self.details = QPlainTextEdit(details, provenance.body)
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(130)
        provenance.form.addRow(self.details)
        sections.addWidget(provenance)
        sections.addWidget(self.excluded)
        sections.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        self._build_footer(layout)
        self.apply_theme(isDarkTheme())
        self._connect_preview()

    def _build_footer(self, layout):
        """Keep persistence status and actions outside the scrolling form."""
        self.error = QLabel(self)
        self.error.setObjectName('markerSaveError')
        self.error.hide()
        self.error.setWordWrap(True)
        self.error.setAccessibleName('保存状态')
        layout.addWidget(self.error)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel, self)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText('保存')
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName('markerSave')
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setDefault(True)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not self.view.read_only)
        layout.addWidget(self.buttons)

    def apply_theme(self, dark):
        self.setStyleSheet(marker_style(dark))

    def _interval_controls(self, form, body, record):
        self.end = self._spin(record.end)
        form.addRow('结束道', self.end)
        self.start_ref = self._reference(record.start_marker_id)
        self.end_ref = self._reference(record.end_marker_id)
        form.addRow('起始标记', self.start_ref)
        form.addRow('结束标记', self.end_ref)
        self.start_ref.currentIndexChanged.connect(lambda: self._sync_boundary(self.start_ref, self.start))
        self.end_ref.currentIndexChanged.connect(lambda: self._sync_boundary(self.end_ref, self.end))
        self._sync_boundary(self.start_ref, self.start)
        self._sync_boundary(self.end_ref, self.end)
        self.inc_start = QCheckBox('包含起始道', body)
        self.inc_end = QCheckBox('包含结束道', body)
        self.inc_start.setChecked(record.include_start)
        self.inc_end.setChecked(record.include_end)
        inclusion = QWidget(body)
        inclusion_layout = QHBoxLayout(inclusion)
        inclusion_layout.setContentsMargins(0, 0, 0, 0)
        inclusion_layout.addWidget(self.inc_start)
        inclusion_layout.addWidget(self.inc_end)
        form.addRow(inclusion)
        def local_time(value):
            return datetime.fromisoformat(value).astimezone(ZoneInfo(self.view.timezone)).isoformat(timespec='microseconds') if value else ''
        self.time_start = QLineEdit(local_time(record.time_start), body)
        self.time_end = QLineEdit(local_time(record.time_end), body)
        for field in (self.time_start, self.time_end):
            field.setPlaceholderText('ISO 8601，含时区；可留空')
        self.range_preview = QLabel(body)
        self.range_preview.setObjectName('markerRangePreview')
        self.range_preview.setWordWrap(True)
        form.addRow(self.range_preview)

    def _connect_preview(self):
        if not isinstance(self.record, EventInterval):
            return
        for widget in (self.start, self.end):
            widget.valueChanged.connect(self._preview_range)
        for widget in (self.source, self.start_ref, self.end_ref):
            widget.currentIndexChanged.connect(self._preview_range)
        for widget in (self.inc_start, self.inc_end):
            widget.toggled.connect(self._preview_range)
        for widget in (self.time_start, self.time_end):
            widget.textChanged.connect(self._preview_range)
        self._preview_range()

    def _links(self, parent):
        widget = QListWidget(parent)
        widget.setMaximumHeight(90)
        available = dict(self.view.interpretation_links)
        for uid in self.record.links:
            available.setdefault(uid, '失效引用 ' + uid)
        for uid, label in available.items():
            item = QListWidgetItem(label, widget)
            item.setData(Qt.ItemDataRole.UserRole, uid)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if uid in self.record.links else Qt.CheckState.Unchecked)
        return widget

    def _spin(self, anchor):
        widget = SpinBox(self)
        widget.setRange(0, 2_000_000_000)
        widget.setSpecialValueText('未设置')
        widget.setValue(anchor.trace + 1 if anchor else 0)
        return widget

    def _reference(self, selected):
        combo = QComboBox(self)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(8)
        combo.addItem('直接输入边界', '')
        for marker in self.view.document.markers:
            if marker.excluded and marker.uid != selected:
                continue
            position = ('已排除' if marker.excluded else
                        f'第 {marker.anchor.trace + 1} 道' if marker.anchor else '缺少道号')
            combo.addItem(f'{marker.name or marker.uid[:8]} · {position} · {marker.uid[:8]}', marker.uid)
        if selected and combo.findData(selected) < 0:
            combo.addItem(f'标记不存在 · {selected[:8]}', selected)
        combo.setCurrentIndex(combo.findData(selected))
        combo.currentTextChanged.connect(combo.setToolTip)
        combo.setToolTip(combo.currentText())
        return combo

    def _anchor(self, widget):
        return MarkerAnchor(self.source.currentData(), widget.value() - 1) if widget.value() else None

    def _sync_boundary(self, combo, spin):
        uid = combo.currentData()
        spin.setEnabled(not uid)
        mark = self.view.markers_by_id.get(uid)
        if mark and mark.anchor and not mark.excluded:
            spin.setValue(mark.anchor.trace + 1)

    def _draft(self):
        changes = dict(name=self.name.text().strip(), purpose=self.purpose.currentText().strip() or '其他',
            evidence=self.evidence.currentText().strip(), note=self.note.toPlainText(),
            excluded=self.excluded.isChecked(), links=tuple(self.links.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.links.count()) if self.links.item(i).checkState() == Qt.CheckState.Checked))
        if isinstance(self.record, EventInterval):
            changes.update(start=self._anchor(self.start), end=self._anchor(self.end),
                include_start=self.inc_start.isChecked(), include_end=self.inc_end.isChecked(),
                time_start=self.time_start.text().strip(), time_end=self.time_end.text().strip(),
                time_source_id=self.source.currentData())
            markers = self.view.markers_by_id
            for side, label in (('start', '起始'), ('end', '结束')):
                uid = getattr(self, f'{side}_ref').currentData()
                mark = markers.get(uid)
                if uid and (mark is None or mark.excluded or mark.anchor is None):
                    raise ValueError(f'请选择可用的{label}标记或直接输入边界')
                changes[f'{side}_marker_id'] = uid
                changes[f'{side}_marker_revision'] = mark.revision if mark else 0
                if mark:
                    changes[side] = mark.anchor
            if (changes['time_start'] or changes['time_end']) and (changes['start'] or changes['end']):
                raise ValueError('道号边界与纯时间事件请分别记录；纯时间事件的道号设为“未设置”')
        elif self.record.origin != 'acquisition':
            changes['anchor'] = self._anchor(self.start)
            if (changes['anchor'] is None and self.record.anchor is None
                    and not any(item.uid == self.record.uid for item in self.view.document.markers)):
                raise ValueError('请输入点标记的道号')
        record = replace(self.record, **changes)
        anchors = (record.start, record.end) if isinstance(record, EventInterval) else (record.anchor,)
        if any(anchor and anchor.source_id == self.view.target_id and anchor.trace >= self.view.count for anchor in anchors):
            raise ValueError('道号超出当前数据范围')
        return record

    def _save(self):
        try:
            record = self._draft()
        except (ValueError, TypeError) as exc:
            self.failed(str(exc))
            return
        self.error.setText('正在保存…')
        self.error.show()
        self.buttons.setEnabled(False)
        self.save_requested.emit(record)

    def _preview_range(self, *_):
        try:
            record = self._draft()
            if not isinstance(record, EventInterval) or not record.closed:
                self.range_preview.setText('未闭合区间，可保存记录')
                return
            indices = self.view.indices(replace(record, excluded=False))
            text = (f'实际首道 {indices[0] + 1} · 末道 {indices[-1] + 1} · {len(indices)} 道'
                    if len(indices) else '期间无采集道或不在当前结果')
            self.range_preview.setText(text)
        except (ValueError, TypeError) as exc:
            self.range_preview.setText(str(exc))

    def failed(self, message):
        self.buttons.setEnabled(True)
        self.error.setText(message)
        self.error.show()

    @staticmethod
    def _details(view, record):
        row = next((item for item in view.rows if item['uid'] == record.uid), None)
        projection = row['projection'] if row else None
        text = [f'测线：{view.document.line_id}', f'记录版本：{record.revision}',
                f'当前来源：{view.target_id}', f'显示时区：{view.timezone}',
                f'逐道采集时间：{"可按 UTC 选道" if view.time_basis_confirmed else "缺失、回跳或基准未确认"}']
        if row:
            text.append('状态：' + row['status'])
        if projection:
            text.append('当前成果道号：' + ', '.join(f'{value + 1:g}' for value in projection.positions))
            if projection.spans:
                text.append('当前片段：' + ', '.join(f'{a + 1}–{b}' for a, b in projection.spans))
                text.append(f'当前道数：{sum(b - a for a, b in projection.spans)}')
        if isinstance(record, MarkerRecord) and record.original:
            text.extend(['原始采集记录：', json.dumps(record.original, ensure_ascii=False, indent=2)])
        if isinstance(record, EventInterval):
            text.append('边界快照：' + json.dumps(asdict(record), ensure_ascii=False, indent=2))
        from ui.widgets.marker_details import measurement_details
        text.extend(measurement_details(view, record, projection))
        return '\n'.join(text)
