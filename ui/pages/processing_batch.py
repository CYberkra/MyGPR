"""Batch application of the current processing draft to persisted raw line inputs."""

from copy import deepcopy

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout
from qfluentwidgets import CheckBox, LineEdit, PrimaryPushButton, PushButton, TransparentPushButton

from ui.page_scaffold import card_title, make_hint
from ui.widgets.action_feedback import bind_rebound


class BatchProcessingDialog(QDialog):
    def __init__(self, lines, steps, parent=None):
        super().__init__(parent)
        self._steps = deepcopy(list(steps or []))
        self.setWindowTitle('批量应用处理链')
        self.setMinimumSize(520, 480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        head = QHBoxLayout()
        title = card_title('选择目标测线')
        head.addWidget(title)
        self._selection_count = make_hint('', parent=self)
        head.addWidget(self._selection_count)
        head.addStretch()
        self._select_all_btn = TransparentPushButton('全选', self)
        self._clear_selection_btn = TransparentPushButton('全不选', self)
        head.addWidget(self._select_all_btn)
        head.addWidget(self._clear_selection_btn)
        layout.addLayout(head)
        hint = make_hint(
            f'将当前 {len(self._steps)} 步处理链应用到各测线的原始输入；每条测线独立运行，失败不阻断其他测线。',
            parent=self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self._lines_list = QListWidget(self)
        self._lines_list.setAccessibleName('批量处理目标测线')
        self._lines_list.setProperty('checkList', True)
        self._lines_list.setUniformItemSizes(True)
        self._lines_list.setAlternatingRowColors(True)
        for line in lines or []:
            line_id = str(getattr(line, 'line_id', '') or '')
            if not line_id:
                continue
            name = str(getattr(line, 'name', '') or line_id)
            item = QListWidgetItem(f'{line_id} · {name}' if name != line_id else line_id)
            item.setToolTip(item.text())
            item.setData(Qt.ItemDataRole.UserRole, line_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self._lines_list.addItem(item)
        layout.addWidget(self._lines_list, 1)
        self._result_name_edit = LineEdit(self)
        self._result_name_edit.setAccessibleName('成果名称前缀')
        self._result_name_edit.setPlaceholderText('可选成果前缀；实际名称会自动追加测线号')
        layout.addWidget(self._result_name_edit)
        self._save_intermediates_check = CheckBox('保存每步中间成果（增加内存与磁盘占用）', self)
        self._save_intermediates_check.setChecked(True)
        layout.addWidget(self._save_intermediates_check)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._cancel_btn = PushButton('取消', self)
        self._run_btn = PrimaryPushButton('开始批量处理', self)
        self._cancel_btn.clicked.connect(self.reject)
        self._run_btn.clicked.connect(self._accept_if_valid)
        buttons.addWidget(self._cancel_btn)
        buttons.addWidget(self._run_btn)
        layout.addLayout(buttons)
        self._lines_list.itemChanged.connect(self._sync_selection)
        self._select_all_btn.clicked.connect(lambda: self._check_all(Qt.CheckState.Checked))
        self._clear_selection_btn.clicked.connect(lambda: self._check_all(Qt.CheckState.Unchecked))
        self._sync_selection()
        bind_rebound(self._select_all_btn, self._clear_selection_btn)

    def _check_all(self, state):
        with QSignalBlocker(self._lines_list):
            for row in range(self._lines_list.count()):
                self._lines_list.item(row).setCheckState(state)
        self._sync_selection()

    def _sync_selection(self):
        count = len(self.selected_line_ids())
        total = self._lines_list.count()
        self._selection_count.setText(f'{count} / {total}')
        self._select_all_btn.setEnabled(count < total)
        self._clear_selection_btn.setEnabled(count > 0)
        self._run_btn.setEnabled(count > 0)
        self._run_btn.setToolTip('' if count else '请至少选择一条目标测线')

    def selected_line_ids(self):
        return [
            str(self._lines_list.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(self._lines_list.count())
            if self._lines_list.item(row).checkState() == Qt.CheckState.Checked
        ]

    def payload(self):
        return {
            'line_ids': self.selected_line_ids(),
            'steps': deepcopy(self._steps),
            'result_name': self._result_name_edit.text().strip(),
            'input_artifact_ids': {},
            'save_intermediates': self._save_intermediates_check.isChecked(),
        }

    def _accept_if_valid(self):
        if self.selected_line_ids():
            self.accept()
        else:
            self._run_btn.setToolTip('请至少选择一条目标测线')
