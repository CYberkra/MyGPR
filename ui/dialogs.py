# -*- coding: utf-8 -*-
"""统一的对话框创建模块（架构纪律唯一许可点之一）。

qfluentwidgets 的 MessageBox / Dialog 只能在页面层或本模块创建；
ui/coordinator_* 接线器与 ui/controllers 均不得创建 QWidget，
需要阻塞式用户确认时调用本模块的函数式 API。
"""

from __future__ import annotations

from pathlib import Path
import re

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget
from qfluentwidgets import MessageBox

__all__ = ["ask_artifact_delete", "ask_discard_interpretation", "choose_processing_package_path"]


def ask_permanent_delete(parent, plan, *, names=None) -> bool:
    from PyQt6.QtWidgets import QTreeWidget, QTreeWidgetItem
    from qfluentwidgets import MessageBoxBase, SubtitleLabel, BodyLabel, setCustomStyleSheet

    nouns = {'project': '项目', 'lines': '测线', 'artifacts': '处理成果', 'spatial': '空间成果'}
    noun = nouns[plan.kind]
    box = MessageBoxBase(parent.window())
    box.widget.setMinimumWidth(496)
    box.viewLayout.addWidget(SubtitleLabel(f'永久删除{noun}？', box))
    if plan.kind == 'project':
        path = BodyLabel(plan.root, box)
        path.setTextFormat(Qt.TextFormat.PlainText)
        path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path.setWordWrap(True)
        box.viewLayout.addWidget(path)
    tree = QTreeWidget(box)
    tree.setHeaderHidden(True)
    tree.setEditTriggers(QTreeWidget.EditTrigger.NoEditTriggers)
    tree.setWordWrap(True)
    tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
    tree.setAccessibleName('将永久删除的对象')
    names = tuple(plan.names if names is None else names)
    tree.setFixedHeight(min(240, max(96, 30 * len(names))))
    items = {key: QTreeWidgetItem([name]) for key, name in zip(plan.targets, names)}
    for index, (key, item) in enumerate(items.items()):
        item.setToolTip(0, item.text(0))
        parent_id = plan.parents[index] if index < len(plan.parents) else ''
        if parent_id in items and parent_id != key:
            items[parent_id].addChild(item)
        else:
            tree.addTopLevelItem(item)
    for name in names[len(plan.targets):]:
        item = QTreeWidgetItem([name])
        item.setToolTip(0, name)
        tree.addTopLevelItem(item)
    tree.expandAll()
    box.viewLayout.addWidget(tree)
    subjects = {'project': '项目产物和导入副本', 'lines': '测线的项目内数据和成果',
                'artifacts': '所列处理成果', 'spatial': '所列空间成果'}
    warning = BodyLabel(f'{subjects[plan.kind]}将永久删除，无法撤销。原始源文件保留。', box)
    warning.setWordWrap(True)
    box.viewLayout.addWidget(warning)
    box.yesButton.setText('永久删除项目' if plan.kind == 'project' else '永久删除')
    box.yesButton.setObjectName('permanentDeleteConfirm')
    box.cancelButton.setText('取消')
    setCustomStyleSheet(box.yesButton,
        '#permanentDeleteConfirm {background:#b42332;color:white;border:1px solid #b42332;}',
        '#permanentDeleteConfirm {background:#f08b93;color:#271113;border:1px solid #f08b93;}')
    box.yesButton.setAutoDefault(False)
    box.cancelButton.setDefault(True)
    box.cancelButton.setFocus()
    return box.exec() == 1


def ask_display_name(parent, title, current, *, subject=""):
    from qfluentwidgets import MessageBoxBase, SubtitleLabel, BodyLabel, LineEdit
    from ui.desktop_backend_facade import validate_display_name
    from ui.page_scaffold import make_hint

    box = MessageBoxBase(parent.window())
    box.widget.setMinimumWidth(380)
    box.viewLayout.addWidget(SubtitleLabel(title, box))
    if subject:
        label = BodyLabel(subject, box)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        box.viewLayout.addWidget(label)
    edit = LineEdit(box)
    edit.setAccessibleName("名称")
    edit.setMaxLength(80)
    edit.setText(current)
    box.viewLayout.addWidget(edit)
    default_hint = "仅修改显示名称，编号、文件和已有成果保持不变。"
    hint = make_hint(default_hint, parent=box)
    hint.setWordWrap(True)
    box.viewLayout.addWidget(hint)
    box.yesButton.setText("保存")
    box.cancelButton.setText("取消")

    def validate(text):
        try:
            valid = validate_display_name(text) != str(current).strip()
        except ValueError as exc:
            valid = False
            hint.setText(str(exc))
            hint.set_hint_key('error')
        else:
            hint.setText(default_hint)
            hint.set_hint_key('secondary')
        box.yesButton.setEnabled(valid)

    edit.textChanged.connect(validate)
    validate(current)
    edit.selectAll()
    edit.setFocus()
    return edit.text().strip() if box.exec() == 1 else None


def ask_project_destination(parent, root):
    from qfluentwidgets import MessageBoxBase, SubtitleLabel, BodyLabel, LineEdit, PushButton
    from PyQt6.QtGui import QTextOption
    from PyQt6.QtWidgets import QHBoxLayout
    from qfluentwidgets import TextEdit
    from ui import file_dialogs

    box = MessageBoxBase(parent.window())
    box.widget.setMinimumWidth(580)
    box.viewLayout.addWidget(SubtitleLabel("迁移项目目录", box))
    box.viewLayout.addWidget(BodyLabel("当前位置", box))
    current = TextEdit(box)
    current.setReadOnly(True)
    current.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
    current.setTabChangesFocus(True)
    current.setAccessibleName("当前位置")
    current.setPlainText(str(root))
    current.setFixedHeight(3 * current.fontMetrics().lineSpacing() + 20)
    box.viewLayout.addWidget(current)
    box.viewLayout.addWidget(BodyLabel("目标项目目录（新目录）", box))
    row = QHBoxLayout()
    edit = LineEdit(box)
    edit.setAccessibleName("目标项目目录")
    edit.textChanged.connect(edit.setToolTip)
    edit.setText(str(Path(root).parent / (Path(root).name + "_迁移")))
    browse = PushButton("浏览…", box)
    row.addWidget(edit, 1)
    row.addWidget(browse)
    box.viewLayout.addLayout(row)

    def choose():
        folder = file_dialogs.getExistingDirectory(parent, "选择目标父目录", str(Path(root).parent))
        if folder:
            edit.setText(str(Path(folder) / Path(root).name))

    browse.clicked.connect(choose)
    hint = BodyLabel("测线、成果、标注和项目内附件将一并复制并校验。成功后打开新位置，旧目录保留。", box)
    hint.setWordWrap(True)
    box.viewLayout.addWidget(hint)
    box.yesButton.setText("开始迁移")
    box.cancelButton.setText("取消")
    edit.textChanged.connect(lambda text: box.yesButton.setEnabled(bool(text.strip())))
    edit.setFocus()
    return edit.text().strip() if box.exec() == 1 else None


def show_project_transfer(parent, cancel):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QProgressDialog

    dialog = QProgressDialog("正在检查并迁移项目…", "取消迁移", 0, 100, parent.window())
    dialog.setWindowTitle("迁移项目目录")
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.canceled.connect(cancel)
    dialog.show()
    return dialog


def choose_processing_package_path(
    parent: QWidget | None, line_id: str, *, artifact_id: str = "", directory: str = ""
) -> str:
    """One native Save As dialog; export publishes with a suffix on collisions."""
    from ui import file_dialogs

    safe_line = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", line_id).strip(" .") or "测线"
    name = f"{safe_line}_处理结果" + ("_到此步" if artifact_id else "") + ".zip"
    folder = Path(directory).expanduser() if directory else Path.home() / "Documents"
    if not folder.is_dir():
        folder = Path.home()
    path, _ = file_dialogs.getSaveFileName(
        parent,
        "打包处理结果（同名文件将自动编号保留）",
        str(folder / name),
        "ZIP 压缩包 (*.zip)",
        confirm_overwrite=False,
    )
    return path


def choose_spatial_export_path(parent: QWidget | None, result_id: str) -> tuple[str, str]:
    from ui import file_dialogs

    filters = (
        "空间成果包 ZIP (*.zip);;GeoJSON (*.geojson);;CSV (*.csv);;"
        "KML (*.kml);;GeoPackage (*.gpkg);;Shapefile (*.shp)"
    )
    path, selected = file_dialogs.getSaveFileName(
        parent, "导出空间成果", str(Path.home() / "Documents" / f"{result_id}.zip"),
        filters, confirm_overwrite=False,
    )
    if not path:
        return "", ""
    suffix = Path(path).suffix.lower().lstrip('.')
    if suffix not in {'zip', 'geojson', 'csv', 'kml', 'gpkg', 'shp'}:
        suffix = next((fmt for fmt in ('geojson', 'csv', 'kml', 'gpkg', 'shp', 'zip')
                       if fmt in selected.lower()), 'zip')
    return path, suffix


def ask_discard_interpretation(parent: QWidget | None, line_id: str) -> bool:
    """Discard only after explicit consent; cancelling keeps the edit session."""
    box = MessageBox(
        "标注尚未保存",
        f"测线 {line_id or '当前测线'} 有未保存的标注修改。继续将关闭当前会话并放弃这些修改。\n\n"
        "如需保留，请取消并先在解释页保存标注。",
        parent.window() if parent is not None else None,
    )
    box.yesButton.setText("放弃修改并继续")
    box.cancelButton.setText("返回保存")
    box.cancelButton.setFocus()
    return box.exec() == 1


def ask_artifact_delete(parent: QWidget | None, names: list[str]) -> bool:
    """成果删除级联确认框：列出将删除的成果名（含级联派生成果）。

    直接删除 MyGPR 成果文件，原始导入源文件保留。返回 True = 用户确认删除；
    名单为空时直接返回 False（不弹框）。
    """
    names = [str(name) for name in (names or []) if str(name)]
    if not names:
        return False
    shown = "\n".join(f"  • {name}" for name in names)
    box = MessageBox(
        "永久删除成果？",
        f"将删除 {len(names)} 个成果（含依赖成果，无法撤销，原始源文件保留）：\n{shown}\n\n确认继续？",
        parent.window() if parent is not None else None,
    )
    box.yesButton.setText("永久删除")
    box.cancelButton.setText("取消")
    return box.exec() == 1  # QDialog.DialogCode.Accepted


def ask_line_properties(parent, line):
    """Edit measured line scale without changing sensor positioning or samples."""
    from PyQt6.QtWidgets import QFormLayout
    from qfluentwidgets import MessageBoxBase, SubtitleLabel, BodyLabel, CheckBox, ComboBox, DoubleSpinBox

    box = MessageBoxBase(parent.window())
    box.widget.setMinimumWidth(430)
    box.viewLayout.addWidget(SubtitleLabel("测线属性", box))
    box.viewLayout.addWidget(BodyLabel(f"测线 {line.line_id} · {line.trace_count} 道", box))
    form = QFormLayout()
    form.setSpacing(10)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    known = CheckBox("已实测", box)
    known.setChecked(line.distance_override != "unknown" and line.length_m > 0)
    mode = ComboBox(box)
    mode.addItems(["测线长度 (m)", "道间距 (m)"])
    value = DoubleSpinBox(box)
    value.setMinimumWidth(222)
    value.setDecimals(6)
    value.setRange(0.000001, 10000000)
    value.setValue(line.length_m if line.length_m > 0 else 1.0)
    direction = CheckBox("反向查看", box)
    direction.setChecked(line.view_reversed)
    time_known = CheckBox("补录时间窗", box)
    time_value = DoubleSpinBox(box)
    time_value.setMinimumWidth(222)
    time_value.setDecimals(6)
    time_value.setRange(0.000001, 10000000)
    prior_window = float(getattr(line, 'time_window_override_ns', 0) or 0)
    time_known.setChecked(prior_window > 0)
    time_value.setValue(prior_window if prior_window > 0 else 250.0)
    form.addRow("距离状态", known)
    form.addRow("输入方式", mode)
    form.addRow("实测值", value)
    form.addRow("时间轴", time_known)
    form.addRow("采集时窗（ns）", time_value)
    form.addRow("查看方向", direction)
    box.viewLayout.addLayout(form)
    note = BodyLabel("补录参数用于原始输入和后续处理，已有成果保留原参数。", box)
    note.setWordWrap(True)
    box.viewLayout.addWidget(note)
    box.yesButton.setText("保存")
    box.cancelButton.setText("取消")
    def update_enabled():
        mode.setEnabled(known.isChecked())
        value.setEnabled(known.isChecked())
        time_value.setEnabled(time_known.isChecked())
        box.yesButton.setEnabled(not known.isChecked() or line.trace_count >= 2)
    def change_mode(index):
        intervals = max(1, line.trace_count - 1)
        value.setValue(value.value() / intervals if index == 1 else value.value() * intervals)
    mode.currentIndexChanged.connect(change_mode)
    known.toggled.connect(update_enabled)
    time_known.toggled.connect(update_enabled)
    update_enabled()
    if box.exec() != 1:
        return None
    length = None
    if known.isChecked():
        length = value.value() * (line.trace_count - 1 if mode.currentIndex() == 1 else 1)
    return length, direction.isChecked(), time_value.value() if time_known.isChecked() else 0.0
