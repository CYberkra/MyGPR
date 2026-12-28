# -*- coding: utf-8 -*-
"""LevelsDialog — B-Scan 显示动态范围（色阶）设置弹窗。

处理页工具条已有低%/高% 两个 SpinBox，但主页 / 解释页的 B-Scan 没有；
与其每页再摆一排控件，不如收进视图右键菜单里的一枚弹窗（用户心智：
「这图的明暗不对 → 右键 → 色阶设置」）。

只改**显示**的 vmin/vmax（百分位裁切），绝不动数据本身。
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QVBoxLayout
from qfluentwidgets import DoubleSpinBox

from ui.page_scaffold import make_hint, style_dialog_actions

__all__ = ['LevelsDialog']

_HINT = '按图内灰度百分位设置显示范围，原始数据保持不变。'


class LevelsDialog(QDialog):
    """低/高百分位输入弹窗；``percentiles()`` 取结果，取消返回 None。"""

    def __init__(self, parent=None, p_low: float = 2.0,
                 p_high: float = 98.0) -> None:
        super().__init__(parent)
        self.setWindowTitle('色阶设置')
        self.setWindowModality(Qt.WindowModality.WindowModal)
        root = QVBoxLayout(self)
        self.setMinimumWidth(390)
        root.setContentsMargins(20, 20, 20, 16)
        root.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(10)
        self._low_spin = DoubleSpinBox(self)
        self._high_spin = DoubleSpinBox(self)
        for spin, value in ((self._low_spin, p_low), (self._high_spin, p_high)):
            spin.setRange(0.0, 100.0)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setValue(float(value))
            spin.setMinimumWidth(180)
            spin.setSuffix(' %')
        self._low_spin.setToolTip('低于该百分位的灰度被压到色阶最暗端')
        self._high_spin.setToolTip('高于该百分位的灰度被压到色阶最亮端')
        form.addRow('低百分位', self._low_spin)
        form.addRow('高百分位', self._high_spin)
        root.addLayout(form)

        self._hint = make_hint(_HINT, parent=self)
        self._hint.setWordWrap(True)
        self._low_spin.valueChanged.connect(self._clear_error)
        self._high_spin.valueChanged.connect(self._clear_error)
        root.addWidget(self._hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确定')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        style_dialog_actions(buttons)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ---------------------------------------------------------------- 结果
    def percentiles(self) -> tuple[float, float] | None:
        """确定的百分位；用户取消返回 None。"""
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        return float(self._low_spin.value()), float(self._high_spin.value())

    def _clear_error(self):
        if self._low_spin.value() < self._high_spin.value() and self._hint.text() != _HINT:
            self._hint.setText(_HINT)
            self._hint.set_hint_key('secondary')

    def _accept_if_valid(self) -> None:
        """低百分位必须严格小于高百分位，否则提示而非静默应用。"""
        low = float(self._low_spin.value())
        high = float(self._high_spin.value())
        if low >= high:
            self._hint.setText('低百分位必须小于高百分位（例如 2 / 98）')
            self._hint.set_hint_key('error')
            self._low_spin.setFocus()
            return
        self.accept()
