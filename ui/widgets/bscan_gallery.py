# -*- coding: utf-8 -*-
"""独立的 BScanGallery 总览墙。处理工作台使用 BScanWorkspace。

仅显示调用方显式传入的数据源。卡片头部标识步骤和当前源，图区保留
完整的 BScanView 缩略图。点击或用键盘选取后关闭，Esc 取消。
"""
from PyQt6.QtCore import QPropertyAnimation, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (QDialog, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout,
                             QLabel, QScrollArea, QSizePolicy, QVBoxLayout,
                             QWidget)
from qfluentwidgets import FluentIcon as FIF

from ui import motion
from ui.design_tokens import color, radius, rgba
from ui.widgets.bscan_view import BScanView
from ui.widgets.elided_caption import ElidedCaptionLabel
from ui.widgets.empty_state import EmptyStateOverlay

_MIN_CARD_H = 200           # 卡最小高（总览工具低于结果网格 320，守可读下限）
_MIN_CARD_W = 240           # 列宽最小值（Q3 视觉走查下限）
_MAX_COLUMNS = 4            # 列数上限（1/2/3/4 档）
_FADE_MS = 200
_STAGGER_MS = 36
_PLACEHOLDER_TEXT = '预览尚未生成'   # 预览异步回填未到的占位文案（测试有断言）


class _GalleryCard(QWidget):
    """单张总览卡：真实 BScanView 缩略图 + 步序徽章 + 名称 + 当前角标。

    整卡可点（mousePressEvent 左键 → sig_clicked(key)）；hover 仅淡描边；
    当前卡 2px border_focus 描边 + 右上「当前」角标（令牌与结果网格
    _sel_qss 同规格）。
    """

    sig_clicked = pyqtSignal(str)          # 卡 key（= 数据源 key）

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._key = ''
        self._current = False
        self.setObjectName('galleryCard')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumSize(_MIN_CARD_W, _MIN_CARD_H)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._apply_qss()

        body = QVBoxLayout(self)
        body.setContentsMargins(8, 10, 8, 8)
        body.setSpacing(8)
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        self._badge = QLabel(self)
        self._badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._name = ElidedCaptionLabel(self)
        self._corner = QLabel('当前', self)
        header.addWidget(self._badge)
        header.addWidget(self._name, 1)
        header.addWidget(self._corner)
        body.addLayout(header)
        self._canvas = QWidget(self)
        self._canvas.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._canvas.setMinimumHeight(120)
        canvas_layout = QVBoxLayout(self._canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        self._view = BScanView(self._canvas, with_colorbar=False)
        self._view.set_title_visible(False)     # 卡头已是唯一信息源
        self._view.set_thumbnail_mode(True)     # 缩略图墙：不画轴、不挂全屏钮
        canvas_layout.addWidget(self._view, 1)
        body.addWidget(self._canvas, 1)
        self._placeholder = QLabel(_PLACEHOLDER_TEXT, self._canvas)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._style_overlays()

    # ------------------------------------------------------------ 样式
    def _apply_qss(self) -> None:
        """常态/hover/当前三态描边：2px 常宽（transparent 占位防布局跳）。"""
        r = radius('md')
        border = color("border_focus") if self._current else 'transparent'
        hover = border if self._current else rgba("primary", 0.4)
        self.setStyleSheet(
            f'#galleryCard{{border:2px solid {border}; border-radius:{r}px;'
            f'background:{color("surface_card")};}}'
            f'#galleryCard:hover{{border-color:{hover};}}'
            f'#galleryCard:focus{{border:2px dashed {color("border_focus")};}}')

    def _style_overlays(self) -> None:
        """徽章/角标/占位提示的令牌色（主题切换经 apply_theme 重刷）。"""
        pill = radius('sm')
        self._badge.setStyleSheet(
            f'QLabel{{color:{color("text_secondary")};'
            f'background:{color("bg_subtle")};'
            f'border-radius:{pill}px;padding:2px 7px;}}')
        self._corner.setStyleSheet(
            f'QLabel{{color:{color("text_inverse")};'
            f'background:{color("primary")};'
            f'border-radius:{pill}px;padding:2px 7px;}}')
        self._placeholder.setStyleSheet(
            f'color:{color("text_muted")};'
            f'border:1px dashed {color("border_default")};'
            f'border-radius:{radius("sm")}px;')
        self._name.setStyleSheet(f'color:{color("text_primary")}; font-weight:600;')

    # ------------------------------------------------------------ 数据
    def set_source(self, source: dict, index: int) -> None:
        """灌入数据源：key/标题/步序徽章/bundle（None → 占位提示）。"""
        source = dict(source or {})
        self._key = str(source.get('key', ''))
        title = str(source.get('title', ''))
        self._name.setText(title)
        self.setAccessibleName(title)
        self.setToolTip(title)
        # 步序徽章：原始数据槽位 = 「输入」，其余按步序 1..n
        self._badge.setText('输入' if index == 0 else str(index))
        bundle = source.get('bundle')
        if bundle is not None:
            self._view.set_bundle(bundle)
            self._view.show()
            self._placeholder.setVisible(False)
        else:
            # 预览异步回填未到（自动弹画廊与预览回填有时序窗）：
            # 空画布无骨架无提示像故障 → muted 虚线占位（如实告知）
            self._view.clear()
            self._view.hide()
            self._placeholder.setVisible(True)

    def set_current(self, current: bool) -> None:
        """当前主区源：2px 描边 + 「当前」角标。"""
        self._current = bool(current)
        self._corner.setVisible(self._current)
        self.setAccessibleDescription('当前' if self._current else '')
        self._apply_qss()

    # ------------------------------------------------------------ 事件
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() == Qt.MouseButton.LeftButton and self._key:
            self.sig_clicked.emit(self._key)
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if self._key and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.sig_clicked.emit(self._key)
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._layout_overlays()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().showEvent(event)
        self._layout_overlays()

    def _layout_overlays(self) -> None:
        """预览尚未返回时，仅显示卡片自己的占位提示。"""
        self._placeholder.setGeometry(self._canvas.rect())

    @pyqtSlot()
    def start_fade(self):
        if motion.effects_enabled():
            motion.start_effect(self._fade_anim)
        else:
            self.finish_fade()

    @pyqtSlot()
    def finish_fade(self):
        self.graphicsEffect().setEnabled(False)

    def apply_theme(self, dark: bool) -> None:
        """主题切换重刷令牌色（主窗 findChildren 鸭子类型遍历；幂等）。"""
        del dark    # 令牌经 design_tokens 按当前主题取值，与结果网格同款
        self._apply_qss()
        self._style_overlays()


class BScanGallery(QDialog):
    """总览墙：动态列数卡片网格；单击整卡 → sig_pick(key) 并关闭。"""

    sig_pick = pyqtSignal(str)      # 宿主接 → on_gallery_pick 语义不变

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle('总览墙 — 打开的数据源')
        self.setModal(False)
        self._sources: list = []
        self._current_key = ''
        self._cards: list = []

        self._body = QWidget(self)
        self._grid = QGridLayout(self._body)
        self._grid.setContentsMargins(12, 12, 12, 12)
        self._grid.setSpacing(12)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setWidget(self._body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._scroll)
        # 空状态：居中引导（源数为 0 时网格区不铺卡）
        self._empty = EmptyStateOverlay(
            self._scroll, icon=FIF.PHOTO, title='暂无打开的数据源', illustration='profile',
            hint='选择测线或运行处理链后，此处展示原始数据与各步结果')
        self._empty.setVisible(True)
        self.setMinimumSize(max(420, _MIN_CARD_W + 48), 360)

    # ------------------------------------------------------------ 数据
    def set_sources(self, sources: list, current_key: str = '') -> None:
        """数据源清单 + 当前主区源 key → 重建卡片墙（含错峰淡入）。"""
        self._sources = [dict(s) for s in (sources or [])]
        self._current_key = str(current_key or '')
        self._rebuild()

    def _rebuild(self) -> None:
        for card in self._cards:
            # 先停错峰淡入动画再销毁：动画运行中目标被删是 Qt 侧
            # access violation 的经典来源（teardown 竞态）
            fade = getattr(card, '_fade_anim', None)
            if fade is not None:
                card._fade_timer.stop()
                try:
                    fade.stop()
                except RuntimeError:
                    pass
            self._grid.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        self._cards = []
        # 列拉伸先全清：QGridLayout 的 setColumnStretch 会跨重排残留
        # （列数从 4 档回落时空列仍按旧 stretch 分走宽度——结果网格教训）
        for col in range(_MAX_COLUMNS):
            self._grid.setColumnStretch(col, 0)
        n = len(self._sources)
        self._empty.setVisible(n == 0)
        if n == 0:
            return
        cols = self._columns_for(n)
        for index, source in enumerate(self._sources):
            card = _GalleryCard(self._body)
            card.set_source(source, index)
            card.set_current(str(source.get('key', '')) == self._current_key)
            card.sig_clicked.connect(self._on_pick)
            row, col = divmod(index, cols)
            self._grid.addWidget(card, row, col)
            self._cards.append(card)
            self._start_fade(card, index)
        for col in range(cols):
            self._grid.setColumnStretch(col, 1)
        self.resize(max(640, cols * 260), 520)

    @staticmethod
    def _columns_for(n: int) -> int:
        """列数档位：n<=1→1；2→2；3→3；>=4→4（验收矩阵 1/3/5/8/12）。"""
        if n <= 1:
            return 1
        if n == 2:
            return 2
        if n == 3:
            return 3
        return 4

    def _start_fade(self, card: _GalleryCard, index: int) -> None:
        """Limit staggering to the first row and release compositing after entry."""
        if not motion.effects_enabled():
            return
        effect = QGraphicsOpacityEffect(card)
        effect.setOpacity(0.0)
        card.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b'opacity', card)
        anim.setDuration(_FADE_MS)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.finished.connect(card.finish_fade)
        card._fade_anim = anim
        # Bind a Qt receiver directly: Python may collect a closure's defaults
        # before a pending deleteLater destroys this card and its timer.
        timer = QTimer(card)
        timer.setSingleShot(True)
        timer.timeout.connect(card.start_fade)
        timer.start(min(index, _MAX_COLUMNS) * _STAGGER_MS)
        card._fade_timer = timer

    # ------------------------------------------------------------ 事件
    def _on_pick(self, key: str) -> None:
        """单击整卡：把该源送回主区（宿主接 sig_pick）并关闭。

        语义同旧版 on_gallery_pick 路径：设当前源 → 可见性规则换入主区。
        """
        self.sig_pick.emit(str(key))
        self.close()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------ 测试口
    def cards(self) -> list:
        """当前卡片清单（测试断言用）。"""
        return list(self._cards)

    def apply_theme(self, dark: bool) -> None:
        """主题切换：逐卡重刷令牌色（幂等，隐藏弹窗被遍历命中也安全）。"""
        for card in self._cards:
            card.apply_theme(dark)
