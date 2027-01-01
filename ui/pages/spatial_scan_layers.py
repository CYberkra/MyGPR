"""Opt-in schematic overlays, sharing the existing C-scan source and slider."""
from __future__ import annotations

from PyQt6.QtCore import QSignalBlocker, QTimer, Qt
from PyQt6.QtWidgets import QApplication, QGridLayout
from qfluentwidgets import CaptionLabel, Slider, SwitchButton

from ui import constants


def _empty_track_count(tracks):
    return sum(1 for track in tracks if not getattr(track, 'points', ()))


class SpatialScanLayersMixin:
    def _build_scan_controls(self, card, layout):
        controls = QGridLayout()
        controls.setHorizontalSpacing(constants.CARD_SPACING)
        controls.setColumnStretch(1, 1)
        layout.addLayout(controls)

        def toggle(row, name, tip):
            switch = SwitchButton(card)
            switch.setAccessibleName(name)
            switch.setToolTip(tip)
            controls.addWidget(CaptionLabel(name, card), row, 0)
            controls.addWidget(switch, row, 1, 1, 2)
            return switch

        def percent(row, name, minimum, value, tip):
            slider = Slider(Qt.Orientation.Horizontal, card)
            slider.setRange(minimum, 100)
            slider.setValue(value)
            slider.setAccessibleName(name)
            slider.setToolTip(tip)
            label = CaptionLabel(f'{value}%', card)
            label.setMinimumWidth(36)
            controls.addWidget(CaptionLabel(name, card), row, 0)
            controls.addWidget(slider, row, 1)
            controls.addWidget(label, row, 2)
            return slider, label

        self._3d_fence_switch = toggle(0, 'B扫栅栏', '沿勾选轨迹显示相对采样剖面，纵向不代表深度')
        self._3d_fence_opacity_slider, self._3d_fence_opacity_label = percent(
            1, '栅栏透明度', 15, 88, '数值越大，栅栏越不透明')
        self._3d_shared_vmax_switch = toggle(
            2, '统一色标', '所有栅栏共用显示样本绝对值的第 98 百分位，关闭后按测线分别缩放')
        self._3d_shared_vmax_switch.setChecked(True)
        self._3d_slice_switch = toggle(3, '水平切片', '显示当前 C 扫切片，沿用其颜色范围')
        self._3d_slice_slider, self._3d_slice_label = percent(
            4, '切片层位', 0, 50, '与 C 扫层位同步，百分比不代表物理深度')

    def _connect_scan_controls(self):
        for switch in (self._3d_fence_switch, self._3d_slice_switch):
            switch.checkedChanged.connect(self._scan_options_changed)
        self._3d_fence_opacity_slider.valueChanged.connect(self._set_fence_opacity)
        self._3d_shared_vmax_switch.checkedChanged.connect(
            lambda _: self._sync_scan_layers(update_slice=False))
        # Fluent Slider calls setValue for every mouse move, even with tracking off.
        self._scan_seek_timer = QTimer(self)
        self._scan_seek_timer.setSingleShot(True)
        self._scan_seek_timer.setInterval(65)
        self._scan_seek_timer.timeout.connect(
            lambda: self._cscan_slider.setValue(self._3d_slice_slider.value()))
        self._3d_slice_slider.valueChanged.connect(self._seek_scan_position)
        self._cscan_slider.valueChanged.connect(self._mirror_scan_position)
        self._mirror_scan_position(self._cscan_slider.value())
        self._scan_options_changed()

    def _seek_scan_position(self, value):
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self._3d_slice_label.setText(f'{value}%')
            self._scan_seek_timer.start()
        else:
            self._cscan_slider.setValue(value)

    def _mirror_scan_position(self, value):
        self._scan_seek_timer.stop()
        with QSignalBlocker(self._3d_slice_slider):
            self._3d_slice_slider.setValue(value)
        self._3d_slice_label.setText(f'{value}%')

    def _set_fence_opacity(self, value):
        self._3d_fence_opacity_label.setText(f'{value}%')
        self._3d_view.scan_layers.set_opacity(value / 100.0)

    def _scan_options_changed(self):
        fence = self._3d_fence_switch.isChecked()
        self._3d_fence_opacity_slider.setEnabled(fence)
        self._3d_shared_vmax_switch.setEnabled(fence)
        self._3d_slice_slider.setEnabled(self._3d_slice_switch.isChecked())
        self._sync_scan_layers(request=True)

    def _sync_scan_layers(self, *, request=False, update_slice=True):
        """Only a user action or entering the view can start an asynchronous read."""
        scene = self._3d_view
        scene._ignored_scan_tracks = _empty_track_count(self._tracks)
        layers = scene.scan_layers
        fence = self._3d_fence_switch.isChecked()
        horizontal = self._3d_slice_switch.isChecked()
        if not (fence or horizontal):
            scene.clear_scan_layers()
            return
        if not scene.isVisible() or self._closed:
            return
        if not self._cscan_matrices:
            if request and self._checked_tracks() and self._cscan_pending_key is None:
                self._request_cscan_preview()
                return
            scene.clear_scan_layers()
            scene.scan_notice('正在读取测线…' if self._cscan_pending_key else '暂无可用测线')
            return
        from ui.pages.spatial_cscan import (
            _common_time_window_ns, _finite_positive, cscan_axis_compatible,
        )

        meta = self._cscan_meta
        compatible = cscan_axis_compatible(
            {lid: meta.get(lid) or {} for lid in self._cscan_matrices})
        common = _common_time_window_ns(meta)
        fractions = {}
        for lid in self._cscan_matrices:
            window = _finite_positive((meta.get(lid) or {}).get('time_window_ns'))
            if not compatible or (common and not window):
                scene.clear_scan_layers()
                scene.scan_notice('测线轴不兼容，请分开选择')
                return
            fractions[lid] = window / common if common else 1.0

        if not scene.scan_ready():
            return
        notices = []
        if fence:
            scene.show_scan_fences(self._cscan_matrices, fractions,
                                   self._3d_shared_vmax_switch.isChecked(),
                                   self._3d_fence_opacity_slider.value() / 100.0)
            if layers.fence_item is None:
                notices.append('无可用栅栏')
        else:
            layers.clear_fences()
        payload = self._cscan_last_payload
        if horizontal and not update_slice and layers.slice_item is not None:
            return
        pending_slice = getattr(self, '_cscan_pending_slice_frac', None)
        level = self._cscan_slider.value() / 100.0
        payload_matches_level = (
            payload is not None
            and (
                'slice_frac' not in payload
                or abs(float(payload['slice_frac']) - level) <= 1e-6
            )
        )
        if horizontal and scene.scan_grid_compatible and payload_matches_level:
            scene.show_scan_slice(payload, level, self._cscan_view._image.getLevels(),
                                  self._cscan_view._cmap.getLookupTable())
        else:
            layers.clear_slice()
        if horizontal:
            if not scene.scan_grid_compatible:
                notices.append('切片与轨迹坐标不兼容')
            elif pending_slice is not None and not payload_matches_level:
                notices.append(f'正在计算层位 {self._cscan_slider.value()}%…')
            elif layers.slice_item is None:
                notices.append('当前层位无有效切片')
            else:
                notices.append(f'层位 {self._cscan_slider.value()}%')
        scene.scan_notice(' · '.join(notices))
