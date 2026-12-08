"""设置页 B 扫预览接线桥。

把设置页预览的跨页接线从 ``ProjectChain`` 和 ``SettingsPage`` 中拆出，
避免两个已有大文件继续触碰项目的债务预算上限。
"""
from __future__ import annotations

from typing import Any


class SettingsPreviewBridge:
    """混入 ``SettingsPage`` 的预览包设置入口。"""

    _preview: Any

    def set_preview_bundle(self, bundle: Any) -> None:
        self._preview.set_preview_bundle(bundle)

    def set_original_preview_bundle(self, bundle: Any) -> None:
        self._preview.set_original_preview_bundle(bundle)


def connect_processing_preview(co: Any, chain: Any) -> None:
    processing = co.page('processingInterface')
    signal = getattr(processing, 'current_preview_changed', None)
    if hasattr(signal, 'connect'):
        signal.connect(
            lambda project_id, line_id, bundle: on_processing_preview_changed(
                co, chain, project_id, line_id, bundle
            )
        )


def on_processing_preview_changed(
    co: Any, chain: Any, project_id: Any, line_id: Any, bundle: Any
) -> None:
    if (not chain.current_line_id
            or str(project_id) != str(co.current_project_id() or '')
            or str(line_id) != chain.current_line_id):
        return
    set_preview(co, bundle)


def _settings_page(co: Any) -> Any | None:
    try:
        return co.page('settingsInterface')
    except KeyError:
        # Focused test harnesses may not register the settings page.
        return None


def set_preview(co: Any, bundle: Any) -> None:
    settings = _settings_page(co)
    setter = getattr(settings, 'set_preview_bundle', None)
    if callable(setter):
        setter(bundle)


def set_original_preview(co: Any, bundle: Any) -> None:
    settings = _settings_page(co)
    setter = getattr(settings, 'set_original_preview_bundle', None)
    if callable(setter):
        setter(bundle)


def clear_preview(co: Any) -> None:
    set_preview(co, None)
    set_original_preview(co, None)
