"""Search, focus and reveal settings without owning preference persistence."""

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtWidgets import QWidget

from ui.settings_support import SettingTarget, match_setting_targets
from ui.widgets.action_feedback import flash_border


class SettingsSearchMixin:
    """Navigate to lazily constructed settings controls."""

    def _search_changed(self, text: str) -> None:
        words = text.casefold().split()
        self._matches = match_setting_targets(self._targets, words)
        self._search_model.setStringList([target.caption for target in self._matches])
        self._empty_search.setVisible(bool(words and not self._matches))
        if self._matches:
            self._completer.complete()
        else:
            self._completer.popup().hide()

    def _open_first_result(self) -> None:
        if self._matches:
            self._go_to_target(self._matches[0])

    def _open_result(self, caption: str) -> None:
        target = next((item for item in self._targets.values() if item.caption == caption), None)
        if target is not None:
            self._go_to_target(target)

    def _go_to_target(self, target: SettingTarget) -> None:
        with QSignalBlocker(self._search):
            self._search.clear()
        self._search_changed('')
        self._select_category(target.category)
        target = self._targets[(target.category, target.label)]
        if target.disclosure is not None:
            target.disclosure.set_expanded(True)
        self._pending_focus = target
        self._focus_timer.start(0)

    def _reveal(self) -> None:
        target, self._pending_focus = self._pending_focus, None
        if target is None or target.control is None or self._active_category != target.category:
            return
        if self._search.text() == target.caption:
            self._search.clear()
        self._panels[target.category].ensureWidgetVisible(target.control, 12, 16)
        row = target.control.parentWidget()
        if row is not None and row.property('settingsRole') == 'row':
            self._highlight(row)
        target.control.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _highlight(self, row: QWidget | None) -> None:
        if self._highlighted is not None:
            self._highlighted.setProperty('settingsFocus', False)
            self._highlighted.style().unpolish(self._highlighted)
            self._highlighted.style().polish(self._highlighted)
        self._highlighted = row
        if row is not None:
            row.setProperty('settingsFocus', True)
            row.style().unpolish(row)
            row.style().polish(row)
            flash_border(row)

    def focus_bscan_settings(self) -> None:
        self._go_to_target(SettingTarget('颜色映射', 'bscan', self._bscan_cmap_combo))
