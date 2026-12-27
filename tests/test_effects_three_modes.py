import pytest

pytest.importorskip('PyQt6')
pytest.importorskip('qfluentwidgets')

from PyQt6.QtCore import QAbstractAnimation
from PyQt6.QtWidgets import QProgressBar, QRadioButton, QWidget

from ui import motion
from ui.pages.settings_page import SettingsPage
from ui.settings_manager import SettingsManager
from ui.widgets.segment_tabs import SlimSegment


def test_three_motion_preferences_persist(qapp, tmp_path):
    path = tmp_path / 'settings.json'
    settings = SettingsManager(str(path))
    assert settings.get('effects_mode') == 'light'
    page = SettingsPage()
    try:
        page.load_settings(settings.get_all())
        page.select_category('appearance')
        for mode, name in [('minimal', 'Minimal'), ('light', 'Light'), ('full', 'Full')]:
            assert settings.commit({'effects_mode': mode})
            page.load_settings(SettingsManager(str(path)).get_all())
            assert page.findChild(QRadioButton, 'settingsEffects' + name).isChecked()
            assert page.settings()['effects_mode'] == mode
    finally:
        page.deleteLater()


def test_minimal_keeps_basic_feedback_but_skips_selection_motion(qapp, monkeypatch):
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    tabs = SlimSegment(host, navigation=True)
    tabs.addItem('a', 'A')
    tabs.addItem('b', 'B')
    host.show()
    qapp.processEvents()
    try:
        motion.set_effects_mode('minimal')
        assert not motion.effects_enabled()
        tabs.setCurrentItem('b')
        assert tabs.currentRouteKey() == 'b'
        assert tabs.slideAni.state() == QAbstractAnimation.State.Stopped
        bar = QProgressBar(host)
        bar.setValue(0)
        motion.animate_progress(bar, 70)
        assert bar._motion_anim.duration() <= 120
        bar._motion_anim.setCurrentTime(bar._motion_anim.duration())
        assert bar.value() == 70
        motion.set_effects_mode('light')
        tabs.setCurrentItem('a')
        assert 0 < tabs.slideAni.duration() < 150
        motion.set_effects_mode('full')
        assert motion.effects_enabled()
    finally:
        motion.set_effects_mode('light')
        host.close()
        host.deleteLater()
