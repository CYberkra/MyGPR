"""No animation may take input, delay a route or outlive its owner."""
import pytest

pytest.importorskip('qfluentwidgets')
from PyQt6.QtCore import QAbstractAnimation, QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QPushButton, QWidget

from ui import motion


def test_light_mode_settles_live_effects_and_keeps_progress_and_selection(qapp, monkeypatch):
    from PyQt6.QtWidgets import QProgressBar
    from ui.widgets.activity_island import ActivityIsland
    from ui.widgets.action_feedback import flash_border
    from ui.widgets.segment_tabs import SlimSegment
    from ui.widgets.theme_reveal import ThemeReveal

    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    tabs = SlimSegment(host, navigation=True)
    tabs.addItem('a', 'A')
    tabs.addItem('b', 'B')
    tabs.setCurrentItem('a')
    host.show()
    qapp.processEvents()
    motion.set_effects_mode('full')
    island = ActivityIsland(host)
    reveal = ThemeReveal(host)
    try:
        island.set_activity('42', '导入', 'running', 37)
        border = flash_border(tabs)
        reveal.capture(host.rect(), True)
        reveal.play()
        assert reveal.isVisible() and border.isVisible()
        motion.set_effects_mode('light')
        assert reveal.isHidden() and reveal.frame.isNull()
        assert border.isHidden() and flash_border(tabs) is None
        assert island.extent == 1. and '37%' in island.accessibleName()
        island.set_activity('', '', '', -1)
        assert island.isHidden()
        tabs.setCurrentItem('b')
        assert 0 < tabs.slideAni.duration() < 150
        assert tabs.currentRouteKey() == 'b'
        bar = QProgressBar(host)
        motion.animate_progress(bar, 70)
        assert bar._motion_anim.duration() <= 120
        monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
        motion.animate_progress(bar, 100)
        assert bar.value() == 100
        motion.set_effects_mode('full')
        assert not motion.effects_enabled()
    finally:
        motion.set_effects_mode('full')
        host.close()
        host.deleteLater()


def test_liquid_navigation_preserves_width_and_selects_immediately(qapp, monkeypatch):
    from ui.widgets.segment_tabs import SlimSegment
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    tabs = SlimSegment(navigation=True)
    for i, label in enumerate(('A', 'Longer location', 'C')):
        tabs.addItem(str(i), label)
    tabs.setCurrentItem('0')
    tabs.show()
    qapp.processEvents()
    tabs.setCurrentItem('1')
    assert tabs.currentRouteKey() == '1'
    tabs.slideAni.setCurrentTime(60)
    width = tabs.indicator_width()
    assert tabs.widget('0').width() < width < tabs.widget('1').width()
    tabs.setCurrentItem('2')
    assert tabs.indicator_width() == pytest.approx(width, abs=1)
    tabs.grab()
    tabs.hide()
    assert tabs.slideAni.state() == QAbstractAnimation.State.Stopped
    assert tabs.indicator_width() == tabs.widget('2').width()
    tabs.deleteLater()


def test_programmatic_hidden_route_has_no_marker_on_its_neighbour(qapp, monkeypatch):
    from ui.widgets.segment_tabs import SlimSegment

    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    tabs = SlimSegment(navigation=True)
    for key in ('project', 'processing', 'settings'):
        tabs.addItem(key, key)
    tabs.widget('processing').hide()
    tabs.setCurrentItem('project')
    tabs.show()
    try:
        qapp.processEvents()
        tabs.setCurrentItem('processing')
        assert tabs.currentRouteKey() == 'processing'
        assert tabs.indicator_width() == 0
        assert tabs.slideAni.state() == QAbstractAnimation.State.Stopped
        tabs.grab()
        tabs.setCurrentItem('settings')
        assert tabs.slideAni.state() == QAbstractAnimation.State.Stopped
        assert tabs.indicator_width() == tabs.widget('settings').width()
        assert tabs.slideAni.value() == tabs.widget('settings').x()
    finally:
        tabs.close()
        tabs.deleteLater()


@pytest.mark.parametrize('dark', [True, False])
def test_mirror_releases_frame_on_input_or_finish(qapp, monkeypatch, dark):
    from ui.widgets.theme_reveal import ThemeReveal
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    host.resize(640, 400)
    button = QPushButton('Test', host)
    button.setGeometry(275, 185, 90, 30)
    host.show()
    qapp.processEvents()
    reveal = ThemeReveal(host)
    first_paints = []
    paint = reveal.paintEvent

    def record(event):
        if reveal.frame.isNull():
            first_paints.append(reveal.width())
        paint(event)

    monkeypatch.setattr(reveal, 'paintEvent', record)
    for stop in ('input', 'finished', 'resize'):
        region = QRect(0, 30, 640, 370)
        reveal.capture(region, dark)
        assert first_paints.pop() == 8 and reveal.isHidden()
        reveal.play()
        assert reveal.isVisible() and reveal.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert host.childAt(button.geometry().center()) is button
        reveal.animation.setCurrentTime(reveal.animation.duration() // 2)
        assert 0 < reveal.width() < region.width()
        assert region.contains(reveal.geometry())
        reveal.grab()
        if stop == 'input':
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        elif stop == 'finished':
            reveal.animation.setCurrentTime(reveal.animation.duration())
        else:
            host.resize(720, 400)
            qapp.processEvents()
        assert reveal.isHidden()
        assert reveal.frame.isNull()
        assert reveal.animation.state() == QAbstractAnimation.State.Stopped
    host.close()
    host.deleteLater()


def test_theme_snapshot_skipped_when_disabled_or_oversized(qapp, monkeypatch):
    from ui.widgets.theme_reveal import ThemeReveal
    host = QWidget()
    host.show()
    qapp.processEvents()
    reveal = ThemeReveal(host)
    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    reveal.capture(host.rect(), True)
    reveal.play()
    assert reveal.isHidden() and reveal.frame.isNull()
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    assert not reveal.fits(QRect(0, 0, 5000, 4000))
    host.close()
    host.deleteLater()


@pytest.fixture(autouse=True)
def full_motion_mode(monkeypatch):
    # These component tests exercise full animations explicitly, not app defaults.
    from ui import constants, motion
    monkeypatch.setattr(motion, '_mode', constants.EFFECTS_FULL)
