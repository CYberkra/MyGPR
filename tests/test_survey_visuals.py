"""Paint-only startup and empty-state artwork must leave business UI available."""
import pytest

pytest.importorskip('qfluentwidgets')

from PyQt6.QtCore import QAbstractAnimation, Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QWidget

from ui import constants, motion


@pytest.mark.parametrize("reduced", [False, True])
def test_survey_art_stops_when_hidden_and_obeys_motion_preference(qapp, monkeypatch, reduced):
    from ui.widgets.survey_art import SurveyStack
    monkeypatch.setattr(motion, 'animations_enabled', lambda: not reduced)
    stack = SurveyStack()
    stack.show()
    qapp.processEvents()
    assert stack.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert stack.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert (stack.reveal.state() == QAbstractAnimation.State.Running) != reduced
    if not reduced:
        stack.reveal.setCurrentTime(100)
        middle = stack.grab().toImage()
        stack.reveal.setCurrentTime(stack.reveal.duration())
        assert stack.grab().toImage() != middle
    assert stack.reveal.progress == 1
    stack.hide()
    stack.show()
    stack.hide()
    assert stack.reveal.state() == QAbstractAnimation.State.Stopped
    stack.deleteLater()


def test_splash_animation_stays_inside_existing_startup_budget(qapp, monkeypatch):
    from ui.widgets.survey_art import SurveySplash
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    host.resize(720, 520)
    splash = SurveySplash(QIcon(constants.APP_ICON_PATH), host)
    assert not splash._deadline.isActive()
    dismissed = []
    splash.dismissed.connect(lambda: dismissed.append(True))
    host.show()
    qapp.processEvents()
    assert splash._deadline.isActive()
    assert 0 < splash.reveal.duration() <= constants.SPLASH_DURATION_MS
    splash.reveal.setCurrentTime(100)
    mid = splash.grab().toImage()
    splash.reveal.setCurrentTime(splash.reveal.duration())
    assert mid != splash.grab().toImage()
    assert not splash.isVisible()
    assert dismissed == [True]
    assert not splash._deadline.isActive()
    splash.close()
    assert splash.reveal.state() == QAbstractAnimation.State.Stopped
    host.close()
    host.deleteLater()


def test_welcome_layers_begin_after_splash_without_delaying_input(qapp, monkeypatch):
    from ui.widgets.survey_art import SurveySplash, SurveyStack

    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    host.splashScreen = SurveySplash(QIcon(constants.APP_ICON_PATH), host)
    stack = SurveyStack(host)
    host.show()
    assert stack.reveal.state() == QAbstractAnimation.State.Paused
    host.splashScreen.close()
    assert stack.reveal.state() == QAbstractAnimation.State.Running
    host.hide()
    assert stack.reveal.state() == QAbstractAnimation.State.Stopped
    host.deleteLater()


def test_first_input_dismisses_splash_and_reaches_native_control(qapp, monkeypatch):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QPushButton
    from ui.widgets.survey_art import SurveySplash
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    button = QPushButton('Open', host)
    splash = SurveySplash(QIcon(constants.APP_ICON_PATH), host)
    clicks = []
    button.clicked.connect(clicks.append)
    host.show()
    assert splash.isVisible()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert not splash.isVisible() and len(clicks) == 1
    host.close()
    host.deleteLater()


def test_small_empty_overlay_gives_priority_to_text(qapp):
    from qfluentwidgets import FluentIcon
    from ui.widgets.empty_state import EmptyStateOverlay
    host = QWidget()
    empty = EmptyStateOverlay(host, icon=FluentIcon.PHOTO, title='No section',
                              hint='Select input', illustration='profile')
    host.resize(500, 360)
    host.show()
    qapp.processEvents()
    assert empty._illustration.isVisible()
    host.resize(320, 92)
    qapp.processEvents()
    assert not empty._illustration.isVisible()
    assert not empty._icon_label.isVisible()
    assert empty.rect().contains(empty._title_label.geometry())
    assert empty.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    host.close()
    host.deleteLater()


@pytest.fixture(autouse=True)
def full_motion_mode(monkeypatch):
    # These component tests exercise full animations explicitly, not app defaults.
    from ui import constants, motion
    monkeypatch.setattr(motion, '_mode', constants.EFFECTS_FULL)
