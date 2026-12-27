"""Fold only the painted surfaces of small cards. Never duplicate controls."""
import pytest

pytest.importorskip('qfluentwidgets')
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QLineEdit, QVBoxLayout, QWidget

from ui import motion
from ui.widgets.collapsible_card import CollapsibleCard


@pytest.fixture
def fold(qapp, monkeypatch):
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    host.resize(380, 410)
    layout = QVBoxLayout(host)
    card = CollapsibleCard('Properties', collapsed=True)
    layout.addWidget(card)
    layout.addStretch()
    field = QLineEdit('0.12')
    card.body_layout().addWidget(field)
    for i in range(4):
        label = QLabel(f'Row {i}')
        label.setFixedHeight(36)
        card.body_layout().addWidget(label)
    host.show()
    qapp.processEvents()
    yield card, field
    host.close()
    host.deleteLater()


def test_fold_reuses_one_frame_on_reversal_then_releases_it(fold, qapp):
    card, field = fold
    card.set_collapsed(False)
    card._animation.setCurrentTime(70)
    qapp.processEvents()
    layer = card._body.fold
    assert layer.isVisible() and not layer.frame.isNull()
    assert layer.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert 0 < layer.height() < card.body_height()
    initial = layer.frame.cacheKey()
    card.grab()
    card.set_collapsed(True)
    assert initial == layer.frame.cacheKey()
    card._animation.setCurrentTime(card._animation.duration())
    assert card._body.isHidden()
    assert layer.isHidden() and layer.frame.isNull()
    assert field.text() == '0.12'


@pytest.mark.parametrize('skip', ['large', 'sensitive', 'reduced', 'restore'])
def test_fold_skips_capture_when_inappropriate(fold, qapp, monkeypatch, skip):
    card, field = fold
    if skip == 'reduced':
        monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    elif skip == 'sensitive':
        field.setEchoMode(QLineEdit.EchoMode.Password)
    elif skip == 'large':
        field.setMinimumHeight(6000)
    card.set_collapsed(False, animate=skip != 'restore')
    assert card._body.fold.frame.isNull()
    assert card._body.fold.isHidden()
    card.hide()
    assert not card._animating


def test_fold_drops_stale_content_on_theme_change_and_hide(fold, qapp):
    card, _ = fold
    card.set_collapsed(False)
    card._animation.setCurrentTime(90)
    qapp.processEvents()
    layer = card._body.fold
    assert not layer.frame.isNull()
    card.apply_theme(True)
    assert layer.frame.isNull()
    card.set_collapsed(True)
    card.hide()
    assert layer.frame.isNull()
    assert card.is_collapsed()


@pytest.mark.parametrize('animate', [True, False])
def test_scroll_column_keeps_expanded_fields_reachable(qapp, monkeypatch, animate):
    from ui.page_scaffold import make_scroll_column

    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    scroll, column = make_scroll_column(300)
    scroll.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    scroll.resize(300, 185)
    try:
        card = CollapsibleCard('Properties', collapsed=True)
        column.addWidget(card)
        for _ in range(6):
            field = QLineEdit()
            field.setFixedHeight(34)
            card.body_layout().addWidget(field)
        column.addWidget(CollapsibleCard('Next', collapsed=True))
        scroll.show()
        qapp.processEvents()
        card.set_collapsed(False, animate=animate)
        if animate:
            card._animation.setCurrentTime(card._animation.duration())
        for _ in range(3):
            qapp.processEvents()
        assert card._body.height() >= card.body_height()
        assert field.geometry().bottom() < card._body.height()
        assert scroll.verticalScrollBar().maximum() > 0
        field.hide()
        old_height = card._body.height()
        for _ in range(3):
            qapp.processEvents()
        assert card._body.height() < old_height
    finally:
        scroll.close()
        scroll.deleteLater()


def test_group_surface_does_not_flicker_on_hover_or_reenable(qapp):
    from ui.page_scaffold import make_card
    from ui.design_tokens import color
    card, _ = make_card('Tools')
    card.setEnabled(False)
    card.setEnabled(True)
    card.isHover = True
    card._updateBackgroundColor()
    assert card.backgroundColor.name() == color('surface_card')
    assert card.backgroundColorAni.state() == card.backgroundColorAni.State.Stopped
    card.deleteLater()


@pytest.fixture(autouse=True)
def full_motion_mode(monkeypatch):
    # These component tests exercise full animations explicitly, not app defaults.
    from ui import constants, motion
    monkeypatch.setattr(motion, '_mode', constants.EFFECTS_FULL)
