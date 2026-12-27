"""Task status, focus and button feedback are independent of animation timing."""
import pytest

pytest.importorskip('qfluentwidgets')

from PyQt6.QtCore import QAbstractAnimation, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from ui import motion
from ui.widgets.output_panel import OutputPanel


def test_task_island_tracks_real_jobs_and_not_batch_rows(qapp, monkeypatch):
    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    panel = OutputPanel()
    panel.resize(820, 300)
    panel.set_open(False)
    panel.show()
    qapp.processEvents()
    island = panel.activity
    table = panel.job_table()
    assert island.isHidden()
    table.upsert_job('one', 'First')
    table.upsert_job('two', 'Second')
    table.add_batch('both', ['one', 'two'])
    table.set_status('two', 'running')
    table.update_progress('two', 3, 4, '')
    table.update_progress('one', 1, 2, '')
    assert 'Second' in island.accessibleName()
    assert '75%' in island.accessibleName()
    assert island.isVisible() and not panel.is_open()
    panel.job_controls._filter.setCurrentIndex(2)  # ended jobs only
    island.setFocus()
    QTest.keyClick(island, Qt.Key.Key_Space)
    assert panel.is_open() and panel._current_tab == 'jobs'
    assert 'running' in panel.job_controls._filter.currentData()
    assert not table.context_table().isRowHidden(table._rows['two'])
    assert table.context_table().currentRow() == table._rows['two']
    table.set_status('two', 'completed')
    assert 'First' in island.accessibleName()
    assert '排队' in island.accessibleName()
    table.set_status('one', 'running')
    table.update_progress('one', 1, 0, '')
    assert '%' not in island.accessibleName()
    table.set_status('one', 'failed')
    assert island.isHidden()
    assert '1 失败' in panel._jobs_tab.text()
    panel.close()
    panel.deleteLater()


def test_reopening_jobs_keeps_empty_actions_and_unknown_totals_hidden(qapp):
    from qfluentwidgets import ProgressBar
    panel = OutputPanel()
    table = panel.job_table()
    table.upsert_job('one', 'First')
    table.upsert_job('two', 'Second')
    table.set_status('one', 'failed')
    table.set_status('two', 'running')
    table.update_progress('two', 12, 0, '')
    panel.show_jobs()
    panel.resize(800, 320)
    panel.show()
    qapp.processEvents()
    actions = table.context_table().findChildren(QPushButton)
    bars = table.context_table().findChildren(ProgressBar)
    assert [button.text() for button in actions if button.isVisible()] == ['取消']
    assert not any(bar.isVisible() for bar in bars)
    table.update_progress('two', 0, 4, '')
    assert sum(bar.isVisible() for bar in bars) == 1
    assert '0%' in panel.activity.accessibleName()
    table.upsert_job('two', 'Updated')
    assert 'Updated' in panel.activity.accessibleName()
    panel.close()
    panel.deleteLater()


@pytest.mark.parametrize('rebuild', [False, True])
def test_log_dissolve_does_not_keep_log_text_or_cover_new_messages(qapp, monkeypatch, rebuild):
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    panel = OutputPanel()
    panel.resize(750, 260)
    panel.show()
    for i in range(4):
        panel.append_log(f'line {i}')
    if rebuild:
        panel.apply_theme(True)
    qapp.processEvents()
    panel.clear_log()
    assert panel._log_edit.toPlainText() == '' and not panel._entries
    layer = panel._log_edit.viewport()._dissolve
    assert layer.isVisible()
    assert len({line.y() for line in layer.lines}) == 4
    assert layer.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    layer.animation.setCurrentTime(120)
    panel.grab()
    panel.append_log('new message')
    assert layer.isHidden() and 'new message' in panel._log_edit.toPlainText()
    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    panel.clear_log()
    assert layer.isHidden()
    panel.close()
    panel.deleteLater()


def test_task_island_reverses_without_restarting_on_each_trace(qapp, monkeypatch):
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    panel = OutputPanel()
    panel.show()
    qapp.processEvents()
    island = panel.activity
    table = panel.job_table()
    table.upsert_job('one', 'First')
    table.set_status('one', 'running')
    island.morph.setCurrentTime(100)
    for index in range(50):
        table.update_progress('one', index, 100, '')
    assert island.morph.currentTime() == 100
    before = island.extent
    island.grab()
    table.set_status('one', 'cancelled')
    assert island.extent == pytest.approx(before)
    island.morph.setCurrentTime(40)
    table.upsert_job('two', 'Second')
    island.morph.setCurrentTime(island.morph.duration())
    assert island.extent == 1.
    assert 'Second' in island.accessibleName()
    assert island.isVisible()
    panel.hide()
    assert island.morph.state() == QAbstractAnimation.State.Stopped
    panel.deleteLater()


@pytest.mark.parametrize('reduced', [False, True])
def test_action_rebounds_without_moving_hit_target(qapp, monkeypatch, reduced):
    from ui.widgets.action_feedback import bind_rebound, flash_border
    monkeypatch.setattr(motion, 'animations_enabled', lambda: not reduced)
    parent = QWidget()
    row = QHBoxLayout(parent)
    button = QPushButton('Confirm', parent)
    row.addWidget(button)
    bind_rebound(button)
    bind_rebound(button)
    clicks = []
    button.clicked.connect(clicks.append)
    parent.show()
    qapp.processEvents()
    start = button.geometry()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    effect = button.graphicsEffect()
    assert effect.isEnabled() == (not reduced)
    border = flash_border(parent)
    if not reduced:
        effect.animation.setCurrentTime(90)
        assert border.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        parent.grab()
        assert flash_border(parent) is border
        effect.animation.setCurrentTime(effect.animation.duration())
    assert parent.childAt(start.center()) is button
    assert button.geometry() == start and len(clicks) == 1
    assert not effect.isEnabled()
    parent.close()
    parent.deleteLater()


def test_pressed_and_rebound_frames_differ_on_real_fluent_button(qapp, monkeypatch):
    from qfluentwidgets import PushButton
    from ui.widgets.action_feedback import bind_rebound
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    parent = QWidget()
    row = QHBoxLayout(parent)
    button = PushButton('Select', parent)
    button.setFixedSize(180, 36)
    row.addWidget(button)
    bind_rebound(button)
    parent.show()
    qapp.processEvents()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    animation = button.graphicsEffect().animation
    animation.setCurrentTime(0)
    pressed = parent.grab().toImage()
    animation.setCurrentTime(82)
    rebound = parent.grab().toImage()
    assert pressed != rebound
    animation.setCurrentTime(animation.duration())
    assert parent.grab().toImage() != pressed
    parent.close()
    parent.deleteLater()


@pytest.fixture(autouse=True)
def full_motion_mode(monkeypatch):
    # These component tests exercise full animations explicitly, not app defaults.
    from ui import constants, motion
    monkeypatch.setattr(motion, '_mode', constants.EFFECTS_FULL)
