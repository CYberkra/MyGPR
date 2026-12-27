# -*- coding: utf-8 -*-
"""标题栏按钮鼠标命中回归测试（真实例化主窗口）。

回归背景：OutputPanel 改造把右列容器 ``_right_area``（有实体的全高
widget，顶部 48px 标题栏留白由 widgetLayout 的 margin 承担）挂进根布局，
它创建于 titleBar 之后、z-order 压过标题栏右半——最小化/最大化/关闭
按钮的鼠标事件被裸容器吞掉（UIA invoke 有效、鼠标点击无效）。
修复：``_build_ui`` 末尾 ``titleBar.raise_()``。

本测试用 ``QApplication.widgetAt`` 断言三个按钮中心的最上层 widget 都
落在 titleBar 内；变异验证（手动 ``_right_area.raise_()`` 模拟回归）证明
该断言对 z-order 敏感。
"""
import pytest

pytest.importorskip('PyQt6')

from PyQt6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture
def window(qapp, monkeypatch, tmp_path, request, close_main_window):
    import ui.main_window as mw
    # 控制器置 None：不启动后端线程，纯 UI 组装
    for name in ('BackendController', 'ProjectController',
                 'ProcessingController', 'InterpretationController',
                 'DeliveryController'):
        monkeypatch.setattr(mw, name, None)
    # 文件树打桩为裸 QWidget：本测试只验标题栏 z-order，不需要树；
    # 且 offscreen 下 qfluentwidgets TreeWidget 与其他用例的树实例
    # 交替走原生窗口生命周期会触发库级 access violation（同
    # tests/test_file_tree.py fixture 注释记载的库级缺陷）
    from PyQt6.QtCore import pyqtSignal
    from PyQt6.QtWidgets import QWidget

    class _FileTreeStub(QWidget):
        """主窗口/接线器对文件树面板的全部调用点的 no-op 桩。"""
        line_selected = pyqtSignal(str)
        line_process_requested = pyqtSignal(str)
        line_delete_requested = pyqtSignal(list)
        delivery_focus_requested = pyqtSignal(str)
        artifact_focus_requested = pyqtSignal(str, str)
        artifact_delete_requested = pyqtSignal(str, str)
        processing_package_requested = pyqtSignal(str, str)

        def set_settings_manager(self, _settings):
            pass
        def apply_page(self, _name):
            pass
        def set_artifacts(self, _artifacts):
            pass
        def set_spatial_results(self, _results):
            pass
        def set_reports(self, _packages):
            pass

    monkeypatch.setattr(mw, 'FileTreePanel', _FileTreeStub)
    warm_pages = getattr(request, 'param', True)
    from ui.settings_manager import SettingsManager
    settings = SettingsManager(str(tmp_path / 'window-settings.json'))
    with monkeypatch.context() as construction:
        if not warm_pages:
            # Suppress automatic warmup only during construction; tests may
            # then exercise the real startup scheduling method explicitly.
            construction.setattr(mw.MyGPRMainWindow, '_start_warmup', lambda _self: None)
        w = mw.MyGPRMainWindow(settings=settings)
    if warm_pages:
        w.ensure_pages_ready()   # 非首屏页为预热构造，测试需显式确保全部就位
    # 开屏画面是与主窗口同位的独立 frameless 窗口（自带一套 TitleBar），
    # SPLASH_DURATION_MS(600ms) 未到时 QApplication.widgetAt 会命中它而不是
    # 主窗口按钮。构造提速把 __init__ 压到 600ms 以内后这个竞态在快机器上
    # 稳定复现（Linux offscreen 首挂）。本测试只验主窗口标题栏 z-order，
    # 显式关闭开屏以去掉时间依赖。
    w.splashScreen.close()
    w.show()
    qapp.processEvents()
    yield w
    close_main_window(w)


def test_titlebar_buttons_receive_mouse(window):
    """三个标题栏按钮中心的最上层 widget 必须是按钮自身（落在 titleBar 内）。"""
    for attr in ('minBtn', 'maxBtn', 'closeBtn'):
        btn = getattr(window.titleBar, attr)
        hit = QApplication.widgetAt(btn.mapToGlobal(btn.rect().center()))
        assert hit is not None and window.titleBar.isAncestorOf(hit), (
            f'{attr} 中心命中最上层 widget '
            f'{type(hit).__name__ if hit is not None else None}，'
            '不在 titleBar 内——标题栏被遮挡，鼠标点击将被吞'
        )


def test_effects_choice_is_searchable_immediate_and_survives_reload(window, monkeypatch, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QRadioButton
    from ui import constants, motion
    from ui.settings_manager import SettingsManager

    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    page = window._page('settingsInterface')
    window._goto_page('settingsInterface')
    assert 'appearance' not in page._panels
    page._search.setText('轻量')
    page._search.textEdited.emit('轻量')
    page._open_first_result()
    # On Qt offscreen the closed completer can still be the active window.
    window.activateWindow()
    qapp.processEvents()
    assert page._active_category == 'appearance'
    light = page.findChild(QRadioButton, 'settingsEffectsLight')
    full = page.findChild(QRadioButton, 'settingsEffectsFull')
    assert light.isChecked() and motion.is_lightweight()
    QTest.mouseClick(full, Qt.MouseButton.LeftButton)
    assert full.isChecked() and not motion.is_lightweight()
    try:
        QTest.mouseClick(light, Qt.MouseButton.LeftButton)
        assert light.isChecked() and motion.is_lightweight()
        assert SettingsManager(window.settings.settings_file).get('effects_mode') == 'light'
        assert page.settings()['effects_mode'] == 'light'
        target = window.settings.get('theme')
        window._theme_button.click()
        assert window.settings.get('theme') != target
        assert window._theme_reveal.frame.isNull()
        with monkeypatch.context() as save:
            save.setattr(window.settings, 'save', lambda: False)
            QTest.mouseClick(full, Qt.MouseButton.LeftButton)
        assert light.isChecked() and light.hasFocus() and motion.is_lightweight()
        assert '未保存' in page._status.text()
        assert page.settings()['effects_mode'] == window.settings.get('effects_mode') == 'light'
        QTest.keyClick(light, Qt.Key.Key_Right)
        assert full.isChecked() and full.hasFocus() and motion.effects_enabled()
        assert SettingsManager(window.settings.settings_file).get('effects_mode') == 'full'
        window._theme_button.click()
        assert window._theme_reveal.isVisible()
    finally:
        motion.set_effects_mode(constants.EFFECTS_FULL)


def test_selected_navigation_text_contrasts_with_rendered_track(window, qapp, monkeypatch):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QPalette
    from tests.test_design_tokens import _contrast
    from ui import motion

    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    nav = window._top_nav
    for _ in range(2):
        window._theme_button.click()
        qapp.processEvents()
        item = nav.currentItem()
        foreground = item.palette().color(QPalette.ColorRole.ButtonText).name()
        # Sample the padding inside the pill, after both translucent layers.
        pos = item.mapTo(window, QPoint(9, item.height() // 2))
        frame = window.grab().toImage()
        background = frame.pixelColor(pos * frame.devicePixelRatio()).name()
        assert _contrast(foreground, background) >= 4.5, (foreground, background)


def test_theme_shortcut_preserves_page_and_failed_save_does_not_start_wipe(window, monkeypatch, qapp):
    from qfluentwidgets import isDarkTheme
    from ui import constants, motion
    from ui import motion
    motion.set_effects_mode('full')
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    page = window.stackedWidget.currentWidget()
    stack_style = window.stackedWidget.styleSheet()
    title_style = window.titleBar.styleSheet()
    dark = isDarkTheme()
    target = constants.THEME_LIGHT if dark else constants.THEME_DARK
    with monkeypatch.context() as save:
        save.setattr(window.settings, 'commit', lambda _values: False)
        window._theme_button.click()
    assert isDarkTheme() == dark
    assert window._theme_reveal.isHidden()
    window._theme_button.click()
    assert window._theme_reveal.isVisible()
    assert window.settings.get('theme') == target
    assert window._page('settingsInterface').settings()['theme'] == target
    assert window.stackedWidget.currentWidget() is page
    assert window.stackedWidget.styleSheet() == stack_style
    assert window.titleBar.styleSheet() != title_style
    window._theme_reveal.dismiss()
    window._goto_page('processingInterface')
    window._theme_button.click()
    assert window._theme_reveal.height() == constants.NAV_TOP_BAR_HEIGHT
    assert isDarkTheme() == dark
    window._theme_reveal.dismiss()


def test_hidden_theme_updates_coalesce_before_first_paint(window, monkeypatch, qapp):
    from qfluentwidgets import isDarkTheme
    from ui import motion

    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    processing = window._page('processingInterface')
    view = processing._workspace.primary_view()
    assert not view.isVisible()
    seen = []
    apply = view.apply_theme

    def record(dark):
        seen.append(dark)
        apply(dark)

    monkeypatch.setattr(view, 'apply_theme', record)
    initial = isDarkTheme()
    for _ in range(3):
        window._theme_button.click()
    assert seen == []
    assert window._theme_reveal.isHidden()
    window._goto_page('processingInterface')
    qapp.processEvents()
    assert view.isVisible() and view._dark is not initial
    assert seen == [not initial]
    window._theme_button.click()
    assert seen == [not initial, initial]
    window._goto_page('projectInterface')
    window._goto_page('processingInterface')
    assert seen == [not initial, initial]


def test_cancel_unsaved_annotation_keeps_window_open(window):
    from unittest.mock import patch

    with patch.object(window.page_coordinator.project, 'confirm_interpretation_close',
                      return_value=False), patch.object(window.settings, 'save') as save:
        assert not window.close()
        assert window.isVisible()
        save.assert_not_called()


def test_long_error_keeps_side_actions_clear(window, qapp):
    from qfluentwidgets import InfoBar

    window.resize(1200, 700)
    path = 'D:/Projects/' + 'UAV_GPR_Survey_2026_L05_processed_' * 5 + 'L05.h5'
    window._infobar('error', '导入测线失败', path, 30000)
    qapp.processEvents()
    bar = window.stackedWidget.findChild(InfoBar)
    assert bar.width() <= window.stackedWidget.width() - 440
    assert bar.contentLabel.text().replace('\n', '') == path
    from PyQt6.QtCore import QCoreApplication, QEvent

    bar.closeButton.click()
    QCoreApplication.sendPostedEvents(bar, QEvent.Type.DeferredDelete)
    assert bar not in window.stackedWidget.findChildren(InfoBar)


def test_destination_long_path_and_focus(window, monkeypatch):
    from qfluentwidgets import LineEdit, MessageBoxBase, TextEdit
    from ui.dialogs import ask_project_destination

    path = 'D:/Projects/' + 'UAV_GPR_Survey_2026_L05_processed_' * 5

    def inspect(box):
        box.widget.adjustSize()
        try:
            current = box.findChild(TextEdit)
            assert current.isReadOnly() and current.toPlainText() == path
            assert box.widget.width() < 700
            assert box.focusWidget() is box.findChild(LineEdit)
            return 0
        finally:
            box.deleteLater()

    monkeypatch.setattr(MessageBoxBase, 'exec', inspect)
    assert ask_project_destination(window, path) is None


def test_top_navigation_receives_mouse(window, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    # Data-dependent routes are gated until a project has lines.
    window._page('projectInterface').set_project_info(type('Summary', (), {'name': 'Test'})())
    window._page('projectInterface').set_lines([type('Line', (), {'line_id': 'L01'})()])
    for key in ('projectInterface', 'processingInterface', 'projectInterface'):
        track = window._top_nav_track
        center = track.mapTo(window, track.rect().center())
        assert abs(center.x() - window.rect().center().x()) <= 1
        item = window._top_nav.items[key]
        hit = QApplication.widgetAt(item.mapToGlobal(item.rect().center()))
        assert hit is item or item.isAncestorOf(hit), (key, type(hit).__name__)
        QTest.mouseClick(item, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert window.stackedWidget.currentWidget() is window.pages[key]


@pytest.mark.parametrize('window', [False], indirect=True)
def test_early_navigation_imports_and_wires_deferred_pages_once(window, qapp):
    from types import SimpleNamespace
    from unittest.mock import patch

    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from ui.main_window import PlaceholderPage

    assert set(window.pages) == {'projectInterface', 'settingsInterface'}
    assert window._agent_drawer is not None
    project = window._page('projectInterface')
    project.set_project_info(SimpleNamespace(project_id='P', name='Test'))
    project.set_lines([SimpleNamespace(line_id='L01')])
    item = window._top_nav.items['processingInterface']
    assert item.isEnabled()
    with patch.object(window.page_coordinator, 'connect_all',
                      wraps=window.page_coordinator.connect_all) as connect:
        QTest.mouseClick(item, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert len(window.pages) == 5
        assert all(not isinstance(page, PlaceholderPage) for page in window.pages.values())
        assert window.stackedWidget.currentWidget() is window.pages['processingInterface']
        connect.assert_called_once_with()
        window.ensure_pages_ready()
        qapp.processEvents()
        connect.assert_called_once_with()


@pytest.mark.parametrize('window', [False], indirect=True)
@pytest.mark.parametrize('outcome', ['ready', 'failed'])
def test_early_navigation_while_backend_pending_does_not_rewire_after_outcome(
        window, qapp, outcome):
    from unittest.mock import Mock, patch

    from PyQt6.QtCore import QObject, pyqtSignal
    from ui.main_window import PlaceholderPage

    class PendingBackend(QObject):
        backend_ready = pyqtSignal()
        backend_failed = pyqtSignal(str)

        def __init__(self, parent):
            super().__init__(parent)
            self.job_bridge = None
            self.shutdown = Mock()

    backend = PendingBackend(window)
    window.backend_controller = backend
    backend.backend_ready.connect(window._on_backend_ready)
    backend.backend_failed.connect(window._on_backend_failed)
    window._set_backend_ready(False)
    window._start_warmup()
    qapp.processEvents()
    assert set(window.pages) == {'projectInterface', 'settingsInterface'}
    assert not getattr(window, '_warmup_scheduled', False)

    with patch.object(window.page_coordinator, 'connect_all',
                      wraps=window.page_coordinator.connect_all) as connect:
        # The task tab is available while data pages are waiting for the backend.
        project = window.pages['projectInterface']
        window.output_panel._jobs_tab.click()
        qapp.processEvents()
        assert window.output_panel._current_tab == 'jobs'
        assert window.output_panel.is_open()
        assert window.stackedWidget.currentWidget() is project
        window.ensure_pages_ready()
        assert window._pages_warmed
        assert len(window.pages) == 5
        assert all(not isinstance(page, PlaceholderPage) for page in window.pages.values())
        assert window.stackedWidget.currentWidget() is project
        connect.assert_called_once_with()

        if outcome == 'ready':
            backend.backend_ready.emit()
        else:
            backend.backend_failed.emit('controlled initialization failure')
        qapp.processEvents()
        window.ensure_pages_ready()
        qapp.processEvents()
        connect.assert_called_once_with()
        assert window._backend_ready is (outcome == 'ready')
        assert window.stackedWidget.currentWidget() is project
        assert window.output_panel._jobs_tab.isEnabled()


def test_startup_navigation_includes_agent_and_aliases_home_to_project(window):
    assert 'homeInterface' not in window._top_nav.items
    assert 'agentInterface' not in window._top_nav.items
    assert window.stackedWidget.count() == 5
    assert window._agent_drawer is not None
    assert window._agent_drawer.isHidden()
    assert not window._agent_btn.isHidden()
    window._goto_page('agentInterface')
    assert not window._agent_drawer.isHidden()
    window._set_agent_drawer_open(False, remember=False)
    window._goto_page('homeInterface')
    assert window.stackedWidget.currentWidget() is window.pages['projectInterface']
    assert window._page('homeInterface') is window._page('projectInterface').startup


def test_agent_drawer_slides_without_squeezing_the_editor(window, qapp, monkeypatch):
    from ui import motion
    from ui import motion
    motion.set_effects_mode('full')
    monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
    window._set_agent_drawer_open(True)
    anim = window._agent_drawer_anim
    anim.setCurrentTime(48)
    qapp.processEvents()
    drawer = window._agent_drawer
    width = drawer._requirement.width()
    assert drawer.width() == 360
    assert 0 < drawer.parentWidget().width() < drawer.width()
    for opened in (False, True, False, True):
        window._set_agent_drawer_open(opened)
        assert window._agent_drawer_anim is anim
        anim.setCurrentTime(45)
        qapp.processEvents()
        assert drawer._requirement.width() == width
    anim.setCurrentTime(anim.duration())
    assert drawer.isVisible() and drawer.width() == drawer.parentWidget().width()
    monkeypatch.setattr(motion, 'animations_enabled', lambda: False)
    window._set_agent_drawer_open(False)
    assert drawer.isHidden() and drawer.parentWidget().isHidden()


def test_agent_floats_only_when_docking_would_crush_the_page(window, qapp, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    monkeypatch.setattr("ui.motion.animations_enabled", lambda: False)
    window.setMinimumSize(800, 450)
    window.resize(890, 470)
    window._set_agent_drawer_open(True, remember=False)
    qapp.processEvents()
    viewport = window._agent_viewport
    host = viewport.parentWidget()
    assert viewport.shade.isVisible()
    assert host.layout().contentsMargins().right() == 0
    assert window.stackedWidget.width() > 720
    assert viewport.shade.geometry().right() + 1 == viewport.x()
    QTest.mouseClick(viewport.shade, Qt.MouseButton.LeftButton)
    assert not viewport.isVisible() and not viewport.shade.isVisible()
    window._set_agent_drawer_open(True, remember=False)
    window.resize(1260, 740)
    qapp.processEvents()
    assert not viewport.shade.isVisible()
    assert host.layout().contentsMargins().right() == viewport.width() == 360
    window.resize(905, 530)
    qapp.processEvents()
    assert viewport.shade.isVisible() and viewport.height() == host.height()
    editor = window._agent_drawer._requirement
    editor.setFocus()
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    assert not window._agent_drawer_open
    assert not viewport.shade.isVisible()


def test_agent_apply_rejection_clears_success_feedback(window, monkeypatch):
    from types import SimpleNamespace
    from tests.test_ui_r2_contracts import _agent_project, _agent_plan
    drawer = window._agent_drawer
    drawer.set_projects([_agent_project()])
    drawer.set_plan(_agent_plan())
    warnings = []
    fake = SimpleNamespace(append_agent_steps=lambda *a: False)
    monkeypatch.setattr(window, '_ensure_processing_page', lambda: fake)
    monkeypatch.setattr(window, '_infobar', lambda kind, *args: warnings.append(kind))
    button = drawer._step_cards[0]._apply_button
    button.click()
    assert button.text() == '加入'
    drawer._apply_all_btn.click()
    assert drawer._apply_all_btn.text() == '全部加入处理链'
    assert warnings == ['warning', 'warning']
    fake.append_agent_steps = lambda *a: True
    button.click()
    assert '已加入' in button.text() and warnings[-1] == 'success'
    fake.append_agent_steps = lambda *a: False
    button.click()
    assert button.text() == '加入' and warnings[-1] == 'warning'


def test_empty_workspace_disables_data_navigation_with_reason(window):
    item = window._top_nav.items['processingInterface']
    assert not item.isEnabled()
    assert '项目' in item.toolTip()
    assert not window._file_tree_panel.isVisible()
    assert item.isHidden()
    assert not window._top_nav.items['settingsInterface'].isHidden()
    assert 'jobsInterface' not in window._top_nav.items
    assert 'deliveryInterface' not in window._top_nav.items
    assert window._file_tree_btn.isHidden()


def test_processing_uses_its_workspace_resource_button(window):
    from types import SimpleNamespace
    project = window._page('projectInterface')
    project.set_project_info(SimpleNamespace(project_id='P1', name='Test'))
    project.set_lines([SimpleNamespace(line_id='L01')])
    assert not window._top_nav.items['processingInterface'].isHidden()
    window._goto_page('processingInterface')
    assert window._file_tree_btn.isVisible()
    window._goto_page('projectInterface')
    assert window._file_tree_btn.isVisible()


def test_future_split_views_receive_preferences_once(window, monkeypatch):
    from ui.widgets.bscan_view import BScanView
    view = BScanView(window)
    wired = []
    monkeypatch.setattr(window, '_wire_bscan_preferences',
                        lambda owner: wired.extend(owner.findChildren(BScanView)))
    processing = window._page('processingInterface')
    processing.bscan_view_created.emit(view)
    processing.bscan_view_created.emit(view)
    assert wired == [view]


def test_startup_and_close_use_existing_project_commands(window, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    created = Mock()
    opened = Mock()
    monkeypatch.setattr(window, '_show_new_project_dialog', created)
    monkeypatch.setattr(window, '_open_project_dialog', opened)
    project = window._page('projectInterface')
    project.startup.new_btn.click()
    project.startup.open_btn.click()
    created.assert_called_once_with()
    opened.assert_called_once_with()
    controller = SimpleNamespace(close_current=Mock())
    monkeypatch.setattr(window, 'project_controller', controller)
    monkeypatch.setattr(window.page_coordinator, 'require_project', lambda: True)
    project.close_project_requested.emit()
    controller.close_current.assert_called_once_with()


def test_project_switch_updates_name_even_when_both_projects_are_empty(window):
    from types import SimpleNamespace
    page = window._page('projectInterface')
    page.set_project_info(SimpleNamespace(project_id='A', name='First'))
    page.set_project_info(SimpleNamespace(project_id='B', name='Second'))
    assert 'Second' in window._project_switch_btn.text()


def test_missing_last_project_leaves_startup_with_specific_reason(window, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr('ui.controllers.recent_projects_controller.run_command',
                        lambda command, **kwargs: command.execute())
    missing = str(tmp_path / 'moved-project')
    window.settings.set('recent_projects', [missing])
    monkeypatch.setattr(window, 'project_controller', SimpleNamespace(open_project=Mock()))
    window._backend_ready = True
    window._last_project_restored = False
    window._restore_last_project()
    assert window._page('projectInterface').workspace_state() == 'startup'
    assert missing in window._page('homeInterface')._startup_error.text()


class TestOutputPanelSplitter:
    """输出面板 QSplitter 分配回归（问题：面板拖不动/一拖就消失）。

    根因：上格宿主 min hint 透传 QStackedWidget「所有页最大 min」（实测
    835 > splitter 总高），QSplitter 永远把下格压到自身最小；且下格 min
    hint 随收/展变化（37↔97）触发 invalidate 重算洗掉显式分配。
    修复：_PageHostWidget 覆写 min hint 固定 300 + OutputPanel content
    min 归零（面板 min hint 恒定）。
    """

    def test_content_host_min_hint_is_capped(self, window):
        """上格宿主 min hint 必须是固定上限，而非页面栈全页最大 min。"""
        import ui.main_window as mw
        host = window._v_splitter.widget(0)
        assert host.minimumSizeHint().height() == mw._CONTENT_HOST_MIN_H
        stacked_min = window.stackedWidget.minimumSizeHint().height()
        assert stacked_min > host.minimumSizeHint().height(), (
            '页面栈全页最大 min 应大于宿主上限，否则覆写无意义')

    def test_output_panel_min_hint_stable_across_toggle(self, window):
        """收/展切换时面板 min hint 恒定（invalidate 重算才不会洗掉分配）。"""
        panel = window.output_panel
        h_open = panel.minimumSizeHint().height()
        panel.set_open(False)
        h_closed = panel.minimumSizeHint().height()
        panel.set_open(True)
        h_reopen = panel.minimumSizeHint().height()
        assert h_open == h_closed == h_reopen, (
            f'min hint 随开合变化：open={h_open} closed={h_closed} '
            f'reopen={h_reopen}')

    @pytest.mark.parametrize('light', [False, True])
    def test_short_window_floats_existing_jobs_without_resizing_the_plot(self, window, qapp,
                                                                         monkeypatch, light):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        from ui import motion

        monkeypatch.setattr(motion, 'animations_enabled', lambda: True)
        monkeypatch.setattr(motion, '_mode', 'light' if light else 'full')
        window.setMinimumSize(820, 450)
        window.resize(883, 469)
        window.activateWindow()
        window._goto_page('processingInterface')
        panel = window.output_panel
        panel.set_open(False)
        panel.append_log('before the resize')
        jobs = panel.job_table()
        jobs.upsert_job('a', 'import line')
        jobs.set_status('a', 'running')
        jobs.update_progress('a', 42, 100, 'computing')
        window.settings.set('output_panel_height', 232)
        qapp.processEvents()
        table = jobs.context_table()
        height = window._v_splitter.sizes()[0]
        assert panel.surface.compact and panel.surface.isHidden()
        QTest.mouseClick(panel.activity, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert panel.is_open() and panel.surface.isVisible()
        assert panel.surface._expansion.isVisible() == (not light)
        assert window._v_splitter.sizes()[0] == height
        assert table.currentRow() == 0 and table.horizontalHeader().isHidden()
        assert table.viewport().rect().contains(table.visualItemRect(table.item(0, 0)))
        assert table.cellWidget(0, jobs._COL_ACTION).control.isVisible()
        panel.activity.setFocus()
        QTest.keyClick(panel.activity, Qt.Key.Key_Escape)
        assert panel.surface.isHidden() and not panel.is_open()
        panel._on_tab_clicked('log')
        assert panel.surface.isVisible() and 'before the resize' in panel._log_edit.toPlainText()
        panel.show_jobs()
        window.resize(1280, 815)
        qapp.processEvents()
        qapp.processEvents()
        assert not panel.surface.compact and panel.surface.isHidden()
        assert table.horizontalHeader().isVisible() and table.currentRow() == 0
        assert panel.isAncestorOf(table) and panel.is_open()
        assert window._v_splitter.sizes()[1] == 232
        window.resize(883, 469)
        qapp.processEvents()
        assert window.settings.get('output_panel_height') == 232
        assert panel.surface.isVisible()
        QTest.mouseClick(window._top_nav.items['settingsInterface'], Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert window.stackedWidget.currentWidget() is window._page('settingsInterface')
        assert panel.surface.isHidden() and not panel.is_open()

    def test_drag_from_collapsed_beats_queued_height_and_saves_last_size(self, window, monkeypatch):
        from PyQt6.QtTest import QTest

        panel = window.output_panel
        panel.set_open(False)
        sp = window._v_splitter
        total = sum(sp.sizes())
        saves = []
        monkeypatch.setattr(window.settings, 'save', lambda: saves.append(True))
        for height in (142, 155, 165, 182, 203):
            sp.setSizes([total - height, height])
            window._on_output_splitter_moved(total - height, 1)
        QTest.qWait(260)
        assert panel.is_open() and sp.sizes()[1] == 203
        assert window.settings.get('output_panel_height') == 203
        assert len(saves) <= 2

    def test_output_panel_height_assignable_and_sticky(self, window, qapp):
        """setSizes 显式分配下格高度必须生效且在事件排空后保持。"""
        from PyQt6.QtCore import QTimer
        from PyQt6.QtTest import QTest
        panel = window.output_panel
        panel.set_open(True)
        # 启动/展开会排队恢复保存高度；先处理这些零延迟回调，再模拟
        # 用户拖动，避免 Linux 事件顺序让恢复值覆盖本测试的显式分配。
        QTest.qWait(1)
        sp = window._v_splitter
        total = sum(sp.sizes())
        sp.setSizes([total - 260, 260])
        qapp.processEvents()
        assert sp.sizes()[1] >= 240, f'显式分配被驳回: {sp.sizes()}'

        sticky = []
        QTimer.singleShot(30, lambda: sticky.append(sp.sizes()[1]))
        # processEvents 不等 timer；processEvents + sleep 交替让 30ms 计时器到期
        for _ in range(10):
            qapp.processEvents()
            qapp.thread().msleep(15)
        assert sticky and sticky[0] >= 240, (
            f'事件排空后高度丢失（重算洗掉）: {sticky}')


def test_agent_drawer_animation_reversal_and_reduced_motion(window, monkeypatch):
    from PyQt6.QtCore import QVariantAnimation
    from PyQt6.QtTest import QSignalSpy, QTest

    from ui import motion
    motion.set_effects_mode('full')
    monkeypatch.setattr("ui.motion.animations_enabled", lambda: True)
    window._set_agent_drawer_open(False, remember=False)
    window._set_agent_drawer_open(True, remember=False, animate=True)
    QTest.qWait(35)
    assert window._agent_drawer_open
    window._toggle_agent_drawer()
    assert not window._agent_drawer_open
    window._toggle_agent_drawer()
    finished = QSignalSpy(window._agent_drawer_anim.finished)
    if window._agent_drawer_anim.state() == QVariantAnimation.State.Running:
        assert finished.wait(2000)
    assert window._agent_drawer_open
    assert not window._agent_drawer.isHidden()
    assert window._agent_drawer.width() == 360
    assert window._agent_drawer_anim.state() == QVariantAnimation.State.Stopped

    monkeypatch.setattr("ui.motion.animations_enabled", lambda: False)
    window._set_agent_drawer_open(False, remember=False, animate=True)
    assert window._agent_drawer.isHidden()
    assert not window._agent_drawer_open
    window._set_agent_drawer_open(True, remember=False, animate=True)
    assert not window._agent_drawer.isHidden()
    assert window._agent_drawer.width() == 360
