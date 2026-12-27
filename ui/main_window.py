# -*- coding: utf-8 -*-
"""MyGPRMainWindow(FluentWindow) 组装器（SPEC §6.1，style_spec §2 复刻）。

主窗口只做「创建 → 布局 → connect」：
    _init_window → _create_controllers → _create_pages
    → _build_ui → _connect_signals → _init_state

页面 / 控制器 / OutputPanel 均以 try/except 导入：缺失时页面降级为
PlaceholderPage（QLabel '页面建设中' 居中），controller / 面板为 None（connect 判空）。
"""
import logging
import os
import re
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QSplitter, QToolButton,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    DropDownPushButton, FluentIcon as FIF, FluentWindow, InfoBar, InfoBarPosition,
    NavigationItemPosition, LineEdit, PrimaryPushButton, PushButton,
    TransparentToolButton, isDarkTheme,
)
from qfluentwidgets.common.style_sheet import styleSheetManager

from ui import constants, design_tokens, file_dialogs, motion
from ui.icons import WorkbenchIcon
from ui.main_window_bscan_prefs import BScanPreferenceMixin
from ui.page_coordinator import PageCoordinator
from ui.qt_defer import defer_call
from ui.logger_config import setup_logger
from ui.settings_manager import SettingsManager
from ui.theme_helpers import apply_theme, control_palette, mono_font_families_qss
from ui.theme_qss import build_role_qss
from ui.widgets.action_feedback import bind_rebound
from ui.widgets.agent_viewport import AgentViewport
from ui.widgets.file_tree_panel import FileTreePanel
from ui.widgets.segment_tabs import SlimSegment
from ui.widgets.survey_art import SurveySplash
from ui.widgets.theme_reveal import ThemeReveal

logger = setup_logger('mygpr_window', 'logs/mygpr_window.log', level=logging.DEBUG)

# 上格宿主最小高：splitter 分配下限（页签条 36 + 页面区保底 ~260）。
# 不覆写时 minimumSizeHint 透传 QStackedWidget 的「所有页最大 min」
# （实测 835px > splitter 总高），QSplitter 永远把下格 OutputPanel 压到
# 自身最小——表现为输出面板拖不动/一拖就消失、页面区视觉补位；且布局
# 常驻溢出态，任何页面数据刷新引发的 min 抖动都会造成整窗闪动。
_CONTENT_HOST_MIN_H = 300


class _PageHostWidget(QWidget):
    """内容行宿主：min hint 不透传页面栈全页最大值（不可见页不钳制布局）。"""

    def minimumSizeHint(self):   # Qt 虚函数命名（CamelCase 是 Qt 约定，非本仓风格）
        return QSize(0, _CONTENT_HOST_MIN_H)


# ------------------------------------------------------------ 页面（[A4]/[A5] 提供，缺失降级占位）
def _import_page_class(module_path: str, class_name: str):
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except Exception as e:  # ImportError 及其他导入期异常 → 占位页
        logger.warning('页面 %s.%s 导入失败，使用占位页: %s', module_path, class_name, e)
        return None


HomePage = _import_page_class('ui.pages.home_page', 'HomePage')
ProjectPage = _import_page_class('ui.pages.project_page', 'ProjectPage')
AgentPage = _import_page_class('ui.pages.agent_page', 'AgentPage')
ProcessingPage = _import_page_class('ui.pages.processing_page', 'ProcessingPage')
InterpretationPage = _import_page_class('ui.pages.interpretation_page', 'InterpretationPage')
SpatialPage = _import_page_class('ui.pages.spatial_page', 'SpatialPage')
SettingsPage = _import_page_class('ui.pages.settings_page', 'SettingsPage')

# ------------------------------------------------------------ 控制器（[A3] 提供，缺失为 None）
def _import_controller_class(class_name: str):
    return _import_page_class(f'ui.controllers.{_camel_to_snake(class_name)}', class_name)


def _camel_to_snake(name: str) -> str:
    out = []
    for i, ch in enumerate(name):
        if ch.isupper() and i > 0:
            out.append('_')
        out.append(ch.lower())
    return ''.join(out)


BackendController = _import_controller_class('BackendController')
AgentController = _import_controller_class('AgentController')
ProjectController = _import_controller_class('ProjectController')
ProcessingController = _import_controller_class('ProcessingController')
InterpretationController = _import_controller_class('InterpretationController')
DeliveryController = _import_controller_class('DeliveryController')

# ------------------------------------------------------------ OutputPanel（底部输出面板，缺失为 None）
OutputPanel = _import_page_class('ui.widgets.output_panel', 'OutputPanel')


class PlaceholderPage(QWidget):
    """占位页：QLabel '页面建设中' 居中（A1 骨架阶段）。"""

    def __init__(self, title: str = '', parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel('页面建设中', self)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        if title:
            self.setToolTip(title)


class _ThemeOnShow(QObject):
    """One observer for hidden widgets. No pending references to deleted pages."""

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Show:
            widget.removeEventFilter(self)
            MyGPRMainWindow._apply_theme_to_widget(widget, isDarkTheme())
        return False


class MyGPRMainWindow(BScanPreferenceMixin, FluentWindow):
    """主窗口组装器（SPEC §6.1）。

    B-Scan 显示偏好（比例/轴单位/色标/色阶/增益/全屏几何）已随 2026-10-05
    的组件化拆分迁至 :class:`ui.main_window_bscan_prefs.BScanPreferenceMixin`
    —— 那是 17 个方法只服务一件事的最自洽一块，机制与 ``BScanView`` 拆成
    interaction / data / fullscreen 三块 mixin 相同。
    """

    _log_signal = pyqtSignal(str)   # 类级信号：跨线程日志安全转发

    # 首屏构造的页面（其余延后到首帧渲染后空闲分片预热，见 _warmup_next_page）。
    # project = 初始可见工作区；settings = 接线/状态回放必需（_connect_signals 取
    # theme_changed、_init_state 回放开局设置）。
    FIRST_PAINT_PAGES = ('projectInterface', 'settingsInterface')

    def __init__(self, settings: SettingsManager = None, parent=None):
        super().__init__(parent)
        self.settings = settings or SettingsManager()
        motion.set_effects_mode(self.settings.get('effects_mode', constants.DEFAULT_EFFECTS_MODE))
        self.spacing = constants.PAGE_SPACING
        self._restoring_settings = False
        self._theme_on_show = _ThemeOnShow(self)
        self.pages = {}             # objectName -> page widget

        # ---- 窗口自身状态 ----
        self._backend_ready = False
        self._backend_error_bar = None      # 后端初始化失败的常驻错误横幅

        self._init_window()
        self._create_controllers()
        self._create_pages()
        # 跨页业务信号链与运行态统一由 PageCoordinator 持有（任务 F 候选 1）
        self.page_coordinator = PageCoordinator(self)
        self._build_ui()
        self._setup_global_shortcuts()
        self._connect_signals()
        self._init_state()
        from PyQt6.QtWidgets import QApplication
        from ui.file_drop import FileDropFilter
        self.setAcceptDrops(True)
        self._file_drop_filter = FileDropFilter(self, self._import_dropped_file)
        QApplication.instance().installEventFilter(self._file_drop_filter)
        # 注入设置值到页面（设置页更改后下次启动生效）——依赖 project/spatial，
        # 二者属延后页，实际注入发生在预热收尾 _finish_warmup()。
        # 首屏后空闲分片构造剩余页面（启动提速：把 6 个非首屏页的构造挪出首帧）
        self._start_warmup()

    def _import_dropped_file(self, source: str) -> None:
        from qfluentwidgets import InfoBar

        if not self._backend_ready:
            InfoBar.warning(
                title='拖入导入',
                content='后端尚未初始化完成，请稍后再拖入测线文件。',
                parent=self)
            return
        if not self._current_project_id():
            InfoBar.warning(title='拖入导入', content='请先打开或新建项目。', parent=self)
            return
        project = self._page('projectInterface')
        if project is None:
            return
        if getattr(project, '_busy', False):
            InfoBar.warning(
                title='拖入导入',
                content='当前正在执行其他任务，请完成后再拖入测线。',
                parent=self)
            return
        if bool(getattr(getattr(project, '_summary', None), 'read_only', False)):
            InfoBar.warning(
                title='拖入导入',
                content='当前项目为只读状态，无法导入新测线。',
                parent=self)
            return
        if project.import_dropped_file(source):
            self.switchTo(project)
        else:
            InfoBar.warning(
                title='拖入导入',
                content='未能导入该文件，请确认文件格式受支持且路径可访问。',
                parent=self)

    def _inject_page_settings(self, changed: set[str] | None = None) -> None:
        """将已保存的默认值传给使用它们的页面。"""
        if changed is None or 'default_dielectric' in changed:
            project = self._page('projectInterface')
            if hasattr(project, 'set_default_dielectric'):
                project.set_default_dielectric(
                    self.settings.get('default_dielectric', constants.DEFAULT_DIELECTRIC))
        if changed is None or 'auto_prefetch_basemap' in changed:
            spatial = self._page('spatialInterface')
            if hasattr(spatial, 'set_auto_prefetch_enabled'):
                spatial.set_auto_prefetch_enabled(
                    bool(self.settings.get('auto_prefetch_basemap', True)))

    # ============================================================ 组装
    def _init_window(self) -> None:
        # Qt recreates a shown raster HWND when its first QOpenGLWidget arrives.
        # Reserve the surface type before showing the window; GL imports and
        # context creation remain lazy, and the main HWND survives first 3D use.
        from PyQt6.QtWidgets import QApplication
        if QApplication.platformName() == 'windows':
            from PyQt6.QtGui import QSurface
            self.winId()
            self.windowHandle().setSurfaceType(QSurface.SurfaceType.OpenGLSurface)
        self.setWindowTitle(constants.APP_NAME)
        # 切页零动画：库默认 PopUpAni 是新页从 76px 下方滑入（"上下跳变"）；
        # 透明度淡入方案对重页面（B-Scan/表格）要整页离屏渲染，切换时卡顿。
        # 苹果系专业工具（System Settings/Xcode）与 VS Code 均为瞬时切换。
        self.stackedWidget.setAnimationEnabled(False)
        # The horizontal shell has no inset navigation pane. Let the window
        # paint its own background instead of repolishing every page each
        # time Fluent changes the default stack's translucent corner.
        styleSheetManager.deregister(self.stackedWidget)
        self.stackedWidget.setStyleSheet('')
        # 禁用 Mica 亚克力背景：Win11 24H2 上浅色 Mica Backdrop 渲染失效，
        # 会导致标题栏/导航栏整片透明、透出桌面（浅色主题"基本不可用"的根因）。
        # 禁用后窗口使用工作台的主题底色，
        # 深浅主题都能稳定渲染，且在 Win10/Win11 各版本表现一致。
        self.setMicaEffectEnabled(False)
        from ui.design_tokens import color
        self.setCustomBackgroundColor(color('bg_surface', False), color('bg_surface', True))
        # 屏幕自适应：目标 1450×850，但不超过可用桌面的 92%；最小尺寸同样
        # 受屏幕约束，避免小屏/高缩放机器上窗口比屏幕大、按钮被挤出可视区。
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None and available.width() > 0:
            max_w = int(available.width() * 0.92)
            max_h = int(available.height() * 0.92)
        else:
            max_w, max_h = constants.WINDOW_WIDTH, constants.WINDOW_HEIGHT
        self.resize(min(constants.WINDOW_WIDTH, max_w),
                    min(constants.WINDOW_HEIGHT, max_h))
        self.setMinimumSize(min(constants.WINDOW_MIN_WIDTH, max_w),
                            min(constants.WINDOW_MIN_HEIGHT, max_h))
        # Windows 默认级联放置会把新窗口不断往右下推；窗口接近屏宽时
        # 右缘会伸出屏幕，屏外部分不渲染（整块黑），看起来像"界面被压缩"。
        # 显式居中到可用桌面，保证窗口完整落在屏内。
        if available is not None and available.width() > 0:
            frame = self.frameGeometry()
            frame.moveCenter(available.center())
            self.move(frame.topLeft())
        self.setWindowIcon(QIcon(constants.APP_ICON_PATH))
        # 竖导航已隐藏（顶部横排 Pivot 页签替代），不再配置展开宽度

        # Keep startup independent of the animation and of backend readiness.
        self.splashScreen = SurveySplash(QIcon(constants.APP_ICON_PATH), self)
        self.splashScreen.show()

    def _create_controllers(self) -> None:
        """控制器缺失（A3 未交付）时为 None，connect 时判空。"""
        self.backend_controller = BackendController(self) if BackendController else None
        self.agent_controller = AgentController(self) if AgentController else None
        self.project_controller = ProjectController(self) if ProjectController else None
        self.processing_controller = ProcessingController(self) if ProcessingController else None
        self.interpretation_controller = (
            InterpretationController(self) if InterpretationController else None)
        self.delivery_controller = DeliveryController(self) if DeliveryController else None

        # 注入 backend
        if self.backend_controller is not None:
            for ctrl in (self.agent_controller, self.project_controller, self.processing_controller,
                         self.interpretation_controller, self.delivery_controller):
                if ctrl is not None and hasattr(ctrl, 'set_backend'):
                    ctrl.set_backend(self.backend_controller)

    def _create_pages(self) -> None:
        page_specs = [
            # objectName, 页面类, 图标, 文本, position
            ('projectInterface', ProjectPage, FIF.FOLDER, '项目', NavigationItemPosition.TOP),
            ('processingInterface', ProcessingPage, FIF.DEVELOPER_TOOLS, '处理',
             NavigationItemPosition.TOP),
            ('interpretationInterface', InterpretationPage, FIF.EDIT, '解释',
             NavigationItemPosition.TOP),
            ('spatialInterface', SpatialPage, FIF.GLOBE, '空间信息',
             NavigationItemPosition.TOP),
            ('settingsInterface', SettingsPage, FIF.SETTING, '设置',
             NavigationItemPosition.BOTTOM),
        ]
        self._nav_specs = [(name, text) for name, _cls, _icon, text, _pos in page_specs]
        # 首屏只构造 FIRST_PAINT_PAGES；其余登记到 _deferred_specs，首帧后
        # 由 QTimer.singleShot(0) 每帧构造一个（见 _warmup_next_page）。
        self._deferred_specs: list = []
        self._pages_warmed = False
        for spec in page_specs:
            if spec[0] in self.FIRST_PAINT_PAGES:
                self._register_page(*spec)
            else:
                self._deferred_specs.append(spec)

    def _register_page(self, object_name, page_class, icon, text, position) -> None:
        """构造单个页面并注册路由 / 注入共享 SettingsManager。"""
        page = page_class(self) if page_class else PlaceholderPage(text, self)
        # 注入共享 SettingsManager：页面不再各自构造实例，避免读-改-写
        # 互相覆盖（共享实例是唯一写者）
        if hasattr(page, 'set_settings_manager'):
            page.set_settings_manager(self.settings)
        # 设置页的当前测线/理想剖面预览独立管理显示参数和基准切换。
        if object_name != 'settingsInterface':
            self._wire_bscan_preferences(page)
            from ui.widgets.bscan_view import BScanView
            for view in page.findChildren(BScanView):
                view.setProperty('mygprPreferencesWired', True)
            created = getattr(page, 'bscan_view_created', None)
            if hasattr(created, 'connect'):
                created.connect(self._wire_new_bscan_view)
        page.setObjectName(object_name)
        self.addSubInterface(page, icon, text, position=position)
        self.pages[object_name] = page
        if object_name == 'projectInterface' and hasattr(page, 'workspace_state_changed'):
            page.workspace_state_changed.connect(self._update_workspace_navigation)
        if (object_name == 'processingInterface'
                and hasattr(page, 'line_changed')
                and getattr(self, '_agent_drawer', None) is not None
                and hasattr(self._agent_drawer, 'select_line')):
            page.line_changed.connect(self._agent_drawer.select_line)
        if object_name == 'agentInterface' and hasattr(page, 'open_settings_requested'):
            page.open_settings_requested.connect(self._open_agent_settings)
            self._connect_agent_page(page)

    def _connect_agent_page(self, page) -> None:
        if hasattr(page, 'apply_step_requested'):
            page.apply_step_requested.connect(self._apply_agent_step)
        if hasattr(page, 'apply_all_requested'):
            page.apply_all_requested.connect(self._apply_agent_all_steps)
        controller = self.agent_controller
        if controller is None or not hasattr(page, 'analysis_requested'):
            return
        page.analysis_requested.connect(controller.analyze)
        page.cancel_requested.connect(controller.cancel)
        page.refresh_requested.connect(controller.refresh_context)
        controller.contexts_ready.connect(page.set_projects)
        controller.context_failed.connect(page.set_context_error)
        controller.busy_changed.connect(page.set_busy)
        controller.progress_changed.connect(page.set_progress)
        controller.plan_ready.connect(page.set_plan)
        controller.plan_failed.connect(page.set_error)
        controller.cancelled.connect(page.set_cancelled)

    def _open_agent_settings(self) -> None:
        settings_page = self._page('settingsInterface')
        select_category = getattr(settings_page, 'select_category', None)
        if callable(select_category):
            select_category('agent')
        self._goto_page('settingsInterface')

    def _wire_new_bscan_view(self, view) -> None:
        """Future split views inherit global defaults and persist user changes once."""
        if view.property('mygprPreferencesWired'):
            return
        from types import SimpleNamespace
        self._wire_bscan_preferences(SimpleNamespace(findChildren=lambda _kind: [view]))
        view.setProperty('mygprPreferencesWired', True)

    def _on_effects_mode_changed(self, mode: str) -> None:
        if self._save_settings_page_preferences('effects', {'effects_mode': mode}):
            motion.set_effects_mode(mode)

    def _on_settings_general_changed(self) -> None:
        """保存即时通用项，并下发成功保存的默认值。"""
        settings_page = self._page('settingsInterface')
        getter = getattr(settings_page, 'settings', None)
        if not callable(getter) or self.settings is None:
            return
        values = getter()
        changes = {
            key: values[key]
            for key in ('default_dielectric', 'max_workers', 'auto_prefetch_basemap')
            if key in values and self.settings.get(key) != values[key]
        }
        if changes and self._save_settings_page_preferences('general', changes):
            self._inject_page_settings(set(changes))
            self._update_workspace_navigation()

    def _on_settings_project_root_requested(self, candidate: str) -> None:
        page = self._page('settingsInterface')
        try:
            path = Path(candidate.strip()).expanduser()
            if not path.is_absolute():
                page.report_save('root', False, '请输入绝对路径，或浏览并选择目录。')
                return
            # Windows may deny canonicalization of an ancestor junction even
            # when the chosen directory itself can be opened.
            path = path.resolve(strict=False)
            if not path.is_dir():
                page.report_save('root', False, '请选择已存在的目录。')
                return
            with os.scandir(path):
                pass
        except (OSError, RuntimeError, ValueError):
            page.report_save('root', False, '无法访问该路径，请选择已存在的目录。')
            return

        if not self.settings.commit({'project_root': str(path)}):
            page.report_save('root', False, '默认目录未保存，仍使用上次保存的路径。')
            return
        page.commit_project_root(str(path))
        page.report_save('root', True, '已保存，下次新建项目时使用。')

    def _on_restore_settings_layout_requested(self) -> None:
        from ui.settings_support import restore_workspace_layout

        page = self._page('settingsInterface')
        saved = restore_workspace_layout(self)
        message = '已恢复默认面板布局。' if saved else '布局设置未保存，当前布局保留。'
        page.report_save('layout', saved, message)

    def _show_settings_diagnostics(self) -> None:
        from ui.settings_support import show_diagnostic_summary

        show_diagnostic_summary(self, backend_ready=self._backend_ready)

    # ---------------------------------------------------------- 首屏后预热
    def _start_warmup(self) -> None:
        """先完成后台初始化，再分片创建页面，避免导入与 Qt 构造争用。"""
        controller = self.backend_controller
        if controller is not None and not self._backend_ready:
            controller.backend_ready.connect(self._schedule_warmup)
            controller.backend_failed.connect(self._schedule_warmup)
        else:
            self._schedule_warmup()

    def _schedule_warmup(self, *_args) -> None:
        """成功或失败均完成页面注册；提前导航已完成时保持幂等。"""
        if getattr(self, '_warmup_scheduled', False):
            return
        self._warmup_scheduled = True
        defer_call(self, self._warmup_next_page)

    def _warmup_next_page(self) -> None:
        if self._pages_warmed:
            return
        # Backend startup remains independent. Only defer speculative GUI
        # construction during the first paint; explicit navigation stays eager.
        if self.splashScreen.isVisible():
            self.splashScreen.dismissed.connect(
                self._warmup_next_page, Qt.ConnectionType.QueuedConnection)
            return
        if not self._deferred_specs:
            self._finish_warmup()
            return
        self._register_page(*self._deferred_specs.pop(0))
        defer_call(self, self._warmup_next_page)

    def _finish_warmup(self) -> None:
        """全部页面就位后的收尾（幂等）：跨页接线 + 设置注入 + 后端门控补齐。"""
        if self._pages_warmed:
            return
        self._pages_warmed = True
        # 清空预热队列：ensure_pages_ready 已同步构造完所有页，此时若还有
        # QTimer.singleShot(0, _warmup_next_page) 留在事件队列里，它会在下面
        # 遍历 pages 期间的嵌套事件循环中执行 _register_page → self.pages[...]
        # 写入，触发「dictionary changed size during iteration」（CI Linux
        # offscreen 上表现为 test_main_window_titlebar 偶发 ERROR）。
        self._deferred_specs.clear()
        # 跨页业务信号链需要全部页面就位。
        self.page_coordinator.connect_all()
        tree = getattr(self, '_file_tree_panel', None)
        collapsed_signal = getattr(tree, 'collapsed_changed', None)
        if hasattr(collapsed_signal, 'connect'):
            collapsed_signal.connect(self._on_file_tree_collapsed_changed)
            self._on_file_tree_collapsed_changed(tree.is_collapsed())
        # 后端先于本收尾就绪的场景：_on_backend_ready 当时因接线未完成而跳过
        # load_methods（methods_loaded 发出时还没有接收者）→ 这里补加载。
        # 反向时序（后端后就绪）由 _on_backend_ready 正常加载，二者恰好互斥不重复。
        if self._backend_ready and self.processing_controller is not None:
            self.processing_controller.load_methods()
        self._inject_page_settings()
        if self.agent_controller is not None and self._backend_ready:
            self.agent_controller.refresh_context()
        if not self._backend_ready:
            # 预热期间后端可能仍未就绪：补齐延后页的禁用态
            # 遍历用 list() 快照：setEnabled 会走 Qt 事件/布局，理论上可能
            # 重入本方法或被其它路径改 pages；快照让遍历对字典变更免疫。
            for object_name, page in list(self.pages.items()):
                if object_name not in self.FIRST_PAINT_PAGES:
                    page.setEnabled(False)
        self._update_workspace_navigation()
        # 两个就绪时机的汇合点：接线完成且后端可用 → 恢复上次项目。
        # 后端后就绪场景由 _on_backend_ready 末尾再调一次（幂等）。
        self._restore_last_project()

        from ui.update_binding import UpdateBinding
        self._updates = UpdateBinding(self)

    def _restore_last_project(self) -> None:
        """启动自动恢复上次打开的项目（记忆需求，幂等）。

        取 recent_projects 首个可访问目录；目录均失效时保留启动内容并
        显示具体路径。open_project 异步执行，回包走既有项目刷新链路。
        """
        if getattr(self, '_last_project_restored', False):
            return
        if not (self._backend_ready and self._pages_warmed
                and self.project_controller is not None):
            return
        self._last_project_restored = True
        recents = self.settings.get('recent_projects') or []
        startup = self._page('homeInterface')
        if callable(getattr(startup, 'restore_last_project', None)):
            startup.set_backend_ready(True)
            startup.restore_last_project(recents)

    def ensure_pages_ready(self) -> None:
        """同步构造全部剩余页面并完成收尾接线（预热竞态兜底 / 测试 / 冒烟）。"""
        while self._deferred_specs:
            self._register_page(*self._deferred_specs.pop(0))
        self._finish_warmup()

    def _build_ui(self) -> None:
        """顶部横排页签 + 左坞文件树 + 底部输出面板（OutputPanel：日志/任务）。

        根布局由 FluentWindow 的 ``导航 | widgetLayout`` 两层改为
        ``导航(隐藏) | 右列[ 页签条 / 内容行(widgetLayout: 文件树|页面) / OutputPanel ]``。
        """
        # 竖导航退役：隐藏 FluentWindow 自带 NavigationInterface。addSubInterface
        # 仍经它注册路由（_onCurrentInterfaceChanged/qrouter 保持自洽），
        # switchTo 只动 stackedWidget，不依赖导航可见性；页签改用顶部横排
        # Pivot（qfluentwidgets 现成 Fluent 组件），左列整列让给文件树。
        self.navigationInterface.hide()

        # 底部输出面板：日志/任务（常驻头部栏 + 可收展内容区，状态记忆）
        self.output_panel = OutputPanel(self) if OutputPanel else None
        if self.output_panel is not None and hasattr(self.output_panel, 'set_settings_manager'):
            self.output_panel.set_settings_manager(self.settings)
            if (self.settings is None
                    or self.settings.get('output_panel_open') is None):
                self.output_panel.restore_layout('log', False)

        # 右列容器：页签条（内含标题栏 48px 净空）/ 竖向 QSplitter[
        # 内容行(widgetLayout: 文件树|页面，stretch 1) / 输出面板（高度可拖）]
        self._right_area = QWidget(self)
        right_col = QVBoxLayout(self._right_area)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)
        self.hBoxLayout.removeItem(self.widgetLayout)
        right_col.addWidget(self._create_top_nav_bar())
        # 标题栏净空由页签条承担，内容行不再预留顶部 48px
        self.widgetLayout.setContentsMargins(0, 0, 0, 0)
        # QSplitter 只收 widget，把内容行 layout 包进宿主 widget
        # （_PageHostWidget：min hint 固定 300，见类注释——透传全页最大
        # min 会导致输出面板被 QSplitter 压死，问题 1/2 同根因）
        content_host = _PageHostWidget(self)
        # A high-DPI desktop can have < 500 logical pixels of available
        # height. Leave room for the output header, table heading and a job.
        available = self.minimumHeight() - self._top_nav_bar.height()
        content_host.setMinimumHeight(min(_CONTENT_HOST_MIN_H, max(200, available - 132)))
        host_col = QVBoxLayout(content_host)
        host_col.setContentsMargins(0, 0, 0, 0)
        host_col.setSpacing(0)
        host_col.addLayout(self.widgetLayout, 1)
        self._v_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._output_height_revision = 0
        self._output_height_save = QTimer(self)
        self._output_height_save.setSingleShot(True)
        self._output_height_save.setInterval(160)
        self._output_height_save.timeout.connect(self._save_output_height)
        self._v_splitter.setChildrenCollapsible(False)
        self._v_splitter.addWidget(content_host)
        if self.output_panel is not None:
            self._v_splitter.addWidget(self.output_panel)
            self._v_splitter.setStretchFactor(0, 1)
            self._v_splitter.setStretchFactor(1, 0)
            surface = self.output_panel.attach_surface(self._right_area, self._v_splitter)
            surface.mode_changed.connect(self._restore_output_panel_height)
            self.output_panel.sig_open_toggled.connect(
                self._on_output_open_toggled)
            self._v_splitter.splitterMoved.connect(
                self._on_output_splitter_moved)
            # 几何就绪后恢复上次拖出的面板高度
            defer_call(self, self._restore_output_panel_height)
        right_col.addWidget(self._v_splitter, 1)
        self.hBoxLayout.addWidget(self._right_area, 1)
        # _right_area 是有实体的全高 widget（顶部 48px 标题栏留白由
        # widgetLayout 的 margin 承担，不在它身上），又创建于 titleBar 之后，
        # z-order 压过标题栏右半——最小化/最大化/关闭按钮的鼠标事件会被它
        # 吞掉（曾表现为"三个按钮点了没反应"）。标题栏必须重新抬到最顶层。
        self.titleBar.raise_()

        # 左侧常驻文件树（页签条 | 文件树 | 页面），面板常驻；
        # 未打开项目时显示空态而不是整树消失（入口通用性）。
        # 注意插 widgetLayout（页签条已承担标题栏净空），不是 hBoxLayout
        # （后者从窗口最顶开始，会把面板顶进标题栏）。
        # 宽度由面板自管（展开 232 / 细条 18），切页感知经 stackedWidget.currentChanged
        self._file_tree_panel = FileTreePanel(self)
        self._file_tree_panel.set_settings_manager(self.settings)
        self.widgetLayout.insertWidget(0, self._file_tree_panel, 0)
        self._agent_drawer = AgentPage(self, defer_status=True) if AgentPage else None
        if self._agent_drawer is not None:
            self._agent_viewport = AgentViewport(
                content_host, self._file_tree_panel, self._agent_drawer)
            self._agent_viewport.dismissed.connect(
                lambda: self._set_agent_drawer_open(False))
            if hasattr(self._agent_drawer, 'set_close_button_visible'):
                self._agent_drawer.set_close_button_visible(True)
            if hasattr(self._agent_drawer, 'close_requested'):
                self._agent_drawer.close_requested.connect(
                    lambda: self._set_agent_drawer_open(False))
            if hasattr(self._agent_drawer, 'open_settings_requested'):
                self._agent_drawer.open_settings_requested.connect(
                    self._open_agent_settings)
            self._connect_agent_page(self._agent_drawer)
            drawer_open = bool(self.settings.get('agent_drawer_open')) if self.settings else False
            self._set_agent_drawer_open(drawer_open, remember=False)
        self._theme_reveal = ThemeReveal(self._right_area)
        self.stackedWidget.currentChanged.connect(self._on_page_switched)
        # currentChanged 不为"启动即所在的初始页"触发，补一次初始页应用，
        # 否则初始页（主页）在打开项目前一直停留在面板默认的展开态
        self._on_page_switched(self.stackedWidget.currentIndex())

    def _create_top_nav_bar(self) -> QWidget:
        """顶部横排页签条：SlimSegment 药丸分段（与日志/任务、处理页预览同款控件）
        套圆角轨道，外加标题栏净空。

        与 Pivot 同属一套信号语义（SegmentedWidget 继承 Pivot）：
        setCurrentItem 与 currentItemChanged 双向同步 stack 页面——点击页签
        → switchTo；程序化 switchTo（快捷键/主页快捷操作/冒烟脚本）
        → _on_page_switched 回写选中态。两侧 setter 均在状态不变时提前返回，
        信号环自然终止。
        """
        bar = QWidget(self)
        bar.setObjectName('topNavBar')
        layout = QGridLayout(bar)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(2, 1)
        layout.setContentsMargins(16, 48, 16, 0)
        bar.setFixedHeight(48 + constants.NAV_TOP_BAR_HEIGHT)
        self._top_nav_bar = bar
        # 药丸轨道：圆角浅底容器收拢导航分段。
        track = QWidget(bar)
        track.setObjectName('topNavTrack')
        track_layout = QHBoxLayout(track)
        track_layout.setContentsMargins(0, 0, 0, 0)
        track_layout.setSpacing(0)
        self._top_nav_track = track
        self._top_nav = SlimSegment(track, navigation=True)
        for object_name, text in self._nav_specs:
            self._top_nav.addItem(object_name, text)
        self._top_nav.currentItemChanged.connect(self._on_top_nav_changed)
        track_layout.addWidget(self._top_nav)
        # 药丸居中（评审 P1-5）：两侧对称 stretch，消除"重心偏左、
        # 右半条空白"的失衡感
        # 左侧：侧栏开关（紧贴项目切换）+ 项目切换下拉
        left_row = QHBoxLayout()
        left_row.setContentsMargins(0, 0, 0, 0)
        left_row.setSpacing(6)
        self._file_tree_btn = TransparentToolButton(WorkbenchIcon.DIRECTORY_TREE, bar)
        self._file_tree_btn.setCheckable(True)
        self._file_tree_btn.setIconSize(QSize(*constants.TOOL_BTN_ICON))
        self._file_tree_btn.setToolTip('项目资源 (Ctrl+B)')
        self._file_tree_btn.setAccessibleName('项目资源')
        self._file_tree_btn.setFixedSize(*constants.TOOL_BTN_SIZE)
        self._file_tree_btn.clicked.connect(self._toggle_file_tree)
        left_row.addWidget(self._file_tree_btn)
        self._project_switch_btn = DropDownPushButton('选择项目', bar, FIF.FOLDER)
        self._project_switch_btn.setFixedHeight(constants.TOOL_BTN_COMPACT[1])
        self._project_switch_btn.setMaximumWidth(220)
        self._project_switch_btn.setToolTip('切换项目 / 新建 / 打开 / 关闭')
        self._project_switch_btn.setAccessibleName('项目切换')
        self._project_switch_btn.clicked.connect(self._show_project_switch_menu)
        left_row.addWidget(self._project_switch_btn)
        layout.addLayout(left_row, 0, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(track, 0, 1, Qt.AlignmentFlag.AlignCenter)
        actions = QHBoxLayout()
        actions.setSpacing(4)
        actions.addStretch(1)
        layout.addLayout(actions, 0, 2)
        self._theme_button = TransparentToolButton(WorkbenchIcon.SWITCH_THEME, bar)
        self._theme_button.setFixedSize(*constants.TOOL_BTN_COMPACT)
        self._theme_button.clicked.connect(self._toggle_theme)
        actions.addWidget(self._theme_button)
        # 右端保留 Agent 副驾驶 (Ctrl+Shift+A)；输出面板由底栏点击或 Ctrl+J 切换。
        self._agent_btn = PushButton('Agent', bar, FIF.ROBOT)
        self._agent_btn.setObjectName('topAgentPill')
        self._agent_btn.setCheckable(True)
        self._agent_btn.setFixedHeight(constants.TOOL_BTN_COMPACT[1])
        self._agent_btn.setToolTip('Agent 副驾驶 (Ctrl+Shift+A)')
        self._agent_btn.setAccessibleName('Agent 副驾驶')
        self._agent_btn.clicked.connect(self._toggle_agent_drawer)
        actions.addWidget(self._agent_btn)
        bind_rebound(self._file_tree_btn, self._theme_button, self._agent_btn)
        self._apply_top_nav_style()
        # 初始选中第一个页面（与 addSubInterface 的初始 stack 页一致）
        if self._nav_specs:
            self._top_nav.setCurrentItem(self._nav_specs[0][0])
        return bar

    def _on_top_nav_changed(self, route_key: str) -> None:
        page = self.pages.get(str(route_key))
        if page is None and self._deferred_specs:
            # 预热未完成就点页签：同步构造（与 _goto_page 同一兜底）
            self.ensure_pages_ready()
            page = self.pages.get(str(route_key))
        if page is not None and self.stackedWidget.currentWidget() is not page:
            self.switchTo(page)

    def _show_project_switch_menu(self) -> None:
        project = self._page('projectInterface')
        if project is None or not hasattr(project, 'startup'):
            return
        self._project_menu = project.startup.project_menu(
            self._project_switch_btn, can_close=project.workspace_state() != 'startup',
            close_requested=project.close_project_requested.emit)
        self._project_menu.exec(self._project_switch_btn.mapToGlobal(
            self._project_switch_btn.rect().bottomLeft()))

    def _update_workspace_navigation(self, _state=None) -> None:
        nav = getattr(self, '_top_nav', None)
        project = self._page('projectInterface')
        if nav is None or project is None or not hasattr(project, 'workspace_state'):
            return
        state = project.workspace_state()
        ready = self._backend_ready or self.backend_controller is None
        project.startup.set_backend_ready(ready)
        summary = getattr(project, '_summary', None)
        switch = getattr(self, '_project_switch_btn', None)
        if switch is not None:
            name = str(getattr(summary, 'name', '') or '选择项目')
            # Reserve space for the folder, real chevron and button insets.
            switch.setText(switch.fontMetrics().elidedText(
                name, Qt.TextElideMode.ElideMiddle, switch.maximumWidth() - 68))
            switch.setToolTip(name + '\n切换项目 / 新建 / 打开 / 关闭')
        tree = getattr(self, '_file_tree_panel', None)
        if tree is not None:
            tree.setVisible(state != 'startup')
        tree_button = getattr(self, '_file_tree_btn', None)
        if tree_button is not None:
            tree_button.setVisible(state != 'startup')
            tree_button.setEnabled(state != 'startup')
            tree_button.setToolTip('项目资源 (Ctrl+B)' if state != 'startup' else '打开项目后可查看项目资源')
        for key in ('processingInterface', 'interpretationInterface', 'spatialInterface'):
            item = nav.items.get(key)
            if item is None:
                continue
            item.setVisible(state != 'startup')
            reason = '' if ready and state == 'ledger' else (
                '后端尚未就绪' if not ready else '请先打开项目' if state == 'startup' else '请先导入测线')
            item.setEnabled(not reason)
            item.setToolTip(reason)

    def _apply_role_qss(self, dark: bool) -> None:
        """Limit role QSS to actual participants instead of repolishing every plot."""
        target = getattr(self, '_right_area', None)
        if target is not None:
            roles = [w for w in target.findChildren(QWidget) if w.property('uiRole')]
            if roles:
                style = build_role_qss(bool(dark))
                for widget in roles:
                    if widget.styleSheet() != style:
                        widget.setStyleSheet(style)

    def _toggle_theme(self) -> None:
        self._on_theme_changed(constants.THEME_LIGHT if isDarkTheme() else constants.THEME_DARK)

    def _apply_top_nav_style(self) -> None:
        """页签条底色、分隔线与右上 Agent 胶囊高亮跟随工作台主题。"""
        from ui.design_tokens import color as token_color, rgba as token_rgba
        dark = isDarkTheme()
        pal = control_palette(dark)
        line = pal['nav_line']
        accent = token_color('primary', dark)
        accent_soft = token_rgba('primary', 0.16 if dark else 0.10, dark)
        accent_line = token_rgba('primary', 0.48, dark)
        if getattr(self, '_top_nav_bar', None) is not None:
            label = '切换至浅色主题' if dark else '切换至深色主题'
            self._theme_button.setToolTip(label)
            self._theme_button.setAccessibleName(label)
            self._top_nav_bar.setStyleSheet(
                f'#topNavBar {{ background: {pal["surface"]}; border-bottom: 1px solid {line}; }}'
                f'#topNavTrack {{ background: {pal["nav_track"]}; border: none;'
                f'border-radius: {design_tokens.radius("xl")}px; }}')
            self._agent_btn.setStyleSheet(
                f'#topAgentPill {{ padding: 4px 14px 4px 36px; border-radius: 10px;'
                f' border: 1px solid {accent_line}; color: {pal["text"]}; background: transparent; }}'
                f'#topAgentPill:hover {{ background: {accent_soft}; }}'
                f'#topAgentPill:checked {{ background: {accent_soft}; color: {token_color("text_accent", dark)};'
                f' border: 1px solid {accent}; }}'
                f'#topAgentPill:focus {{ border-color: {accent}; }}')

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        # FluentWindow.resizeEvent 为竖导航收起钮把标题栏右移 46px；竖导航
        # 已隐藏，标题栏拉满全宽（横排页签在其下方行，不重叠）。
        self.titleBar.move(0, 0)
        self.titleBar.resize(self.width(), self.titleBar.height())

    # ------------------------------------------------------------ 输出面板高度（竖向 QSplitter）
    def _output_panel_target_height(self) -> int:
        """展开态目标高度：用户上次拖出的值（settings），否则常量默认。"""
        default = (constants.OUTPUT_PANEL_HEIGHT
                   + constants.OUTPUT_PANEL_HEADER_HEIGHT)
        saved = self.settings.get('output_panel_height') if self.settings else None
        try:
            return max(80, int(saved)) if saved else default
        except (TypeError, ValueError):
            return default

    def _set_output_panel_height(self, target: int) -> None:
        """把 splitter 下格调整到 target，上格吃掉余量（保下限防挤没）。

        收/展会 ``setVisible`` 切换下格 min hint（37 ↔ 97），其触发的
        child invalidate 会在事件循环里让 QSplitter 按 stretch 重算、
        把这里的显式分配洗掉（下格 stretch=0 被压回 min）——故事件循环
        排空后再重申一次分配。
        """
        # A compact/docked change arrives in the splitter's resize filter,
        # before sizes() has caught up with the new height.
        total = self._v_splitter.height() - self._v_splitter.handleWidth()
        if total <= 0:
            return
        if self.output_panel.surface.compact:
            target = self.output_panel.minimumSizeHint().height()
        else:
            target = min(target, max(126, total - 350))
        sizes = [max(0, total - target), target]
        self._output_height_revision += 1
        revision = self._output_height_revision
        self._v_splitter.setSizes(sizes)

        def settle():
            if revision == self._output_height_revision:
                self._v_splitter.setSizes(sizes)

        defer_call(self, settle)

    def _restore_output_panel_height(self) -> None:
        """启动恢复：按开合态把 splitter 下格设为展开高/头部栏高。"""
        if self.output_panel is None:
            return
        if sum(self._v_splitter.sizes()) <= 0:
            # 构造函数末尾几何尚未分配，事件循环起来后重试一次
            defer_call(self, self._restore_output_panel_height, 100)
            return
        if self.output_panel.is_open():
            self._set_output_panel_height(self._output_panel_target_height())
        else:
            self._set_output_panel_height(
                constants.OUTPUT_PANEL_HEADER_HEIGHT + 2)

    def _on_output_open_toggled(self, open_: bool) -> None:
        """输出面板收/展：下格在「展开高 ↔ 仅头部栏」间切换。"""
        if open_ and self._v_splitter.sizes()[1] > constants.OUTPUT_PANEL_HEADER_HEIGHT + 8:
            # A drag out of the collapsed state already placed the divider.
            return
        if open_:
            self._set_output_panel_height(self._output_panel_target_height())
        else:
            self._set_output_panel_height(
                constants.OUTPUT_PANEL_HEADER_HEIGHT + 2)

    def _on_output_splitter_moved(self, _pos: int, _index: int) -> None:
        """用户拖拽改变面板高度 → 记忆（仅展开态；收起时下格是头部栏高）。

        收起态拖 handle = 用户想要更高面板：内容区恢复显示，高度以用户
        拖出的为准（本面板 min hint 恒定，显隐切换不会洗掉当前分配）。
        """
        self._output_height_revision += 1
        if self.output_panel is None or self.output_panel.surface.compact:
            return
        height = self._v_splitter.sizes()[1]
        if not self.output_panel.is_open():
            if height <= constants.OUTPUT_PANEL_HEADER_HEIGHT + 8:
                return
            self.output_panel.set_open(True)
        self.settings.set('output_panel_height', height)
        self._output_height_save.start()

    def _save_output_height(self):
        if self.settings is not None:
            self.settings.save()

    def _toggle_file_tree(self) -> None:
        """页签条右端钮 / Ctrl+B：收/展文件树（面板按页记忆持久化）。"""
        panel = getattr(self, '_file_tree_panel', None)
        if panel is not None:
            panel.toggle_panel()

    def _toggle_agent_drawer(self) -> None:
        """顶栏右端钮 / Ctrl+Shift+A：收/展全局右侧 Agent 副驾驶抽屉。"""
        drawer = getattr(self, '_agent_drawer', None)
        if drawer is None:
            return
        want_open = not bool(getattr(self, '_agent_drawer_open', not drawer.isHidden()))
        self._set_agent_drawer_open(want_open)

    def _set_agent_drawer_open(
        self, open_: bool, *, remember: bool = True, animate: bool | None = None
    ) -> None:
        drawer = getattr(self, '_agent_drawer', None)
        if drawer is None:
            return
        from PyQt6.QtCore import QEasingCurve, QVariantAnimation

        open_ = bool(open_)
        self._agent_drawer_open = open_
        viewport = self._agent_viewport
        target_w = drawer.width() if open_ else 0
        use_anim = self.isVisible() and motion.effects_enabled() and (remember if animate is None else animate)

        btn = getattr(self, '_agent_btn', None)
        if btn is not None:
            btn.setChecked(open_)
        if remember and self.settings is not None:
            self.settings.set('agent_drawer_open', open_)
            self.settings.save()

        anim = getattr(self, '_agent_drawer_anim', None)
        if anim is not None:
            anim.stop()

        start_w = viewport.width() if viewport.isVisible() else 0
        if not use_anim or start_w == target_w:
            viewport.setFixedWidth(target_w)
            drawer.setVisible(open_)
            viewport.setVisible(open_)
            return

        if open_:
            viewport.setFixedWidth(start_w)
            drawer.show()
            viewport.show()

        if anim is None:
            anim = QVariantAnimation(self)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.setDuration(220)
            anim.valueChanged.connect(viewport.setFixedWidth)
            anim.finished.connect(self._settle_agent_drawer)
            self._agent_drawer_anim = anim

        anim.setStartValue(int(start_w))
        anim.setEndValue(int(target_w))
        motion.start_effect(anim)

    def _settle_agent_drawer(self):
        if not self._agent_drawer_open:
            self._agent_drawer.hide()
            self._agent_viewport.hide()

    def _ensure_processing_page(self):
        page = self.pages.get('processingInterface')
        if page is None and self._deferred_specs:
            self.ensure_pages_ready()
            page = self.pages.get('processingInterface')
        if page is not None:
            self.switchTo(page)
        return page

    def _apply_agent_step(self, line_id: str, method_id: str, params: dict) -> None:
        self._apply_agent_all_steps(line_id, [(method_id, params)])

    def _apply_agent_all_steps(self, line_id: str, steps: list) -> None:
        if not steps:
            return
        drawer = getattr(self, '_agent_drawer', None)
        plan = drawer.applicable_plan() if drawer is not None else None
        if plan is None or plan.line_id != line_id:
            self._infobar('warning', 'Agent 建议', '当前方案已失效，请重新生成。')
            return
        page = self._ensure_processing_page()
        apply = getattr(page, 'append_agent_steps', None)
        if not callable(apply) or not apply(plan.project_id, plan.line_id, plan.artifact_id, steps):
            self._infobar('warning', 'Agent 建议', '请切换到方案对应且可编辑的测线和数据源后再加入。')
            return
        drawer.confirm_apply()
        self._infobar('success', 'Agent 建议', f'已将 {len(steps)} 个步骤加入处理链')

    def _on_file_tree_collapsed_changed(self, collapsed: bool) -> None:
        btn = getattr(self, '_file_tree_btn', None)
        if btn is not None:
            btn.setChecked(not bool(collapsed))
        processing = self._page('processingInterface')
        setter = getattr(processing, 'set_project_resources_visible', None)
        if callable(setter):
            setter(not bool(collapsed))

    def _page(self, object_name: str):
        """按 objectName 取页面（占位页返回原样，调用方自行判接口）。"""
        if object_name == 'homeInterface':
            project = self.pages.get('projectInterface')
            return getattr(project, 'startup', project)
        return self.pages.get(object_name)

    def _setup_global_shortcuts(self) -> None:
        """全局快捷键：Ctrl+1~5 切页签，Ctrl+B 文件树，Ctrl+J 输出面板，F1 清单。"""
        self._page_shortcuts = [
            ('Ctrl+1', 'projectInterface', '项目'),
            ('Ctrl+2', 'processingInterface', '处理'),
            ('Ctrl+3', 'interpretationInterface', '解释'),
            ('Ctrl+4', 'spatialInterface', '空间信息'),
            ('Ctrl+5', 'settingsInterface', '设置'),
        ]
        for seq, obj_name, _title in self._page_shortcuts:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda checked=False, on=obj_name: self._goto_page(on))
        if self.output_panel is not None:
            self._panel_toggle = QShortcut(QKeySequence('Ctrl+J'), self)
            self._panel_toggle.setContext(Qt.ShortcutContext.WindowShortcut)
            self._panel_toggle.activated.connect(self.output_panel.toggle_panel)
            self._show_tasks_shortcut = QShortcut(QKeySequence('Ctrl+7'), self)
            self._show_tasks_shortcut.activated.connect(self.output_panel.show_jobs)
        self._file_tree_toggle = QShortcut(QKeySequence('Ctrl+B'), self)
        self._file_tree_toggle.setContext(Qt.ShortcutContext.WindowShortcut)
        self._file_tree_toggle.activated.connect(self._toggle_file_tree)
        self._agent_drawer_toggle = QShortcut(QKeySequence('Ctrl+Shift+A'), self)
        self._agent_drawer_toggle.setContext(Qt.ShortcutContext.WindowShortcut)
        self._agent_drawer_toggle.activated.connect(self._toggle_agent_drawer)
        self._shortcuts_help = QShortcut(QKeySequence("F1"), self)
        self._shortcuts_help.setContext(Qt.ShortcutContext.WindowShortcut)
        self._shortcuts_help.activated.connect(self._show_shortcuts_dialog)

    def _connect_signals(self) -> None:
        """窗口自身接线 + 委托 PageCoordinator 完成全量业务接线（SPEC §7）。"""
        self._log_signal.connect(self._on_log_message)

        settings_page = self._page('settingsInterface')

        # ---------------- 控制器日志转发（三级通道之一）
        controllers = (self.backend_controller, self.agent_controller, self.project_controller,
                       self.processing_controller, self.interpretation_controller,
                       self.delivery_controller)
        for ctrl in controllers:
            if ctrl is not None and hasattr(ctrl, 'log_message'):
                ctrl.log_message.connect(self._log_signal)

        # ---------------- 后端生命周期
        if self.backend_controller is not None:
            if hasattr(self.backend_controller, 'backend_ready'):
                self.backend_controller.backend_ready.connect(self._on_backend_ready)
            if hasattr(self.backend_controller, 'backend_failed'):
                self.backend_controller.backend_failed.connect(self._on_backend_failed)

        # Agent 只跟随已打开项目的只读目录；上下文变化先取消在途方案请求。
        if self.agent_controller is not None and self.project_controller is not None:
            self.project_controller.project_opened.connect(
                lambda _summary: self.agent_controller.refresh_context())
            self.project_controller.project_closed.connect(self.agent_controller.cancel)
            self.project_controller.project_closed.connect(self.agent_controller.refresh_context)
            self.project_controller.lines_updated.connect(
                lambda _lines: self.agent_controller.refresh_context())
            self.project_controller.artifacts_updated.connect(
                lambda _line_id, _artifacts: self.agent_controller.refresh_context())

        # ---------------- 设置页（SPEC §6.4）
        if hasattr(settings_page, 'theme_changed'):
            settings_page.theme_changed.connect(self._on_theme_changed)
        if hasattr(settings_page, 'effects_mode_changed'):
            settings_page.effects_mode_changed.connect(self._on_effects_mode_changed)
        if hasattr(settings_page, 'bscan_view_changed'):
            settings_page.bscan_view_changed.connect(
                self._on_settings_bscan_changed)
        if hasattr(settings_page, 'general_changed'):
            settings_page.general_changed.connect(
                self._on_settings_general_changed)
        if hasattr(settings_page, 'project_root_requested'):
            settings_page.project_root_requested.connect(
                self._on_settings_project_root_requested)
        if hasattr(settings_page, 'shortcuts_requested'):
            settings_page.shortcuts_requested.connect(self._show_shortcuts_dialog)
        if hasattr(settings_page, 'layout_reset_requested'):
            settings_page.layout_reset_requested.connect(self._on_restore_settings_layout_requested)
        if hasattr(settings_page, 'diagnostics_requested'):
            settings_page.diagnostics_requested.connect(self._show_settings_diagnostics)

        # ---------------- 跨页业务信号链（项目/测线/导入/处理/解释/成果/任务）
        # 延后到预热收尾：connect_all() 需要全部页面存在（见 _finish_warmup）。

    def _init_state(self) -> None:
        # 恢复主题设置（回放期间抑制副作用）
        self._restoring_settings = True
        try:
            self._on_theme_changed(self.settings.get('theme', constants.THEME_LIGHT))
        finally:
            self._restoring_settings = False

        # 回放设置到设置页控件（blockSignals，不触发 theme_changed）
        settings_page = self._page('settingsInterface')
        if hasattr(settings_page, 'load_settings'):
            settings_page.load_settings(self.settings.get_all())

        # 后端就绪门控：除主页/设置外页面禁用，backend_ready 后 enable
        if self.backend_controller is not None:
            self._set_backend_ready(False)
            self.backend_controller.start(
                max_workers=int(self.settings.get('max_workers', constants.MAX_WORKERS)))
            self.log_message('INFO 后端初始化中…')
        else:
            self.log_message('WARNING BackendController 未就绪（骨架阶段），全部页面保持启用')

        self.log_message('INFO MyGPR 探地雷达数据处理软件启动成功')

    # ============================================================ 日志 / 主题 / 后端门控
    def log_message(self, msg: str) -> None:
        """统一日志入口（三级通道之一：底部输出面板日志 tab）。"""
        self._log_signal.emit(msg)

    def _on_log_message(self, msg: str) -> None:
        if self.output_panel is not None:
            self.output_panel.append_log(msg)

    @staticmethod
    def _apply_theme_to_widget(widget, dark: bool, output_panel=None) -> None:
        """Apply one theme pass without also repainting the workspace's children."""
        if widget is output_panel:
            return
        apply_fn = getattr(widget, 'apply_theme', None)
        if not callable(apply_fn):
            widget.update()
            return
        try:
            if getattr(widget, '_theme_refresh_children', False):
                apply_fn(dark, refresh_views=False)
            else:
                apply_fn(dark)
        except Exception as e:
            logger.debug('apply_theme 调用失败: %s', e)

    def _on_theme_changed(self, theme: str) -> None:
        """主题切换槽：全窗控件只应用一次主题，避免工作区与子视图重复重绘。"""
        theme = str(theme)
        if not self._restoring_settings and not self._save_settings_page_preferences(
                'theme', {'theme': theme}):
            return
        dark = theme == constants.THEME_DARK
        reveal = self._theme_reveal
        if not self._restoring_settings and dark != isDarkTheme():
            region = self._right_area.rect().adjusted(0, 48, 0, 0)
            # Data pages and the Agent drawer get a toolbar-only transition.
            page = self.stackedWidget.currentWidget()
            startup = (page is self._page('projectInterface')
                       and getattr(page, 'workspace_state', lambda: '')() == 'startup')
            if (not (startup or page is self._page('settingsInterface'))
                    or getattr(self, '_agent_drawer_open', False) or not reveal.fits(region)):
                region.setHeight(constants.NAV_TOP_BAR_HEIGHT)
            elif self.output_panel is not None:
                region.setBottom(self.output_panel.mapTo(
                    self._right_area, self.output_panel.rect().topLeft()).y() - 1)
            reveal.capture(region, dark)
        apply_theme(theme)
        self._apply_role_qss(dark)
        if self.output_panel is not None:
            self.output_panel.apply_theme(dark)
        self._apply_top_nav_style()
        for widget in self.findChildren(QWidget):
            if widget is self.output_panel:
                continue
            if widget.isVisible():
                self._apply_theme_to_widget(widget, dark)
            elif callable(getattr(type(widget), 'apply_theme', None)):
                # Installing the same event filter again coalesces rapid theme
                # switches. QEvent.Show arrives before painting the new page.
                widget.installEventFilter(self._theme_on_show)
        self.update()
        # 设置页主题 ComboBox 回写（blockSignals 防循环）
        settings_page = self._page('settingsInterface')
        if hasattr(settings_page, 'set_theme_text'):
            settings_page.set_theme_text(theme)
        if not self._restoring_settings:
            reveal.play()

    def _set_backend_ready(self, ready: bool) -> None:
        """后端未就绪时禁用除主页/设置外的页面，就绪后恢复。"""
        self._backend_ready = bool(ready)
        # list() 快照：本方法可能在预热期间被后端就绪回调触发，此时
        # _warmup_next_page 仍会往 pages 里加页 —— 直接遍历原字典会在
        # 嵌套事件循环中抛「dictionary changed size during iteration」。
        for object_name, page in list(self.pages.items()):
            if object_name in ('projectInterface', 'settingsInterface'):
                continue
            page.setEnabled(ready)
        self._update_workspace_navigation()
        if ready:
            self.log_message('SUCCESS 后端初始化完成')
            logger.info('backend ready')

    def _on_backend_failed(self, error: str) -> None:
        self.log_message(f'ERROR 后端初始化失败: {error}')
        logger.error('backend init failed: %s', error)
        # P0-2：失败必须可见——常驻错误横幅（含重试），而非静默禁用页面
        if self._backend_error_bar is not None:
            self._backend_error_bar.close()
        retry_btn = PushButton('重试')
        retry_btn.clicked.connect(self._retry_backend)
        bar = InfoBar.error(
            title='后端未就绪',
            content=str(error or '后端初始化失败，部分功能不可用'),
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=-1,  # 常驻，直到重试成功或用户手动关闭
            parent=self)
        bar.addWidget(retry_btn)
        self._backend_error_bar = bar

    def _retry_backend(self) -> None:
        """后端失败后重试初始化；成功后由 _on_backend_ready 恢复页面。"""
        if self._backend_error_bar is not None:
            self._backend_error_bar.close()
            self._backend_error_bar = None
        if self.backend_controller is not None:
            self.backend_controller.start(
                max_workers=int(self.settings.get('max_workers', constants.MAX_WORKERS)))

    def _on_backend_ready(self) -> None:
        """backend_ready：接通 JobBridge → 任务控件；加载方法库与预设。"""
        self._set_backend_ready(True)
        # 控制器注入 backend_controller（构造期已注入，此处幂等兜底）
        for ctrl in (self.agent_controller, self.project_controller, self.processing_controller,
                     self.interpretation_controller, self.delivery_controller):
            if ctrl is not None and hasattr(ctrl, 'set_backend'):
                ctrl.set_backend(self.backend_controller)
        bridge = getattr(self.backend_controller, 'job_bridge', None)
        if bridge is not None:
            # 任务信号槽在 PageCoordinator（候选 1 重构迁移到接线器）；
            # 由接线器显式接线：槽位不存在会立刻 AttributeError 暴露，
            # 而非 hasattr 探测静默跳过（历史事故：load_methods 不执行 → 方法库为空）。
            if self.page_coordinator is not None:
                self.page_coordinator.connect_job_bridge(bridge)
                bridge.status_changed.connect(self.page_coordinator.project.on_job_status)
                bridge.job_completed.connect(
                    lambda job_id, _success, _message, _result:
                    self.page_coordinator.project.on_job_status(job_id, 'completed'))
        if self.agent_controller is not None:
            self.agent_controller.refresh_context()
        if self.processing_controller is not None and self._pages_warmed:
            # 仅在预热收尾（connect_all 已接通 methods_loaded → 方法库）后加载。
            # 后端就绪若先于收尾，信号会发进空气（历史事故同款：方法库空白），
            # 由 _finish_warmup 接线完成后补加载，见下。
            self.processing_controller.load_methods()
        # 后端后就绪场景：接线若已完成则此刻恢复上次项目（幂等，先到先得）
        self._restore_last_project()

    # ============================================================ 项目对话框（窗口 UI）
    def _new_project_identity_fields(
            self, dialog: QDialog, form: QFormLayout) -> tuple[LineEdit, LineEdit]:
        """Build directory and project-name controls."""
        root_row = QHBoxLayout()
        root_edit = LineEdit(dialog)
        root_edit.setText(str(self.settings.get(
            'project_root', constants.DEFAULT_PROJECT_ROOT)))
        browse_btn = PushButton('浏览', dialog)
        browse_btn.setFixedWidth(70)

        def _browse() -> None:
            path = file_dialogs.getExistingDirectory(
                dialog, '选择项目根目录', root_edit.text().strip()
                or constants.DEFAULT_PROJECT_ROOT)
            if path:
                root_edit.setText(path)

        browse_btn.clicked.connect(_browse)
        root_row.addWidget(root_edit, 1)
        root_row.addWidget(browse_btn)
        form.addRow('项目根目录:', root_row)

        name_edit = LineEdit(dialog)
        name_edit.setPlaceholderText('例如: 新区道路探测')
        form.addRow('项目名称:', name_edit)

        return root_edit, name_edit

    @staticmethod
    def _new_project_error_label(dialog: QDialog) -> QLabel:
        """Create the inline validation message independently of dialog layout."""
        dark = bool(isDarkTheme())
        error_label = QLabel(dialog)
        error_label.setWordWrap(True)
        error_label.setVisible(False)
        error_label.setStyleSheet(
            f'color: {design_tokens.color("error", dark)};'
            f'font-size: {constants.FONT_SIZE_SECONDARY}pt;'
            'padding: 2px 2px 0px 2px;'
        )

        return error_label

    @staticmethod
    def _add_project_path_preview(
            dialog: QDialog, form: QFormLayout, root_edit: LineEdit,
            name_edit: LineEdit, error_label: QLabel) -> None:
        """Keep path preview and stale-error feedback in sync with the inputs."""
        dark = bool(isDarkTheme())
        mono_qss = mono_font_families_qss()
        r_md = design_tokens.radius('md')

        def _preview_qss(border_token: str, color_token: str) -> str:
            return (
                f'background: {design_tokens.color("bg_subtle", dark)};'
                f'border: 1px solid {design_tokens.color(border_token, dark)};'
                f'border-radius: {r_md}px;'
                'padding: 6px 10px;'
                f'color: {design_tokens.color(color_token, dark)};'
                f'font-family: {mono_qss};'
                f'font-size: {constants.FONT_SIZE_SECONDARY}pt;'
            )

        preview_normal_qss = _preview_qss('border_default', 'text_muted')
        preview_warn_qss = _preview_qss('warning', 'warning')
        preview_label = QLabel(dialog)
        preview_label.setTextFormat(Qt.TextFormat.PlainText)
        preview_label.setWordWrap(True)
        preview_label.setStyleSheet(preview_normal_qss)
        form.addRow('目标路径:', preview_label)

        def _update_preview() -> None:
            root = root_edit.text().strip()
            name = name_edit.text().strip()
            if root:
                target = Path(root) / (name if name else '<项目名称>')
                if name and target.exists():
                    preview_label.setStyleSheet(preview_warn_qss)
                    preview_label.setText(f'目标路径已存在：{target}（请更换名称或直接打开已有项目）')
                else:
                    preview_label.setStyleSheet(preview_normal_qss)
                    preview_label.setText(f'将创建于：{target}')
            else:
                preview_label.setStyleSheet(preview_normal_qss)
                preview_label.setText('将创建于：<请选择项目根目录>')
            if error_label.isVisible():
                error_label.clear()
                error_label.setVisible(False)

        root_edit.textChanged.connect(_update_preview)
        name_edit.textChanged.connect(_update_preview)
        _update_preview()

    @staticmethod
    def _add_project_detail_fields(dialog: QDialog, form: QFormLayout) -> dict[str, LineEdit]:
        """Build the optional metadata disclosure; the caller reads values on acceptance."""
        # P1-9：6 个可选元数据折叠进"项目详情"，首屏只留根目录+名称
        detail_btn = QToolButton(dialog)
        detail_btn.setText('项目详情（可选）')
        detail_btn.setCheckable(True)
        detail_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        detail_btn.setArrowType(Qt.ArrowType.RightArrow)
        form.addRow(detail_btn)

        detail_widget = QWidget(dialog)
        detail_form = QFormLayout(detail_widget)
        detail_form.setContentsMargins(0, 0, 0, 0)
        detail_form.setSpacing(8)
        meta_edits = {}
        for key, label in (('location', '位置(可选):'), ('operator', '操作员(可选):'),
                           ('project_no', '项目编号(可选):'),
                           ('device_model', '设备型号(可选):'),
                           ('coordinate_system', '坐标系(可选):'),
                           ('vertical_datum', '高程基准(可选):')):
            edit = LineEdit(dialog)
            detail_form.addRow(label, edit)
            meta_edits[key] = edit
        detail_widget.setVisible(False)
        form.addRow(detail_widget)

        def _toggle_detail(checked: bool) -> None:
            detail_widget.setVisible(checked)
            detail_btn.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

        detail_btn.toggled.connect(_toggle_detail)
        return meta_edits

    def _show_new_project_dialog(self) -> None:
        """新建项目对话框：选目录 + 项目名 + 可选元数据 → create_project。"""
        cancel_restore = getattr(self._page('homeInterface'), 'cancel_pending_restore', None)
        if callable(cancel_restore):
            cancel_restore()
        if not self.page_coordinator.project.can_change_project():
            return
        if not self._backend_ready:
            self._infobar('warning', '新建项目', '后端尚未就绪，请稍后再试')
            return
        if self.project_controller is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('新建项目')
        dialog.setMinimumWidth(520)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        form.setSpacing(10)

        root_edit, name_edit = self._new_project_identity_fields(dialog, form)
        error_label = self._new_project_error_label(dialog)
        self._add_project_path_preview(dialog, form, root_edit, name_edit, error_label)
        meta_edits = self._add_project_detail_fields(dialog, form)
        layout.addLayout(form)
        layout.addWidget(error_label)

        def _show_error(message: str, target_edit: LineEdit) -> None:
            error_label.setText(message)
            error_label.setVisible(True)
            target_edit.setFocus()

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        ok_btn = PrimaryPushButton('创建', dialog)
        ok_btn.setDefault(True)
        cancel_btn = PushButton('取消', dialog)
        cancel_btn.clicked.connect(dialog.reject)
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        def _accept() -> None:
            name = name_edit.text().strip()
            root = root_edit.text().strip()
            if not root:
                _show_error('项目根目录不能为空', root_edit)
                return
            if not name:
                _show_error('项目名称不能为空', name_edit)
                return
            if re.search(r'[<>:"/\\|?*]', name):
                _show_error('项目名称不能包含以下字符：< > : " / \\ | ? *', name_edit)
                return
            if name in {'.', '..'} or name.endswith('.'):
                _show_error('项目名称不能为 . 或 ..，且不能以句点结尾', name_edit)
                return
            meta = {key: edit.text().strip()
                    for key, edit in meta_edits.items() if edit.text().strip()}
            dialog.accept()
            self.project_controller.create_project(root, name, meta)

        ok_btn.clicked.connect(_accept)
        name_edit.setFocus()
        dialog.exec()

    def _open_project_dialog(self) -> None:
        """打开项目：目录对话框 → open_project。"""
        cancel_restore = getattr(self._page('homeInterface'), 'cancel_pending_restore', None)
        if callable(cancel_restore):
            cancel_restore()
        if not self.page_coordinator.project.can_change_project():
            return
        if not self._backend_ready:
            self._infobar('warning', '打开项目', '后端尚未就绪，请稍后再试')
            return
        if self.project_controller is None:
            return
        root = file_dialogs.getExistingDirectory(
            self, '选择项目目录', str(self.settings.get(
                'project_root', constants.DEFAULT_PROJECT_ROOT)))
        if root:
            self.project_controller.open_project(root)

    # ============================================================ 通用辅助
    def _infobar(self, level: str, title: str, content: str,
                 duration: int = None) -> None:
        """统一 InfoBar 用户反馈（success/info/warning/error）。"""
        fn = {'success': InfoBar.success, 'info': InfoBar.info,
              'warning': InfoBar.warning, 'error': InfoBar.error}.get(
            level, InfoBar.info)
        if duration is None:
            duration = {'success': 2000, 'info': 2000,
                        'warning': 3000, 'error': 15000}[level]  # 错误常驻更久，避免来不及读
        show_notice = getattr(getattr(self, 'output_panel', None), 'show_notice', None)
        if callable(show_notice) and show_notice(level, title, str(content), duration):
            return
        # 按提示栏正文的实际字宽折行，避免长路径横跨两侧工具区。
        from PyQt6.QtGui import QFont, QTextLayout, QTextOption

        font = QFont(self.font())
        font.setPixelSize(14)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        lines = []
        for paragraph in str(content).split('\n'):
            # QTextLine 的位置以 UTF-16 码元计，路径可能含非 BMP 字符。
            data = paragraph.encode('utf-16-le', errors='replace')
            layout = QTextLayout(paragraph, font)
            layout.setTextOption(option)
            layout.beginLayout()
            while (line := layout.createLine()).isValid():
                line.setLineWidth(540)
                start = 2 * line.textStart()
                stop = start + 2 * line.textLength()
                lines.append(data[start:stop].decode('utf-16-le'))
            layout.endLayout()
        message = '\n'.join(lines)
        fn(title=title, content=message,
           orient=Qt.Orientation.Horizontal, isClosable=True,
           position=InfoBarPosition.TOP, duration=duration, parent=self.stackedWidget)

    def _goto_page(self, object_name: str) -> None:
        """按 objectName 切导航页（HomePage.goto_page / 快速操作）。"""
        if object_name == 'agentInterface':
            self._set_agent_drawer_open(True)
            return
        if object_name == 'homeInterface':
            object_name = 'projectInterface'
        page = self.pages.get(str(object_name))
        if page is None and self._deferred_specs:
            # 预热未完成就切到延后页：立即同步构造全部剩余页面，避免空白页
            self.ensure_pages_ready()
            page = self.pages.get(str(object_name))
        if page is not None:
            self.switchTo(page)

    def _on_page_switched(self, index: int) -> None:
        """页面切换 → 顶部页签选中态同步 + 文件树按该页记忆的展开态收/放。"""
        widget = self.stackedWidget.widget(index)
        name = str(widget.objectName() or '') if widget is not None else ''
        top_nav = getattr(self, '_top_nav', None)
        if name and top_nav is not None:
            top_nav.setCurrentItem(name)
        if name and self._file_tree_panel is not None:
            self._file_tree_panel.apply_page(name)
        self._update_workspace_navigation()

    def _show_shortcuts_dialog(self) -> None:
        """F1 与设置页共用快捷键清单。"""
        from ui.settings_support import show_shortcuts

        show_shortcuts(self)

    def _current_project_id(self):
        if self.project_controller is None:
            return None
        return self.project_controller.current_project_id

    def _require_project(self) -> bool:
        """无项目门控（SPEC §7）：未打开项目时提示并返回 False。"""
        if not self._backend_ready:
            self._infobar('warning', '提示', '后端尚未就绪，请稍后再试')
            return False
        if not self._current_project_id():
            self._infobar('warning', '提示', '请先在主页打开或新建项目')
            return False
        return True

    def _require_line(self) -> str:
        """返回当前测线号；无项目/无测线时提示并返回 ''。

        当前测线的写入点在 PageCoordinator（候选 1 状态迁移），
        此处只读——须委托 coordinator，读 self 会 AttributeError
        且被 Qt 信号槽吞掉（表现为"运行处理链没反应"）。
        """
        if not self._require_project():
            return ''
        pc = self.page_coordinator
        if pc is None:
            return ''
        line_id = pc.current_line_id()   # coordinator 拥有该状态（候选 1 迁移）
        if not line_id:
            self._infobar('warning', '提示', '请先在项目页导入并选择测线')
            return ''
        return line_id

    def _job_bridge(self):
        if self.backend_controller is None:
            return None
        return getattr(self.backend_controller, 'job_bridge', None)

    # ============================================================ 关闭
    def closeEvent(self, event) -> None:
        if not self.page_coordinator.project.confirm_interpretation_close():
            event.ignore()
            return
        drawer_anim = getattr(self, '_agent_drawer_anim', None)
        if drawer_anim is not None:
            drawer_anim.stop()
        shutdown_startup = getattr(self._page('homeInterface'), 'shutdown', None)
        if callable(shutdown_startup):
            shutdown_startup()
        # 1) 先关解释标注会话（可能涉及后端会话资源）
        if self.interpretation_controller is not None:
            try:
                self.interpretation_controller.close_session()
            except Exception as e:  # noqa: BLE001
                logger.warning('关闭标注会话异常（已吞掉）: %s', e)
        # 2) 持久化管理器中的状态（包括尚未写盘的处理会话布局）。
        settings = self._page('settingsInterface')
        shutdown_settings = getattr(settings, 'shutdown', None)
        if callable(shutdown_settings):
            shutdown_settings()
        self._output_height_save.stop()
        self.settings.save()
        if self.agent_controller is not None:
            self.agent_controller.shutdown()
        spatial = self._page('spatialInterface')
        shutdown_spatial = getattr(spatial, 'shutdown', None)
        if callable(shutdown_spatial):
            shutdown_spatial()
        # 3) 后端 shutdown
        if self.backend_controller is not None:
            try:
                self.backend_controller.shutdown()
            except Exception as e:
                logger.warning('backend shutdown 异常（已吞掉）: %s', e)
        super().closeEvent(event)
