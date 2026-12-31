"""Optional source snapshot binding. Independent of WinSparkle checks and consent."""
from __future__ import annotations

from dataclasses import dataclass
import http.client
from pathlib import Path
import threading
import zipfile

from PyQt6.QtCore import QObject, QSignalBlocker, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication, QFileDialog

from ui.controllers.backend_controller import run_command
from ui.desktop_backend_facade import installed_source_release, sync_source_release, validate_source_directory


@dataclass
class _SourceCommand:
    release: object
    directory: Path
    stop: threading.Event
    progress: object
    finished: object

    def execute(self):
        result = None
        message = '无法完成源码同步，请重试'
        try:
            result = sync_source_release(self.release, self.directory, self.stop.is_set, self.progress.emit)
            message = '已取消源码同步'
        except ValueError as error:
            message = f'源码同步失败：{error}'
        except (OSError, http.client.HTTPException, zipfile.BadZipFile):
            message = '源码同步失败，请检查网络、磁盘空间和目录权限后重试'
        except (RuntimeError, OverflowError, EOFError, zipfile.LargeZipFile):
            message = '无法读取源码包，请重试'
        finally:
            if self.stop.is_set() and result is None:
                message = '已取消源码同步'
            try:
                self.finished.emit(result, message)
            except RuntimeError:
                # Parent window already destroyed during application shutdown.
                self.stop.set()


class SourceBinding(QObject):
    _progress = pyqtSignal(str)
    _finished = pyqtSignal(object, str)

    def __init__(self, binding, internal, version):
        super().__init__(binding)
        self.panel = panel = binding.panel
        self.settings = binding.window.settings
        self.stop = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._automatic)
        if internal is None:
            return
        panel.source_box.show()
        try:
            self.release = installed_source_release(internal, version)
        except (OSError, ValueError, TypeError, KeyError):
            panel.source_status.setText('此安装版没有可验证的正式源码信息')
            panel.source_box.setEnabled(False)
            return
        self._progress.connect(panel.source_status.setText)
        self._finished.connect(self._done)
        self._refresh()
        panel.source_auto.toggled.connect(self._toggle)
        panel.source_choose.clicked.connect(self._choose)
        panel.source_now.clicked.connect(self._manual)
        QApplication.instance().aboutToQuit.connect(self.cancel)
        binding.window.destroyed.connect(self.cancel)
        if self.settings.get('source_sync_enabled', False):
            self.timer.start(5000)

    def _refresh(self):
        with QSignalBlocker(self.panel.source_auto):
            self.panel.source_auto.setChecked(self.settings.get('source_sync_enabled', False))
        folder = self.settings.get('source_mirror_directory', '')
        self.panel.source_path.setText(folder or '请选择独立空目录，已有版本会保留。')
        self.panel.source_status.setText(f'正式源码 v{self.release.version} · {self.release.commit[:12]}')

    def _save(self, **changes):
        saved = self.settings.commit(changes)
        self._refresh()
        if not saved:
            self.panel.source_status.setText('无法保存源码同步设置，未更改原有偏好')
        return saved

    def _choose(self):
        directory = QFileDialog.getExistingDirectory(self.panel, '选择独立源码镜像目录',
                                                      self.settings.get('source_mirror_directory', ''))
        if not directory:
            return False
        try:
            validate_source_directory(Path(directory))
        except (OSError, ValueError):
            self.panel.source_status.setText('请选择独立空目录或已有源码镜像，不能使用开发或安装目录')
            return False
        return self._save(source_mirror_directory=directory, source_sync_last_commit='')

    def _toggle(self, enabled):
        self.timer.stop()
        if enabled and not self.settings.get('source_mirror_directory', '') and not self._choose():
            with QSignalBlocker(self.panel.source_auto):
                self.panel.source_auto.setChecked(False)
            return
        if self._save(source_sync_enabled=enabled) and enabled:
            self._start()

    def _automatic(self):
        if (self.settings.get('source_sync_enabled', False)
                and self.settings.get('source_mirror_directory', '')
                and self.settings.get('source_sync_last_commit', '') != self.release.commit):
            self._start()

    def _manual(self):
        self.timer.stop()
        if self.stop is not None:
            self.cancel()
            self.panel.source_status.setText('正在取消源码同步…')
            self.panel.source_now.setEnabled(False)
        elif self.settings.get('source_mirror_directory', '') or self._choose():
            self._start()

    def _start(self):
        if self.stop is not None:
            return
        self.stop = threading.Event()
        self.panel.source_choose.setEnabled(False)
        self.panel.source_auto.setEnabled(False)
        self.panel.source_now.setText('取消同步')
        self.panel.source_status.setText('正在检查源码镜像…')
        directory = Path(self.settings.get('source_mirror_directory'))
        run_command(_SourceCommand(self.release, directory, self.stop, self._progress, self._finished),
                    name='mygpr-source-sync')

    def cancel(self):
        self.timer.stop()
        if self.stop is not None:
            self.stop.set()

    def _done(self, result, message):
        self.stop = None
        self.panel.source_choose.setEnabled(True)
        self.panel.source_auto.setEnabled(True)
        self.panel.source_now.setEnabled(True)
        self.panel.source_now.setText('仅同步源码')
        if result is not None:
            action = '已同步' if result.downloaded else '已核对，无需下载'
            message = f'{action} · {result.path.name}'
            if not self.settings.commit({'source_sync_last_commit': self.release.commit}):
                message += '（同步记录未保存）'
        self.panel.source_status.setText(message)
