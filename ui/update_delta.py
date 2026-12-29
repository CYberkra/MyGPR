"""Manual update preference. Automatic checks and fallback stay with WinSparkle."""
from __future__ import annotations

import hashlib
import os
import subprocess

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog


class DeltaCheck(QObject):
    def __init__(self, binding, helper):
        super().__init__(binding)
        self.binding = binding
        self.helper = helper
        self.busy = False
        self.process = None
        self.progress = None
        self.token = ''
        QApplication.instance().aboutToQuit.connect(self.cancel)

    def start(self):
        if self.busy or self.binding.controller.busy:
            return
        self.busy = True
        self.binding.set_busy(True)
        self.binding.set_status('正在检查更新…')
        self._run('probe', self.binding._active_channel)

    def _run(self, action, value):
        process = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert('PYINSTALLER_RESET_ENVIRONMENT', '1')
        process.setProcessEnvironment(env)
        process.finished.connect(lambda code, status: self._done(process, action, code))
        process.errorOccurred.connect(lambda error: self._done(process, action, -1)
                                     if error == QProcess.ProcessError.FailedToStart else None)
        process.start(str(self.helper), [action, value])

    def cancel(self):
        if self.process is not None:
            process, self.process = self.process, None
            process.kill()
            process.deleteLater()
        self._reset()

    def _reset(self, message=''):
        if self.progress:
            self.progress.reset()
            self.progress.deleteLater()
            self.progress = None
        if self.busy:
            self.busy = False
            self.binding.set_busy(False)
            self.binding.set_status(message)

    def _full(self):
        self._reset()
        self.binding.controller.check()

    def _choice(self, target, size, full):
        box = QMessageBox(self.binding.window)
        box.setWindowTitle('更新 MyGPR')
        box.setText(f'可更新到 {target}。下载后将关闭并重启 MyGPR。')
        install = box.addButton(f'增量更新（{size / 1e6:.1f} MB）', QMessageBox.ButtonRole.AcceptRole)
        complete = box.addButton(f'完整安装包（{full / 1e6:.1f} MB）', QMessageBox.ButtonRole.ActionRole)
        box.addButton('稍后', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is install:
            return 'install'
        return 'full' if box.clickedButton() is complete else 'later'

    def _done(self, process, action, code):
        if process is not self.process:
            return
        self.process = None
        output = bytes(process.readAllStandardOutput()).decode('ascii', errors='replace').strip()
        process.deleteLater()
        if code or not output:
            self._full()
            return
        if action == 'probe':
            try:
                target, size, full, self.token = output.split()
                choice = self._choice(target, int(size), int(full))
            except ValueError:
                self._full()
                return
            if choice == 'full':
                self._full()
            elif choice == 'install':
                self.progress = QProgressDialog('正在下载并校验增量更新…', '取消', 0, 0, self.binding.window)
                self.progress.canceled.connect(self.cancel)
                self.progress.show()
                self._run('download', self.token)
            else:
                self._reset()
            return
        self._install(output)

    def _install(self, expected):
        binding = self.binding
        repair = self.helper.parent.parent / 'MyGPR-Repair.exe'
        try:
            with repair.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    self._full()
                    return
            allowed, reason = binding.prepare_close()
        except (RuntimeError, ValueError, OSError):
            self._reset('暂时无法安全退出，请稍后重试')
            return
        if not allowed:
            self._reset(reason)
            return
        self._reset()
        binding.freeze(True)
        if not binding.window.close():
            binding.freeze(False)
            binding.set_status('关闭已取消，未开始安装')
            return
        try:
            subprocess.Popen([str(repair), 'apply', self.token], cwd=repair.parent,
                             env=dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT='1'),
                             creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError:
            QMessageBox.warning(None, 'MyGPR', '无法启动增量安装，请重新打开 MyGPR 并选择完整安装包。')
