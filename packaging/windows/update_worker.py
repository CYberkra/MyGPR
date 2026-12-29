"""Standalone onefile worker. No imports from the tree being upgraded."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mygpr.infrastructure.updates import delta, delivery
from mygpr.infrastructure.updates.configuration import UpdateConfiguration
from mygpr.infrastructure.updates.process_mutex import MUTEX_NAME

REPAIR = 'MyGPR-Repair.exe'


def _exclusive():
    """Keep both mutex handles alive until restart. Never terminate another process."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    create.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handles = []
    for name in (MUTEX_NAME + '.Updating', MUTEX_NAME):
        for _ in range(300):
            handle = create(None, False, name)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
                handles.append(handle)
                break
            kernel.CloseHandle(handle)
            if name != MUTEX_NAME:
                raise RuntimeError('An update is already running')
            time.sleep(0.1)
        else:
            raise RuntimeError('MyGPR is still running')
    return lambda: [kernel.CloseHandle(h) for h in reversed(handles)]


def _repair_copy(root):
    # The installed worker may itself change. Execute the transaction from a
    # separate, byte-checked copy that can also be run after loss of power.
    path = delta.checked(root, REPAIR)
    sha = delta.digest(Path(sys.executable))
    if not path.exists():
        with open(sys.executable, 'rb') as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    if delta.digest(path) != sha:
        raise ValueError('Unexpected repair executable')
    return sha


def _notify(text):
    ctypes.windll.user32.MessageBoxW(None, text, 'MyGPR', 0x30)


def finish(root, command, token, tool, key, *, restart=True):
    release = _exclusive()
    fallback = False
    try:
        entry = delta.pending(root)
        if entry:
            _, token = entry
            offer = delivery.authenticate(token, tool, key)
            delta.recover(root, offer.verify_package(root), token)
            fallback = True
        elif command == 'apply':
            try:
                offer = delivery.authenticate(token, tool, key)
                offer.check_base(root)
                delta.install(root, offer.verify_package(root), token, expected=(offer.before, offer.after))
            except Exception:
                if delta.pending(root):
                    raise
                fallback = True
        else:
            return
        if not fallback:
            try:
                offer.cache(root).unlink(missing_ok=True)
            except OSError:
                pass  # A locked cache file must not prevent restarting a committed upgrade.
    finally:
        release()
    if not restart:
        # Unattended verification must still authenticate, lock, commit or roll back.
        if fallback and command == 'apply':
            raise RuntimeError('Full installer required')
        return
    environment = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT='1',
                       MYGPR_REPAIR_SHA=delta.digest(Path(sys.executable)))
    if fallback:
        environment['MYGPR_FULL_UPDATE'] = '1'
    subprocess.Popen([str(root / 'MyGPR.exe')], cwd=root, env=environment)


def main():
    exe = Path(sys.executable)
    command = sys.argv[1] if len(sys.argv) > 1 else 'recover'
    value = sys.argv[2] if len(sys.argv) > 2 else ''
    bundle = Path(sys._MEIPASS)
    tool = bundle / 'winsparkle-tool.exe'
    config = UpdateConfiguration.load(bundle / 'windows_updates.json')
    if exe.name == REPAIR:
        finish(exe.parent, command, value, tool, config.public_key, restart='--no-restart' not in sys.argv)
        return
    root = exe.parent.parent
    if command == 'probe':
        token = delivery.probe(config.feed(value), root, value, tool, config.public_key)
        if token:
            offer = delivery.authenticate(token, tool, config.public_key)
            print(offer.target, offer.size, offer.full_size, token)
    elif command == 'download':
        offer = delivery.authenticate(value, tool, config.public_key)
        delivery.download(root, offer)
        offer.check_base(root)
        print(_repair_copy(root))
    else:
        raise ValueError('Run MyGPR-Repair.exe from the application folder')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if Path(sys.executable).name == REPAIR and '--no-restart' not in sys.argv:
            _notify('无法安全完成更新。请关闭所有 MyGPR 窗口后再次运行 MyGPR-Repair.exe。'
                    '若仍然失败，请保留备份并在新目录安装完整版本。')
        raise
