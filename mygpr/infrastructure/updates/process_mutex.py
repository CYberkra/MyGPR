"""Keep the Inno application mutex alive until the frozen process exits."""
import ctypes
import os
from pathlib import Path
import time
import sys

_HANDLE = None
MUTEX_NAME = r'Local\MyGPR.Application'


def hold_installer_mutex():
    global _HANDLE
    if sys.platform != 'win32' or not getattr(sys, 'frozen', False) or _HANDLE:
        return
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    create.restype = ctypes.c_void_p
    _HANDLE = create(None, False, MUTEX_NAME)
    if not _HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())


def check_pending_update(root: Path) -> bool:
    """Called immediately after creating the application mutex in the launcher."""
    from . import delta
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    existing = kernel.OpenMutexW
    existing.restype = ctypes.c_void_p
    existing.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p]
    if existing(0x100000, False, MUTEX_NAME + '.Updating'):
        return False
    if (root / delta.TRANSACTION).exists():
        ctypes.windll.user32.MessageBoxW(None, '上次更新中断，请关闭 MyGPR 并运行安装目录下的 MyGPR-Repair.exe。',
                                        'MyGPR', 0x30)
        return False
    # Only remove our own matching repair copy, after the worker has exited.
    expected = os.environ.pop('MYGPR_REPAIR_SHA', '')
    if expected:
        repair = delta.checked(root, 'MyGPR-Repair.exe')
        for _ in range(20):
            try:
                if repair.is_file() and delta.digest(repair) == expected:
                    repair.unlink()
                break
            except OSError:
                time.sleep(0.1)
    return True
