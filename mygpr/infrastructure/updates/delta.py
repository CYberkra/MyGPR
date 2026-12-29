"""File-level changes between authenticated Windows onedir inventories.

The delivery boundary verifies the signed archive digest before install *and*
recovery. Never use paths from a local journal or an installed inventory as
authority to overwrite a file.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import tempfile
import zipfile

from .configuration import windows_build_version

INVENTORY = 'mygpr-managed-files.txt'
TRANSACTION = '.mygpr-pending'
VERSION = '_internal/VERSION'
MAX_INDEX = 4 << 20
MAX_TREE = 2 << 30


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(root: Path, name: str) -> Path:
    """Check every existing component, including the installation root."""
    path = root
    for part in ('', *name.split('/')):
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            # New files may have missing parents. Continue checking the next component.
            info = None
        if info is not None and (stat.S_ISLNK(info.st_mode)
                                 or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f'Unsafe link: {path}')
    return path


def parse_inventory(data: bytes) -> dict[str, str]:
    files = {}
    seen = {}
    if len(data) > MAX_INDEX:
        raise ValueError('Inventory too large')
    for line in data.decode('utf-8').splitlines():
        sha, _, name = line.partition('|')
        if not re.fullmatch('[a-f0-9]{64}', sha) or not (name == 'MyGPR.exe' or name.startswith('_internal/')):
            raise ValueError('Invalid managed entry')
        parts = name.split('/')
        for i, part in enumerate(parts, start=1):
            if (not part or part.endswith((' ', '.')) or re.search(r'[\\:*?"<>|~\x00-\x1f]', part)
                    or PureWindowsPath(part).is_reserved()):
                raise ValueError('Unsafe Windows path')
            prefix = '/'.join(parts[:i])
            entry = (prefix, i == len(parts))
            if seen.setdefault(prefix.casefold(), entry) != entry:
                raise ValueError('Conflicting Windows paths')
        if name in files:
            raise ValueError('Duplicate managed entry')
        files[name] = sha
    if not {'MyGPR.exe', VERSION} <= files.keys():
        raise ValueError('Incomplete application inventory')
    files[INVENTORY] = hashlib.sha256(data).hexdigest()
    return files


def inventory(root: Path) -> bytes:
    with checked(root, INVENTORY).open('rb') as handle:
        return handle.read(MAX_INDEX + 1)


def verify(root: Path, files: dict[str, str]) -> None:
    for name, sha in files.items():
        path = checked(root, name)
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f'Unexpected file: {name}')


def version(root: Path) -> str:
    value = checked(root, VERSION).read_text(encoding='utf-8-sig').strip()
    windows_build_version(value)
    return value


def changed(old, new):
    names = {}
    for name in old.keys() | new.keys():
        if names.setdefault(name.casefold(), name) != name:
            raise ValueError('Case-only rename is not supported')
    return {name for name in names.values() if old.get(name) != new.get(name)}


def build(base: Path, target: Path, destination: Path) -> None:
    before, after = inventory(base), inventory(target)
    old, new = parse_inventory(before), parse_inventory(after)
    verify(base, old)
    verify(target, new)
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr('base.txt', before)
        archive.writestr(INVENTORY, after)
        for name in sorted((changed(old, new) & new.keys()) - {INVENTORY}):
            archive.write(target / name, name)


def _plan(archive: zipfile.ZipFile):
    for name in ('base.txt', INVENTORY):
        if archive.getinfo(name).file_size > MAX_INDEX:
            raise ValueError('Oversize inventory')
    old = parse_inventory(archive.read('base.txt'))
    new = parse_inventory(archive.read(INVENTORY))
    changes = changed(old, new)
    expected = {'base.txt', INVENTORY} | (changes & new.keys())
    if (len(archive.infolist()) != len(expected) or set(archive.namelist()) != expected
            or sum(info.file_size for info in archive.infolist()) > MAX_TREE):
        raise ValueError('Unexpected archive contents')
    return old, new, changes


def _check_metadata(root, old, new):
    # A leftover mygpr-*.dist-info folder changes Python version discovery.
    # Refuse to remove untracked or modified files to make such a folder empty.
    for folder in checked(root, '_internal').glob('mygpr-*.dist-info'):
        prefix = folder.relative_to(root).as_posix()
        checked(root, prefix)
        if any(name.startswith(prefix + '/') for name in new):
            continue
        if not any(name.startswith(prefix + '/') for name in old):
            raise ValueError('Unmanaged package metadata')
        for parent, directories, files in folder.walk(on_error=_raise_error):
            for entry in directories + files:
                name = (parent / entry).relative_to(root).as_posix()
                checked(root, name)
                if name not in old and not any(n.startswith(name + '/') for n in old):
                    raise ValueError('Unmanaged metadata entry')


def _raise_error(error):
    raise error


def _copy(source, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source, target.open('xb') as output:
        shutil.copyfileobj(source, output, 1 << 20)
        output.flush()
        os.fsync(output.fileno())


def _prune(root, removed):
    for name in removed:
        parent = checked(root, name).parent
        while parent != root and parent != root / '_internal':
            try:
                parent.rmdir()  # Never recursively remove a managed directory.
            except OSError:
                break
            parent = parent.parent


def _discard(work, changes):
    # The work directory can outlive the process. Do not recursively delete
    # foreign content introduced after a crash.
    for branch in ('old', 'new'):
        for name in changes:
            checked(work, branch + '/' + name).unlink(missing_ok=True)
        _prune(work, {branch + '/' + name for name in changes})
    checked(work, 'journal').unlink(missing_ok=True)
    work.rmdir()


def pending(root: Path) -> tuple[Path, str] | None:
    try:
        with checked(root, TRANSACTION).open('rb') as stream:
            folder, token = stream.read(16385).decode('ascii').split('\n')
    except FileNotFoundError:
        return None
    if not re.fullmatch(r'\.mygpr-stage-[a-z0-9_]{8}', folder) or len(token) > 16000:
        raise ValueError('Invalid transaction')
    return checked(root, folder), token


def recover(root: Path, package: Path, token: str = '') -> None:
    entry = pending(root)
    if not entry:
        return
    work, recorded = entry
    if token != recorded:
        raise ValueError('Unrelated transaction')
    with zipfile.ZipFile(package) as archive:
        old, new, changes = _plan(archive)
    # Only sanctioned intermediate states are recoverable. A file edited
    # after the interruption must never be overwritten during a retry.
    restore = []
    for name in changes:
        path = checked(root, name)
        actual = digest(path) if path.exists() else None
        if actual == old.get(name):
            continue
        if actual != new.get(name):
            raise ValueError(f'Cannot safely roll back: {name}')
        if name in old and digest(checked(work, 'old/' + name)) != old[name]:
            raise ValueError(f'Invalid backup: {name}')
        restore.append(name)
    for name in restore:
        path = checked(root, name)
        if name in old:
            path.parent.mkdir(parents=True, exist_ok=True)
            checked(work, 'old/' + name).replace(path)
        else:
            path.unlink()
    _prune(root, new.keys() - old.keys())
    verify(root, old)
    (root / TRANSACTION).unlink()
    _discard(work, changes)


def install(root: Path, package: Path, token: str = '', *, expected=None) -> None:
    """Stage and flush *all* replacements/backups before publishing the journal."""
    if pending(root):
        raise ValueError('Recover the interrupted transaction first')
    with zipfile.ZipFile(package) as archive:
        old, new, changes = _plan(archive)
        if expected and (old[INVENTORY], new[INVENTORY]) != expected:
            raise ValueError('Inventory mismatch')
        verify(root, old)
        _check_metadata(root, old, new)
        for name in new.keys() - old.keys():
            if checked(root, name).exists():
                raise ValueError(f'Unmanaged file: {name}')
        size = sum(z.file_size for z in archive.infolist())
        size += sum((root / n).stat().st_size for n in changes & old.keys())
        if shutil.disk_usage(root).free < size + (16 << 20):
            raise OSError('Insufficient free space')
        work = Path(tempfile.mkdtemp(prefix='.mygpr-stage-', dir=root))
        try:
            for name in changes:
                if name in new:
                    target = checked(work, 'new/' + name)
                    _copy(archive.open(name), target)
                    if digest(target) != new[name]:
                        raise ValueError(f'Invalid patch data: {name}')
                if name in old:
                    backup = checked(work, 'old/' + name)
                    _copy(checked(root, name).open('rb'), backup)
                    if digest(backup) != old[name]:
                        raise ValueError('Baseline changed during staging')
            journal = work / 'journal'
            with journal.open('xb') as output:
                output.write(f'{work.name}\n{token}'.encode('ascii'))
                output.flush()
                os.fsync(output.fileno())
            journal.replace(root / TRANSACTION)
        except Exception:
            _discard(work, changes)
            raise
    try:
        for name in sorted(changes, key=lambda n: (n == INVENTORY, n == 'MyGPR.exe', n)):
            target = checked(root, name)
            if name in old and digest(target) != old[name]:
                raise ValueError('Changed during installation')
            if name not in new:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                staged = checked(work, 'new/' + name)
                if name in old:
                    staged.replace(target)
                else:
                    # Atomic create-if-absent, including on Windows.
                    os.link(staged, target)
        _prune(root, old.keys() - new.keys())
        verify(root, new)
        _check_metadata(root, new, new)
        (root / TRANSACTION).unlink()
    except Exception:
        recover(root, package, token)
        raise
    _discard(work, changes)
