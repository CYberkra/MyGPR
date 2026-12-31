"""Opt-in release snapshots. No working copy, Git operations or installer mutations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile
from urllib.parse import urlsplit
import urllib.request
import zipfile

from .configuration import RELEASES_URL
from .delta import MAX_INDEX, TRANSACTION, checked, digest, inventory

CURRENT = 'CURRENT.txt'
_VERSION = r'[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}'
_SNAPSHOT = re.compile(rf'MyGPR-{_VERSION}-[0-9a-f]{{40}}')
_MAX_ARCHIVE = 64 << 20
_MAX_TREE = 256 << 20
_MAX_ENTRIES = 30000
_CHUNK = 256 << 10


class Cancelled(Exception):
    """The user cancelled before the atomic publication point."""


@dataclass(frozen=True)
class SourceRelease:
    version: str
    commit: str
    sha256: str
    size: int
    tree: str

    def __post_init__(self):
        if (not re.fullmatch(_VERSION, self.version) or not re.fullmatch('[0-9a-f]{40}', self.commit)
                or not all(re.fullmatch('[0-9a-f]{64}', h) for h in (self.sha256, self.tree))
                or type(self.size) is not int or not 0 < self.size <= _MAX_ARCHIVE):
            raise ValueError('仅支持带有可信源码摘要的正式安装版')

    @classmethod
    def installed(cls, internal: Path, display_version: str) -> SourceRelease:
        # This file travels *inside* the signed installer / authenticated delta.
        if checked(internal.parent, TRANSACTION).exists():
            raise ValueError('请先完成安装恢复')
        content = checked(internal, 'windows-build.json').read_bytes()
        # Detect mixed build files after an interrupted or incomplete installation.
        # Match only this file on the UI thread. Validating thousands of unrelated
        # Windows paths is reserved for the installer.
        managed = inventory(internal.parent)
        suffix = b'|_internal/windows-build.json'
        expected = hashlib.sha256(content).hexdigest().encode('ascii') + suffix
        if len(managed) > MAX_INDEX or [s for s in managed.splitlines() if s.endswith(suffix)] != [expected]:
            raise ValueError('安装版源码信息与安装清单不一致')
        metadata = json.loads(content)
        if (metadata['version'] != display_version
                or checked(internal, 'VERSION').read_text('utf-8-sig').strip() != display_version):
            raise ValueError('安装版版本信息不一致')
        return cls(display_version, metadata['application_commit'], metadata['source_sha256'],
                   metadata['source_size'], metadata['source_tree_sha256'])

    @property
    def folder(self):
        return f'MyGPR-{self.version}-{self.commit}'

    @property
    def filename(self):
        return f'MyGPR_V{self.version}_source.zip'

    @property
    def url(self):
        return f'{RELEASES_URL}/download/v{self.version}/{self.filename}'


@dataclass(frozen=True)
class SyncResult:
    path: Path
    downloaded: bool


def _check(cancelled):
    if cancelled():
        raise Cancelled()


def _validate_part(part):
    if (not part or part.endswith((' ', '.')) or part.casefold() in {'.git', '.hg', '.svn'}
            or re.search(r'[\\:*?"<>|~\x00-\x1f]', part) or PureWindowsPath(part).is_reserved()):
        raise ValueError('源码包含不安全的路径')


def tree_digest(root: Path, cancelled=lambda: False) -> str:
    """Canonical file inventory, independent of archive compression and timestamps."""
    hashes = {}
    total = 0

    def visit(directory):
        nonlocal total
        for path in directory.iterdir():
            _check(cancelled)
            _validate_part(path.name)
            checked(directory, path.name)
            if path.is_dir():
                visit(path)
            else:
                if not path.is_file() or path.stat().st_nlink != 1:
                    raise ValueError('源码目录含链接或特殊文件')
                total += path.stat().st_size
                if total > _MAX_TREE or len(hashes) >= _MAX_ENTRIES:
                    raise ValueError('源码目录超出大小限制')
                hashes[path.relative_to(root).as_posix()] = digest(path)

    visit(root)
    inventory = hashlib.sha256()
    for name in sorted(hashes):
        inventory.update(f'{hashes[name]}|{name}\n'.encode())
    return inventory.hexdigest()


def _check_url(url):
    target = urlsplit(url)
    if (target.scheme != 'https' or target.username is not None or target.password is not None
            or target.port not in (443, None)
            or target.hostname not in {'github.com', 'release-assets.githubusercontent.com',
                                       'objects.githubusercontent.com'}):
        raise ValueError('源码下载重定向地址不受信任')


class _ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _ReleaseProxy(urllib.request.ProxyHandler):
    def __init__(self):
        # Resolve each HTTPS hop separately. Never retain proxy URLs on the handler.
        super().__init__({})

    def https_open(self, req):
        proxy = urllib.request.getproxies().get('https')
        if not proxy or urllib.request.proxy_bypass(req.host):
            return
        # urllib tunnels HTTPS through HTTP CONNECT. Its default proxy_open can
        # add Basic credentials and does not implement TLS to the proxy itself.
        match = re.fullmatch(r'(?:http://)?((?:[\w.-]+|\[[a-f0-9:.]+\])(?::[0-9]{1,5})?)/?', proxy, re.I)
        if not match:
            raise ValueError('仅支持无需凭证的 HTTP 代理，请检查代理配置后重试')
        req.set_proxy(match[1], 'http')


def _open(url):
    _check_url(url)
    client = urllib.request.build_opener(_ReleaseProxy(), _ReleaseRedirect())
    return client.open(url, timeout=15)


def _download(release, path, opener, cancelled):
    checksum = hashlib.sha256()
    with opener(release.url) as response, path.open('xb') as out:
        while block := response.read(_CHUNK):
            _check(cancelled)
            if out.tell() + len(block) > release.size:
                raise ValueError('源码包超过预期大小')
            checksum.update(block)
            out.write(block)
        if out.tell() != release.size or checksum.hexdigest() != release.sha256:
            raise ValueError('源码包不完整或摘要不匹配')


def _entries(archive, release):
    prefix = f'MyGPR-{release.version}/'
    if archive.comment != release.commit.encode('ascii'):
        raise ValueError('源码包提交与安装版不符')
    if len(archive.infolist()) > _MAX_ENTRIES or sum(i.file_size for i in archive.infolist()) > _MAX_TREE:
        raise ValueError('源码包超出解压限制')
    seen, entries = {}, set()
    for item in archive.infolist():
        if item.orig_filename != item.filename or not item.filename.startswith(prefix):
            raise ValueError('源码目录或版本不匹配')
        kind = stat.S_IFMT(item.external_attr >> 16)
        if (kind not in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG)
                or item.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT or item.flag_bits & 1):
            raise ValueError('源码包含链接、特殊文件或加密条目')
        if item.filename in entries:
            raise ValueError('源码重复路径')
        entries.add(item.filename)
        if item.filename == prefix:
            continue
        relative = item.filename[len(prefix):].removesuffix('/')
        parts = relative.split('/')
        for index, part in enumerate(parts, 1):
            _validate_part(part)
            name = '/'.join(parts[:index])
            identity = (name, item.is_dir() or index < len(parts))
            if seen.setdefault(name.casefold(), identity) != identity:
                raise ValueError('源码路径冲突')
        if not item.is_dir():
            yield relative, item


def _unpack(path, stage, release, cancelled):
    stage.mkdir()
    with zipfile.ZipFile(path) as archive:
        for name, item in _entries(archive, release):
            _check(cancelled)
            target = checked(stage, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open('xb') as out:
                while block := source.read(_CHUNK):
                    _check(cancelled)
                    out.write(block)
    if (stage / 'VERSION').read_text('utf-8-sig').strip() != release.version:
        raise ValueError('源码 VERSION 与安装版不符')


def _current(root: Path):
    if not root.is_absolute() or not root.name or '..' in root.parts or str(root).startswith(('\\\\', '//')):
        raise ValueError('请选择本地独立目录')
    for parent in (*reversed(root.parents), root):
        checked(parent, '')
        if any(os.path.lexists(parent / item) for item in ('.git', '.hg', '.svn', 'MyGPR.exe', 'pyproject.toml')):
            raise ValueError('不能选择开发工作区或安装目录')
    if not root.is_dir():
        raise ValueError('源码目录不存在，请重新选择')
    pointer = checked(root, CURRENT)
    for path in root.iterdir():
        if path == pointer or re.fullmatch(r'\.mygpr-sync-[a-z0-9_]{8}', path.name):
            continue
        if not _SNAPSHOT.fullmatch(path.name) or not checked(root, path.name).is_dir():
            raise ValueError('请选择空目录或已有的 MyGPR 源码镜像')
    if not pointer.exists():
        return None
    if not pointer.is_file() or pointer.stat().st_size > 100 or pointer.stat().st_nlink != 1:
        raise ValueError('镜像索引异常，请更换目录')
    value = pointer.read_text('ascii').removesuffix('\n')
    if not _SNAPSHOT.fullmatch(value) or not checked(root, value).is_dir():
        raise ValueError('镜像索引异常，请更换目录')
    return value


def validate_directory(root: Path) -> None:
    _current(root)


def synchronize(release: SourceRelease, root: Path, *, cancelled=lambda: False, progress=lambda text: None,
                opener=_open) -> SyncResult:
    """Only publish a new snapshot. Never clean, merge or reset an existing one."""
    _check(cancelled)
    previous = _current(root)
    target = checked(root, release.folder)
    existing = target.exists()
    if existing:
        progress('正在核对本地源码…')
        if tree_digest(target, cancelled) != release.tree:
            raise ValueError('同版本源码已被修改，文件已保留，请选择其他目录')
        if previous == release.folder:
            return SyncResult(target, False)
    with tempfile.TemporaryDirectory(dir=root, prefix='.mygpr-sync-', ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        stage = work / 'snapshot'
        if not existing:
            progress(f'正在下载 v{release.version} 源码…')
            _download(release, work / 'source.zip', opener, cancelled)
            progress('正在验证提交并解压源码…')
            _unpack(work / 'source.zip', stage, release, cancelled)
            (work / 'source.zip').unlink()
            if tree_digest(stage, cancelled) != release.tree:
                raise ValueError('源码文件与安装版不匹配')
        pointer = work / CURRENT
        with pointer.open('xb') as out:
            out.write((release.folder + '\n').encode('ascii'))
            out.flush()
            os.fsync(out.fileno())
        _check(cancelled)
        if _current(root) != previous:
            raise ValueError('镜像已发生变化，请重试')
        if not existing:
            if os.path.lexists(target):
                raise ValueError('目标已存在，未覆盖任何文件')
            stage.rename(target)
        # An interruption here leaves a complete, reusable but inactive snapshot.
        if previous is not None:
            pointer.replace(root / CURRENT)
        elif os.name == 'nt':
            pointer.rename(root / CURRENT)  # Fail if a new file appeared in the meantime.
        else:
            os.link(pointer, root / CURRENT)
    return SyncResult(target, not existing)
