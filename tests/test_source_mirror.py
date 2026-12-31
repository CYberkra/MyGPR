"""Isolated source releases. No Git executable, credentials or network at runtime."""
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import stat
import threading
import zipfile

import pytest

from mygpr.infrastructure.updates import delta, source_mirror as mirror

COMMIT = '1' * 40


def package(tmp_path, version='1.2.3', commit=COMMIT, extra=None, content_version=None):
    source = tmp_path / f'source-{version}'
    source.mkdir()
    (source / 'VERSION').write_text(content_version or version, encoding='utf-8')
    (source / 'sub').mkdir()
    (source / 'sub/算法.py').write_bytes(b'example')
    data = io.BytesIO()
    prefix = f'MyGPR-{version}/'
    with zipfile.ZipFile(data, 'w') as archive:
        archive.comment = commit.encode()
        archive.writestr(prefix, b'')
        for item in sorted(source.rglob('*')):
            archive.write(item, prefix + item.relative_to(source).as_posix())
        if extra is not None:
            archive.writestr(extra, b'unexpected')
    payload = data.getvalue()
    release = mirror.SourceRelease(version, commit, hashlib.sha256(payload).hexdigest(),
                                   len(payload), mirror.tree_digest(source))
    return release, payload


@pytest.fixture
def root(tmp_path):
    dest = tmp_path / 'mirror'
    dest.mkdir()
    return dest


def install(release, root, data, **kwargs):
    return mirror.synchronize(release, root, opener=lambda url: io.BytesIO(data), **kwargs)


def test_two_releases_exact_versions_cached_and_old_edits_preserved(tmp_path, root):
    first, data = package(tmp_path)
    result = install(first, root, data)
    assert result.downloaded and result.path.joinpath('sub/算法.py').read_bytes() == b'example'
    assert (root / mirror.CURRENT).read_text().strip() == first.folder
    again = mirror.synchronize(first, root, opener=lambda url: pytest.fail('redundant download'))
    assert not again.downloaded
    result.path.joinpath('sub/算法.py').write_bytes(b'local edits')
    with pytest.raises(ValueError):
        install(first, root, data)
    second, data = package(tmp_path, '1.2.4', '2' * 40)
    assert install(second, root, data).path.name == second.folder
    assert result.path.joinpath('sub/算法.py').read_bytes() == b'local edits'
    assert (root / mirror.CURRENT).read_text().strip() == second.folder


@pytest.mark.parametrize('bad', ['wrong_version', 'wrong_commit', 'wrong_sha', 'wrong_tree', 'truncated'])
def test_mismatch_does_not_switch_and_can_retry(tmp_path, root, bad):
    first, data = package(tmp_path)
    install(first, root, data)
    release, data = package(tmp_path, '1.2.4', '2'*40)
    invalid = {'wrong_version': replace(release, version='1.2.5'), 'wrong_commit': replace(release, commit='3'*40),
               'wrong_sha': replace(release, sha256='f'*64), 'wrong_tree': replace(release, tree='e'*64)}
    with pytest.raises(ValueError):
        install(invalid.get(bad, release), root, data[:-1] if bad == 'truncated' else data)
    assert (root / mirror.CURRENT).read_text().strip() == first.folder
    assert {p.name for p in root.iterdir()} == {first.folder, mirror.CURRENT}
    assert install(release, root, data).downloaded


@pytest.mark.parametrize('name', ['../p', '/abs', 'C:/evil', 'x\\y', 'aux.py', '.git/config', 'sub/../x',
                                  'sub/a:b', 'SUB/算法.py', 'file.', 'name /test', 'link'])
def test_unsafe_archive_rejected(tmp_path, root, name):
    member = zipfile.ZipInfo('MyGPR-1.2.3/' + name)
    # On Windows ZipInfo normalizes backslashes when constructing test archives.
    member.filename = member.orig_filename
    if name == 'link':
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
    release, data = package(tmp_path, extra=member)
    with pytest.raises(ValueError, match='路径|链接|目录|冲突'):
        install(release, root, data)
    assert not list(root.iterdir())


def test_version_inside_an_otherwise_matching_archive_is_checked(tmp_path, root):
    release, data = package(tmp_path, content_version='1.2.2')
    with pytest.raises(ValueError, match='VERSION'):
        install(release, root, data)
    assert not list(root.iterdir())


def test_directory_changed_during_download_is_preserved(tmp_path, root):
    release, data = package(tmp_path)
    notes = root / 'notes'

    def fetch(url):
        notes.write_text('local work')
        return io.BytesIO(data)

    with pytest.raises(ValueError):
        mirror.synchronize(release, root, opener=fetch)
    assert list(root.iterdir()) == [notes] and notes.read_text() == 'local work'


def test_protect_developer_checkout_and_unrelated_data(tmp_path, root):
    release, _ = package(tmp_path)
    (root / '.git').write_text('gitdir: another-worktree')
    empty = root / 'empty'
    empty.mkdir()
    notes = root / 'notes'
    notes.write_bytes(b'uncommitted')
    for dest in [root, empty]:
        with pytest.raises(ValueError):
            mirror.synchronize(release, dest, opener=lambda _: pytest.fail('must not download'))
    (root / '.git').unlink()
    with pytest.raises(ValueError):
        mirror.synchronize(release, root, opener=lambda _: pytest.fail('must not download'))
    assert notes.read_bytes() == b'uncommitted' and not list(empty.iterdir())


def test_cancel_and_network_failure_leave_nothing_then_retry(tmp_path, root):
    release, payload = package(tmp_path)
    cancel = threading.Event()

    class Interrupted(io.BytesIO):
        def read(self, n):
            cancel.set()
            return super().read(n)

    with pytest.raises(mirror.Cancelled):
        mirror.synchronize(release, root, opener=lambda _: Interrupted(payload), cancelled=cancel.is_set)
    with pytest.raises(TimeoutError):
        mirror.synchronize(release, root, opener=lambda _: (_ for _ in ()).throw(TimeoutError()))
    assert not list(root.iterdir())
    assert install(release, root, payload).downloaded


def metadata_for(release):
    return dict(version=release.version, application_commit=release.commit, source_sha256=release.sha256,
                source_size=release.size, source_tree_sha256=release.tree)


def installation(path, release):
    internal = path / '_internal'
    internal.mkdir(parents=True)
    (path / 'MyGPR.exe').write_bytes(b'synthetic placeholder')
    (internal / 'VERSION').write_text(release.version)
    (internal / 'windows-build.json').write_text(json.dumps(metadata_for(release)))
    lines = [f'{delta.digest(p)}|{p.relative_to(path).as_posix()}\n' for p in path.rglob('*') if p.is_file()]
    (path / delta.INVENTORY).write_text(''.join(lines))
    return internal


def test_installed_metadata_requires_stable_identity(tmp_path):
    release, _ = package(tmp_path)
    internal = installation(tmp_path / 'app', release)
    assert mirror.SourceRelease.installed(internal, '1.2.3') == release
    assert release.url == 'https://github.com/CYberkra/MyGPR/releases/download/v1.2.3/MyGPR_V1.2.3_source.zip'
    with pytest.raises(ValueError):
        mirror.SourceRelease.installed(internal, '1.2.4')
    for change in [dict(version='1.2.3a1'), dict(commit='HEAD'), dict(sha256='x' * 64), dict(size=0)]:
        with pytest.raises(ValueError):
            replace(release, **change)
    (internal.parent / delta.TRANSACTION).touch()
    with pytest.raises(ValueError, match='恢复'):
        mirror.SourceRelease.installed(internal, '1.2.3')
    (internal.parent / delta.TRANSACTION).unlink()
    (internal / 'windows-build.json').write_text(json.dumps(metadata_for(replace(release, commit='a'*40))))
    with pytest.raises(ValueError):
        mirror.SourceRelease.installed(internal, '1.2.3')


@pytest.mark.parametrize('url', ['https://github.com.evil.invalid/zip', 'file:///tmp/zip',
                                  'https://user:pass@github.com/file', 'http://github.com/zip'])
def test_no_redirect_to_other_origins_or_credentials(url):
    with pytest.raises(ValueError):
        mirror._check_url(url)


@pytest.fixture
def proxy_network(monkeypatch):
    """Run real urllib routing, CONNECT setup and redirects without any socket I/O."""
    import http.client
    from email.message import Message
    import socket
    import ssl
    from urllib.response import addinfourl

    proxies, bypass, routes, replies = {}, set(), [], []
    monkeypatch.setattr(mirror.urllib.request, 'getproxies', lambda: proxies)
    monkeypatch.setattr(mirror.urllib.request, 'proxy_bypass', bypass.__contains__)
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **kw: pytest.fail('unexpected network'))

    def request(conn, method, path, data, headers, **kwargs):
        assert conn._context.check_hostname and conn._context.verify_mode == ssl.CERT_REQUIRED
        assert conn.timeout == 15 and method == 'GET'
        for sent in (headers, conn._tunnel_headers):
            assert not {'authorization', 'proxy-authorization', 'cookie'} & {k.lower() for k in sent}
        routes.append((conn.host, conn.port, conn._tunnel_host))
        if isinstance(replies[0], Exception):
            raise replies.pop(0)

    def response(conn):
        body = replies.pop(0)
        headers = Message()
        if isinstance(body, str):
            headers['Location'] = body
            body = b''
        result = addinfourl(io.BytesIO(body), headers, '', 302 if headers else 200)
        result.reason = 'simulated'
        return result

    monkeypatch.setattr(http.client.HTTPSConnection, 'request', request)
    monkeypatch.setattr(http.client.HTTPSConnection, 'getresponse', response)
    return proxies, bypass, routes, replies


def test_proxy_direct_tunnel_redirect_and_bypass(tmp_path, root, proxy_network):
    proxies, bypass, routes, replies = proxy_network
    release, payload = package(tmp_path)
    replies.extend([b'direct', 'https://release-assets.githubusercontent.com/example', payload])
    with mirror._open(release.url) as response:
        assert response.read() == b'direct'
    proxies['https'] = 'http://proxy.invalid:8123'
    bypass.add('release-assets.githubusercontent.com')
    assert mirror.synchronize(release, root).downloaded
    assert routes == [('github.com', 443, None), ('proxy.invalid', 8123, 'github.com'),
                      ('release-assets.githubusercontent.com', 443, None)]


@pytest.mark.parametrize('address', [
    pytest.param('http://example:fake@proxy.invalid:8080', id='userinfo'),
    pytest.param('socks5://proxy.invalid:1234', id='socks'),
    pytest.param('https://proxy.invalid:8443', id='tls-to-proxy'),
])
def test_proxy_refuses_credentials_or_unsupported_scheme_before_connect(proxy_network, address):
    proxies, _, routes, _ = proxy_network
    proxies['https'] = address
    with pytest.raises(ValueError, match='代理') as error:
        mirror._open('https://github.com/example')
    assert 'fake' not in str(error.value) and not routes


def test_proxy_failure_cancel_bad_redirect_and_retry(tmp_path, root, proxy_network):
    proxies, _, routes, replies = proxy_network
    release, payload = package(tmp_path)
    proxies['https'] = 'proxy.invalid:3128'
    replies.extend([TimeoutError(), payload, 'https://example.invalid/zip', payload])
    with pytest.raises(OSError):
        mirror.synchronize(release, root)
    with pytest.raises(mirror.Cancelled):
        mirror.synchronize(release, root, cancelled=lambda: len(routes) == 2)
    with pytest.raises(ValueError, match='重定向'):
        mirror.synchronize(release, root)
    assert not list(root.iterdir()) and routes == [('proxy.invalid', 3128, 'github.com')] * 3
    proxies['https'] = 'http://retry.invalid:8123'
    assert mirror.synchronize(release, root).downloaded
    assert routes[-1] == ('retry.invalid', 8123, 'github.com')


def test_cancel_before_publication_and_interrupted_switch(tmp_path, root, monkeypatch):
    first, data = package(tmp_path)
    install(first, root, data)
    second, data = package(tmp_path, '1.2.4', 'b'*40)
    cancel = threading.Event()
    with pytest.raises(mirror.Cancelled):
        install(second, root, data, cancelled=cancel.is_set,
                progress=lambda text: cancel.set() if '解压' in text else None)
    assert not (root / second.folder).exists()
    with monkeypatch.context() as m:
        def locked(*_):
            raise PermissionError('locked index')
        m.setattr(Path, 'replace', locked)
        with pytest.raises(PermissionError):
            install(second, root, data)
    assert (root / mirror.CURRENT).read_text().strip() == first.folder
    assert (root / first.folder / 'VERSION').read_text() == '1.2.3'
    retry = mirror.synchronize(second, root, opener=lambda _: pytest.fail('must reuse completed snapshot'))
    assert not retry.downloaded and (root / mirror.CURRENT).read_text().strip() == second.folder


def test_no_links_in_destination_or_existing_snapshot(tmp_path, root):
    import os
    release, payload = package(tmp_path)
    outside = tmp_path / 'external'
    outside.mkdir()
    alias = tmp_path / 'alias'
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(outside), str(alias))
    else:
        alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        install(release, alias, payload)
    snapshot = install(release, root, payload).path
    if os.name == 'nt':
        _winapi.CreateJunction(str(outside), str(snapshot / 'extra'))
    else:
        (snapshot / 'extra').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        install(release, root, payload)
    assert not list(outside.iterdir())


def test_build_exports_before_configuration_overrides(tmp_path, monkeypatch):
    import runpy
    build = runpy.run_path('packaging/windows/build.py')['export_release_source']
    source = tmp_path / 'source'
    module = source / 'mygpr/infrastructure/updates/source_mirror.py'
    module.parent.mkdir(parents=True)
    module.touch()
    (source / 'VERSION').write_text('1.2.3')
    (source / 'config.json').write_bytes(b'official source')

    def archive(args, cwd):
        assert args[:4] == ['git', 'archive', '--format=zip', '--prefix=MyGPR-1.2.3/'] and args[-1] == COMMIT
        with zipfile.ZipFile(args[-2], 'w') as out:
            out.comment = COMMIT.encode()
            for file in source.rglob('*'):
                if file.is_file():
                    out.write(file, 'MyGPR-1.2.3/' + file.relative_to(source).as_posix())

    monkeypatch.setitem(build.__globals__, 'run', archive)
    assert build(source, tmp_path, '1.2.3a1', COMMIT) == {}
    identity = build(source, tmp_path, '1.2.3', COMMIT)
    (source / 'config.json').write_bytes(b'private preview configuration')
    asset = tmp_path / 'assets/MyGPR_V1.2.3_source.zip'
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == identity['source_sha256']
    assert identity['source_tree_sha256'] != mirror.tree_digest(source)
    with zipfile.ZipFile(asset) as package_zip:
        assert package_zip.read('MyGPR-1.2.3/config.json') == b'official source'


def test_settings_page_off_manual_cancel_retry_auto_and_version_change(qapp, tmp_path, root, monkeypatch):
    import time
    from types import SimpleNamespace

    pytest.importorskip('qfluentwidgets')
    from PyQt6.QtWidgets import QWidget
    from ui.pages.settings_page import SettingsPage
    from ui.settings_manager import SettingsManager
    from ui.update_binding import UpdateBinding
    from mygpr.infrastructure.updates.configuration import UpdateConfiguration

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.settings = SettingsManager(str(tmp_path / 'settings.json'))
            self.page = SettingsPage(self)
            self.page.load_settings(self.settings.get_all())
            self.page.resize(930, 710)
            self.resize(930, 710)

        def _page(self, name):
            return self.page

    first, payload = package(tmp_path)
    internal = installation(tmp_path / 'app', first)
    current = first
    requests = []
    fail = False
    hold = threading.Event()
    hold.set()
    original = mirror.synchronize

    def fetch(url):
        requests.append(url)
        assert hold.wait(4)
        if fail:
            raise fail
        return io.BytesIO(payload)

    def configured_sync(*args, **kwargs):
        return original(*args, **kwargs, opener=fetch)

    monkeypatch.setattr('mygpr.interfaces.updates.synchronize', configured_sync)
    monkeypatch.setattr('ui.update_binding.sys', SimpleNamespace(platform='win32', frozen=True, _MEIPASS=str(internal)))
    monkeypatch.setattr('ui.update_binding._read_version', lambda: current.version)
    monkeypatch.setattr('ui.update_binding.windows_update_configuration',
                        lambda _: UpdateConfiguration('test', 'https://example.org/appcast.xml'))
    native_checks = []
    client = SimpleNamespace(start=lambda **kw: None, check=lambda **kw: native_checks.append(kw), cleanup=lambda: None)
    monkeypatch.setattr('ui.update_binding.windows_update_client', lambda _: client)
    monkeypatch.setattr('ui.source_binding.QFileDialog.getExistingDirectory', lambda *_: str(root))

    def open_settings():
        window = Window()
        binding = UpdateBinding(window)
        binding._timer.stop()
        window.page.select_category('about')
        window.show()
        qapp.processEvents()
        return window, binding, binding.panel

    def wait_until(predicate):
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert predicate()

    window, binding, panel = open_settings()
    try:
        assert panel.source_box.isVisible() and not panel.source_auto.isChecked()
        binding.source._automatic()
        assert not requests and not list(root.iterdir())
        with monkeypatch.context() as m:
            m.setattr('ui.source_binding.QFileDialog.getExistingDirectory', lambda *_: str(internal))
            panel.source_auto.click()
            assert not panel.source_auto.isChecked() and not requests
            assert not window.settings.get('source_mirror_directory')
        with monkeypatch.context() as m:
            m.setattr(window.settings, 'save', lambda: False)
            panel.source_auto.click()
            assert '保存' in panel.source_status.text()
            assert not panel.source_auto.isChecked() and not requests
        panel.source_choose.click()
        assert window.settings.get('source_mirror_directory') == str(root)
        hold.clear()
        panel.source_now.click()
        wait_until(lambda: len(requests) == 1)
        panel.source_now.click()
        hold.set()
        wait_until(lambda: binding.source.stop is None)
        assert '取消' in panel.source_status.text() and not list(root.iterdir())
        for fail in (TimeoutError('offline'), EOFError('incomplete archive')):
            panel.source_now.click()
            wait_until(lambda: binding.source.stop is None)
            assert '重试' in panel.source_status.text() and panel.source_now.isEnabled()
        fail = False
        panel.source_now.click()
        wait_until(lambda: binding.source.stop is None)
        assert (root / first.folder / 'VERSION').is_file()
        assert not panel.source_auto.isChecked() and not native_checks
        panel.source_auto.click()
        wait_until(lambda: binding.source.stop is None)
        assert '无需下载' in panel.source_status.text() and len(requests) == 4
        assert window.settings.get('source_sync_enabled')
    finally:
        hold.set()
        window.close()
        window.deleteLater()
        qapp.processEvents()

    current, payload = package(tmp_path, '1.2.4', '2' * 40)
    upgraded = installation(tmp_path / 'next', current)
    patch = tmp_path / 'update.zip'
    delta.build(internal.parent, upgraded.parent, patch)
    delta.install(internal.parent, patch)
    assert (root / mirror.CURRENT).read_text().strip() == first.folder
    window, binding, panel = open_settings()
    try:
        assert binding.source.timer.isActive()
        binding.source.timer.start(1)
        wait_until(lambda: len(requests) == 5 and binding.source.stop is None)
        assert requests[-1] == current.url
        assert (root / mirror.CURRENT).read_text().strip() == current.folder
        assert not native_checks
        panel.source_auto.click()
        assert not window.settings.get('source_sync_enabled')
        panel.check_button.click()
        assert native_checks == [dict(silent=False)]
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()

    # An older or damaged build cannot sync, even with an existing opt-in.
    assert SettingsManager(str(tmp_path / 'settings.json')).commit({'source_sync_enabled': True})
    (internal / 'windows-build.json').unlink()
    window, binding, panel = open_settings()
    try:
        assert not binding.source.timer.isActive() and not panel.source_now.isEnabled()
        assert '没有可验证' in panel.source_status.text() and len(requests) == 5
        panel.check_button.click()
        assert native_checks == [dict(silent=False)] * 2
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()
