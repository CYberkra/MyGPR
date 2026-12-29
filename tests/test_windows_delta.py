"""Offline file-level updates. No installed copy, registry, user settings or live feed."""
import base64
from dataclasses import replace
import hashlib
import http.client
import io
import os
import subprocess
from types import SimpleNamespace
from pathlib import Path
import shutil
import zipfile

import pytest

from mygpr.infrastructure.updates import delta, delivery
from scripts.publish_windows_update import make_appcast, public_key


def frozen(root, version, files):
    files = {'_internal/VERSION': version.encode(), 'MyGPR.exe': version.encode(),
             '_internal/runtime.dll': b'unchanged', **files}
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    content = ''.join(f'{hashlib.sha256(data).hexdigest()}|{name}\r\n' for name, data in files.items())
    (root / delta.INVENTORY).write_bytes(content.encode())
    return root


@pytest.fixture
def pair(tmp_path):
    old = frozen(tmp_path / 'old', '1.2.3', {'_internal/gone.txt': b'old'})
    new = frozen(tmp_path / 'new', '1.3.0', {'_internal/add/a.txt': b'new'})
    package = tmp_path / 'patch.zip'
    delta.build(old, new, package)
    (old / 'project.h5').write_bytes(b'private synthetic fixture')
    return old, new, package


def assert_matches(root, reference):
    for item in reference.rglob('*'):
        if item.is_file():
            assert (root / item.relative_to(reference)).read_bytes() == item.read_bytes()
    assert (root / 'project.h5').read_bytes() == b'private synthetic fixture'


def test_exact_tree_with_add_remove_and_preservation(pair):
    old, new, package = pair
    with zipfile.ZipFile(package) as z:
        assert '_internal/runtime.dll' not in z.namelist()
        assert '_internal/gone.txt' not in z.namelist()
    delta.install(old, package)
    assert_matches(old, new)
    assert not (old / '_internal/gone.txt').exists()
    assert not (old / delta.TRANSACTION).exists()


@pytest.mark.parametrize('name', ['_internal/VERSION', 'MyGPR.exe', '_internal/runtime.dll', '_internal/add/a.txt'])
def test_drift_or_collision_never_overwrites(pair, name):
    old, _, package = pair
    (old / name).parent.mkdir(parents=True, exist_ok=True)
    (old / name).write_bytes(b'user data')
    with pytest.raises(ValueError):
        delta.install(old, package)
    assert (old / name).read_bytes() == b'user data'
    assert (old / '_internal/gone.txt').exists()


@pytest.mark.parametrize('name', ['../oops', 'C:/x', '_internal/../escape', '_internal/a:b', '_internal/NUL.txt',
                                  '_internal/foo.', '_internal/a\\b', 'user.txt', '_internal//x', '_internal/../x'])
def test_unsafe_windows_paths_rejected(name, pair):
    valid = delta.inventory(pair[0])
    with pytest.raises(ValueError):
        delta.parse_inventory(valid + ('a'*64 + '|' + name + '\n').encode())


def test_power_loss_and_repeat_recovery(pair, monkeypatch, tmp_path):
    old, _, package = pair
    backup = shutil.copytree(old, tmp_path / 'ref')
    original = Path.replace

    def interrupted(self, target):
        result = original(self, target)
        if target == old / 'MyGPR.exe':
            raise SystemExit
        return result

    with monkeypatch.context() as m:
        m.setattr(Path, 'replace', interrupted)
        with pytest.raises(SystemExit):
            delta.install(old, package)
    assert (old / delta.TRANSACTION).exists()
    delta.recover(old, package)
    delta.recover(old, package)
    assert_matches(old, backup)
    assert not (old / '_internal/add/a.txt').exists()


def test_rollback_when_an_existing_file_is_locked(monkeypatch, pair, tmp_path):
    old, _, package = pair
    before = shutil.copytree(old, tmp_path / 'reference')
    replace = Path.replace

    def locked(self, target):
        if target == old / 'MyGPR.exe':
            raise PermissionError('locked')
        return replace(self, target)

    monkeypatch.setattr(Path, 'replace', locked)
    with pytest.raises(PermissionError):
        delta.install(old, package)
    assert_matches(old, before)
    assert not (old / '_internal/add/a.txt').exists()
    assert not (old / delta.TRANSACTION).exists()


def test_space_preflight(monkeypatch, pair):
    old, _, package = pair
    monkeypatch.setattr(shutil, 'disk_usage', lambda root: SimpleNamespace(free=0))
    with pytest.raises(OSError, match='space'):
        delta.install(old, package)
    assert (old / '_internal/gone.txt').is_file()
    assert not (old / delta.TRANSACTION).exists()


def test_case_aliases_rejected(pair):
    old, _, _ = pair
    data = delta.inventory(old) + b'1' * 64 + b'|_internal/GONE.TXT\n'
    with pytest.raises(ValueError, match='Conflicting'):
        delta.parse_inventory(data)


def test_link_to_outside_folder_is_never_traversed(pair, tmp_path):
    old, _, package = pair
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = old / '_internal/add'
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='link'):
        delta.install(old, package)
    assert not list(outside.iterdir())


def test_reject_extra_zip_member(pair):
    old, _, package = pair
    with zipfile.ZipFile(package, 'a') as archive:
        archive.writestr('../extra', b'bad')
    with pytest.raises(ValueError, match='archive'):
        delta.install(old, package)
    assert (old / '_internal/gone.txt').exists()


def proposal(old, new, package):
    return delivery.Offer('stable', '1.2.3', '1.3.0', delta.digest(old / delta.INVENTORY),
                          delta.digest(new / delta.INVENTORY), 'https://example.org/update.zip',
                          package.stat().st_size, delta.digest(package), 'https://example.org/setup.exe',
                          100000, '0' * 64, base64.b64encode(bytes(64)).decode())


def test_older_wrong_or_expensive_offer_not_selected(pair):
    offer = proposal(*pair)
    offer.validate()
    with pytest.raises(ValueError):
        replace(offer, target='1.0.1').validate()
    with pytest.raises(ValueError):
        replace(offer, platform='windows-arm64').validate()
    with pytest.raises(ValueError):
        replace(offer, base='1.2.4').check_base(pair[0])
    with pytest.raises(ValueError):
        replace(offer, size=60001).check_base(pair[0])
    replace(offer, size=60000).check_base(pair[0])


class Response(io.BytesIO):
    def __init__(self, data, status=200, content_range=''):
        super().__init__(data)
        self.status = status
        self.headers = {'Content-Range': content_range}


@pytest.mark.parametrize('resume', [True, False])
def test_resume_or_restart_on_200(pair, resume):
    offer = proposal(*pair)
    root, _, package = pair
    data = package.read_bytes()
    with pytest.raises(http.client.IncompleteRead):
        delivery.download(root, offer, opener=lambda _: Response(data[:101]))

    def reopen(request):
        assert request.get_header('Range') == 'bytes=101-'
        if resume:
            return Response(data[101:], 206, f'bytes 101-{len(data)-1}/{len(data)}')
        return Response(data)

    assert delivery.download(root, offer, opener=reopen).read_bytes() == data


def test_invalid_range_and_digest_never_installed(pair):
    root, _, package = pair
    offer = proposal(*pair)
    data = package.read_bytes()
    with pytest.raises(ValueError, match='range'):
        delivery.download(root, offer, opener=lambda _: Response(data, 206, 'bytes 1-3/4'))
    with pytest.raises(ValueError, match='digest'):
        delivery.download(root, offer, opener=lambda _: Response(b'X' * len(data)))
    assert not offer.cache(root).exists()
    assert (root / '_internal/gone.txt').is_file()


def test_real_ed25519_descriptor_bound_to_full_installer(pair, tmp_path):
    location = os.environ.get('MYGPR_TEST_WINSPARKLE')
    if os.name != 'nt' or not location:
        pytest.skip('Requires pinned WinSparkle tools')
    tool = Path(location) / 'WinSparkle-0.9.4/bin/winsparkle-tool.exe'
    key = tmp_path / 'test.key'
    subprocess.run([tool, 'generate-key', '--file', key], check=True, capture_output=True)
    pub = public_key(tool, key)
    offer = proposal(*pair)
    descriptor = tmp_path / 'offer'
    descriptor.write_bytes(offer.payload())
    signature = subprocess.check_output([tool, 'sign', '--private-key-file', key, descriptor], text=True).strip()
    token = offer.token(signature)
    xml = make_appcast(version=offer.target, url=offer.full_url, notes_url='https://example.org/notes',
                       signature=offer.full_signature, length=offer.full_size, patches=[token])
    assert delivery.discover(xml, pair[0], 'stable', tool, pub) == token
    assert delivery.discover(xml, pair[0], 'preview', tool, pub) is None
    assert delivery.discover(xml, pair[1], 'stable', tool, pub) is None
    with pytest.raises(ValueError, match='fallback'):
        delivery.discover(xml.replace(b'setup.exe', b'other.exe'), pair[0], 'stable', tool, pub)
    modified = replace(offer, sha256='0' * 64).token(signature)
    with pytest.raises(subprocess.CalledProcessError):
        delivery.authenticate(modified, tool, pub)


def test_unmanaged_metadata_survives_without_corrupting_version(tmp_path):
    old = frozen(tmp_path / 'seed', '1.0.0', {'_internal/mygpr-1.0.0.dist-info/METADATA': b'original'})
    new = frozen(tmp_path / 'target', '1.0.1', {'_internal/mygpr-1.0.1.dist-info/METADATA': b'target'})
    package = tmp_path / 'signed.zip'
    delta.build(old, new, package)
    notes = old / '_internal/mygpr-1.0.0.dist-info/local.txt'
    notes.write_bytes(b'user data')
    with pytest.raises(ValueError, match='metadata'):
        delta.install(old, package)
    assert notes.read_bytes() == b'user data'
    assert delta.version(old) == '1.0.0' and not delta.pending(old)


def test_tampered_payload_never_reaches_live_tree(pair, tmp_path):
    root, _, package = pair
    invalid = tmp_path / 'invalid.zip'
    with zipfile.ZipFile(package) as original, zipfile.ZipFile(invalid, 'w') as changed:
        for name in original.namelist():
            changed.writestr(name, b'bad' if name == 'MyGPR.exe' else original.read(name))
    with pytest.raises(ValueError, match='patch data'):
        delta.install(root, invalid)
    assert delta.version(root) == '1.2.3' and not delta.pending(root)
    assert not list(root.glob('.mygpr-stage-*'))


def test_refuse_recovery_over_user_modification(pair, monkeypatch):
    old, _, package = pair
    original = Path.replace

    def interrupted(self, target):
        result = original(self, target)
        if target == old / 'MyGPR.exe':
            raise SystemExit
        return result

    with monkeypatch.context() as context:
        context.setattr(Path, 'replace', interrupted)
        with pytest.raises(SystemExit):
            delta.install(old, package)
    user = old / '_internal/add/a.txt'
    user.write_bytes(b'edited after interruption')
    with pytest.raises(ValueError, match='safely roll back'):
        delta.recover(old, package)
    assert user.read_bytes() == b'edited after interruption' and delta.pending(old)
