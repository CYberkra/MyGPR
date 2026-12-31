"""Release archive and baseline selection use only exact synthetic frozen files."""
from pathlib import Path
import hashlib
import json
import zipfile

import pytest

from mygpr.infrastructure.updates import delta
from scripts.archive_windows_build import archive_build, prepare_baselines, verify_archive

COMMIT = 'a' * 40


def fixture_build(root, version='1.2.3'):
    tree = root / 'dist' / 'MyGPR'
    files = {'MyGPR.exe': b'exe', delta.VERSION: version.encode(),
             '_internal/runtime.dll': b'dependency'}
    for name, data in files.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    inventory = ''.join(f'{hashlib.sha256(data).hexdigest()}|{name}\n'
                        for name, data in files.items()).encode()
    (tree / delta.INVENTORY).write_bytes(inventory)
    installer = root / 'assets' / f'MyGPR-{version}-Windows-x64-Setup.exe'
    installer.parent.mkdir()
    installer.write_bytes(b'installer')
    manifest = {'version': version, 'application_commit': COMMIT,
                'inventory_sha256': hashlib.sha256(inventory).hexdigest(),
                'installer_name': installer.name, 'installer_sha256': delta.digest(installer),
                'update_public_key': 'fixture', 'architecture': 'AMD64',
                'python': '3.13.18 fixture'}
    (root / 'build-provenance.json').write_text(json.dumps(manifest), encoding='utf-8')
    (root / 'frozen-build-check.json').write_text(json.dumps(
        {'status': 'passed', 'frozen': True, 'versions': dict.fromkeys(('distribution', 'report', 'settings'), version)}),
        encoding='utf-8')
    return root


def test_archive_verify_and_baseline_plan(tmp_path):
    root = fixture_build(tmp_path / 'build')
    archive = tmp_path / 'archives' / 'MyGPR-v1.2.3-frozen.zip'
    archive_build(root, archive, '1.2.3', COMMIT)
    assert verify_archive(archive, '1.2.3', COMMIT)['application_commit'] == COMMIT
    target = fixture_build(tmp_path / 'target', '1.2.4') / 'build-provenance.json'
    results = prepare_baselines(archive.parent, target, [('1.2.3', COMMIT), ('1.2.2', 'b' * 40)], tmp_path / 'stage')
    assert results[0]['status'] == 'ready'
    delta.verify(Path(results[0]['delta_from']), delta.parse_inventory(
        delta.inventory(root / 'dist' / 'MyGPR')))
    assert results[1]['status'] == 'unavailable'
    assert 'missing' in results[1]['reason']
    with pytest.raises(FileExistsError):
        archive_build(root, archive, '1.2.3', COMMIT)


@pytest.mark.parametrize('fault', ['file', 'extra', 'installer', 'commit', 'check'])
def test_archive_rejects_unverified_build(tmp_path, fault):
    root = fixture_build(tmp_path / 'build')
    if fault == 'file':
        (root / 'dist/MyGPR/MyGPR.exe').write_bytes(b'modified')
    elif fault == 'extra':
        (root / 'dist/MyGPR/private.txt').write_bytes(b'not managed')
    elif fault == 'installer':
        (root / 'assets/MyGPR-1.2.3-Windows-x64-Setup.exe').write_bytes(b'modified')
    elif fault == 'check':
        (root / 'frozen-build-check.json').write_text('{}', encoding='utf-8')
    archive = tmp_path / 'bad.zip'
    with pytest.raises(ValueError):
        archive_build(root, archive, '1.2.3', 'b' * 40 if fault == 'commit' else COMMIT)
    assert not archive.exists()


def test_tampered_archive_rejected(tmp_path):
    root = fixture_build(tmp_path / 'build')
    archive = tmp_path / 'original.zip'
    archive_build(root, archive, '1.2.3', COMMIT)
    bad = tmp_path / 'bad.zip'
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(bad, 'w') as dest:
        for name in src.namelist():
            dest.writestr(name, b'changed' if name.endswith('MyGPR.exe') else src.read(name))
    with pytest.raises(ValueError):
        verify_archive(bad, '1.2.3', COMMIT)


def test_incompatible_baseline_is_not_staged(tmp_path):
    root = fixture_build(tmp_path / 'build')
    archive = tmp_path / 'archives' / 'MyGPR-v1.2.3-frozen.zip'
    archive_build(root, archive, '1.2.3', COMMIT)
    target = fixture_build(tmp_path / 'target', '1.2.4') / 'build-provenance.json'
    manifest = json.loads(target.read_text())
    manifest['python'] = '3.12.12 fixture'
    target.write_text(json.dumps(manifest))
    result = prepare_baselines(archive.parent, target, [('1.2.3', COMMIT)], tmp_path / 'stage')
    assert result[0]['status'] == 'unavailable'
    assert not (tmp_path / 'stage').exists()



def test_baseline_rejects_wrong_official_commit(tmp_path):
    root = fixture_build(tmp_path / 'build')
    archive = tmp_path / 'archives' / 'MyGPR-v1.2.3-frozen.zip'
    archive_build(root, archive, '1.2.3', COMMIT)
    target = fixture_build(tmp_path / 'target', '1.2.4') / 'build-provenance.json'
    with pytest.raises(ValueError, match='commit mismatch'):
        prepare_baselines(archive.parent, target, [('1.2.3', 'b' * 40)], tmp_path / 'stage')
    assert not (tmp_path / 'stage').exists()
