"""Complete frozen applications and real HTTPS updater UI, explicitly dispatched on CI."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def acceptance():
    source = os.environ.get('MYGPR_CI_UPDATE_INPUTS')
    if sys.platform != 'win32' or os.environ.get('GITHUB_ACTIONS') != 'true' or not source:
        pytest.skip('Explicit Windows update_installation workflow with complete package artifacts required')
    spec = importlib.util.spec_from_file_location('verify_update', ROOT / 'packaging/windows/verify_update.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, Path(source)


def test_complete_legacy_installer_upgrade(acceptance):
    module, inputs = acceptance
    output = ROOT / 'output/ci-regressions/legacy-upgrade'
    output.mkdir(parents=True, exist_ok=True)
    previous = inputs / 'MyGPR-0.11.0-Windows-x64-Setup.exe'
    with urllib.request.urlopen('https://github.com/CYberkra/MyGPR/releases/download/v0.11.0/' + previous.name,
                                timeout=60) as response, previous.open('wb') as destination:
        while block := response.read(1024 * 1024):
            destination.write(block)
    with previous.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == '2dd386865850996cd242c01021e4105af21c8483cc5af9e6516d9e731130a72b'
    release = json.loads((inputs / 'release/build-provenance.json').read_text(encoding='utf-8'))
    source = output / 'original.h5'
    module.synthetic_source(source)
    subprocess.run([sys.executable, str(ROOT / 'packaging/windows/verify_install.py'),
        str(inputs / 'release/assets' / release['installer_name']), '--previous-installer', str(previous),
        '--expected-version', release['version'], '--hdf5', str(source), '--output', str(output / 'verification')],
        check=True, timeout=600)


def test_complete_signed_native_update_and_rejections(acceptance):
    module, inputs = acceptance
    module.run_acceptance(inputs, ROOT / 'output/ci-regressions/native-update',
        os.environ['MYGPR_CI_INSTALLER_SIGNATURE'], ROOT / 'output/update-tls/server.pem',
        ROOT / 'output/update-tls/server.key',
        ROOT / 'output/update-tools/WinSparkle-0.9.4/bin/winsparkle-tool.exe')


@pytest.mark.parametrize("baseline", [None, "0.16.1"], ids=["fresh", "previous-stable"])
def test_release_specific_full_install(acceptance, baseline):
    """Disposable runner only. Use the immutable merge build, never a rebuilt EXE."""
    module, inputs = acceptance
    tool = ROOT / 'output/update-tools/WinSparkle-0.9.4/bin/winsparkle-tool.exe'
    release, target, _, _ = module.verified_inputs(inputs, os.environ['MYGPR_CI_INSTALLER_SIGNATURE'], tool)
    assert release['version'] == '0.16.2'
    assert release['application_commit'] == '0bf4cc55d47768fa0a640a0e3eafdd2a2f6e2307'
    assert release['installer_sha256'] == '210dae23287240ce47e4f73525e3e5d30d71f3aafab4287a61d2367efbbd3e4b'
    output = ROOT / 'output/ci-regressions' / ('full-previous' if baseline else 'full-fresh')
    output.mkdir(parents=True)
    sample = output / 'synthetic.h5'
    module.synthetic_source(sample)
    command = [sys.executable, str(ROOT / 'packaging/windows/verify_install.py'), str(target),
               '--expected-version', release['version'], '--hdf5', str(sample), '--output', str(output / 'verified')]
    if baseline:
        import shutil
        previous = inputs / 'MyGPR-0.16.1-Windows-x64-Setup.exe'
        url = 'https://github.com/CYberkra/MyGPR/releases/download/v0.16.1/' + previous.name
        with urllib.request.urlopen(url, timeout=120) as source, previous.open('xb') as dest:
            shutil.copyfileobj(source, dest)
        with previous.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert actual == '0a91e9b657dc8560229181f84cf56fa5fb159baacb51ae003bc88195725e8172'
        command.extend(['--previous-installer', str(previous)])
    subprocess.run(command, cwd=ROOT, check=True, timeout=600)
