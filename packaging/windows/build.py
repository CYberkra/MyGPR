"""Build a Windows installer from an immutable source export and this recipe."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import runpy
import shutil
import struct
import subprocess
import sys
import zipfile

RECIPE = Path(__file__).resolve().parent
ROOT = RECIPE.parents[1]


def run(command, **kwargs):
    print(subprocess.list2cmdline([str(item) for item in command]), flush=True)
    subprocess.run([str(item) for item in command], check=True, **kwargs)


def create_app_icon(source: Path, destination: Path) -> None:
    """Use the same source-owned logo as the window and splash screen."""
    from PIL import Image

    with Image.open(source / 'ui/resources/mygpr_logo.png') as image:
        image.convert('RGBA').save(destination, format='ICO',
                                   sizes=[(size, size) for size in (16, 24, 32, 48, 64, 128, 256)])


def export_release_source(source: Path, output: Path, version: str, commit: str) -> dict:
    """Bind the exact release asset to the authenticated installer, before configuration overrides."""
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        return {}
    if not (source / 'mygpr/infrastructure/updates/source_mirror.py').is_file():
        return {}  # Historical builds predate opt-in source mirrors.
    from mygpr.infrastructure.updates.source_mirror import SourceRelease, tree_digest

    assets = output / 'assets'
    assets.mkdir(exist_ok=True)
    archive = assets / f'MyGPR_V{version}_source.zip'
    run(['git', 'archive', '--format=zip', f'--prefix=MyGPR-{version}/', '-o', archive, commit], cwd=ROOT)
    with zipfile.ZipFile(archive) as z:
        if (z.comment != commit.encode('ascii') or z.testzip() is not None
                or z.read(f'MyGPR-{version}/VERSION').decode('utf-8-sig').strip() != version):
            raise ValueError('Source package does not match the immutable build')
    with archive.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    release = SourceRelease(version, commit, checksum, archive.stat().st_size, tree_digest(source))
    return {'source_sha256': release.sha256, 'source_size': release.size, 'source_tree_sha256': release.tree}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-ref', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--inno', required=True, type=Path)
    parser.add_argument('--update-public-key-file', type=Path)
    parser.add_argument('--preview-feed', default='')
    parser.add_argument('--certificate-thumbprint', default='')
    args = parser.parse_args()
    if sys.platform != 'win32' or struct.calcsize('P') != 8:
        raise RuntimeError('Build requires 64-bit Windows Python')
    if sys.version_info[:2] == (3, 12) and sys.version_info[:3] < (3, 12, 12):
        raise RuntimeError('Use Python 3.12.12+ for freezing; older compiler/runtime patches fail SciPy imports')
    output = args.output.resolve()
    # Only task-owned output below the repository output tree may be replaced.
    allowed = (ROOT / 'output').resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError('Build output must be a subdirectory of repository/output')
    output.mkdir(parents=True, exist_ok=True)
    source = (output / 'source').resolve()
    if not source.is_relative_to(output):
        raise ValueError('Source export must remain inside the build output')
    if source.exists():
        shutil.rmtree(source)
    source.mkdir()
    commit = subprocess.check_output(
        ['git', 'rev-parse', '--verify', f'{args.source_ref}^{{commit}}'], cwd=ROOT, text=True).strip()
    archive = output / 'source.zip'
    run(['git', 'archive', '--format=zip', '-o', archive, commit], cwd=ROOT)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(source)
    version = (source / 'VERSION').read_text(encoding='utf-8-sig').strip()
    if metadata.version('mygpr') != version:
        raise ValueError('Install the source-ref wheel into the isolated build environment first')
    import tomllib
    from packaging.requirements import Requirement
    project = tomllib.loads((source / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    dependencies = project['dependencies'] + project['optional-dependencies']['gui']
    for dependency in dependencies:
        requirement = Requirement(dependency)
        if requirement.marker is None or requirement.marker.evaluate():
            if metadata.version(requirement.name) not in requirement.specifier:
                raise ValueError(f'Build environment does not satisfy {dependency}')
    run([sys.executable, '-m', 'pip', 'check'])
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
    )
    icon = output / 'MyGPR.ico'
    create_app_icon(source, icon)
    source_identity = export_release_source(source, output, version, commit)
    update_public_key = ''
    update_bundle = None
    update_module = source / 'mygpr/infrastructure/updates/configuration.py'
    if update_module.is_file():
        update_api = runpy.run_path(str(update_module))
        version_tuple = tuple(map(int, update_api['windows_build_version'](version).split('.')))
        if args.update_public_key_file:
            update_public_key = args.update_public_key_file.read_text(encoding='utf-8').strip()
            if not update_public_key:
                raise ValueError('The supplied update public key file is empty')
        update_config = source / 'config/windows_updates.json'
        config = json.loads(update_config.read_text(encoding='utf-8'))
        if not args.update_public_key_file:
            update_public_key = str(config.get('public_key') or '').strip()
        config.update(public_key=update_public_key, preview_feed=args.preview_feed)
        update_config.write_text(json.dumps(config, indent=2), encoding='utf-8')
        if update_public_key:
            update_api['UpdateConfiguration'].load(update_config)
            from update_tools import prepare_winsparkle
            update_bundle = prepare_winsparkle(output / 'updater')
    else:
        if args.update_public_key_file:
            raise ValueError('This source ref predates application update support')
        version_tuple = (*map(int, version.split('.')), 0)
    resource = VSVersionInfo(
        ffi=FixedFileInfo(filevers=version_tuple, prodvers=version_tuple,
                          mask=0x3f, flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
        kids=[StringFileInfo([StringTable('040904B0', [StringStruct(key, value) for key, value in {
            'CompanyName': 'MyGPR Project', 'FileDescription': 'MyGPR',
            'FileVersion': version, 'InternalName': 'MyGPR', 'OriginalFilename': 'MyGPR.exe',
            'ProductName': 'MyGPR', 'ProductVersion': version,
        }.items()])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])],
    )
    version_info = output / 'version-info.txt'
    version_info.write_text(str(resource), encoding='utf-8')
    notices = output / 'third-party-licenses'
    notices.mkdir(exist_ok=True)
    packages = []
    for distribution in metadata.distributions():
        name = distribution.metadata['Name']
        packages.append({'name': name, 'version': distribution.version,
                         'license': distribution.metadata.get('License-Expression') or
                                    distribution.metadata.get('License', '')})
        for file in distribution.files or []:
            if any(part.lower().startswith(('license', 'copying', 'notice')) for part in file.parts):
                origin = Path(distribution.locate_file(file))
                if origin.is_file():
                    destination = notices / name / str(file).replace('../', '')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(origin, destination)
    inventory = output / 'build-environment.json'
    inventory.write_text(json.dumps({'scope': 'build environment, including QA/build tools; not a bundled-module claim',
                                    'packages': sorted(packages, key=lambda row: row['name'].lower())},
                                   indent=2), encoding='utf-8')
    run([sys.executable, '-m', 'cyclonedx_py', 'environment', '--output-reproducible',
         '--of', 'JSON', '-o', output / 'windows-build-environment.cdx.json'])
    run([sys.executable, '-m', 'piplicenses', '--format=json', '--with-urls',
         '--output-file', output / 'windows-environment-licenses.json'])
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    environment.pop('MYGPR_FREEZE_WINSPARKLE', None)
    environment['PATH'] = os.pathsep.join([str(Path(sys.executable).parent),
                                          str(Path(os.environ['SystemRoot']) / 'System32'),
                                          os.environ['SystemRoot']])
    environment.update(MYGPR_FREEZE_SOURCE=str(source), MYGPR_FREEZE_ICON=str(icon),
                       MYGPR_FREEZE_VERSION_INFO=str(version_info))
    if update_bundle:
        environment['MYGPR_FREEZE_WINSPARKLE'] = str(update_bundle)
    run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
         '--distpath', output / 'dist', '--workpath', output / 'build', RECIPE / 'MyGPR.spec'],
        cwd=source, env=environment)
    dist = output / 'dist/MyGPR'
    worker = RECIPE / 'update_worker.py'
    if update_bundle and (source / 'mygpr/infrastructure/updates/delivery.py').is_file():
        # Independent interpreter, verifier and trust root survive an interrupted onedir swap.
        run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onefile', '--name', 'MyGPRUpdate',
             '--paths', source, '--specpath', output, '--workpath', output / 'worker-build',
             '--distpath', dist / '_internal', '--icon', icon,
             '--add-data', f'{update_config};.',
             '--add-data', str(update_bundle / 'bin/winsparkle-tool.exe') + ';.', worker],
            cwd=source, env=environment)
    if update_bundle:
        for license_name in ('COPYING', 'COPYING.expat'):
            target = notices / 'WinSparkle' / license_name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(update_bundle / license_name, target)
    shutil.copytree(notices, dist / '_internal/third-party-licenses', dirs_exist_ok=True)
    shutil.copy2(inventory, dist / '_internal/build-environment.json')
    for name in ('windows-build-environment.cdx.json', 'windows-environment-licenses.json'):
        shutil.copy2(output / name, dist / '_internal' / name)
    recipe_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(RECIPE.iterdir()) if path.is_file()}
    provenance = {**source_identity, 'version': version, 'application_commit': commit, 'application_ref': args.source_ref,
                  'python': sys.version, 'platform': platform.platform(), 'architecture': platform.machine(),
                  'build_environment': 'build-environment.json', 'recipe_sha256': recipe_hashes,
                  'pyinstaller': metadata.version('PyInstaller'),
                  'signed': bool(args.certificate_thumbprint), 'update_public_key': update_public_key}
    (dist / '_internal/windows-build.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    check_environment = environment.copy()
    check_environment.update(QT_QPA_PLATFORM='offscreen',
                             MYGPR_SETTINGS_FILE=str(output / 'build-check/config/settings.json'))
    run([dist / 'MyGPR.exe', '--package-check', output / 'frozen-build-check.json'],
        cwd=output, env=check_environment, timeout=120)
    signing = []
    if args.certificate_thumbprint:
        if not re.fullmatch(r'[0-9A-Fa-f]{40}', args.certificate_thumbprint):
            raise ValueError('Certificate thumbprint must be 40 hexadecimal characters')
        command = ['signtool.exe', 'sign', '/sha1', args.certificate_thumbprint,
                   '/fd', 'SHA256', '/td', 'SHA256', '/tr', 'https://timestamp.digicert.com']
        run([*command, dist / 'MyGPR.exe'])
        run(['signtool.exe', 'verify', '/pa', dist / 'MyGPR.exe'])
        signing = ['/DMyGPRSigned', '/SMyGPRSigner=' + subprocess.list2cmdline(command) + ' $f']
    # Only hashed files shipped by an earlier package can be removed on upgrade.
    managed = []
    for path in sorted(dist.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            managed.append(f'{digest}|{path.relative_to(dist).as_posix()}')
    (dist / 'mygpr-managed-files.txt').write_text('\n'.join(managed) + '\n', encoding='utf-8')
    provenance['inventory_sha256'] = hashlib.sha256((dist / 'mygpr-managed-files.txt').read_bytes()).hexdigest()
    run([args.inno.resolve(), f'/DAppVersion={version}', f'/DAppFileVersion={".".join(map(str, version_tuple))}',
         f'/DDistDir={dist}', f'/DOutputDir={output / "assets"}', f'/DIconPath={icon}',
         *signing, RECIPE / 'MyGPR.iss'])
    installer = output / 'assets' / f'MyGPR-{version}-Windows-x64-Setup.exe'
    with installer.open('rb') as stream:
        provenance.update(installer_name=installer.name, installer_sha256=hashlib.file_digest(stream, 'sha256').hexdigest())
    if signing:
        run(['signtool.exe', 'verify', '/pa', installer])
    (output / 'build-provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
