"""Archive immutable Windows release builds for later file-level updates.

The archive contains only the managed frozen tree and build/check provenance.
It contains no installer credentials, user directories or signing keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

from mygpr.infrastructure.updates import delta

PREFIX = 'dist/MyGPR/'
MANIFEST = 'build-provenance.json'
CHECK = 'frozen-build-check.json'


def _identity(manifest: dict, check: dict, version: str, commit: str) -> None:
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise ValueError('Only stable release builds may be archived')
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Expected an immutable source commit')
    if manifest.get('version') != version or manifest.get('application_commit') != commit:
        raise ValueError('Build version or commit mismatch')
    if (check.get('status') != 'passed' or not check.get('frozen')
            or check.get('versions') != dict.fromkeys(('distribution', 'report', 'settings'), version)):
        raise ValueError('Frozen-build check is missing or inconsistent')


def _verify_zip(z: zipfile.ZipFile, version: str, commit: str | None) -> dict:
    if any(z.getinfo(name).file_size > delta.MAX_INDEX for name in (MANIFEST, CHECK)):
        raise ValueError('Oversize build metadata')
    manifest = json.loads(z.read(MANIFEST))
    check = json.loads(z.read(CHECK))
    _identity(manifest, check, version, commit or manifest.get('application_commit', ''))
    info = z.getinfo(PREFIX + delta.INVENTORY)
    if info.file_size > delta.MAX_INDEX:
        raise ValueError('Oversize frozen inventory')
    raw = z.read(info)
    files = delta.parse_inventory(raw)
    if hashlib.sha256(raw).hexdigest() != manifest.get('inventory_sha256'):
        raise ValueError('Frozen inventory differs from build provenance')
    names = {MANIFEST, CHECK} | {PREFIX + name for name in files}
    if set(z.namelist()) != names or len(z.infolist()) != len(names):
        raise ValueError('Unexpected or duplicate archive member')
    if sum(item.file_size for item in z.infolist()) > delta.MAX_TREE:
        raise ValueError('Frozen archive exceeds tree-size limit')
    if z.read(PREFIX + delta.VERSION).decode('utf-8-sig').strip() != version:
        raise ValueError('Archived application version mismatch')
    for name, expected in files.items():
        with z.open(PREFIX + name) as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'Archived file hash mismatch: {name}')
    return manifest


def verify_archive(archive: Path, version: str, commit: str | None = None) -> dict:
    with zipfile.ZipFile(archive) as z:
        return _verify_zip(z, version, commit)


def archive_build(root: Path, destination: Path, version: str, commit: str) -> None:
    manifest = json.loads((root / MANIFEST).read_text(encoding='utf-8'))
    check = json.loads((root / CHECK).read_text(encoding='utf-8'))
    _identity(manifest, check, version, commit)
    installer_name = f'MyGPR-{version}-Windows-x64-Setup.exe'
    installer = root / 'assets' / installer_name
    if (manifest.get('installer_name') != installer_name
            or delta.digest(installer) != manifest.get('installer_sha256')):
        raise ValueError('Installer hash differs from build provenance')
    tree = root / 'dist' / 'MyGPR'
    raw = delta.inventory(tree)
    if hashlib.sha256(raw).hexdigest() != manifest.get('inventory_sha256'):
        raise ValueError('Frozen inventory differs from build provenance')
    files = delta.parse_inventory(raw)
    delta.verify(tree, files)
    if delta.version(tree) != version:
        raise ValueError('Frozen application version mismatch')
    # No undisclosed files can be copied into an artifact.
    actual = {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()}
    if actual != files.keys():
        raise ValueError('Frozen tree contains untracked or missing files')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / destination.name
        with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as z:
            for filename in (MANIFEST, CHECK):
                z.write(root / filename, filename)
            for name in sorted(files):
                z.write(delta.checked(tree, name), PREFIX + name)
        verify_archive(temporary, version, commit)
        temporary.replace(destination)


def prepare_baselines(archive_dir: Path, target_manifest: Path, releases: list[tuple[str, str]],
                      stage: Path) -> list[dict]:
    """Check the two most recent *official* release versions selected by publisher."""
    target = json.loads(target_manifest.read_text(encoding='utf-8'))
    if len(releases) > 2 or len(releases) != len({version for version, _ in releases}):
        raise ValueError('Provide at most two distinct prior official release versions')
    results = []
    for version, commit in releases:
        report = {'version': version, 'status': 'unavailable'}
        if not re.fullmatch(r'\d+\.\d+\.\d+', version) or not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise ValueError('Expected a stable version and immutable release commit')
        if tuple(map(int, version.split('.'))) >= tuple(map(int, target['version'].split('.'))):
            raise ValueError('Baseline must precede the target version')
        archive = archive_dir / f'MyGPR-v{version}-frozen.zip'
        if not archive.is_file():
            report['reason'] = 'original frozen archive missing'
        else:
            report.update(_stage_baseline(archive, target, version, commit, stage))
        results.append(report)
    return results


def _stage_baseline(archive: Path, target: dict, version: str, commit: str, stage: Path) -> dict:
    # Invalid/tampered archives are a hard error, not silently accepted as a base.
    with zipfile.ZipFile(archive) as z:
        previous = _verify_zip(z, version, commit)
        if (previous['update_public_key'] != target['update_public_key']
                or previous['architecture'] != target['architecture']
                or target['architecture'].lower() not in ('amd64', 'x86_64')
                or previous['python'].split('.')[:2] != target['python'].split('.')[:2]):
            return {'status': 'unavailable', 'reason': 'incompatible signing key, architecture or Python ABI'}
        path = stage / f'v{version}'
        path.mkdir(parents=True, exist_ok=False)
        # Every path was verified on the same open archive.
        for name in z.namelist():
            output = path / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, output.open('xb') as dest:
                while block := source.read(1 << 20):
                    dest.write(block)
    tree = path / PREFIX.rstrip('/')
    delta.verify(tree, delta.parse_inventory(delta.inventory(tree)))
    return {'status': 'ready', 'delta_from': str(tree)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create')
    create.add_argument('--build-root', type=Path, required=True)
    create.add_argument('--archive', type=Path, required=True)
    create.add_argument('--version', required=True)
    create.add_argument('--commit', required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('--archive', type=Path, required=True)
    verify.add_argument('--version', required=True)
    verify.add_argument('--commit', required=True)
    baselines = commands.add_parser('baselines')
    baselines.add_argument('--archive-dir', type=Path, required=True)
    baselines.add_argument('--target-manifest', type=Path, required=True)
    baselines.add_argument('--previous-release', action='append', default=[],
                           metavar='VERSION=COMMIT')
    baselines.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'create':
        archive_build(args.build_root, args.archive, args.version, args.commit)
        print(delta.digest(args.archive))
    elif args.command == 'verify':
        verify_archive(args.archive, args.version, args.commit)
        print(delta.digest(args.archive))
    else:
        releases = []
        for entry in args.previous_release:
            version, sep, commit = entry.partition('=')
            if not sep:
                parser.error('Provide prior release as VERSION=COMMIT')
            releases.append((version, commit))
        print(json.dumps(prepare_baselines(args.archive_dir, args.target_manifest,
                                           releases, args.stage), indent=2))


if __name__ == '__main__':
    main()
