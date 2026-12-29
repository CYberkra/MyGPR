"""Optional signed extension to the existing WinSparkle full-installer feed."""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request

from defusedxml import ElementTree

from . import delta
from .configuration import https_url, windows_build_version

ELEMENT = '{urn:mygpr:windows:delta:1}patch'
SPARKLE = '{http://www.andymatuschak.org/xml-namespaces/sparkle}'


def _number(version):
    return tuple(map(int, windows_build_version(version).split('.')))


@dataclass(frozen=True)
class Offer:
    channel: str
    base: str
    target: str
    before: str
    after: str
    url: str
    size: int
    sha256: str
    full_url: str
    full_size: int
    full_sha256: str
    full_signature: str
    platform: str = 'windows-x64'
    schema: str = 'mygpr.windows_delta.v1'

    def payload(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode('ascii')

    def token(self, signature):
        return base64.b64encode(self.payload()).decode('ascii') + '.' + signature

    def validate(self):
        if (self.schema != 'mygpr.windows_delta.v1' or self.platform != 'windows-x64'
                or self.channel not in ('stable', 'preview') or _number(self.base) >= _number(self.target)
                or (self.channel == 'stable' and _number(self.target)[-1] != 60000)
                or type(self.size) is not int or type(self.full_size) is not int
                or not 0 < self.size <= self.full_size <= delta.MAX_TREE
                or not https_url(self.full_url).endswith('.exe') or not https_url(self.url).endswith('.zip')
                or len(base64.b64decode(self.full_signature, validate=True)) != 64
                or any(not re.fullmatch('[a-f0-9]{64}', h)
                       for h in (self.sha256, self.before, self.after, self.full_sha256))):
            raise ValueError('Invalid delta descriptor')

    def check_base(self, root):
        if self.size * 5 > self.full_size * 3:
            raise ValueError('Use the full installer')
        data = delta.inventory(root)
        files = delta.parse_inventory(data)
        if files[delta.INVENTORY] != self.before or delta.version(root) != self.base:
            raise ValueError('This delta is for a different build')
        delta.verify(root, files)

    def cache(self, root):
        return delta.checked(root, f'.mygpr-{self.sha256}.zip')

    def verify_package(self, root):
        path = self.cache(root)
        if path.stat().st_size != self.size or delta.digest(path) != self.sha256:
            raise ValueError('Corrupt update package')
        return path


def authenticate(token: str, tool: Path, key: str) -> Offer:
    """Verify exactly the publisher's bytes with the pinned build-time tool."""
    if len(token) > 16000:
        raise ValueError('Oversize delta descriptor')
    body, signature = token.split('.')
    if len(base64.b64decode(signature, validate=True)) != 64:
        raise ValueError('Invalid signature')
    raw = base64.b64decode(body, validate=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'offer'
        path.write_bytes(raw)
        subprocess.run([str(tool), 'verify', '--public-key', key, '--signature', signature, str(path)],
                       check=True, capture_output=True, timeout=15,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    offer = Offer(**json.loads(raw))
    offer.validate()
    return offer


def discover(xml, root, channel, tool, key):
    document = ElementTree.fromstring(xml, forbid_dtd=True)
    item = document.find('channel/item')
    if item is None:
        return None
    full = item.find('enclosure')
    if full is None:
        return None
    for node in item.findall(ELEMENT)[:4]:
        token = node.text or ''
        offer = authenticate(token, tool, key)
        if offer.channel != channel or offer.base != delta.version(root):
            continue
        required = {'url': offer.full_url, 'length': str(offer.full_size),
                    SPARKLE + 'os': offer.platform, SPARKLE + 'edSignature': offer.full_signature,
                    SPARKLE + 'shortVersionString': offer.target,
                    SPARKLE + 'version': windows_build_version(offer.target)}
        if not required.items() <= full.attrib.items():
            raise ValueError('Mismatched fallback installer')
        offer.check_base(root)
        return token
    return None


def _open(request):
    response = urllib.request.urlopen(request, timeout=15)
    try:
        https_url(response.geturl())
    except ValueError:
        response.close()
        raise
    return response


def probe(url, *args):
    with _open(https_url(url)) as response:
        xml = response.read((1 << 20) + 1)
    if len(xml) > 1 << 20:
        raise ValueError('Oversize appcast')
    return discover(xml, *args)


def download(root, offer, *, opener=_open):
    """Resume a content-addressed partial file. Never trust HTTP offsets alone."""
    final = offer.cache(root)
    if final.exists():
        try:
            return offer.verify_package(root)
        except ValueError:
            if delta.pending(root):
                raise
            final.unlink()
    partial = delta.checked(root, final.name + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= offer.size:
        if offset == offer.size and delta.digest(partial) == offer.sha256:
            return partial.replace(final)
        partial.unlink()
        offset = 0
    if shutil.disk_usage(root).free < offer.size - offset + (16 << 20):
        raise OSError('Insufficient free space')
    request = urllib.request.Request(offer.url, headers={'Accept-Encoding': 'identity'})
    if offset:
        request.add_header('Range', f'bytes={offset}-')
    with opener(request) as response:
        if response.status == 200:
            offset = 0
            partial.unlink(missing_ok=True)
        elif response.status != 206 or response.headers.get('Content-Range') != (
                f'bytes {offset}-{offer.size - 1}/{offer.size}'):
            raise ValueError('Invalid range response')
        if offset and partial.stat().st_nlink != 1:
            raise ValueError('Unsafe partial file')
        with partial.open('ab' if offset else 'xb') as output:
            while block := response.read(1 << 20):
                if output.tell() + len(block) > offer.size:
                    raise ValueError('Excess download data')
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
    if partial.stat().st_size != offer.size:
        raise http.client.IncompleteRead(b'', offer.size - partial.stat().st_size)
    if delta.digest(partial) != offer.sha256:
        partial.unlink()
        raise ValueError('Invalid download digest')
    return partial.replace(final)
