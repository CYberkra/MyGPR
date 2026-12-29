"""Opt-in isolated acceptance with two frozen trees and a signed localhost feed."""
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from mygpr.infrastructure.updates import delta, delivery

pytestmark = pytest.mark.skipif(os.name != 'nt' or not os.getenv('MYGPR_DELTA_QA'),
                                reason='Requires two dedicated Windows delta builds')


def local_certificate(folder):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'localhost')])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost')]), critical=False)
            .sign(key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    path, private = folder / 'cert.pem', folder / 'tls.key'
    path.write_bytes(cert.public_bytes(pem))
    private.write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return path, private


def test_signed_delta_via_settings_button(qapp, monkeypatch):
    from PyQt6.QtWidgets import QWidget
    from ui.update_binding import UpdateBinding
    from ui.widgets.update_panel import UpdatePanel

    qa = Path(os.environ['MYGPR_DELTA_QA']).resolve()
    seed, target = qa / 'seed', qa / 'target'
    feed = qa / 'feed'
    xml = (feed / 'appcast.xml').read_bytes()
    source = seed / 'dist/MyGPR'
    new = target / 'dist/MyGPR'
    config = json.loads((source / '_internal/config/windows_updates.json').read_text())
    assert config['preview_feed'] == 'https://localhost:18453/appcast.xml'
    meta = json.loads((seed / 'build-provenance.json').read_text())
    recipe = Path(__file__).resolve().parents[1] / 'packaging/windows/update_worker.py'
    assert delta.digest(recipe) == meta['recipe_sha256'][recipe.name] and '--no-restart' in recipe.read_text('utf-8')
    tool = seed / 'updater/WinSparkle-0.9.4/bin/winsparkle-tool.exe'
    key = config['public_key']
    token = delivery.discover(xml, source, 'preview', tool, key)
    offer = delivery.authenticate(token, tool, key)
    installer = target / 'assets' / offer.full_url.rsplit('/', 1)[-1]
    assert installer.stat().st_size == offer.full_size and delta.digest(installer) == offer.full_sha256
    subprocess.run([tool, 'verify', '--public-key', key, '--signature', offer.full_signature, installer],
                   capture_output=True, check=True)
    archive = feed / offer.url.rsplit('/', 1)[-1]
    assert offer.url == 'https://localhost:18453/' + archive.name
    full_checks, launches, requests = [], [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if self.path == '/appcast.xml':
                payload = xml
            elif self.path == '/' + archive.name:
                payload = archive.read_bytes()
                if not full_checks:
                    payload = b'!' + payload[1:]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.panel = UpdatePanel(self)
            prefs = {'update_channel': 'preview', 'update_automatic': False}
            self.settings = SimpleNamespace(get=prefs.get, set=prefs.__setitem__, save=lambda: True)
            self.interpretation_controller = None
            self._backend_ready = self._pages_warmed = True
            self.page_coordinator = SimpleNamespace(project=SimpleNamespace(_busy_sources=set(), _active_job_ids=set()),
                processing=SimpleNamespace(processing_job_id=''), jobs=SimpleNamespace(import_job_ids={}, spatial_job_ids={}))

        def _page(self, name):
            return SimpleNamespace(update_panel=self.panel)

    def full_check(silent):
        full_checks.append(silent)
        client.event('error')  # Suppress the native installer in a non-disposable account.

    def launch(argv, **kwargs):
        assert argv[1:] == ['apply', token]
        launches.append(subprocess.Popen([*argv, '--no-restart'], **kwargs))

    with tempfile.TemporaryDirectory(dir=qa) as scratch, ThreadingHTTPServer(('localhost', 18453), Handler) as server:
        folder = Path(scratch)
        app = shutil.copytree(source, folder / 'installed')
        (app / 'project.h5').write_bytes(b'synthetic test project')
        cert, private = local_certificate(folder)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, private)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv('SSL_CERT_FILE', str(cert))
        monkeypatch.setenv('NO_PROXY', 'localhost')
        monkeypatch.setenv('MYGPR_SETTINGS_FILE', str(folder / 'isolated/settings.json'))
        monkeypatch.setenv('MYGPR_RUNTIME_ROOT', str(folder / 'runtime'))
        monkeypatch.setattr('ui.update_binding.sys', SimpleNamespace(platform='win32', frozen=True,
                                                                    _MEIPASS=str(app / '_internal')))
        client = SimpleNamespace(start=lambda **kw: setattr(client, 'event', kw['event']), check=full_check,
                                 cleanup=lambda: None)
        monkeypatch.setattr('ui.update_binding.windows_update_client', lambda path: client)
        monkeypatch.setattr('ui.update_delta.subprocess', SimpleNamespace(Popen=launch,
                            CREATE_NO_WINDOW=subprocess.CREATE_NO_WINDOW))
        window = Window()
        binding = UpdateBinding(window)
        binding._timer.stop()
        monkeypatch.setattr(binding._delta, '_choice', lambda *_: 'install')
        started = time.perf_counter()
        try:
            for attempt in range(2):
                window.panel.check_button.click()
                deadline = time.monotonic() + 100
                while binding._delta.busy and time.monotonic() < deadline:
                    qapp.processEvents()
                    time.sleep(0.02)
                assert not binding._delta.busy and full_checks == [False]
                if attempt == 0:
                    assert requests == ['/appcast.xml', '/' + archive.name]
                    assert not launches and delta.version(app) == offer.base
                    started = time.perf_counter()
            assert len(launches) == 1 and launches[0].wait(120) == 0
        finally:
            server.shutdown()
            binding.controller.stop()
            window.deleteLater()
        elapsed = time.perf_counter() - started
        old_files = delta.parse_inventory(delta.inventory(source))
        expected = delta.parse_inventory(delta.inventory(new))
        delta.verify(app, expected)
        assert not any((app / path).exists() for path in old_files.keys() - expected.keys())
        assert (app / 'project.h5').read_bytes() == b'synthetic test project'
        assert not delta.pending(app)
        assert requests == ['/appcast.xml', '/' + archive.name] * 2
        report = folder / 'check.json'
        subprocess.run([app / 'MyGPR.exe', '--package-check', report], cwd=folder, check=True, timeout=120)
        result = json.loads(report.read_text(encoding='utf-8'))
        assert result['status'] == 'passed' and result['versions']['distribution'] == offer.target
        print(f'{offer.size} / {offer.full_size} bytes, {elapsed:.2f}s, {len(expected)} verified files')


def test_frozen_repair_after_main_executable_swap(monkeypatch):
    """Stop just before the inventory commit, then start the independent repair binary."""
    qa = Path(os.environ['MYGPR_DELTA_QA']).resolve()
    seed = qa / 'seed'
    source = seed / 'dist/MyGPR'
    meta = json.loads((seed / 'build-provenance.json').read_text())
    recipe = Path(__file__).resolve().parents[1] / 'packaging/windows/update_worker.py'
    assert delta.digest(recipe) == meta['recipe_sha256'][recipe.name] and '--no-restart' in recipe.read_text('utf-8')
    tool = seed / 'updater/WinSparkle-0.9.4/bin/winsparkle-tool.exe'
    key = meta['update_public_key']
    token = delivery.discover((qa / 'feed/appcast.xml').read_bytes(), source, 'preview', tool, key)
    offer = delivery.authenticate(token, tool, key)
    with tempfile.TemporaryDirectory(dir=qa) as scratch:
        app = shutil.copytree(source, Path(scratch) / 'interrupted')
        repair = shutil.copy2(app / '_internal/MyGPRUpdate.exe', app / 'MyGPR-Repair.exe')
        shutil.copy2(qa / 'feed' / offer.url.rsplit('/', 1)[-1], offer.cache(app))
        (app / 'settings.json').write_bytes(b'{"synthetic":true}')
        original = Path.replace

        def interrupt(path, target):
            result = original(path, target)
            if target == app / 'MyGPR.exe':
                raise SystemExit
            return result

        with monkeypatch.context() as m:
            m.setattr(Path, 'replace', interrupt)
            with pytest.raises(SystemExit):
                delta.install(app, offer.verify_package(app), token, expected=(offer.before, offer.after))
        assert delta.pending(app) and delta.version(app) == offer.target
        for _ in range(2):
            subprocess.run([repair, 'recover', '--no-restart'], check=True, cwd=app,
                           timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        delta.verify(app, delta.parse_inventory(delta.inventory(source)))
        assert not delta.pending(app) and delta.version(app) == offer.base
        assert (app / 'settings.json').read_bytes() == b'{"synthetic":true}'
