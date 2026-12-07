"""Disconnessioni reali del protocollo simulate, senza chiamate GitHub."""
from http.client import IncompleteRead, RemoteDisconnected
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import protezione_rete
from ragequit import github


def response(data):
    stream = io.BytesIO(json.dumps(data).encode())
    stream.headers = {}
    return stream


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.api = github.GitHub(self.temp.name, request_budget=20)
        self.sleep = patch.object(protezione_rete.time, 'sleep')
        self.sleep.start()
        self.addCleanup(self.sleep.stop)
        self.logger = patch.object(github, 'log')
        self.log = self.logger.start()
        self.addCleanup(self.logger.stop)

    def test_closed_connection_retried_and_cached(self):
        with patch.object(github, 'urlopen', side_effect=[RemoteDisconnected(), response([{'id': 1}])]) as request:
            data, next_url = self.api.get('/repos/owner/repo/pulls/1/reviews')
        self.assertEqual(data, [{'id': 1}])
        self.assertIsNone(next_url)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(self.api.requests, 2)
        self.assertEqual(len(list(Path(self.temp.name).glob('*.json'))), 1)

    def test_incomplete_body_never_cached(self):
        class InterruptedBody(io.BytesIO):
            headers = {}
            def read(self, *args):
                raise IncompleteRead(b'[{"id":', 10)
        calls = []
        def open_response(*args, **kwargs):
            calls.append(None)
            self.assertEqual(list(Path(self.temp.name).glob('*.json')), [])
            return InterruptedBody() if len(calls) == 1 else response([{'id': 2}])
        with patch.object(github, 'urlopen', side_effect=open_response):
            self.assertEqual(self.api.get('/repos/o/r/pulls/2/reviews')[0], [{'id': 2}])
        self.assertEqual(self.api.requests, 2)

    def test_persistent_failure_stops_after_six_attempts(self):
        with patch.object(github, 'urlopen', side_effect=RemoteDisconnected('secret-body-must-not-be-logged')) as request:
            with self.assertRaisesRegex(RuntimeError, 'dopo 6 tentativi') as failure:
                self.api.get('/repos/o/r')
        self.assertEqual(request.call_count, 6)
        self.assertEqual(self.api.requests, 6)
        self.assertEqual(list(Path(self.temp.name).glob('*.json')), [])
        self.assertNotIn('secret-body', str(self.log.call_args_list) + str(failure.exception))

    def test_http_permission_and_limit_failures_are_not_retried(self):
        for code in (401, 403, 404, 429):
            with self.subTest(code=code), patch.object(github, 'urlopen', side_effect=HTTPError('https://api.github.com/repos/o/r', code, 'failure', {}, None)) as request:
                with self.assertRaisesRegex(RuntimeError, str(code)):
                    self.api.get('/repos/o/r')
                self.assertEqual(request.call_count, 1)

    def test_disconnect_respects_request_budget(self):
        self.api.request_budget = 2
        with patch.object(github, 'urlopen', side_effect=RemoteDisconnected()) as request:
            with self.assertRaisesRegex(RuntimeError, 'Budget richieste'):
                self.api.get('/repos/o/r')
        self.assertEqual(request.call_count, 2)
        self.assertEqual(self.api.requests, 2)

    def test_cached_response_does_not_repeat_request(self):
        with patch.object(github, 'urlopen', return_value=response([])):
            self.api.get('/repos/o/r/pulls/1/reviews')
        with patch.object(github, 'urlopen') as request:
            self.assertEqual(self.api.get('/repos/o/r/pulls/1/reviews'), ([], None))
            request.assert_not_called()
        self.assertEqual(self.api.requests, 1)
        self.assertEqual(self.api.hits, 1)

    def test_install_is_idempotent(self):
        original = github.GitHub.get
        protezione_rete.install(github)
        protezione_rete.install(github)
        self.assertIs(github.GitHub.get, original)


class FrozenDispatchTests(unittest.TestCase):
    def test_launcher_protects_collection_only(self):
        spec = importlib.util.spec_from_file_location('connection_launcher', ROOT / 'avvia_analisi.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        frozen = Path('original_sources')
        with patch.object(launcher.subprocess, 'run') as run:
            launcher.invoke('02_raccogli_discussioni.py', ['--esperimento', 'saved'], frozen)
            command = run.call_args.args[0]
            self.assertIn(str(ROOT / 'protezione_rete.py'), command)
            self.assertIn(str(frozen / '02_raccogli_discussioni.py'), command)
            launcher.invoke('07_classifica_autori.py', ['--esperimento', 'saved'], frozen)
            self.assertNotIn(str(ROOT / 'protezione_rete.py'), run.call_args.args[0])

    def test_original_version_runs_under_protection_without_source_changes(self):
        # Esegue il bootstrap in un processo separato per verificare anche gli import.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / 'ragequit'
            package.mkdir()
            (package / '__init__.py').write_text('', encoding='utf-8')
            source = '''from http.client import RemoteDisconnected
def log(message): pass
class GitHub:
    def __init__(self): self.requests = 0; self.request_budget = 10
    def get(self, path):
        self.requests += 1
        if self.requests == 1: raise RemoteDisconnected()
        return [{'id': 3}], None
'''
            (package / 'github.py').write_text(source, encoding='utf-8')
            script = root / '02_raccogli_discussioni.py'
            script.write_text('''import sys
from ragequit.github import GitHub
assert sys.argv[1:] == ['--esperimento', 'saved']
api = GitHub()
assert api.get('/repos/o/r')[0] == [{'id': 3}]
assert api.requests == 2
print('protected-original-ok')
''', encoding='utf-8')
            result = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(ROOT / 'protezione_rete.py'),
                                     str(script), '--esperimento', 'saved'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('protected-original-ok', result.stdout)
            self.assertEqual((package / 'github.py').read_text(encoding='utf-8'), source)


if __name__ == '__main__':
    unittest.main()
