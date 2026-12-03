"""Publication failures must never acknowledge unpersisted answers."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cgi_storage import SnapshotStudy, StorageBusy, writer_lock
from server import HERE, export, now


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='snapshot-test-')
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / 'responses.sqlite3'
        self.app = SnapshotStudy(self.database, HERE / 'build/manifest.private.json',
                                 'https://cmp.felk.cvut.cz', lock_timeout=0)

    def request(self, path='/api/bootstrap', body=None, cookie=''):
        raw = json.dumps({} if body is None else body).encode()
        environ = {'PATH_INFO': path, 'SCRIPT_NAME': '/~galieraf/index.cgi',
                   'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': 'application/json',
                   'CONTENT_LENGTH': str(len(raw)), 'HTTP_ORIGIN': 'https://cmp.felk.cvut.cz',
                   'HTTP_COOKIE': cookie, 'wsgi.input': io.BytesIO(raw), 'wsgi.errors': io.StringIO()}
        response = []
        data = b''.join(self.app(environ, lambda status, headers: response.extend([status, headers])))
        return response[0], dict(response[1]), json.loads(data)

    def test_failed_publish_does_not_acknowledge_or_change_saved_state(self):
        _, headers, boot = self.request()
        cookie = headers['Set-Cookie'].split(';')[0]
        before = self.database.read_bytes()
        state = boot['state']
        state.update(consentAt=now(), startedAt=now(), view='survey')
        tid = boot['study']['trials'][0]['id']
        state['answers'][tid] = {'choice': 'A', 'updatedAt': now()}
        event = {'attemptId': state['id'], 'revision': 1, 'eventId': 'retry', 'state': state}
        with patch('cgi_storage.os.replace', side_effect=OSError('simulated storage failure')):
            status, _, _ = self.request('/api/save', event, cookie)
        self.assertTrue(status.startswith('503'))
        self.assertEqual(self.database.read_bytes(), before)
        self.assertEqual(len(export(self.database)['events']), 0)
        self.assertEqual(self.request('/api/save', event, cookie)[0], '200 OK')
        self.assertEqual(self.request('/api/save', event, cookie)[0], '200 OK')
        self.assertEqual(len(export(self.database)['events']), 1)
        self.assertFalse(self.database.with_name(self.database.name + '.lock').exists())

    def test_stale_lock_fails_closed_and_static_stays_available(self):
        with writer_lock(self.database):
            self.assertTrue(self.request()[0].startswith('503'))
            self.assertFalse(self.database.exists())
            environ = {'REQUEST_METHOD': 'GET', 'PATH_INFO': '/', 'SCRIPT_NAME': '/~galieraf/index.cgi'}
            result = []
            body = b''.join(self.app(environ, lambda status, headers: result.append(status)))
            self.assertEqual(result, ['200 OK'])
            self.assertIn(b'<base href="/~galieraf/index.cgi/">', body)
            with self.assertRaises(StorageBusy):
                with writer_lock(self.database, timeout=0):
                    self.fail('A second writer entered the locked section')

    def test_old_snapshot_remains_complete_after_publication(self):
        self.request()
        before = export(self.database)
        self.request()
        previous = self.database.with_name(self.database.name + '.previous')
        self.assertEqual(export(previous), before)
        self.assertEqual(len(export(self.database)['attempts']), 2)
        self.assertFalse(any(p.name.startswith('.responses') for p in self.database.parent.iterdir()))

    def test_precreated_symlink_is_rejected(self):
        outside = self.database.parent / 'unrelated.txt'
        outside.write_text('unchanged')
        self.database.symlink_to(outside)
        self.assertTrue(self.request()[0].startswith('503'))
        self.assertEqual(outside.read_text(), 'unchanged')
        self.assertTrue(self.database.is_symlink())


if __name__ == '__main__':
    unittest.main()
