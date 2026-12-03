"""Real CGI subprocesses with disposable data; no remote hosting access."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from email.parser import BytesParser
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from server import HERE, export, now


class CGIIntegration(unittest.TestCase):
    mount = '/~galieraf/index.cgi'
    origin = 'https://cmp.felk.cvut.cz'

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='study-cgi-')
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / 'responses.sqlite3'
        self.gateway = Path(self.temp.name) / 'index.cgi'
        template = (HERE / 'deploy/index.cgi').read_text()
        template = template.replace("ROOT / 'private/app'", f'Path({str(HERE.parents[1])!r})')
        template = template.replace("ROOT / 'private/data/preview.sqlite3'", f'Path({str(self.database)!r})')
        self.gateway.write_text(template)

    def request(self, path='', body=None, cookie='', origin=None):
        payload = json.dumps(body).encode() if body is not None else b''
        env = {key: value for key, value in os.environ.items() if not key.startswith(('HTTP_', 'STUDY_'))}
        env.update(REQUEST_METHOD='POST' if body is not None else 'GET',
                   SCRIPT_NAME=self.mount, PATH_INFO=path, QUERY_STRING='',
                   SERVER_NAME='cmp.felk.cvut.cz', SERVER_PORT='443',
                   SERVER_PROTOCOL='HTTP/1.1', GATEWAY_INTERFACE='CGI/1.1',
                   HTTPS='on', HTTP_HOST='cmp.felk.cvut.cz', HTTP_COOKIE=cookie,
                   CONTENT_TYPE='application/json', CONTENT_LENGTH=str(len(payload)))
        if origin is not None:
            env['HTTP_ORIGIN'] = origin
        result = subprocess.run([sys.executable, str(self.gateway)], input=payload,
                                env=env, capture_output=True, check=True, timeout=30)
        self.assertEqual(result.stderr, b'', result.stderr.decode())
        headers, data = result.stdout.split(b'\r\n\r\n', 1)
        headers = BytesParser().parsebytes(headers + b'\r\n\r\n')
        return int(headers.get('Status', '200').split()[0]), headers, data

    def boot(self, cookie=''):
        status, headers, data = self.request('/api/bootstrap', {'language': 'en'}, cookie, self.origin)
        self.assertEqual(status, 200)
        return headers, json.loads(data)

    def test_mounted_html_cookie_assets_and_denied_files(self):
        for path in ['', '/', '/index.html']:
            status, headers, data = self.request(path)
            self.assertEqual(status, 200)
            self.assertIn(b'<base href="/~galieraf/index.cgi/">', data)
            self.assertEqual(int(headers['Content-Length']), len(data))
        headers, boot = self.boot()
        for attribute in ['Path=/~galieraf/index.cgi/', 'Secure', 'HttpOnly', 'SameSite=Lax']:
            self.assertIn(attribute, headers['Set-Cookie'])
        for path in ['/transport.js', '/' + boot['study']['trials'][0]['A'][0]['src']]:
            self.assertEqual(self.request(path)[0], 200)
        transport = self.request('/transport.js')[2]
        self.assertIn(b'request("api/save"', transport)
        self.assertNotIn(b'request("/api/', transport)
        for path in ['/server.py', '/sample_manifest.json', '/api/export', '/responses.sqlite3', '/../server.py']:
            self.assertEqual(self.request(path)[0], 404)

    def test_save_resume_retry_complete_and_new_attempt_across_processes(self):
        headers, boot = self.boot()
        cookie = headers['Set-Cookie'].split(';')[0]
        state = deepcopy(boot['state'])
        state.update(consentAt=now(), startedAt=now(), view='survey')
        for revision, trial in enumerate(boot['study']['trials'], 1):
            state['answers'][trial['id']] = {'choice': 'A', 'updatedAt': now()}
            event = {'attemptId': state['id'], 'eventId': f'answer-{revision}', 'revision': revision,
                     'instructionVersion': 'criteria-2026-11-18-v1', 'state': state}
            self.assertEqual(self.request('/api/save', event, cookie, self.origin)[0], 200)
            self.assertEqual(self.request('/api/save', event, cookie, self.origin)[0], 200)
        state.update(view='complete', completedAt=now(), currentIndex=9, feedback='CGI test')
        event = {'attemptId': state['id'], 'eventId': 'finish', 'revision': 11, 'state': state}
        self.assertEqual(self.request('/api/save', event, cookie, self.origin)[0], 200)
        _, resumed = self.boot(cookie)
        self.assertEqual(resumed['state'], state)
        self.assertEqual(resumed['revision'], 11)
        self.assertEqual(self.request('/api/save', event, cookie, 'https://other.example')[0], 403)
        self.assertEqual(self.request('/api/save', event, '', self.origin)[0], 401)
        status, _, data = self.request('/api/attempts', {'language': 'cs'}, cookie, self.origin)
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(data)['state']['id'], state['id'])
        self.assertEqual(len(export(self.database)['events']), 11)
        first_event = json.loads(export(self.database)['events'][0]['payload'])
        self.assertEqual(first_event['instructionVersion'], 'criteria-2026-11-18-v1')
        self.assertEqual(self.database.stat().st_mode & 0o777, 0o640)

    def test_concurrent_cgi_allocations(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.boot()[1], range(16)))
        self.assertEqual(len({result['state']['id'] for result in results}), 16)
        self.assertEqual(len(export(self.database)['attempts']), 16)

    def test_closed_collection_preserves_existing_attempts_and_saves(self):
        headers, boot = self.boot()
        cookie = headers['Set-Cookie'].split(';')[0]
        marker = self.database.parent / 'COLLECTION_CLOSED'
        marker.touch()
        before = self.database.read_bytes()
        for path, browser_cookie in [('/api/bootstrap',''),('/api/bootstrap','study_browser=unknown'),('/api/attempts',cookie)]:
            status, response_headers, _ = self.request(path, {}, browser_cookie, self.origin)
            self.assertEqual(status, 410)
            self.assertNotIn('Set-Cookie', response_headers)
            self.assertEqual(self.database.read_bytes(), before)
        status, _, payload = self.request('/healthz')
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(payload)['collectionClosed'])
        _, resumed = self.boot(cookie)
        self.assertEqual(resumed['state']['id'], boot['state']['id'])
        self.assertTrue(resumed['study']['collectionClosed'])
        state = deepcopy(resumed['state'])
        state.update(consentAt=now(), startedAt=now(), view='survey')
        state['answers'][boot['study']['trials'][0]['id']] = {'choice':'A','updatedAt':now()}
        event = {'attemptId':state['id'],'eventId':'partial-after-close','revision':1,'state':state}
        self.assertEqual(self.request('/api/save',event,cookie,self.origin)[0],200)
        for trial in boot['study']['trials']:
            state['answers'][trial['id']] = {'choice':'A','updatedAt':now()}
        state.update(view='complete', completedAt=now(), currentIndex=9)
        event.update(eventId='finish-after-close',revision=2)
        self.assertEqual(self.request('/api/save',event,cookie,self.origin)[0],200)
        state['feedback'] = 'Feedback submitted after recruitment closed'
        event.update(eventId='feedback-after-close',revision=3)
        self.assertEqual(self.request('/api/save',event,cookie,self.origin)[0],200)
        _, final = self.boot(cookie)
        self.assertEqual(final['state'],state)
        data = export(self.database)
        self.assertEqual(len(data['attempts']),1)
        self.assertEqual(len(data['participants']),1)
        self.assertEqual(len(data['events']),3)
        marker.unlink()
        self.boot()
        self.assertEqual(len(export(self.database)['attempts']),2)

    def test_closed_empty_collection_does_not_create_response_snapshot(self):
        (self.database.parent / 'COLLECTION_CLOSED').touch()
        status, _, _ = self.request('/api/bootstrap',{},origin=self.origin)
        self.assertEqual(status,410)
        self.assertFalse(self.database.exists())


if __name__ == '__main__':
    unittest.main()
