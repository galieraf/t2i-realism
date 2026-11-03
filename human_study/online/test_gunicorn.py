"""Smoke-test the production WSGI entrypoint, Secure cookies and a worker restart.
Requires the pinned gunicorn in the Python environment. Uses disposable data.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request,urlopen
from server import HERE

with tempfile.TemporaryDirectory(prefix='study-gunicorn-') as temp:
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    base='http://127.0.0.1:'+str(port)
    environment=dict(os.environ,STUDY_DATABASE=str(Path(temp)/'responses.sqlite3'),STUDY_ORIGIN='https://study.example.invalid')
    def request(path,body=None,cookie=None):
        headers={'Content-Type':'application/json','Origin':'https://study.example.invalid'}
        if cookie:headers['Cookie']=cookie
        return urlopen(Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers),timeout=5)
    attempt=None;cookie=None
    for run in range(2):
        process=subprocess.Popen([sys.executable,'-m','gunicorn','--chdir',str(HERE),'--bind','127.0.0.1:'+str(port),'--workers','1','--threads','4','--access-logfile','/dev/null','wsgi:application'],env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            for _ in range(50):
                try:
                    with request('/healthz') as response:assert json.load(response)['ok']
                    break
                except (URLError,TimeoutError):
                    if process.poll() is not None:raise RuntimeError(process.stderr.read().decode())
                    time.sleep(.1)
            else:raise RuntimeError('Gunicorn did not start')
            with request('/api/bootstrap',{},cookie) as response:
                data=json.load(response)
                if run==0:
                    header=response.headers['Set-Cookie']
                    assert 'HttpOnly' in header and 'Secure' in header and 'SameSite=Lax' in header
                    cookie=header.split(';')[0];attempt=data['state']['id']
                else:assert data['state']['id']==attempt
        finally:
            process.terminate();process.wait(timeout=10);process.stderr.close()
    print('Gunicorn passed: pinned production entrypoint, HTTPS-origin cookie flags, database persistence across process restart.')
