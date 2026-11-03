"""Integration checks against real HTTP and a disposable SQLite database."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.cookiejar import CookieJar
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import csv
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPCookieProcessor, Request
from wsgiref.simple_server import make_server, WSGIRequestHandler
from server import Study, HERE, now, export

class Quiet(WSGIRequestHandler):
    def log_message(self,*args):pass

class Integration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='study-test-')
        self.db=Path(self.temp.name)/'responses.sqlite3'
        self.app=Study(self.db,HERE/'build/manifest.private.json')
        self.start()
        self.client=build_opener(HTTPCookieProcessor(CookieJar()))
    def start(self):
        self.http=make_server('127.0.0.1',0,self.app,handler_class=Quiet)
        self.base='http://127.0.0.1:'+str(self.http.server_port)
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True);self.thread.start()
    def stop(self):
        self.http.shutdown();self.http.server_close();self.thread.join()
    def tearDown(self):self.stop();self.temp.cleanup()
    def request(self,path,body=None,client=None,origin=None):
        headers={'Content-Type':'application/json'}
        if origin:headers['Origin']=origin
        req=Request(self.base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers)
        return (client or self.client).open(req)
    def post(self,path,body,**kwargs):
        with self.request(path,body,**kwargs) as response:return json.load(response)
    def boot(self):return self.post('/api/bootstrap',{'language':'en'})
    def event(self,b,event_id='e1'):
        return {'attemptId':b['state']['id'],'eventId':event_id,'revision':b['revision']+1,'state':deepcopy(b['state'])}
    def begun(self,b):
        b=deepcopy(b);b['state'].update(consentAt=now(),startedAt=now(),view='survey');return b
    def test_full_lifecycle_revisions_export_restart(self):
        b=self.begun(self.boot());e=self.event(b)
        ids=[t['id'] for t in b['study']['trials']]
        self.assertEqual(Counter(t['criterion'] for t in b['study']['trials']),{'quality':4,'correspondence':3,'real_photo':2,'attention':1})
        e['state']['answers'][ids[0]]={'choice':'A','updatedAt':now()}
        a=self.post('/api/save',e);self.assertEqual(a['revision'],1)
        # A lost acknowledgement must not append a second revision.
        self.assertEqual(self.post('/api/save',e),a)
        resumed=self.boot();self.assertEqual(resumed['study'],b['study']);self.assertEqual(resumed['state']['answers'],e['state']['answers'])
        data=export(self.db);self.assertEqual(len(data['events']),1);self.assertNotIn('token_hash',json.dumps(data))
        e2=deepcopy(e);e2.update(eventId='edit',revision=2);e2['state']['answers'][ids[0]]['choice']='B'
        self.post('/api/save',e2)
        for i in range(1,10):
            e2=deepcopy(e2);e2.update(eventId='answer'+str(i),revision=i+2)
            e2['state']['answers'][ids[i]]={'choice':'A','updatedAt':now()}
            self.post('/api/save',e2)
        e2=deepcopy(e2);e2.update(eventId='finish',revision=12);e2['state'].update(view='complete',completedAt=now(),currentIndex=9)
        self.post('/api/save',e2)
        e2=deepcopy(e2);e2.update(eventId='feedback',revision=13);e2['state']['feedback']='Pilot feedback: příliš malé?'
        self.post('/api/save',e2)
        self.stop();self.app=Study(self.db,HERE/'build/manifest.private.json');self.start()
        restored=self.boot();self.assertEqual(restored['state'],e2['state']);self.assertEqual(restored['revision'],13)
        new=self.post('/api/attempts',{'language':'cs'});self.assertEqual(new['attemptNumber'],2);self.assertNotEqual(new['state']['id'],b['state']['id'])
        data=export(self.db);self.assertEqual(len(data['attempts']),2);self.assertEqual(len(data['events']),13)
        old,new_assign=[json.loads(r['assignments']) for r in data['attempts']]
        self.assertFalse({a['scene'] for a in old if a['criterion']!='attention'} & {a['scene'] for a in new_assign if a['criterion']!='attention'})
        backup=Path(self.temp.name)/'backup.sqlite3'
        with sqlite3.connect(self.db) as source,sqlite3.connect(backup) as target:source.backup(target)
        self.assertEqual(export(self.db),export(backup))
        destination=Path(self.temp.name)/'private-export.json'
        subprocess.run([sys.executable,str(HERE/'server.py'),'--database',str(self.db),'--export',str(destination)],check=True)
        self.assertEqual(json.loads(destination.read_text()),export(self.db))
        self.assertEqual(destination.stat().st_mode & 0o077,0)
        tables=Path(self.temp.name)/'analysis'
        subprocess.run([sys.executable,str(HERE/'analyze.py'),str(destination),str(tables)],check=True)
        with (tables/'responses.csv').open() as f: analyzed=list(csv.DictReader(f))
        self.assertEqual(len(analyzed),20)
        control=next(r for r in analyzed if r['attempt_number']=='1' and r['criterion']=='attention')
        self.assertEqual(control['attention_pass'],'False')
        self.assertEqual(control['complete'],'True')  # failed check never automatically excludes a completed attempt

        self.stop();self.app=Study(backup,HERE/"build/manifest.private.json");self.start()
        recovered=self.boot();self.assertEqual(recovered["state"]["id"],new["state"]["id"])
    def test_validation_and_private_files(self):
        b=self.begun(self.boot());e=self.event(b);tid=b['study']['trials'][0]['id']
        serialized=json.dumps(b)
        for hidden in ['target_side','expected','generator','modifier','seed','pair_id','prompt_v2','source_sha256']:
            self.assertNotIn('"'+hidden+'"',serialized)
        for t in b['study']['trials']:self.assertEqual('prompt' in t,t['criterion']=='correspondence')
        for path in ['/data/study.json','/sample_manifest.json','/../sample_manifest.json','/var/study.sqlite3','/api/export','/server.py']:
            with self.assertRaises(HTTPError) as caught:self.request(path)
            self.assertEqual(caught.exception.code,404)
        for changes in [ {'answers':{tid:{'choice':'C','updatedAt':now()}}}, {'answers':{'foreign':{'choice':'A','updatedAt':now()}}}, {'view':'complete'}, {'currentIndex':-1}, {'feedback':'x'*10001}, {'imageErrors':{tid:'yes'}}, {'durations':{tid:-1}}, {'consentAt':None,'answers':{tid:{'choice':'A','updatedAt':now()}}} ]:
            bad=deepcopy(e);bad['state'].update(changes)
            with self.assertRaises(HTTPError) as caught:self.post('/api/save',bad)
            self.assertEqual(caught.exception.code,400)
        with self.assertRaises(HTTPError) as caught:self.post('/api/save',e,origin='https://evil.example')
        self.assertEqual(caught.exception.code,403)
        other=build_opener(HTTPCookieProcessor(CookieJar()));self.post('/api/bootstrap',{},client=other)
        with self.assertRaises(HTTPError) as caught:self.post('/api/save',e,client=other)
        self.assertEqual(caught.exception.code,404)
        self.post('/api/save',e)
        stale=deepcopy(e);stale['eventId']='stale'
        with self.assertRaises(HTTPError) as caught:self.post('/api/save',stale)
        self.assertEqual(caught.exception.code,409)
    def test_assets_and_static(self):
        b=self.boot();paths={'/','/styles.css','/app.js','/study-core.js','/transport.js','/favicon.svg'}
        for t in b['study']['trials']:
            for side in ['A','B']:paths.add('/'+t[side][0]['src'])
        for path in paths:
            with self.request(path) as r:self.assertEqual(r.status,200);self.assertGreater(len(r.read()),10)
    def test_200_allocations_coverage_and_concurrency(self):
        def allocate(i):
            with self.app.db() as db,self.app.transaction(db):return self.app.allocate(db,'simulation-'+str(i),'en')
        with ThreadPoolExecutor(max_workers=6) as workers:attempts=list(workers.map(allocate,range(200)))
        counts=Counter();sides=Counter();both=[]
        for row in attempts:
            a=json.loads(row['assignments']);ordinary=[t for t in a if t['criterion']!='attention']
            self.assertEqual(len({t['scene'] for t in ordinary}),9)
            self.assertEqual(len(a),10)
            for t in ordinary:counts[t['criterion'],t['pair_id']]+=1;sides[t['criterion'],t['cell'],t['target_side']]+=1
            both.append(tuple(t['target_side'] for t in a if t['criterion']=='real_photo'))
        for p in self.app.manifest['pool']:
            for criterion in (['real_photo'] if p['kind']=='real_photo' else ['quality','correspondence']):self.assertGreater(counts[criterion,p['id']],0)
        self.assertIn(('A','A'),both);self.assertIn(('B','B'),both)
        for criterion in ['quality','correspondence','real_photo']:
            values=[v for (c,p),v in counts.items() if c==criterion]
            print(criterion,'pair assignment range:',min(values),max(values))
        for c,cell,side in sides:
            self.assertLessEqual(abs(sides[c,cell,'A']-sides[c,cell,'B']),5)

if __name__=='__main__':unittest.main(verbosity=2)
