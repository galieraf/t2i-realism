"""Small WSGI survey backend. Python >=3.9; stdlib only. Private manifest never served."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from html import escape
from http.cookies import SimpleCookie
import json
import mimetypes
import os
from pathlib import Path
import random
import secrets
import sqlite3
import time
from urllib.parse import quote
from wsgiref.simple_server import make_server, WSGIServer, WSGIRequestHandler
from socketserver import ThreadingMixIn

HERE=Path(__file__).resolve().parent
UI=HERE.parent/'prototype/dist'

def now(): return datetime.now(timezone.utc).isoformat()
def encode(value): return json.dumps(value,ensure_ascii=False,separators=(',',':'))
def token_hash(value): return hashlib.sha256(value.encode()).hexdigest()

class Error(Exception):
    def __init__(self,status,message): self.status,self.message=status,message

class Study:
    def __init__(self, database, manifest, origin=None, *, initialize=True, closed=False):
        self.database=Path(database)
        self.manifest=json.loads(Path(manifest).read_text())
        if not self.manifest['review_complete']: raise ValueError('Photo review must be completed before serving')
        self.origin=origin
        self.closed=closed
        if origin and (not origin.startswith('https://') or origin.endswith('/')): raise ValueError('Public origin must be https://host without trailing slash')
        self.rng=random.SystemRandom()
        if not initialize:return  # Static CGI requests never open the response database.
        self.database.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS participants(id TEXT PRIMARY KEY,token_hash TEXT UNIQUE,created TEXT);
            CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY,participant TEXT,number INTEGER,version TEXT,sample_version TEXT,phase TEXT,created TEXT,updated TEXT,revision INTEGER,state TEXT,assignments TEXT,manifest_hash TEXT,UNIQUE(participant,number));
            CREATE TABLE IF NOT EXISTS events(attempt TEXT,event_id TEXT,revision INTEGER,received TEXT,payload TEXT,PRIMARY KEY(attempt,event_id));
            CREATE TABLE IF NOT EXISTS manifests(hash TEXT PRIMARY KEY,content TEXT);
            CREATE INDEX IF NOT EXISTS attempts_participant ON attempts(participant);
            ''')
            self.manifest_hash=token_hash(encode(self.manifest))
            db.execute('INSERT OR IGNORE INTO manifests VALUES(?,?)',(self.manifest_hash,encode(self.manifest)))
        os.chmod(self.database,0o600)
    @contextmanager
    def db(self):
        db=sqlite3.connect(str(self.database),timeout=30,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=DELETE')  # one host, persistent local disk; no NFS WAL
        db.execute('PRAGMA synchronous=FULL')
        try: yield db
        finally: db.close()
    @contextmanager
    def transaction(self,db):
        db.execute('BEGIN IMMEDIATE')
        try:
            yield
            db.commit()
        except Exception:
            db.rollback();raise
    def participant(self,db,environ,create=False):
        cookie=SimpleCookie()
        try: cookie.load(environ.get('HTTP_COOKIE',''))
        except Exception: pass
        token=cookie['study_browser'].value if 'study_browser' in cookie else ''
        p=db.execute('SELECT * FROM participants WHERE token_hash=?',(token_hash(token),)).fetchone() if token else None
        if p:return p,None
        if not create:raise Error(401,'Browser session missing; reload this page')
        token=secrets.token_urlsafe(32);pid=secrets.token_hex(16)
        db.execute('INSERT INTO participants VALUES(?,?,?)',(pid,token_hash(token),now()))
        return db.execute('SELECT * FROM participants WHERE id=?',(pid,)).fetchone(),token
    def allocate(self,db,pid,language):
        history=db.execute('SELECT * FROM attempts').fetchall()
        # Balance collected responses first, then assigned loads (including partial
        # attempts), so abandoned assignments do not permanently consume coverage. A transaction serializes allocation across concurrent workers.
        loads=Counter(); responses=Counter(); sides=Counter();seen=set();n=1
        for row in history:
            assignments=json.loads(row['assignments']);state=json.loads(row['state'])
            if row['participant']==pid:
                n=max(n,row['number']+1);seen.update(a['scene'] for a in assignments)
            if row['version']!=self.manifest['study_version']: continue
            for a in assignments:
                if a['criterion']=='attention':continue
                for key in [(a['criterion'],a['cell']), (a['criterion'],a['pair_id'])]:
                    loads[key]+=1
                    if a['id'] in state['answers']: responses[key]+=1
                sides[(a['criterion'],a['cell'],a['target_side'])]+=1
        if n>100:raise Error(429,'Attempt limit reached for this browser')
        recent=db.execute('SELECT COUNT(*) FROM attempts WHERE participant=? AND created>?',(pid,datetime.fromtimestamp(time.time()-60,timezone.utc).isoformat())).fetchone()[0]
        if recent>=5: raise Error(429,'Please wait a minute before starting another attempt')
        selected=[];used=set()
        criteria=['quality']*4+['correspondence']*3+['real_photo']*2
        self.rng.shuffle(criteria)
        for criterion in criteria:
            pool=[p for p in self.manifest['pool'] if p['kind']==('real_photo' if criterion=='real_photo' else 'preference') and p['scene'] not in used]
            fresh=[p for p in pool if p['scene'] not in seen]
            if fresh:pool=fresh
            self.rng.shuffle(pool)
            pair=min(pool,key=lambda p:(responses[criterion,p['cell']],loads[criterion,p['cell']],responses[criterion,p['id']],loads[criterion,p['id']]))
            # Global cell/criterion balancing; never impose opposite sides within a person.
            # Random jitter avoids a predictable alternation; deficit > 4 is corrected.
            delta=sides[criterion,pair['cell'],'A']-sides[criterion,pair['cell'],'B']
            target=self.rng.choice(['A','B']) if abs(delta)<=4 else ('B' if delta>0 else 'A')
            a={'id':secrets.token_hex(16),'pair_id':pair['id'],'criterion':criterion,'target_side':target,**{k:pair[k] for k in ['cell','scene','generator','modifier','seed','scene_id','experiment']}}
            a['prompt']=pair['prompt']
            base=pair['real'] if criterion=='real_photo' else pair['modified']
            other=pair['generated'] if criterion=='real_photo' else pair['baseline']
            a['A'],a['B']=(base,other) if target=='A' else (other,base)
            selected.append(a);used.add(pair['scene'])
            loads[criterion,pair['cell']]+=1;loads[criterion,pair['id']]+=1;sides[criterion,pair['cell'],target]+=1
        check=self.manifest['attention']
        selected.insert(self.rng.randrange(2,9),{'id':secrets.token_hex(16),'pair_id':'attention','criterion':'attention','scene':check['scene'],'expected':check['expected'],'A':check['A'],'B':check['B']})
        aid=secrets.token_hex(16);stamp=now()
        state={'id':aid,'language':language,'createdAt':stamp,'startedAt':None,'consentAt':None,'completedAt':None,'currentIndex':0,'view':'intro','answers':{},'durations':{},'imageErrors':{},'feedback':''}
        db.execute('INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(aid,pid,n,self.manifest['study_version'],self.manifest['sample_version'],self.manifest['phase'],stamp,stamp,0,encode(state),encode(selected),self.manifest_hash))
        return db.execute('SELECT * FROM attempts WHERE id=?',(aid,)).fetchone()
    def public(self,row,pid):
        assignments=json.loads(row['assignments'])
        trials=[]
        for a in assignments:
            t={'id':a['id'],'criterion':a['criterion'],'A':[a['A']],'B':[a['B']]}
            if a['criterion']=='correspondence':t['prompt']=a['prompt']
            trials.append(t)
        check=next(a for a in assignments if a['criterion']=='attention')
        return {'participantId':pid,'attemptNumber':row['number'],'revision':row['revision'],'state':json.loads(row['state']), 'study':{'version':row['version'],'sampleVersion':row['sample_version'],'phase':row['phase'],'collectionClosed':self.closed,'responseFormat':'forced-choice-ab','trials':trials,'hero':{'baseline':check['A'],'modified':check['B']}}}
    def validate(self,state,assignments,old):
        if not isinstance(state,dict):raise Error(400,'Invalid state')
        allowed={'id','language','createdAt','startedAt','consentAt','completedAt','currentIndex','view','answers','durations','imageErrors','feedback'}
        if set(state)!=allowed or state['id']!=old['id'] or state['createdAt']!=old['createdAt']:raise Error(400,'Invalid state fields')
        ids={a['id'] for a in assignments}
        if state['language'] not in ['en','cs'] or state['view'] not in ['intro','survey','complete']:raise Error(400,'Invalid language/view')
        if type(state['currentIndex'])!=int or not 0<=state['currentIndex']<10:raise Error(400,'Invalid task index')
        if not isinstance(state['feedback'],str) or len(state['feedback'])>10000:raise Error(400,'Feedback too long')
        for key in ['startedAt','consentAt','completedAt']:
            if state[key] is not None:
                if not isinstance(state[key],str) or len(state[key])>40: raise Error(400,'Invalid timestamp')
                try:datetime.fromisoformat(state[key].replace('Z','+00:00'))
                except ValueError:raise Error(400,'Invalid timestamp')
        for key in ['answers','durations','imageErrors']:
            if not isinstance(state[key],dict) or not set(state[key])<=ids:raise Error(400,'Task does not belong to attempt')
        for a in state['answers'].values():
            if not isinstance(a,dict) or set(a)!={'choice','updatedAt'} or a['choice'] not in ['A','B'] or not isinstance(a['updatedAt'],str) or len(a['updatedAt'])>40:raise Error(400,'Invalid A/B answer')
        for d in state['durations'].values():
            if type(d) not in (float,int) or not 0<=d<=1e10:raise Error(400,'Invalid duration')
        if any(type(e)!=bool for e in state['imageErrors'].values()):raise Error(400,'Invalid image error')
        if (state['view']=='complete' or state['completedAt']) and len(state['answers'])!=10:raise Error(400,'Incomplete attempt')
        if state['answers'] and not(state['startedAt'] and state['consentAt']):raise Error(400,'Consent required')
    def __call__(self,environ,start_response):
        headers=[('Cache-Control','no-store'),('X-Content-Type-Options','nosniff'),('Referrer-Policy','no-referrer'),('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")]
        try:
            method=environ['REQUEST_METHOD'];path=environ.get('PATH_INFO') or '/'
            mount=quote(environ.get('SCRIPT_NAME','').rstrip('/'),safe='/~')+'/'
            if method=='GET' and path=='/healthz':result={'ok':True,'version':self.manifest['study_version'],'collectionClosed':self.closed}
            elif path in ['/api/bootstrap','/api/attempts','/api/save']:
                if method!='POST':raise Error(405,'Use POST')
                origin=environ.get('HTTP_ORIGIN')
                expected=self.origin or 'http://'+environ.get('HTTP_HOST','')
                if origin and origin!=expected:raise Error(403,'Origin mismatch')
                if environ.get('HTTP_SEC_FETCH_SITE')=='cross-site':raise Error(403,'Cross-site request')
                if environ.get('CONTENT_TYPE','').split(';')[0]!='application/json':raise Error(415,'JSON required')
                try:length=int(environ.get('CONTENT_LENGTH','0'))
                except ValueError:raise Error(400,'Invalid content length')
                if not 0<length<=131072:raise Error(413,'Request size limit')
                try:body=json.loads(environ['wsgi.input'].read(length))
                except (ValueError,UnicodeError):raise Error(400,'Invalid JSON')
                if not isinstance(body,dict):raise Error(400,'JSON object required')
                if self.closed and path=='/api/attempts':raise Error(410,'The survey is closed to new attempts. Thank you for your interest.')
                with self.db() as db, self.transaction(db):
                    try:
                        participant,cookie=self.participant(db,environ,path=='/api/bootstrap' and not self.closed)
                    except Error as e:
                        if self.closed and path=='/api/bootstrap' and e.status==401:
                            raise Error(410,'The survey is closed to new attempts. Thank you for your interest.')
                        raise
                    pid=participant['id']
                    if cookie:headers.append(('Set-Cookie','study_browser='+cookie+'; HttpOnly; SameSite=Lax; Path='+mount+'; Max-Age=31536000'+('; Secure' if self.origin else '')))
                    if path in ['/api/bootstrap','/api/attempts']:
                        row=db.execute('SELECT * FROM attempts WHERE participant=? ORDER BY number DESC LIMIT 1',(pid,)).fetchone()
                        if row is None or path=='/api/attempts':
                            if self.closed:raise Error(410,'The survey is closed to new attempts. Thank you for your interest.')
                            row=self.allocate(db,pid,body.get('language','en') if body.get('language') in ['en','cs'] else 'en')
                        result=self.public(row,pid)
                    else:
                        row=db.execute('SELECT * FROM attempts WHERE id=? AND participant=?',(body.get('attemptId'),pid)).fetchone()
                        if not row:raise Error(404,'Attempt not found')
                        event=body.get('eventId')
                        if not isinstance(event,str) or not 1<=len(event)<=80:raise Error(400,'Invalid event ID')
                        previous=db.execute('SELECT revision,payload FROM events WHERE attempt=? AND event_id=?',(row['id'],event)).fetchone()
                        if previous:
                            if previous['payload']!=encode(body):raise Error(409,'Event ID reused with different content')
                            result={'revision':previous['revision'],'eventId':event}
                        else:
                            if body.get('revision')!=row['revision']+1:raise Error(409,'Another tab changed this attempt. Reload to reconcile.')
                            self.validate(body.get('state'),json.loads(row['assignments']),json.loads(row['state']))
                            stamp=now()
                            db.execute('INSERT INTO events VALUES(?,?,?,?,?)',(row['id'],event,body['revision'],stamp,encode(body)))
                            db.execute('UPDATE attempts SET state=?,revision=?,updated=? WHERE id=?',(encode(body['state']),body['revision'],stamp,row['id']))
                            result={'revision':body['revision'],'eventId':event}
            elif method=='GET':
                # Exact allowlist: no generic directory/static handler, no research JSON.
                if path in ['/','/index.html','/app.js','/transport.js','/study-core.js','/styles.css','/favicon.svg']:
                    file=UI/('index.html' if path=='/' else path[1:])
                elif path.startswith('/assets/') and len(path)==76 and all(c in '0123456789abcdef' for c in path[8:-4]) and path.endswith('.png'):
                    file=HERE/'build/public'/path[1:]
                else:raise Error(404,'Not found')
                if not file.is_file():raise Error(404,'Not found')
                data=file.read_bytes()
                if path in ['/','/index.html']:
                    data=data.replace(b'<head>',('<head>\n    <base href="'+escape(mount,quote=True)+'">').encode(),1)
                headers.extend([('Content-Type',mimetypes.guess_type(str(file))[0] or 'application/octet-stream'),('Content-Length',str(len(data)))])
                start_response('200 OK',headers);return [data]
            else:raise Error(405,'Method not allowed')
            data=encode(result).encode();status='200 OK'
        except Error as e:
            data=encode({'error':e.message}).encode();status=str(e.status)+' Error'
        except Exception:
            import traceback
            traceback.print_exc()
            data=b'{"error":"Server error; please retry"}';status='500 Internal Server Error'
        headers.extend([('Content-Type','application/json; charset=utf-8'),('Content-Length',str(len(data)))])
        start_response(status,headers);return [data]

def export(database):
    with sqlite3.connect(str(database)) as db:
        db.row_factory=sqlite3.Row
        db.execute('BEGIN')  # export attempts and event history from one consistent snapshot
        return {table:[dict(r) for r in db.execute('SELECT * FROM '+table)] for table in ['participants','attempts','events','manifests'] if table!='participants'} | {'participants':[{'id':r[0],'created':r[1]} for r in db.execute('SELECT id,created FROM participants')]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,default=HERE/'var/study.sqlite3')
    parser.add_argument('--manifest',type=Path,default=HERE/'build/manifest.private.json')
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8080)
    parser.add_argument('--origin',help='Exact external HTTPS origin; enables Secure cookies')
    parser.add_argument('--export',type=Path);parser.add_argument('--backup',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.export:
        content=encode(export(args.database))+'\n'
        with args.export.open('x') as f:f.write(content)
        return
    if args.backup:
        if args.backup.exists():parser.error('Backup destination already exists')
        with sqlite3.connect(str(args.database)) as source,sqlite3.connect(str(args.backup)) as target:source.backup(target)
        return
    class Threaded(ThreadingMixIn,WSGIServer): daemon_threads=True
    class Quiet(WSGIRequestHandler):
        def log_message(self,*args):pass # no participant IP or cookie logging
    with make_server(args.host,args.port,Study(args.database,args.manifest,args.origin),server_class=Threaded,handler_class=Quiet) as server:
        print('Survey listening on http://'+args.host+':'+str(server.server_port),flush=True)
        server.serve_forever()

if __name__=='__main__':main()
