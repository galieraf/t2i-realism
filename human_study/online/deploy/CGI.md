# CMP CGI hosting on NFS

Verified by the operator on 2026-11-18: public Python CGI executes on `waltz`
(Python 3.11, SQLite available); `/mnt/personal` there is NFS4 from haarflash.
Apache honors `Require all denied` in .htaccess (deny/allow/deny tested).
These are host checks reported by the operator, not local agent access.

## Deployment

Build the ordinary release, then the website archive:

```
.venv/bin/python human_study/online/package.py
.venv/bin/python human_study/online/package_cgi.py
```

Transfer the CGI archive and checksum into the already protected `access-test`
directory on ptak, never into the public root. On ptak:

```
cd /mnt/personal/galieraf/access-test
sha256sum -c image-study-cgi-pilot-2026-11-v3.tar.gz.sha256
# Only after checksum says OK:
tar -xzf image-study-cgi-pilot-2026-11-v3.tar.gz -C /mnt/personal/galieraf
chmod 755 /mnt/personal/galieraf/index.cgi
chmod 3777 /mnt/personal/galieraf/private/data
```

The bundle installs a redirecting index.html, executable index.cgi, and private/
protected by `Require all denied`. The release and data are inside private/.
No existing response database is included or overwritten. The initial database
is **preview.sqlite3**, separate from real recruitment; change DATABASE in
index.cgi to responses.sqlite3 only after preview passes and browser events are
Saved online. Keep historical assets when updating a release with real answers.

`preview.sqlite3` is only a filename, not a special database mode: all acknowledged
answers are persisted normally. It may be retained as the pilot database. Renaming
it is not required to collect answers. Switching to another filename starts a
separate collection and leaves the old file intact. Updating the website bundle
retains that file but replaces index.cgi with the bundled preview configuration;
preserve any intentional DATABASE customization when deploying future bundles.

Criteria instructions have a version in index.html. The browser includes
instructionVersion in each new saved event; the existing backend stores it in
events.payload and the private JSON export retains it. Old queued events retain
their original metadata. Before this versioning, events have no such field.
If instruction wording changes again, bump this version and archive the prior
HTML/JS. This records the wording used for each edit, not only when an attempt
began. These client-reported labels support the deployment log; do not treat
them as authenticated participant attributes. Review initial responses as a
pilot; separate substantive instruction/sample changes in later analysis.

The data directory needs read permission too: snapshot publication opens the
directory read-only to fsync it. Mode 3733 was insufficient for CGI users other
than the directory owner; use 3777. HTTP access remains denied by private/.htaccess.
The data directory's setgid bit makes CGI files inherit the researcher's group.
Snapshots use 0640 for researcher read access. The sticky bit prevents other local
users from removing CGI-owned entries; CGI lock directories are 0700. The database
is never world-writable. Keep private/ and its .htaccess researcher-owned and not
writable by CGI. Confirm actual ownership/group and HTTP denial after extraction.

## Storage protocol

CGI uses SnapshotStudy instead of concurrent SQLite access to an NFS file:

1. Atomic mkdir acquires the shared writer lock.
2. Copy the current published snapshot to a private, verified local /tmp directory.
   TMPDIR is ignored to avoid shared-home temporary storage.
3. All SQLite connections, journals and transactions operate locally.
4. Before HTTP success, copy the complete database to a new shared file, fsync it,
   then atomically rename it over the published snapshot. A hard link retains the
   complete previous snapshot. Fsync the containing directory.
5. Remove the lock, then pass the buffered response to the CGI handler.

Every writer must use this protocol. Never run ordinary server.py or Gunicorn
against the shared snapshot, and never edit it with SQLite. Static GETs do not
open the database or acquire the lock. Timeouts/storage failures return 503 so
the existing idempotent browser queue retries without falsely acknowledging
Saved online. Lost acknowledgements remain safe on retry.

The NFS server must still correctly provide atomic mkdir, rename, hard links and
durable fsync. This avoids SQLite locking over NFS, not every storage failure.
Each successful API request copies the full DB: measure latency and size during
the pilot. This is for the small pilot, not high-throughput hosting. The gateway
fails closed if /tmp is not a recognized local Linux filesystem.

Locks never expire automatically: a paused writer must not overlap another.
A CGI process killed before cleanup leaves a lock and API requests return 503;
static pages remain available and browser queues retain pending events. Recovery:
disable the CGI entrypoint, verify all outstanding CGI executions have ended,
then move the stale lock directory aside as the data/ directory owner. Re-enable
the gateway. Never remove a live lock. No admin access is inherently required,
but the outstanding process must be verified stopped before recovery.

## Actual-host checks and results

### Close recruitment while allowing existing attempts to finish

After deploying the matching server.py, cgi_storage.py and frontend app.js,
create `private/data/COLLECTION_CLOSED` as the researcher. This marker blocks
bootstrap for unknown browsers and all new/repeat attempts at the backend, even
if someone bypasses index.html or keeps an old page open. Existing valid cookies
can bootstrap/resume and save their assigned attempt, including feedback.
The UI shows the closing message to new visitors and hides the repeat button
when an existing browser reloads. No response files are deleted or reset.

First keep a private copy of the immutable response snapshot. After touching the
marker, verify `/index.cgi/healthz` reports collectionClosed true and that a new
private browser context sees the closing message. Counts may still increase as
previously allocated attempts finish; capture another final snapshot later.
Removing only COLLECTION_CLOSED reopens recruitment. Do not disable CGI or its
save endpoint while existing browser queues need acknowledgement.

Snapshot copying is safe only for this immutable-snapshot gateway; do not apply
ordinary cp to other live SQLite deployments. The application remains online for
closing messages and existing submissions; CGI has no persistent process to stop.

- `/~galieraf/private/protection-test.txt` must return 403; also test private
  manifest/snapshot paths. Neither may be downloadable.
- `/~galieraf/index.cgi/healthz` must show the current release version.
- At `/~galieraf/`, verify scripts/images, consent, partial saving, reload,
  edits, completion, feedback, new attempts, offline retry, concurrent browsers.
- Cookie must have Secure/HttpOnly/SameSite and Path `/~galieraf/index.cgi/`.
- Confirm preview.sqlite3 has CGI ownership, researcher group and mode 0640,
  and that subsequent CGI requests can update it successfully.
- Validate exported answers and restoration before real collection.

For export/backup, copy the published snapshot to a private local path first,
then use existing server.py --export or --backup on that local copy. Here a simple
copy is safe because published snapshots are immutable and replaced atomically;
this exception does not apply to ordinary live SQLite databases. The .previous
file is only one previous generation. Keep separate private off-host backups.

Local tests exercise CGI concurrency, resume, idempotency, authorization, failed
publication, stale locks and previous-generation preservation. They cannot prove
the real NFS server's durability or Apache configuration.
