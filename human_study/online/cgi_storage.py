"""Serialized CGI storage: SQLite runs locally; NFS stores immutable snapshots.

All writers must use this gateway, never open the shared snapshot with SQLite.
The mkdir lock deliberately has no expiry: a paused writer must not be bypassed.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import tempfile
import time
import uuid

from server import Study


class StorageBusy(Exception):
    pass


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def writer_lock(database, timeout=8):
    lock = database.with_name(database.name + '.lock')
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock.mkdir(mode=0o700)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise StorageBusy('Storage is busy; retry later')
            time.sleep(0.05)
    try:
        (lock / 'owner.json').write_text(json.dumps({
            'host': socket.gethostname(), 'pid': os.getpid(), 'created': time.time()
        }))
        yield
    finally:
        (lock / 'owner.json').unlink(missing_ok=True)
        lock.rmdir()


def local_temp_root():
    """Ignore TMPDIR (it may point at shared home); require a known local /tmp."""
    root = Path('/tmp').resolve()
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields, filesystem = line.split(' - ', 1)
        mount = Path(fields.split()[4].replace('\\040', ' '))
        if root == mount or mount in root.parents:
            mounts.append((len(str(mount)), filesystem.split()[0]))
    # Fail closed on unknown/network filesystems instead of silently using NFS.
    supported = {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs', 'tmpfs', 'overlay'}
    if not mounts or max(mounts)[1] not in supported:
        raise RuntimeError('A local /tmp filesystem is required for SQLite processing')
    return root


def publish_snapshot(local, destination):
    """Flush a complete file, preserve the previous generation, then rename."""
    staged = destination.with_name('.' + destination.name + '.' + uuid.uuid4().hex)
    backup_stage = staged.with_suffix('.previous')
    try:
        with local.open('rb') as source, staged.open('xb') as target:
            # In the supplied setgid data directory, the researcher's group can
            # read/export snapshots; only the CGI owner can modify their bytes.
            os.chmod(staged, 0o640)
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        if destination.exists():
            # The published inode is never changed in place. A hard link makes a
            # complete previous snapshot without copying the whole DB again.
            os.link(destination, backup_stage)
            os.replace(backup_stage, destination.with_name(destination.name + '.previous'))
            sync_directory(destination.parent)
        os.replace(staged, destination)
        sync_directory(destination.parent)
    finally:
        staged.unlink(missing_ok=True)
        backup_stage.unlink(missing_ok=True)


class SnapshotStudy:
    def __init__(self, database, manifest, origin, *, lock_timeout=8):
        self.database = Path(database)
        self.manifest = Path(manifest)
        self.origin = origin
        self.lock_timeout = lock_timeout

    def __call__(self, environ, start_response):
        path = environ.get('PATH_INFO') or '/'
        if environ['REQUEST_METHOD'] != 'POST' or path not in {'/api/bootstrap', '/api/attempts', '/api/save'}:
            return Study(self.database, self.manifest, self.origin, initialize=False,
                         closed=(self.database.parent / 'COLLECTION_CLOSED').exists())(environ, start_response)
        try:
            with writer_lock(self.database, self.lock_timeout):
                with tempfile.TemporaryDirectory(prefix='image-study-', dir=local_temp_root()) as temp:
                    local = Path(temp) / 'responses.sqlite3'
                    try:
                        fd = os.open(self.database, os.O_RDONLY | os.O_NOFOLLOW)
                    except FileNotFoundError:
                        pass
                    else:
                        with os.fdopen(fd, 'rb') as source:
                            info = os.fstat(source.fileno())
                            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
                                raise RuntimeError('Snapshot must be a regular file owned by CGI')
                            with local.open('xb') as target:
                                shutil.copyfileobj(source, target)
                    response = []
                    def capture(status, headers, exc_info=None):
                        response[:] = [status, headers]
                    app = Study(local, self.manifest, self.origin,
                                closed=(self.database.parent / 'COLLECTION_CLOSED').exists())
                    chunks = app(environ, capture)
                    try:
                        body = b''.join(chunks)
                    finally:
                        if hasattr(chunks, 'close'):
                            chunks.close()
                    if response[0].startswith('200 '):
                        # A successful WSGI result is withheld until the complete
                        # database has been flushed and published on shared storage.
                        publish_snapshot(local, self.database)
                    status, headers = response
            start_response(status, headers)
            return [body]
        except StorageBusy:
            message = b'{"error":"Storage busy; saving will retry"}'
        except Exception:
            import traceback
            traceback.print_exc(file=environ.get('wsgi.errors'))
            message = b'{"error":"Storage unavailable; saving will retry"}'
        start_response('503 Service Unavailable', [
            ('Content-Type', 'application/json; charset=utf-8'),
            ('Content-Length', str(len(message))), ('Cache-Control', 'no-store'),
            ('Retry-After', '4'), ('X-Content-Type-Options', 'nosniff')
        ])
        return [message]
