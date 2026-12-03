#!/usr/bin/env python3
"""CMP CGI gateway; private/ must be protected by its supplied .htaccess."""
import os
from pathlib import Path
import sys
from wsgiref.handlers import CGIHandler

ROOT = Path(__file__).resolve().parent
APP_ROOT = ROOT / 'private/app'
DATABASE = ROOT / 'private/data/preview.sqlite3'
ORIGIN = 'https://cmp.felk.cvut.cz'


def main():
    os.umask(0o077)
    if not (APP_ROOT / 'human_study/online/server.py').is_file():
        raise RuntimeError('Configure APP_ROOT with the private extracted release path')
    if not DATABASE.parent.is_dir():
        raise RuntimeError('Configure an existing private database directory')
    sys.path.insert(0, str(APP_ROOT / 'human_study/online'))
    from cgi_storage import SnapshotStudy
    application = SnapshotStudy(DATABASE, APP_ROOT / 'human_study/online/build/manifest.private.json', ORIGIN)
    CGIHandler().run(application)


if __name__ == '__main__':
    main()
