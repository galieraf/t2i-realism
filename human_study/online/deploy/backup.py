"""Consistent SQLite backup. Destination is private and outside the web tree."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
os.umask(0o077)
source=Path(os.environ['STUDY_DATABASE'])
destination=Path(os.environ.get('STUDY_BACKUP_DIR','/var/lib/image-study/backups'))
destination.mkdir(parents=True,exist_ok=True)
name=datetime.now(timezone.utc).strftime('study-%Y%m%dT%H%M%S%fZ.sqlite3')
target=destination/name
with sqlite3.connect(source) as src, sqlite3.connect(target) as dst:
    src.backup(dst)
    if dst.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise RuntimeError('Backup integrity check failed')
# Retain 30 days locally; copy backups to administrator-managed off-host storage.
cutoff=datetime.now(timezone.utc).timestamp()-30*86400
for old in destination.glob('study-*.sqlite3'):
    if old.stat().st_mtime<cutoff:old.unlink()
print(target.name)
