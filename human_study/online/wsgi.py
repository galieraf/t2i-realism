"""Gunicorn entrypoint; all configuration comes from service environment."""
import os
from server import Study, HERE
os.umask(0o077)
application=Study(os.environ['STUDY_DATABASE'],HERE/'build/manifest.private.json',os.environ['STUDY_ORIGIN'])
