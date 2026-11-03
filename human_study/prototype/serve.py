"""Compatibility entrypoint for the online pilot. See ../online/README.md."""
from pathlib import Path
import runpy
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'online/server.py'),run_name='__main__')
