"""Compatibility entrypoint: prepare the frozen online pilot, including private provenance."""
from pathlib import Path
import runpy
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'online/prepare.py'),run_name='__main__')
