"""Serve only the static survey prototype; no response collection backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.request import urlopen


DIST = Path(__file__).resolve().parent / "dist"


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if not self.path.startswith("/assets/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404, "Not found")
        return None


def check_server(host, port):
    base = "http://{}:{}".format(host, port)
    for path in ("/", "/styles.css", "/study-core.js", "/app.js", "/favicon.svg"):
        with urlopen(base + path, timeout=10) as response:
            if response.status != 200 or not response.read():
                raise RuntimeError("Could not load " + path)
    with urlopen(base + "/data/study.json", timeout=10) as response:
        study = json.loads(response.read().decode("utf-8"))
    paths = set()
    for trial in study["trials"]:
        for group in ("baseline", "modified", "real", "generated"):
            for image in trial.get(group, []):
                paths.add(image["src"])

    def check_image(path):
        with urlopen(base + "/" + path, timeout=15) as response:
            if response.status != 200 or len(response.read()) < 100:
                raise RuntimeError("Image could not load: " + path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(check_image, sorted(paths)))
    print("HTTP check passed: HTML, CSS, JavaScript, study JSON and all {} images.".format(len(paths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--check", action="store_true", help="Check an already running preview and exit")
    args = parser.parse_args()
    if not (DIST / "data/study.json").is_file():
        parser.error("Prepare assets first: .venv/bin/python human_study/prototype/prepare_assets.py")
    if args.check:
        check_server(args.host, args.port)
        return
    # chdir belongs only to this server process and also supports Python 3.6,
    # whose SimpleHTTPRequestHandler has no directory constructor argument.
    os.chdir(str(DIST))
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Image Perception Study: http://{args.host}:{server.server_address[1]}", flush=True)
    print("Local prototype. Responses stay in the browser. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
