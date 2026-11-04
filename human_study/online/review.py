"""Local researcher gallery for all frozen stimuli; never part of participant API."""
import argparse
from collections import defaultdict
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent

def gallery(manifest):
    groups = defaultdict(list)
    for pair in manifest['pool']:
        groups[(pair['kind'], pair['generator'], pair['modifier'])].append(pair)
    nav, sections = [], []
    for index, ((kind, generator, modifier), pairs) in enumerate(groups.items()):
        name = ('Real photograph / generated' if kind == 'real_photo' else 'Baseline / modified')
        title = f'{generator} · {modifier} · {name} ({len(pairs)} pairs)'
        nav.append(f'<li><a href="#group-{index}">{html.escape(title)}</a></li>')
        cards = []
        for pair in pairs:
            roles = ['real', 'generated'] if kind == 'real_photo' else ['baseline', 'modified']
            figures = []
            for role in roles:
                src = 'public/' + pair[role]['src']
                figures.append(f'<figure><figcaption>{html.escape(role)}</figcaption><a href="/{src}" target="_blank" rel="noopener"><img loading="lazy" src="/{src}" width="512" height="512" alt="{html.escape(role)}"></a></figure>')
            description = f"{pair['id']} · scene {pair['scene_id']} · seed {pair['seed']}"
            cards.append(f'<article><h3>{html.escape(description)}</h3><p>{html.escape(pair["prompt"])}</p><div class="pair">{"".join(figures)}</div></article>')
        sections.append(f'<section id="group-{index}"><h2>{html.escape(title)}</h2>{"".join(cards)}<a href="#top">Back to top ↑</a></section>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Frozen stimulus review</title><style>body{font:16px system-ui;background:#f6f5f1;color:#242824;max-width:1100px;margin:30px auto;padding:0 16px}a{color:#85492d}li{margin:8px 0}section{margin:50px 0}article{border-top:1px solid #ccc;padding:20px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0}figcaption{font-weight:bold;margin:8px 0}img{display:block;width:100%;height:auto;aspect-ratio:1;object-fit:contain}h3{font-size:16px}p{line-height:1.5}</style>'
            f'<body id="top"><h1>Frozen stimulus review · {html.escape(manifest["sample_version"])}</h1>'
            '<p>Researcher view: all 180 selected pairs (360 images). Labels reveal the conditions and the real photographs. '
            'This gallery is separate from the participant survey. Click an image to open its prepared 512×512 PNG.</p>'
            f'<ul>{"".join(nav)}</ul>{"".join(sections)}</body></html>').encode()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8081)
    args = parser.parse_args()
    manifest = json.loads((HERE / 'sample_manifest.json').read_text())
    content = gallery(manifest)
    allowed = {'/public/assets/' + name: HERE / 'build/public/assets' / name for name in manifest['sources']}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ['/', '/review.html']:
                data, mime = content, 'text/html; charset=utf-8'
            elif path in allowed and allowed[path].is_file():
                data, mime = allowed[path].read_bytes(), 'image/png'
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers(); self.wfile.write(data)
        def log_message(self, *args): pass
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'Researcher gallery: http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()

if __name__ == '__main__': main()
