"""Capture every question type from the real UI using disposable localhost data.

Only test responses are generated. The public site/database is never contacted.
Requires Playwright/Chromium; PDF creation uses matplotlib and Pillow.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import zipfile
from wsgiref.simple_server import make_server, WSGIServer, WSGIRequestHandler
from socketserver import ThreadingMixIn

from playwright.sync_api import sync_playwright, expect
from server import HERE, Study, export


TYPES = {
    'quality': ('01_visual_quality', 'Visual quality comparison'),
    'correspondence': ('02_description_match', 'Semantic correspondence to the description'),
    'real_photo': ('03_real_photo_identification', 'Identification of the real photograph'),
    'attention': ('04_attention_check', 'Instruction / attention check'),
}


class Threaded(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class Quiet(WSGIRequestHandler):
    def log_message(self, *args):
        pass


def make_pdf(directory):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    with PdfPages(directory / 'question_types.pdf', metadata={
            'Title': 'Image Perception Study — four question types',
            'Author': 'Rafael Galiev', 'Subject': 'Actual local UI screenshots, disposable test data'}) as pdf:
        for name, _ in TYPES.values():
            with Image.open(directory / (name + '.png')) as image:
                fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4), facecolor='white')
                axis = fig.add_axes([0.015, 0.015, 0.97, 0.97])
                axis.imshow(image)
                axis.axis('off')
                pdf.savefig(fig, dpi=300)
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        parser.error('Output directory must be empty to preserve previous captures')
    manifest = {
        'sample_version': json.loads((HERE / 'sample_manifest.json').read_text())['sample_version'],
        'language': 'en', 'viewport_css_pixels': {'width':1440, 'height':1080},
        'device_scale_factor': 2, 'database': 'disposable local temporary directory; deleted after capture',
        'selection': 'first occurrence of each criterion in one ordinary random test allocation',
        'screenshots': [],
        'ui_sha256': {name: hashlib.sha256((HERE.parent / 'prototype/dist' / name).read_bytes()).hexdigest()
                      for name in ['index.html', 'app.js', 'transport.js', 'styles.css', 'study-core.js']},
    }
    with tempfile.TemporaryDirectory(prefix='thesis-ui-capture-', dir='/tmp') as temp:
        database = Path(temp) / 'test-responses.sqlite3'
        application = Study(database, HERE / 'build/manifest.private.json')
        server = make_server('127.0.0.1', 0, application, server_class=Threaded, handler_class=Quiet)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(viewport=manifest['viewport_css_pixels'], device_scale_factor=2,
                                              locale='en-GB', color_scheme='light', reduced_motion='reduce')
                page = context.new_page()
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto('http://127.0.0.1:' + str(server.server_port) + '/?lang=en')
                expect(page.locator('#start-button')).to_be_visible()
                page.locator('#consent-checkbox').check()
                page.locator('#start-button').click()
                expect(page.locator('#save-status')).to_have_attribute('data-status', 'saved')
                assignments = json.loads(export(database)['attempts'][0]['assignments'])
                captured = set()
                for index, trial in enumerate(assignments):
                    expect(page.locator('.counter b')).to_have_text(str(index + 1))
                    expect(page.locator('#save-status')).to_have_attribute('data-status', 'saved')
                    page.wait_for_function("Array.from(document.querySelectorAll('.image-zoom img')).every(i => i.complete && i.naturalWidth === 512)")
                    page.evaluate('document.fonts.ready')
                    expect(page.locator('#image-error')).to_be_hidden()
                    criterion = trial['criterion']
                    if criterion not in captured:
                        name, caption = TYPES[criterion]
                        expect(page.locator('input[name="answer"]:checked')).to_have_count(0)
                        page.mouse.move(2, 2)
                        page.screenshot(path=str(directory / (name + '.png')), full_page=True,
                                        animations='disabled', caret='hide')
                        # A second genuine browser screenshot of just the question
                        # is convenient for thesis figures without the site footer.
                        page.locator('.survey').screenshot(path=str(directory / (name + '_question.png')),
                                                           animations='disabled', caret='hide')
                        manifest['screenshots'].append({
                            'criterion': criterion, 'file': name + '.png',
                            'question_crop': name + '_question.png', 'caption': caption,
                            'task_number': index + 1, 'pair_id': trial['pair_id'],
                            'answer_selected_at_capture': False,
                        })
                        captured.add(criterion)
                        print('Captured:', criterion, flush=True)
                    choice = trial.get('expected', 'A')
                    page.locator('label[data-choice="' + choice + '"]').click()
                    expect(page.locator('#save-status')).to_have_attribute('data-status', 'saved')
                    page.locator('#next-button').click()
                expect(page.locator('#participant-feedback')).to_be_visible()
                expect(page.locator('#save-status')).to_have_attribute('data-status', 'saved')
                assert captured == set(TYPES)
                assert not errors, errors
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    from PIL import Image
    for capture in manifest['screenshots']:
        file = directory / capture['file']
        with Image.open(file) as image:
            capture['pixel_dimensions'] = list(image.size)
        capture['sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    (directory / 'capture_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    make_pdf(directory)
    archive = directory.parent / (directory.name + '.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for file in sorted(directory.iterdir()):
            out.write(file, arcname=directory.name + '/' + file.name)
    print('Screenshots:', directory)
    print('ZIP:', archive)


if __name__ == '__main__':
    main()
