"""Optional Playwright end-to-end test. Uses only disposable data and loopback HTTP.
Install playwright + chromium in a test environment; no production dependency.
"""
import json
from pathlib import Path
import tempfile
import threading
from wsgiref.simple_server import make_server
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, WSGIRequestHandler
from playwright.sync_api import sync_playwright, expect
from server import HERE, Study, export

class Threaded(ThreadingMixIn,WSGIServer):daemon_threads=True
class Quiet(WSGIRequestHandler):
    def log_message(self,*args):pass

def main():
    with tempfile.TemporaryDirectory(prefix='survey-browser-') as temp:
        database=Path(temp)/'study.sqlite3'
        app=Study(database,HERE/'build/manifest.private.json')
        server=make_server('127.0.0.1',0,app,server_class=Threaded,handler_class=Quiet)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base='http://127.0.0.1:'+str(server.server_port)
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True)
                context=browser.new_context(viewport={'width':1280,'height':900})
                page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(base);expect(page.locator('#start-button')).to_be_visible()
                expect(page.locator('#start-button')).to_be_disabled()
                assert page.locator('#instructions-title').bounding_box()['y']<page.locator('#start-button').bounding_box()['y']
                def saved():expect(page.locator('#save-status')).to_have_attribute('data-status','saved',timeout=15000)
                def state():return json.loads(export(database)['attempts'][0]['state'])
                page.locator('#consent-checkbox').check();page.locator('#start-button').click();saved()
                page.locator('label[data-choice="A"]').click();saved()
                first=export(database)['attempts'][0];assignment=json.loads(first['assignments']);tid=assignment[0]['id'];aid=first['id'];pid=first['participant']
                assert state()['answers'][tid]['choice']=='A' and not state()['completedAt']
                # Answer changed during an outage, then reload before successful retry.
                context.set_offline(True)
                page.locator('label[data-choice="B"]').click()
                expect(page.locator('#save-status')).to_have_attribute('data-status','offline',timeout=15000)
                assert state()['answers'][tid]['choice']=='A'
                context.set_offline(False);page.reload();saved()
                assert state()['answers'][tid]['choice']=='B'
                assert json.loads(export(database)['attempts'][0]['assignments'])==assignment
                expect(page.locator('input[value="B"]')).to_be_checked()
                # Same image size and viewer for both options.
                page.locator('[data-zoom="0"]').click();expect(page.locator('#image-dialog')).to_be_visible();page.locator('#next-image').click();page.locator('#close-image').click()
                for i in range(10):
                    # Existing answer may be edited; no special correctness logic in browser.
                    page.locator('label[data-choice="A"]').click();saved()
                    page.locator('#next-button').click()
                expect(page.locator('#participant-feedback')).to_be_visible();saved()
                assert state()['completedAt'] and len(state()['answers'])==10
                page.locator('#participant-feedback').fill('Pilot feedback / Příliš malé?')
                assert state()['feedback']==''
                expect(page.locator('#feedback-save-status')).to_have_attribute('data-status','draft')
                page.locator('[data-language="cs"]').click();saved()
                assert state()['feedback']==''
                page.locator('[data-language="en"]').click();saved()
                page.reload();expect(page.locator('#participant-feedback')).to_have_value('Pilot feedback / Příliš malé?');saved()
                assert state()['feedback']==''
                expect(page.locator('#feedback-save-status')).to_have_attribute('data-status','draft')
                page.screenshot(path=str(HERE/'build/complete-feedback-draft.png'),full_page=True,animations='disabled')
                page.locator('#submit-feedback').click();saved()
                expect(page.locator('#feedback-save-status')).to_have_attribute('data-status','saved')
                assert state()['feedback']=='Pilot feedback / Příliš malé?'
                page.screenshot(path=str(HERE/'build/complete-desktop.png'),full_page=True,animations='disabled')
                page.set_viewport_size({'width':390,'height':844})
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                expect(page.locator('.result-restart .button')).to_be_visible()
                page.screenshot(path=str(HERE/'build/complete-mobile.png'),full_page=True,animations='disabled')
                page.set_viewport_size({'width':1280,'height':900})
                page.reload();expect(page.locator('#participant-feedback')).to_have_value('Pilot feedback / Příliš malé?');saved()
                context.on('dialog',lambda dialog:dialog.accept())
                page.locator('[data-action="reset"]').click();expect(page.locator('#consent-checkbox')).to_be_visible();saved()
                attempts=export(database)['attempts'];assert len(attempts)==2
                assert attempts[1]['participant']==pid and attempts[1]['number']==2 and attempts[1]['id']!=aid
                assert json.loads(attempts[0]['state'])['feedback']=='Pilot feedback / Příliš malé?'
                page.locator('[data-language="cs"]').click();expect(page.locator('#start-button')).to_have_text('Začít dotazník');saved()
                for width in [375,390,720]:
                    page.set_viewport_size({'width':width,'height':844})
                    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),width
                    assert page.locator('#instructions-title').bounding_box()['y']<page.locator('#start-button').bounding_box()['y']
                page.screenshot(path=str(HERE/'build/mobile-intro.png'),full_page=True)
                page.locator('#consent-checkbox').check();page.locator('#start-button').click();saved()
                page.set_viewport_size({'width':375,'height':844})
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                images=page.locator('.image-zoom img');assert images.count()==2
                for n in range(2):
                    expect(images.nth(n)).to_be_visible()
                    assert images.nth(n).evaluate('(im) => im.naturalWidth === 512 && im.naturalHeight === 512')
                page.screenshot(path=str(HERE/'build/mobile-task.png'),full_page=True)
                # Image failures reach the server even with no answer.
                page.route('**/assets/**',lambda route:route.abort())
                page.reload();expect(page.locator('#image-error')).to_be_visible();saved()
                latest=json.loads(export(database)['attempts'][1]['state']);assert any(latest['imageErrors'].values())
                assert not errors,errors
                print('Browser passed: consent, immediate save, outage+reload retry, stable assignment, answer edits, viewer, ten tasks, completion, feedback, reload, repeat attempt, EN/CS, widths 375/390/720, image errors; no JS exceptions.')
                browser.close()
        finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':main()
