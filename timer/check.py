"""Static checks. Add --browser for an isolated offline, synthetic Chromium smoke test."""
import argparse,base64,csv,io,json,re,subprocess,tempfile,os
from pathlib import Path
from PIL import Image

parser=argparse.ArgumentParser()
parser.add_argument('path',type=Path)
parser.add_argument('--browser',action='store_true')
args=parser.parse_args()
page=args.path.read_text(encoding='utf8')
deck=json.loads(re.search(r'^const deck=(.*);$',page,re.M)[1])
assert len(deck)==len(set(k for k,z in deck))==57 and sum(len(z) for k,z in deck)==159
for k,z in deck:
    assert re.fullmatch('[0-9a-f]{12}',k)
    for v in z:
        with Image.open(io.BytesIO(base64.b64decode(v,validate=True))) as image:
            assert image.format=='PNG'
            image.verify()
rest=page.replace(re.search(r'^const deck=(.*);$',page,re.M)[1],'')
assert 'connect-src \'none\'' in rest and not any(w in rest for w in ['diversity','confidence','v4,','fetch(','XMLHttpRequest','localStorage','http://','https://'])
subprocess.run(['node', '--check'],input=page.split('<script>')[1].split('</script>')[0],text=True,check=True)
print('Static checks passed for 57 blind items and 159 valid PNGs.')
if not args.browser: raise SystemExit
from playwright.sync_api import sync_playwright
# Tests use no saved profile and discard the synthetic download.
with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
    os.environ['TMPDIR']=temp
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_BINARY'),headless=True,downloads_path=temp,
                                  args=['--disable-background-networking','--disable-sync','--disable-component-update'])
        context=browser.new_context(offline=True,accept_downloads=True)
        tab=context.new_page()
        tab.set_default_timeout(6000)
        errors=[]
        tab.on('pageerror',lambda exc:errors.append(str(exc)))
        tab.goto(args.path.resolve().as_uri())
        tab.click('#start')
        tab.wait_for_selector('#work')
        assert tab.is_disabled('#save')
        tab.click('#pause')
        before=tab.evaluate('elapsed()')
        tab.wait_for_timeout(150)
        assert tab.evaluate('elapsed()')==before
        tab.click('#resume')
        tab.evaluate('window.dispatchEvent(new Event("blur"))')
        assert tab.is_hidden('#work')
        tab.click('#resume')
        tab.evaluate('Object.defineProperty(document,"hidden",{configurable:true,value:true});document.dispatchEvent(new Event("visibilitychange"));delete document.hidden')
        assert tab.is_hidden('#work')
        tab.click('#resume')
        for k,pics in deck:
            tab.wait_for_selector('#work')
            assert tab.locator('figure').count()==len(pics)
            tab.get_by_role('button',name='Unsure').click()
            tab.click('#save')
        assert tab.inner_text('#state')=='Review complete'
        with tab.expect_download() as dl:
            tab.click('#export')
        with dl.value.path().open() as f: out=list(csv.DictReader(f))
        assert [r['item'] for r in out]==[k for k,v in deck]
        assert all(float(r['active_seconds'])>0 and r['response']=='Unsure' for r in out)
        assert int(out[0]['pauses'])==3 and not errors,errors
        assert tab.evaluate('performance.getEntriesByType("resource").filter(r=>/^https?:/.test(r.name)).length')==0
        browser.close()
print('Offline synthetic clicks passed. The temporary test CSV has been discarded.')
