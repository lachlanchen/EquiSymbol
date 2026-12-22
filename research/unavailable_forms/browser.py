"""Open the actual saved form answers offline and check the downloadable ink."""
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep
import sys
from playwright.sync_api import sync_playwright

A=Path('evidence/stream-v1/unavailable-forms')
F=A/'browser'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(service_sha):
    f=A/'service.json'
    assert sha(f)==service_sha
    info=json.loads(f.read_bytes())
    data, results = info['assets'], []
    assert all(sha(Path(k))==v for k,v in data.items())
    # First correct and first wrong titles, first refusal, first failure to open.
    F.mkdir(exist_ok=True)
    capture={'zh-print-right':'returned','zh-print-declined':'declined',
             'en-print-wrong':'misread','en-photo-opening-failure':'failed'}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-dev-shm-usage'])
        try:
            last_download=0.
            for width in (1180,390):
                page=browser.new_page(viewport={'width':width,'height':970},accept_downloads=True)
                page.context.set_offline(True)
                for item in info['specimens']:
                    index=item['index']
                    b=A/'examples'/f'{index:05d}'/'strongest'
                    uri=b/'index.html'
                    assert data[str(uri)]==sha(uri)
                    page.goto(uri.resolve().as_uri())
                    page.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
                    assert page.evaluate('document.documentElement.scrollWidth')<=width
                    assert all(v.startswith('https://commons.wikimedia.org/wiki/File:') for v in
                               page.locator('a:not([download])').evaluate_all('(links) => links.map(x=>x.href)'))
                    r=json.loads((b/'result.json').read_bytes())
                    links=page.locator('a[download]')
                    assert links.count()== (2 if r['status']=='quoted' else 0)
                    files={}
                    for link in links.all():
                        # Rapid bulk clicks can exceed the browser's per-tab download rate.
                        sleep(max(0., last_download+.24-monotonic()))
                        print('Checking',width,index,link.get_attribute('download'),flush=True)
                        with page.expect_download(timeout=6000) as saved:
                            link.click()
                        op=saved.value
                        last_download=monotonic()
                        name=op.suggested_filename
                        files[name]=sha(Path(op.path()))
                        assert data[str(b/name)]==files[name]==r['files'][name]
                    for tag in item['first']:
                        if tag in capture:
                            page.evaluate('scrollTo(0,0)')
                            page.screenshot(path=F/(capture[tag]+'-'+str(width)+'.png'),full_page=True)
                    results.append(dict(width=width,index=index,page=data[str(uri)],download=files,
                                        status=r['status']))
                page.close()
        finally:
            browser.close()
    assets={str(f):sha(f) for f in sorted(F.glob('*.png'))}
    assert len(assets)==len(capture)*2
    report=dict(bindings={str(f):service_sha,str(Path(__file__).resolve().relative_to(Path.cwd())):sha(Path(__file__))},
                images=assets,tests=results)
    outfile=A/'browser.json'
    with outfile.open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write('\n')
    print(sha(outfile),len(results),sum(len(v['download']) for v in results))


if __name__=='__main__':
    run(*sys.argv[1:])
