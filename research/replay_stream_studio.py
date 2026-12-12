"""Control the visible local studio, verify model outputs against the independent replay."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright, expect


EVIDENCE=Path('evidence/stream-v1/preview')
ORIGINAL=EVIDENCE/'result.json'
CARD=EVIDENCE/'model.json'


def digest(b):
    return hashlib.sha256(b).hexdigest()


def desktop(target,root,cdp):
    results=[]
    independent=json.loads(ORIGINAL.read_bytes())
    cases=independent['cases']
    config=json.loads(CARD.read_bytes())
    weights=config['bindings'][config['language']['file']]
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp(cdp)
        tab,=[t for t in browser.contexts[0].pages if t.url==target]
        tab.bring_to_front()
        tab.on('pageerror',lambda err:errors.append(str(err)))
        lens=tab.locator
        click=tab.click
        assert lens('#prompt').input_value() in ('',*[row['text'] for row in cases]),'Unrelated input in use'
        assert lens('#reading').text_content() in ('Text and codes will appear here.','文字与编码会显示在这里。',
                                                    '',*[row['text'] for row in cases]),'Unrelated image in use'
        tab.set_default_timeout(60000)
        tab.reload()
        expect(lens('#modelId')).to_contain_text(weights[:12])
        if lens('#lang').text_content()!='中文':
            click('#lang')
        expect(lens('#answerHeading')).to_have_text('Continuation')

        def run(i,via):
            row=cases[i-1]
            want=row['typed']
            expect(lens('#run')).to_be_enabled()
            expect(lens('#reading')).to_have_text(row['text'])
            assert lens('#reading').text_content()==row['text']
            click('#run')
            expect(lens('#save')).to_be_enabled()
            with tab.expect_download() as value:
                click('#save')
            record=json.loads(value.value.path().read_bytes())
            inp=record['input']
            out=record['output']
            emission=out['emission']
            assert out['model']==weights and inp['text']==row['text']
            assert inp['ids']==want['symbols']
            if via=='picture':
                assert inp['rows'] and lens('#preview').is_visible()
            assert emission['text']==want['text']==lens('#answer').text_content()
            assert emission['stop']==want['stop'] and emission['ids']==want['raw']
            assert out['reference'] is None and not lens('#notice').is_visible()
            assert len(emission['trace'])==lens('.traceitem').count()
            drift=max(abs(x['logp']-y) for x,y in zip(emission['trace'],want['logp'],strict=True))
            assert drift<1e-5
            info=dict(prefix=i,via=via,ids=inp['ids'],actual_type=inp['source'],stop=emission['stop'],
                length=len(emission['ids']),steps=emission['ids'],max_logp_drift=drift,
                corrected=inp.get('corrected_bits'),sha256=digest(emission['text'].encode()),
                seconds=out['seconds'])
            results.append(info)
            print(i,via,emission['stop'],drift,flush=True)
            return info

        for i,row in enumerate(cases,1):
            assert digest((EVIDENCE/f'prefix-{i}.png').read_bytes())==row['png']
            click(f'[data-prefix="{i}"]')
            run(i,'picture')
            if i==1:
                click('#mode')
                expect(lens('#reading')).to_have_text(' '.join(map(str,row['typed']['symbols'])))
                click('#mode')
                click('#bridge summary')
                with tab.expect_download() as download:
                    click('#inputPacket')
                pkt=json.loads(download.value.path().read_bytes())
                wire=bytearray(base64.b64decode(pkt['words']))
                for offset in range(0,len(wire),4096):
                    wire[offset]^=0x07
                pkt['words']=base64.b64encode(wire).decode()
                with tab.expect_file_chooser() as chooser:
                    click('#openPacket')
                chooser.value.set_files({'name':'wire.json','mimeType':'application/json',
                                         'buffer':json.dumps(pkt).encode()})
                expect(lens('#observation')).to_contain_text('bits repaired')
                click('#bridge summary')
                assert set(run(1,'corrupted binary')['corrected'])=={3}
                click('#again')
                expect(lens('#reading')).to_have_text(row['typed']['text'])
                click('#clear')
                lens('#prompt').fill(row['text'])
                run(1,'text')
                click('#mode')
                click('#edit')
                lens('#editor').fill(' '.join(str(i) for i in cases[1]['typed']['symbols']))
                click('#edit')
                click('#mode')
                run(2,'replace IDs')
        click('[data-tab="training"]')
        expect(lens('#curve .point').first).to_be_visible()
        check=dict(development_observations=lens('#curve .point').count())
        tab.screenshot(path=root/'curve.png',full_page=True)
        click('[data-tab="library"]')
        counts={}
        for name in ('山','telephone','-less'):
            click('[data-head="'+name+'"]')
            expect(lens('.sourceTitle strong')).to_have_text(name)
            counts[name]=dict(sections=lens('.record').count(),images=lens('.history figure').count())
            if name=='山':
                assert counts[name]['images']>0
            assert counts[name]['sections']>0
        click('[data-tab="work"]')
        click('#lang')
        expect(lens('#heading')).to_have_text('阅读与续写')
        expect(lens('#run')).to_be_enabled()
        assert lens('#answer').text_content()==cases[-1]['typed']['text'] and not errors
        shot=tab.screenshot(path=root/'studio.png',full_page=True)
    pins=[CARD,ORIGINAL,Path(__file__),Path('radial/stream_studio.py'),*sorted(Path('radial/studio').glob('*'))]
    result=dict(bindings={str(p):digest(p.read_bytes()) for p in pins},weights=weights,
                screenshot=digest(shot),runs=results,library=counts,training=check,errors=errors)
    (root/'browser.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8180)
    parser.add_argument('--cdp-port',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args()
    opts.out.mkdir(parents=True,exist_ok=True)
    desktop(f'http://127.0.0.1:{opts.port}/',opts.out,f'http://127.0.0.1:{opts.cdp_port}')
