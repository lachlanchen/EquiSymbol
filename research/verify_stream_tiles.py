"""Re-enter every Unicode scalar through actual visible PNG bytes."""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np
from PIL import Image
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_agent import Assistant
from radial.stream_codec import START
from radial.stream_release import load
from radial.stream_raster import Tiles, NotASheet, escape, HOME
from research.stream_roll import load as camera
from research.stream_focus_data import read, write, sha

ROOT=Path('evidence/stream-v1')
DIR=ROOT/'tiles'
CARD=ROOT/'preview/model.json'
PRE=ROOT/'preview/result.json'
ALPHA=Path('models/glyph-stream/alphabet.json')
LOCK=ROOT/'optical-lock.json'
TARGET=DIR/'replay.json'


def inputs():
    return {str(Path(p).resolve().relative_to(Path.cwd().resolve())):sha(p)
            for p in (CARD,PRE,ALPHA,LOCK,DIR/'inventory.json',ROOT/'tiles-plan.md',
            HOME/'palette.bin', HOME/'manifest.json', 'research/verify_stream_tiles.py',
            'radial/stream_raster.py','radial/stream_agent.py','radial/stream_codec.py',
            'radial/ink_model.py','radial/stream_release.py','radial/stream_decoding.py',
            'tests/test_stream_raster.py','tests/test_stream_agent.py')}


def grid_scan(app, texts):
    """Check pixel strips, no ancillary data. Bind all generated files by SHA chain."""
    cells=missing=bytecount=sheets=ids=0
    t=time.perf_counter()
    digest=sha256()
    for text in texts:
        sheet=app.tiles.render(text,columns=64)
        with Image.open(BytesIO(sheet.png)) as im:
            assert im.mode=='L' and im.format=='PNG' and not im.info
            decoded=app.tiles.read(im,explicit=False)
            assert decoded==text
            # An independent container strips every external property.
            fresh=BytesIO()
            Image.fromarray(np.array(im)).save(fresh,format='PNG',compress_level=1)
        assert fresh.getvalue()!=sheet.png
        s=app.inspect(fresh.getvalue())
        typed=app.inspect(text)
        assert s.source=='tiles' and (s.ids,s.text,s.spans)==(typed.ids,text,typed.spans)
        digest.update(sha256(sheet.png).digest()+sha256(fresh.getvalue()).digest())
        digest.update(sha256(text.encode()).digest()+sha256(np.asarray(s.ids,dtype='<u2').tobytes()).digest())
        sheets+=1
        cells+=len(text)
        ids+=len(s.ids)
        bytecount+=len(sheet.png)
        missing+=sheet.escapes
        if sheets%25==0:
            print('recovered',sheets,cells,missing,round(time.perf_counter()-t,2),flush=True)
    return dict(sheets=sheets,points=cells,escapes=missing,symbols=ids,bytes=bytecount,
                chain=digest.hexdigest(),seconds=time.perf_counter()-t)


def all_unicode():
    for start in range(0,0x110000,8192):
        yield ''.join(chr(i) for i in range(start,start+8192) if not 0xd800<=i<=0xdfff)


def damage(app):
    palette=app.tiles
    x=palette.tile('山')
    pad=np.array(Image.open(BytesIO(palette.render('').png)))
    bad=x.copy()
    bad[0,0]=254
    arrow=escape('🙂')
    arrow[8,6]=85
    high=escape('\U0010ffff')
    high[5:15,5:11]=high[17:27,21:27]
    # Form an impossible Unicode scalar through valid, visible hex tiles.
    surrogate=escape('\ud700')
    surrogate[17:27,5:11]=escape('\u0800')[17:27,5:11]
    invalid=[bad,arrow,surrogate,high,pad[:31,:],np.hstack((pad,x)),
             np.vstack((x,pad)),escape('山')]
    for a in invalid:
        try:
            app.inspect({'sheet':Image.fromarray(a)})
        except NotASheet:
            pass
        else:
            raise AssertionError('Accepted altered or noncanonical data')
    auto={}
    for name,data in (('one_pixel',bad),('white',palette.tile(' ')),('extra_row',np.vstack((x,pad)))):
        r=app.inspect(data)
        assert r.source!='tiles'
        auto[name]=dict(path=r.source,sha256=sha256(data.tobytes()).hexdigest())
    assert app.inspect(app.visualize('   \n')).text=='   \n'
    return dict(rejected=len(invalid),automatic=auto)


def logits(app,x):
    pref=[START,*app.inspect(x).ids]
    ids=torch.tensor([pref],dtype=torch.long)
    return app.decoder.readout(app.decoder.hidden(ids,{})[:,-1]).cpu().float().numpy()


def intervention(app):
    tests=[]
    for j,case in enumerate(read(PRE)['cases'],1):
        given=(PRE.parent/f'prefix-{j}.png').read_bytes()
        assert sha256(given).hexdigest()==case['png']
        tests.append((case['text'],given,'uncropped'))
    control='汉字「山」的起源是'
    other='汉字「水」的起源是'
    view=app.visualize(control)
    a=np.array(Image.open(BytesIO(view.png)))
    b=a.copy()
    ix=control.index('山')
    b[:,ix*32:(ix+1)*32]=np.array(Image.open(BytesIO(app.visualize('水').png)))
    diff=(a!=b).reshape(32,-1,32).any(axis=(0,2))
    assert np.flatnonzero(diff).tolist()==[ix]
    buf=BytesIO()
    Image.fromarray(b).save(buf,format='PNG',compress_level=2)
    assert app.inspect(buf.getvalue()).text==other
    tests.extend([(control,view.png,'before'),(other,buf.getvalue(),'after')])
    output=[]
    captures=[]
    for j,(text,pixels,kind) in enumerate(tests):
        stream=app.inspect(text)
        picture=app.inspect(pixels)
        assert stream.text==picture.text and stream.ids==picture.ids
        z=logits(app,text)
        original=app.continue_text(text,limit=32)
        assert original.reply.ids
        visual=app.visualize(text)
        probes={'image':pixels,'grid':visual.png,'stream':picture,'glyphs':{'codepoints':list(map(ord,text))},
                'symbols':{'ids':list(stream.ids)},'balanced':app.symbols(text)}
        checks=[]
        for route,value in probes.items():
            answer=app.continue_text(value,limit=32)
            assert answer.prefix==original.prefix and answer.available==original.available
            assert np.array_equal(logits(app,value),z)
            assert answer.reply==original.reply and answer.sheet.png==original.sheet.png
            assert app.inspect(answer.sheets).text==answer.generated
            checks.append(route)
        if j<4:
            assert list(original.reply.ids)==read(PRE)['cases'][j]['typed']['raw']
        else:
            captures.append(z)
        address={}
        for key,info in [('input',visual),('answer',original.sheet)]:
            path=DIR/f'{key}-{j+1}.png'
            path.write_bytes(info.png)
            address[path.name]=info.payload()
        output.append(dict(text=text,kind=kind,path=picture.source,probes=checks,
                original=sha256(pixels).hexdigest(),logits=sha256(z.astype('<f4').tobytes()).hexdigest(),
                files=address,prefix=original.prefix,reply=asdict(original.reply)))
    change=np.abs(captures[0]-captures[1])
    assert np.max(change)>0 and change.size==16384
    return dict(calls=sum(len(r['probes']) for r in output),rows=output,edit_cell=ix,
                maximum_logit_change=float(np.max(change)),changed_logits=int((change>0).sum()))


@torch.inference_mode()
def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start=time.perf_counter()
    deps=inputs()
    inventory=read(DIR/'inventory.json')
    tiles=Tiles.load(expected=inventory['manifest'])
    assert (HOME/'manifest.json').stat().st_size+(HOME/'palette.bin').stat().st_size==inventory['bytes']<=8*2**20
    parent,card=load(CARD,with_shelf=False)
    app=Assistant(camera(SteadyCamera),parent.language,compact=True,tiles=tiles).eval()
    assert sum(p.numel() for p in app.camera.parameters())==read(LOCK)['params']
    alpha=read(ALPHA)['alphabet']
    optical=grid_scan(app,(alpha[i:i+4096] for i in range(0,len(alpha),4096)))
    assert len(alpha)==optical['points']==22528 and optical['escapes']==38
    malformed=damage(app)
    print('optical',optical,malformed,flush=True)
    calls=intervention(app)
    print('logits',calls['calls'],calls['changed_logits'],flush=True)
    complete=grid_scan(app,all_unicode())
    assert complete['points']==0x110000-2048
    assert complete['points']-complete['escapes']==len(tiles.table)-1
    assert deps==inputs()
    write(TARGET,dict(inputs=deps,bytes=inventory['bytes'],optical=optical,calls=calls,
                universe=complete,negative=malformed,run=os.environ.get('INVOCATION_ID'),
                seconds=time.perf_counter()-start,peak_kib=resource.getrusage(0).ru_maxrss))
    print('complete',sha(TARGET),complete,flush=True)


if __name__=='__main__':
    main()
