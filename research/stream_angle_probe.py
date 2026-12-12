"""Attribute development failures without letting the known slope enter a deployed read."""
from collections import Counter,defaultdict
import gzip
import hashlib
import time

import cv2
import numpy as np
import orjson
import torch

from radial.glyph_light import Camera,level
from radial.glyph_pixels import ink_field,whole_line,read_strips
from radial.stream_vision import image_from
from research.check_stream_light import RESULT as LIGHT,STRESS,records,HISTORY,TARGET,degrade,compress
from research.stream_legend import EVIDENCE,sha,write,read


PLAN=EVIDENCE/'aperture-plan.md'
PUBLIC=EVIDENCE/'aperture'
PROBE=PUBLIC/'diagnosis.json'


def reverse(ink,key):
    # Reconstruct the known camera transform for sensitivity only.
    rng=np.random.default_rng(int(key[:16],16))
    side=int(rng.integers(48,147))
    angle=float(rng.uniform(-8,8))
    h,w=ink.shape
    m=cv2.getRotationMatrix2D((w/2,h/2),-angle,1)
    return cv2.warpAffine(ink,m,(w,h)),angle


def samples():
    report=read(LIGHT)
    assert report['accepted'] and all(sha(p)==h for p,h in report['bindings'].items())
    prior={};edited={}
    for obj,path,index in [(read(STRESS),TARGET/'script-stress.jsonl.gz','data'),
                           (report,TARGET/'light-dev.jsonl.gz','rows')]:
        assert sha(path)==obj[index]
        with gzip.open(path) as f:
            for item in map(orjson.loads,f):
                if index=='data':
                    prior[item['source']]=item['modified']
                elif item['sample']:
                    edited[(item['source'],item['condition'])]=item
    assert len(edited)==2*len(prior)==7108
    seen=set()
    for i,tag,key,pic,label,ref in records():
        if key not in prior or key in seen:
            continue
        seen.add(key)
        replica=degrade(pic,key)
        assert hashlib.sha256(replica).hexdigest()==prior[key]
        for view,im in (('clean',pic),('augmented',replica)):
            yield i,tag,key,im,label,ref['case'],view,edited[(key,view)]
    assert seen==set(prior)


@torch.inference_mode()
def main():
    if PROBE.exists():
        raise FileExistsError(PROBE)
    t=time.monotonic()
    paths={str(p):sha(p) for p in (LIGHT,STRESS,PLAN,'research/stream_angle_probe.py',
             'radial/glyph_pixels.py','radial/glyph_light.py','radial/glyph_line.py')}
    model=Camera.load(private=TARGET)
    by=defaultdict(lambda:defaultdict(Counter))
    totals=defaultdict(Counter)
    rows=[]
    for i,tag,key,img,label,kind,condition,meta in samples():
        if tag in HISTORY:
            continue
        now=time.perf_counter()
        stream=model(img)
        latency=time.perf_counter()-now
        assert stream.text==meta['observed']
        assert not getattr(stream,'sign',None)
        field=level(ink_field(image_from(img)))
        better,tilt=reverse(field,key) if condition=='augmented' else (field,0.)
        def strip(x):
            region=whole_line(x)
            return read_strips(model.reader.line,model.reader.alphabet,[region])[0]['text']
        line=strip(field)
        known=strip(better)
        raw=stream.text==label
        one=line==label
        oracle=known==label
        turn=bool(stream.orientation.turns)
        vertical=stream.orientation.vertical
        fragmented=len(stream.rows)!=1
        values=dict(n=1,current=int(raw),whole=int(one),untilted=int(oracle),
                    turn=int(turn),vertical=int(vertical),multi_or_missing=int(fragmented),
                    miss_turned=int(turn and not raw),miss_vertical=int(vertical and not raw),
                    miss_fragmented=int(fragmented and not raw),miss_when_flat=int(not raw and abs(tilt)<2),
                    gains_no_turn=int(one and not raw),losses_no_turn=int(raw and not one),
                    gains_known=int(oracle and not raw),losses_known=int(raw and not oracle),
                    gains_known_vs_strip=int(oracle and not one),losses_known_vs_strip=int(one and not oracle))
        by[kind][condition].update(values)
        totals[condition].update(values)
        rows.append(dict(id=i,source=key,condition=condition,kind=kind,tilt=tilt,predicted=stream.text,
                         strip_read=line,known=known,latency=latency,**values))
        if len(rows)%1000==0:
            print('measured',len(rows),time.monotonic()-t,flush=True)
    for mode in ('clean','augmented'):
        assert totals[mode]['current']==read(LIGHT)['totals']['modern'][mode]['exact']
    assert len(rows)==3190
    path=TARGET/'angle-dev-probe.jsonl.gz'
    ok=totals['augmented']['untilted']>totals['augmented']['current']
    write(PROBE,dict(inputs=paths,record=compress(path,rows),by=by,totals=totals,continue_test=ok,
             median=float(np.median([r['latency'] for r in rows])),seconds=time.monotonic()-t))
    print('probe',sha(PROBE),ok,totals['augmented'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
