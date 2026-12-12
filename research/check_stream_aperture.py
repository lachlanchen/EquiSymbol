"""Dev comparison on complete images with the frozen illumination baseline."""
from collections import Counter,defaultdict
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from radial.glyph_aperture import ShortCamera,compact
from radial.glyph_light import Camera
from radial.glyph_pixels import ink_field
from radial.stream_vision import image_from
from research.stream_angle_probe import PUBLIC,TARGET,PROBE,PLAN,samples,HISTORY
from research.check_stream_light import control,correct,compress
from research.stream_legend import sha,write,read

RESULT=PUBLIC/'dev.json'


def accept(totals,latency):
    m=totals['modern']['augmented']
    if (m['exact']-m['old'])*100<3*m['n'] or latency>=.110:
        return False
    for group in ('history','modern'):
        for stat in totals[group].values():
            if (stat['old']-stat['exact'])*200>stat['n']:
                return False
    return all(totals[g]['raw']['exact']>=totals[g]['raw']['old'] for g in ('line','original','typeset'))


@torch.inference_mode()
def main():
    t=time.monotonic()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    d=read(PROBE)
    assert d['continue_test'] and sha(TARGET/'angle-dev-probe.jsonl.gz')==d['record']
    assert all(sha(f)==digest for f,digest in d['inputs'].items())
    pins={str(f):sha(f) for f in (Path(__file__),PROBE,PLAN,'radial/glyph_aperture.py',
                                  'research/check_stream_light.py','tests/test_glyph_aperture.py')}
    reader=ShortCamera.load(private=TARGET)
    base=Camera.load(private=TARGET)
    for a,b in zip(reader.parameters(),base.parameters(),strict=True):
        assert torch.equal(a,b)
    totals=defaultdict(lambda:defaultdict(Counter))
    detail=defaultdict(lambda:defaultdict(Counter))
    ledger=[]
    delays=[]
    for i,tag,key,img,label,kind,condition,prior in samples():
        group='history' if tag in HISTORY else 'modern'
        start=time.perf_counter()
        out=reader(img)
        elapsed=time.perf_counter()-start
        if group=='modern':
            delays.append(elapsed)
        old=prior['observed']==label
        now=out.text==label
        assert old==bool(prior['exact'])
        eligible=compact(reader.reader.transform(ink_field(image_from(img))))
        sign=bool(getattr(out,'sign',None))
        assert sign==bool(prior['sign'])
        if sign or not eligible:
            assert out.text==prior['observed']
        changed=prior['observed']!=out.text
        values=dict(n=1,eligible=int(eligible),old=int(old),exact=int(now),changed=int(changed),
               gain=int(now and not old),loss=int(old and not now),sign=int(sign))
        totals[group][condition].update(values)
        detail[kind][condition].update(values)
        ledger.append(dict(index=i,source=key,kind=kind,condition=condition,prior=prior['observed'],
                           label=label,text=out.text,elapsed=elapsed,**values))
        if len(ledger)%1500==0:
            print('short',len(ledger),round(time.monotonic()-t,2),flush=True)
    assert len(ledger)==7108
    for cond in ('clean','augmented'):
        assert totals['modern'][cond]['old']==d['totals'][cond]['current']
    print('short',dict(totals),flush=True)
    for i,(tag,item,pic) in enumerate(control()):
        field=reader.reader.transform(ink_field(image_from(pic)))
        tests=compact(field)
        meter=totals[tag]['raw']
        n=len(item['anchors']) if tag=='original' else 1
        meter.update(dict(images=1,n=n,eligible=int(tests)))
        if not tests:
            continue
        before=base(pic)
        after=reader(pic)
        old,now=[correct(tag,item,r) for r in (before,after)]
        values=dict(old=old,exact=now,gain=max(0,now-old),loss=max(0,old-now),
                    changed=int(after.text!=before.text))
        meter.update(values)
        ledger.append(dict(source=item['png'],kind=tag,condition='raw',n=n,
                  prior=before.text,text=after.text,**values))
    assert i+1==1064
    latency=float(np.median(delays))
    opt=accept(totals,latency)
    raw=compress(TARGET/'aperture-dev.jsonl.gz',ledger)
    report=dict(bindings=pins,rows=raw,totals=totals,detail=detail,accepted=opt,
             seconds=time.monotonic()-t,latency=dict(n=len(delays),median=latency,p95=float(np.quantile(delays,.95))))
    write(RESULT,report)
    print('result',opt,sha(RESULT),report['latency'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    main()
