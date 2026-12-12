"""Measure small-print sampling at predicted locations, before any field-level diagnosis."""
from collections import Counter
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import time

import cv2
import torch
from PIL import Image

from radial.glyph_detail import DetailCamera,factor,medium,extent,suppress
from radial.glyph_form import RuledCamera
from radial.glyph_pixels import ink_field
from research.stream_forms import PUBLIC,examples,collect,ci
from research.check_stream_forms import DECISION,ledger
from research.check_stream_light import TARGET,control,correct
from research.stream_legend import EVIDENCE,sha,read,write

PLAN=EVIDENCE/'form-detail-plan.md'
SPLIT=PUBLIC/'internal.json'
RESULT=PUBLIC/'detail-choice.json'
CONTROL=PUBLIC/'training-ruled.json'
TRIAL=PUBLIC/'training-detail.json'


def split():
    data=ledger(CONTROL)
    result=sorted((r['png'],r['name']) for r in data)
    assert len({r[0] for r in result})==len(result)==149
    return dict(internal=[a[0] for a in result[:30]],fit=[a[0] for a in result[30:]],
                plan=sha(PLAN),control=sha(CONTROL))


def pins():
    choice=read(DECISION)
    assert choice['accepted']=='ruled' and choice['details']['ruled']['report']==sha(CONTROL)
    assert read(SPLIT)==split()
    return {str(k):sha(k) for k in [Path(__file__),PLAN,CONTROL,DECISION,SPLIT,
             'radial/glyph_detail.py','radial/glyph_form.py','research/stream_forms.py']}


def evaluate(old,now):
    assert [v['name'] for v in old]==[v['name'] for v in now]
    return {k:ci([r[k]-b[k] for r,b in zip(now,old)]) for k in ('f1','spatial_recall')}


@torch.inference_mode()
def decide():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    start=time.monotonic()
    refs=pins()
    assert read(TRIAL)['bindings']==refs
    ref=ledger(CONTROL)
    trial=ledger(TRIAL)
    comparison=evaluate(ref,trial)
    sections={}
    strata=read(SPLIT)
    for part in ('fit','internal'):
        keep=set(strata[part])
        a,b=([item for item in rows if item['png'] in keep] for rows in (ref,trial))
        assert len(keep)==len(a)==len(b)
        sections[part]=evaluate(a,b)
    controls={}
    camera=DetailCamera.load(private=TARGET)
    base=RuledCamera.load(private=TARGET)
    for tag,meta,pic in control():
        meter=controls.setdefault(tag,Counter())
        meter['n']+=1
        if medium(camera.reader.transform(ink_field(pic))):
            a,b=correct(tag,meta,base(pic)),correct(tag,meta,camera(pic))
            meter.update(dict(eligible=1,old=a,exact=b,delta=b-a))
    assert sum(r['n'] for r in controls.values())==1064
    active=0
    for (_,pic,_),row in zip(examples('training'),trial,strict=True):
        assert hashlib.sha256(pic).hexdigest()==row['png']
        raw=camera.reader.transform(ink_field(Image.open(BytesIO(pic))))
        h=extent(raw)
        if medium(raw) and h is not None and not row['vertical']:
            ink=suppress(raw,h)
            active+=int(factor(ink,extent(ink))>=1.10)
    med=read(TRIAL)['metrics']['median_seconds']
    ok=comparison['f1']['interval'][0]>0 and comparison['spatial_recall']['mean']>0 and med<3.5
    ok=ok and all(d['delta']>=0 for d in controls.values())
    write(RESULT,dict(bindings=refs,proposal=sha(TRIAL),contrast=comparison,strata=sections,
              adjusted=active,median_seconds=med,controls=controls,accepted=ok,seconds=time.monotonic()-start))
    print('detail',sha(RESULT),comparison,active,med,ok)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','assess'])
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.phase=='dev':
        if not SPLIT.exists():
            write(SPLIT,split())
        collect('training','detail',DetailCamera.load(private=TARGET),pins())
    else:
        decide()
