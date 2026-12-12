"""Seal all unassisted observations before reading any development annotations."""
import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import torch

from radial.glyph_detail import DetailCamera, medium
from radial.glyph_pixels import ink_field
from radial.glyph_small import SmallCamera
from research.check_stream_forms import ledger
from research.check_stream_light import control, correct
from research.evaluate_stream_sign import TARGET
from research.stream_form_detail import RESULT as DENSITY, SPLIT, TRIAL, evaluate, split
from research.stream_forms import collect, PUBLIC, summary
from research.stream_legend import read, sha, write
from research.train_stream_stencil import FIT, PLAN, ASSET, inputs

RESULT = PUBLIC/'stencil-choice.json'
PRED = PUBLIC/'training-stencil.json'


def pins():
    assert read(DENSITY)['accepted'] and read(DENSITY)['proposal']==sha(TRIAL)
    assert read(FIT)['inputs']==inputs() and sha(ASSET)==read(FIT)['model']
    assert read(SPLIT)==split()
    return {str(p):sha(p) for p in
            (SPLIT, TRIAL, DENSITY, PLAN, FIT, Path(__file__), 'radial/glyph_stencil.py',
             'radial/glyph_small.py','research/stream_forms.py','radial/glyph_detail.py')}


def restore():
    return SmallCamera.load(private=TARGET,stencil=ASSET,expected=read(FIT)['model'])


@torch.inference_mode()
def assess():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    start = time.monotonic()
    old, new = ledger(TRIAL), ledger(PRED)
    assert read(PRED)['bindings']==pins()
    controls={}
    model=restore()
    baseline = DetailCamera.load(private=TARGET)
    for tag,item,pic in control():
        counts=controls.setdefault(tag,Counter())
        counts['n']+=1
        if medium(model.reader.transform(ink_field(pic))):
            a=correct(tag,item,baseline(pic))
            b=correct(tag,item,model(pic))
            counts.update(dict(eligible=1,old=a,exact=b,delta=b-a))
    assert sum(r['n'] for r in controls.values())==1064
    result = {}
    for part in ('internal','fit'):
        pick=set(read(SPLIT)[part])
        a,b=([r for r in rows if r['png'] in pick] for rows in (old,new))
        assert [r['png'] for r in a]==[r['png'] for r in b] and len(a)==len(pick)
        result[part]=dict(previous=summary(a),current=summary(b),change=evaluate(a,b))
        for tag, predicate in [('gain',lambda x:x>0),('loss',lambda x:x<0)]:
            result[part]['first_'+tag]=next((dict(png=j['png'],name=j['name'],expected=j['expected'],
                hits=[i['hits'],j['hits']], outputs=[i['emitted'],j['emitted']], f1=[i['f1'],j['f1']])
                for i,j in zip(a,b) if predicate(j['f1']-i['f1'])),None)
    checks=result['internal']
    good=checks['change']['f1']['interval'][0]>0 and checks['change']['spatial_recall']['mean']>0
    good=good and checks['current']['median_seconds']<3.5 and all(k['delta']>=0 for k in controls.values())
    write(RESULT,dict(bindings=pins(),trial=sha(PRED),measurements=result,controls=controls,
              accepted=good,seconds=time.monotonic()-start))
    print('stencil',sha(RESULT),good,checks['change'],checks['current']['median_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','assess'])
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.phase=='dev':
        collect('training','stencil',restore(),pins())
    else:
        assess()
