"""Measure separate local and local-with-rule-suppression observations."""
from collections import Counter
from pathlib import Path
import argparse
import gzip
import time

import cv2
import numpy as np
import orjson
from PIL import Image
import torch

from radial.glyph_aperture import ShortCamera
from radial.glyph_form import medium,extent,suppress,LocalCamera,RuledCamera
from radial.glyph_pixels import ink_field
from research.check_stream_light import control,correct
from research.stream_forms import PUBLIC,STASH,collect,examples
from research.stream_legend import sha,EVIDENCE,read,write
from research.evaluate_stream_sign import TARGET

CONTROL=EVIDENCE/'aperture'/'dev.json'
PLAN=EVIDENCE/'forms-recovery-plan.md'
BASE=PUBLIC/'training-camera.json'
DECISION=PUBLIC/'decision.json'
CANDIDATES={'local':LocalCamera,'ruled':RuledCamera}


def paths():
    assert read(CONTROL)['accepted']
    assert sha(STASH/'training-camera.jsonl.gz')==read(BASE)['raw']
    assert all(sha(p)==h for p,h in read(BASE)['bindings'].items())
    return {str(p):sha(p) for p in (PLAN,BASE,CONTROL,Path(__file__),'radial/glyph_form.py',
              'radial/glyph_aperture.py','research/stream_forms.py','tests/test_glyph_form.py')}


def ledger(path):
    assert sha(path.with_suffix('.jsonl.gz'))==read(path)['ledger']
    with gzip.open(path.with_suffix('.jsonl.gz')) as f:
        return list(map(orjson.loads,f))


@torch.inference_mode()
def assess():
    if DECISION.exists():
        raise FileExistsError(DECISION)
    start=time.monotonic()
    record=paths()
    bymode={}
    old=ledger(BASE)
    camera=ShortCamera.load(private=TARGET)
    models={k:cls.load(private=TARGET) for k,cls in CANDIDATES.items()}
    for method,model in models.items():
        report=PUBLIC/('training-'+method+'.json')
        m=read(report)
        assert record==m['bindings']
        rows=ledger(report)
        changes=[]
        for before,after in zip(old,rows,strict=True):
            assert before['png']==after['png']
            changes.append(dict(name=after['name'],png=after['png'],delta=after['f1']-before['f1'],
                           expected=after['expected'],hits=[before['hits'],after['hits']],
                           emitted=[before['emitted'],after['emitted']]))
        bymode[method]=dict(report=sha(report),f1=m['metrics']['f1']['mean'],
            paired=m['comparison']['f1'],spatial=m['comparison']['spatial_recall'],
            median=m['metrics']['median_seconds'],controls={},
            first_gain=next((r for r in changes if r['delta']>0.),None),
            first_loss=next((r for r in changes if r['delta']<0.),None))
    for tag,item,pic in control():
        image=camera.reader.transform(ink_field(pic))
        if medium(image):
            base=correct(tag,item,camera(pic))
        for name,model in models.items():
            counts=bymode[name]['controls'].setdefault(tag,Counter())
            counts['n']+=1
            if medium(image):
                observed=correct(tag,item,model(pic))
                counts.update(dict(eligible=1,camera=base,actual=observed,difference=observed-base))
    from io import BytesIO
    branches=Counter()
    for _,pic,_ in examples('training'):
        image=camera.reader.transform(ink_field(Image.open(BytesIO(pic))))
        branches['pages']+=1
        if medium(image):
            branches['medium']+=1
            h=extent(image)
            if h is not None:
                branches['local_eligible']+=1
                trial=suppress(image,h)
                branches['rules_removed']+=int(trial is not image and not np.array_equal(trial,image))
                branches['remaining_with_scale']+=int(extent(trial) is not None)
    for method,details in bymode.items():
        controls=details['controls']
        assert sum(row['n'] for row in controls.values())==1064
        details['passes']=(details['paired']['interval'][0]>0 and details['spatial']['mean']>0
                 and details['median']<2.5 and all(row['difference']>=0 for row in controls.values()))
    accepted=max((k for k,v in bymode.items() if v['passes']),key=lambda k:bymode[k]['f1'],default=None)
    write(DECISION,dict(bindings=record,branches=branches,details=bymode,accepted=accepted,
                        seconds=time.monotonic()-start))
    print('decision',accepted,sha(DECISION),branches,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['local','ruled','assess','test'])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.step=='assess':
        assess()
    elif args.step=='test':
        from research.lock_stream_input import LOCK,check
        check()
        assert read(DECISION)['bindings']==paths()
        method=read(DECISION)['accepted']
        collect('testing',method or 'short',
            CANDIDATES.get(method,ShortCamera).load(private=TARGET),
            dict(paths(),**{str(LOCK):sha(LOCK),str(DECISION):sha(DECISION)}))
    else:
        collect('training',args.step,CANDIDATES[args.step].load(private=TARGET),paths())
