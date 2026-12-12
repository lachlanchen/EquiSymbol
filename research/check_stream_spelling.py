"""Retain page-level measurements, raw replies and independent control decisions."""
from collections import Counter
from io import BytesIO
import gzip
import hashlib
from pathlib import Path
import time
import zipfile

import cv2
import orjson
from PIL import Image
import torch

from radial.glyph_prefix import BeamCamera
from radial.glyph_form import medium,extent
from radial.glyph_pixels import ink_field
from research.check_stream_stencil import ASSET,TARGET,FIT,RESULT as CHOICE,restore,control,correct
from research.stream_legend import sha,write,read,EVIDENCE
from research.stream_form_detail import SPLIT,split,evaluate
from research.check_stream_forms import ledger
from research.stream_forms import STASH,PUBLIC,examples,ZIP,SHA,grade,summary
from research.stream_spelling import FILE,PLAN,RECEIPT
from research.stream_series import compress

RESULT=PUBLIC/'prefix.json'
BEFORE=PUBLIC/'training-stencil.json'
ARMS=('greedy','beam','spelling')


def load(mode):
    return BeamCamera.load(mode=mode,private=TARGET,stencil=ASSET,expected=read(FIT)['model'],
             prior=FILE,prior_sha=read(RECEIPT)['quantized'])


def decoded(frame):
    return orjson.loads(orjson.dumps(frame,option=orjson.OPT_SERIALIZE_NUMPY))


def pins():
    assert read(SPLIT)==split()
    assert read(CHOICE)['trial']==sha(BEFORE) and read(CHOICE)['accepted']
    assert all(sha(k)==v for k,v in read(RECEIPT)['inputs'].items())
    assert sha(FILE)==read(RECEIPT)['quantized']
    return {str(k):sha(k) for k in [Path(__file__),SPLIT,PLAN,RECEIPT,CHOICE,FIT,BEFORE,
                    'radial/glyph_prefix.py','tests/test_glyph_prefix.py','research/stream_forms.py']}


def stable(frame):
    return {k:frame[k] for k in ('ids','text','rows','orientation','deskew','spans','alphabet')}


def replay(a,b):
    drift=0.
    for k in a:
        if k!='rows':
            assert a[k]==b[k],k
    for x,y in zip(a['rows'],b['rows'],strict=True):
        for k in ('direction','text','box'):
            assert x[k]==y[k],k
        drift=max(drift,abs(x['confidence']-y['confidence']),abs(x['layout']-y['layout']))
        for s,t in zip(x['positions'],y['positions'],strict=True):
            assert s[:2]==t[:2]
            drift=max(drift,abs(s[2]-t[2]))
    return drift


def qualified(delta,score,control):
    return (delta['f1']['interval'][0]>0 and delta['spatial_recall']['mean']>0
            and score['median_seconds']<3.5 and all(v['delta']>=0 for v in control.values()))


def select(outcomes):
    p=outcomes['spelling']
    b=outcomes['beam']
    if p['qualified'] and (not b['qualified'] or p['versus_beam']['f1']['interval'][0]>0):
        return 'spelling'
    return 'beam' if b['qualified'] else 'greedy'


@torch.inference_mode()
def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    start=time.monotonic()
    bound=pins()
    old=restore()
    models={mode:load(mode) for mode in ARMS}
    observations={mode:[] for mode in ARMS}
    labels=[]
    max_drift=0.
    keep=set(read(SPLIT)['internal'])
    base=STASH/'training-stencil.jsonl.gz'
    assert sha(base)==read(BEFORE)['raw']
    with gzip.open(base) as stream:
        verified={v['png']:stable(v) for v in map(orjson.loads,stream) if v['png'] in keep}
    for name,pic,k in examples('training'):
        digest=hashlib.sha256(pic).hexdigest()
        if digest not in keep:
            continue
        j=len(labels)%len(ARMS)
        with Image.open(BytesIO(pic)) as im:
            ink=ink_field(im)
        for mode in ARMS[j:]+ARMS[:j]:
            t0=time.monotonic()
            response=models[mode](pic).payload()
            latency=time.monotonic()-t0
            v=decoded(response)
            v.update(png=digest,name=name,shape=list(ink.shape),ink=float((ink>.38).mean()),elapsed=latency)
            if mode=='greedy':
                max_drift=max(max_drift,replay(verified[digest],stable(v)))
            observations[mode].append(v)
        labels.append(k)
        if len(labels)%5==0:
            print('measured',len(labels),round(time.monotonic()-start,2),flush=True)
    assert len(labels)==len(keep)==30
    outputs={mode:compress(STASH/('internal-'+mode+'.jsonl.gz'),v) for mode,v in observations.items()}
    assert sha(ZIP)==SHA
    compare=[v for v in ledger(BEFORE) if v['png'] in keep]
    controls={mode:{} for mode in ARMS}
    for tag,item,picture in control():
        ink=old.reader.transform(ink_field(picture))
        eligible=medium(ink) and extent(ink) is not None
        if eligible:
            original=old(picture)
        for mode,model in models.items():
            record=controls[mode].setdefault(tag,Counter())
            record.update(n=1)
            if eligible:
                got=model(picture)
                record.update(eligible=1,delta=correct(tag,item,got)-correct(tag,item,original),
                              changed=int(got.text!=original.text))
    grades={}
    results={}
    with zipfile.ZipFile(ZIP) as z:
        for mode in ARMS:
            obs=observations[mode]
            scores=grades[mode]=[grade(orjson.loads(z.read(path)),a,b)
                          for path,a,b in zip(labels,obs,obs[1:]+obs[:1],strict=True)]
            if mode=='greedy':
                for a,b in zip(scores,compare):
                    assert all(a[k]==b[k] for k in a if k not in ('donor','wrong','latency'))
            digest=compress(PUBLIC/('internal-'+mode+'.jsonl.gz'),scores)
            changes=evaluate(grades['greedy'],scores)
            metrics=summary(scores)
            results[mode]=dict(metrics=metrics,raw=outputs[mode],ledger=digest,controls=controls[mode],
                    delta=changes,qualified=qualified(changes,metrics,controls[mode]),
                    better=sum(x['f1']>y['f1'] for x,y in zip(scores,compare)),
                    worse=sum(x['f1']<y['f1'] for x,y in zip(scores,compare)))
            print(mode,changes,metrics['median_seconds'],flush=True)
    results['spelling']['versus_beam']=evaluate(grades['beam'],grades['spelling'])
    write(RESULT,dict(inputs=bound,max_prior_drift=max_drift,results=results,selected=select(results),seconds=time.monotonic()-start))
    print('selected',select(results),sha(RESULT),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
