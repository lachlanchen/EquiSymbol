"""Protect ordinary image reads without replacing any character decision."""
from collections import Counter
import gzip
from pathlib import Path
import time

import cv2
import numpy as np
import orjson
from safetensors.torch import load_file
import torch

from radial.glyph_isolation import Isolation
from radial.glyph_pixels import ink_field
from research.fit_stream_isolation import PUBLIC,TARGET,HIST,TRAIN,FIT,MODEL,PLAN,pins
from research.evaluate_stream_sign import image_inputs,compress
from research.stream_legend import sha,write,read

DEV=PUBLIC/'dev.json'
SPEC=TARGET/'isolation.json'
SIGN=TARGET/'sign.json'
HISTORY=('evobc','obimd','hanziyuan')
ORDINARY=('line','typeset','original')
MODERN=('modern','multi')


def cutoff(rows):
    # At equality every tied row passes. Move one representable float beyond
    # the greatest score that would violate either group limit.
    ordinary=[v['score'] for v in rows if v['tag'] in ORDINARY and v['accept']]
    k=sum(v['tag'] in MODERN for v in rows)//100
    printed=sorted((v['score'] for v in rows if v['tag'] in MODERN and v['accept']),reverse=True)
    unsafe=ordinary+printed[k:k+1]
    return float(np.nextafter(np.float32(max(unsafe)),np.float32(np.inf))) if unsafe else -1.e10


def counts(rows,t):
    out=Counter()
    for x in rows:
        held=x['accept'] and x['score']>=t
        out['n']+=1
        out['pre']+=int(x['accept'])
        out['post']+=int(held)
        out['kept_correct']+=int(held and x.get('correct',False))
        out['correct']+=int(x['accept'] and x.get('correct',False))
    return dict(out)


def select(rows,t):
    by={g:counts([r for r in rows if r['tag']==g],t) for g in (*HISTORY,*MODERN,*ORDINARY)}
    hist=counts([r for r in rows if r['tag'] in HISTORY],t)
    ordinary=counts([r for r in rows if r['tag'] in ORDINARY],t)
    print_controls=counts([r for r in rows if r['tag'] in MODERN],t)
    ok=(hist['post']>0 and 10*hist['kept_correct']>=9*hist['correct']
         and 10*hist['kept_correct']>=7*hist['post'] and ordinary['post']==0
         and 100*print_controls['post']<=print_controls['n'])
    return dict(by_collection=by,historical=hist,ordinary=ordinary,printed=print_controls,pass_dev=ok)


def measure(part,gate):
    old=HIST/(part+'.json')
    report=read(old)
    raw=TARGET/(part+'-grades.jsonl.gz')
    assert sha(raw)==report['grades']
    meta=[]
    durations=[]
    with gzip.open(raw,'rb') as fp:
        for (tag,key,im),s in zip(image_inputs(part),fp,strict=True):
            v=orjson.loads(s)
            assert v['tag']==tag and v['source']==key
            row=dict(tag=tag,source=key,accept=v['accept'])
            if v['accept']:
                ink=ink_field(im)
                t=time.perf_counter()
                row['score']=gate.measure(ink)
                durations.append(time.perf_counter()-t)
                if tag in HISTORY:
                    row['correct']=v['correct']
                    row['known']=v['known']
            meta.append(row)
    latency=dict(count=len(durations),p50=float(np.median(durations)),
                 p95=float(np.quantile(durations,.95)),total=sum(durations))
    return meta,latency


def run():
    if DEV.exists() or SPEC.exists():
        raise FileExistsError('Already calibrated')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    begin=time.perf_counter()
    fit=read(FIT)
    assert sha(TRAIN)==fit['input'] and sha(MODEL)==fit['weights']
    assert pins()==read(TRAIN)['inputs']
    gate=Isolation(fit['dim'])
    gate.load_state_dict(load_file(str(MODEL)))
    gate.eval()
    names=[PLAN,TRAIN,FIT,'research/calibrate_stream_isolation.py','research/evaluate_stream_sign.py',
           'radial/glyph_sign.py','radial/glyph_pixels.py','radial/glyph_isolation.py',HIST/'dev.json']
    bindings={str(f):sha(f) for f in names}
    rows,speed=measure('dev',gate)
    path=TARGET/'route-dev.jsonl.gz'
    ledger=compress(path,rows)
    floor=cutoff(rows)
    decision=select(rows,floor)
    assert decision['historical']['correct']==10331
    gate_report=dict(bindings=bindings,scores=ledger,threshold=floor,**decision,latency=speed,seconds=time.perf_counter()-begin)
    write(DEV,gate_report)
    # An automatic-path manifest is separate from the declared sign-only calibration.
    sign_files={'sign.safetensors':read(HIST/'fit.json')['weights'],
                'alphabet.json':read(HIST/'inventory.json')['files']['alphabet.json']}
    assert all(sha(TARGET/f)==h for f,h in sign_files.items())
    sign=dict(files=sign_files,threshold=read(HIST/'dev.json')['threshold'],dev=sha(HIST/'dev.json'))
    if SIGN.exists():
        assert sign==read(SIGN)
    else:
        write(SIGN,sign)
    write(SPEC,dict(files={'sign.json':sha(SIGN),'isolation.safetensors':fit['weights']},
                    dim=fit['dim'],threshold=floor,enabled=decision['pass_dev'],dev=sha(DEV)))
    print('dev',floor,decision,speed,sha(DEV),sha(SPEC),flush=True)


if __name__=='__main__':
    run()
