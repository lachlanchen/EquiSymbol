"""Replay the CPU path end to end from source images, with no suggested readings."""
from collections import Counter
import gzip
from pathlib import Path
import time

import cv2
import numpy as np
import orjson
import torch

from radial.stream_perception import Perception
from radial.stream_symbols import packet
from research.calibrate_stream_isolation import PUBLIC,TARGET,HIST,DEV,SIGN,SPEC,FIT
from research.evaluate_stream_sign import image_inputs,compress
from research.stream_legend import read,write,sha,EVIDENCE,ASSETS
from research.stream_probe import match,totals


def run():
    target=PUBLIC/'full-dev.json'
    if target.exists():
        raise FileExistsError(target)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files=['radial/stream_perception.py','radial/glyph_isolation.py','radial/glyph_sheet.py',
           'radial/stream_input.py','radial/stream_symbols.py','research/check_stream_route.py',
           'research/evaluate_stream_sign.py',ASSETS/'vision.json',DEV,FIT,EVIDENCE/'sheet-scale/decision.json']
    bindings={str(f):sha(f) for f in files}
    spec=read(DEV)
    assert spec['pass_dev'] and read(SPEC)['dev']==sha(DEV)
    assert all(sha(f)==v for f,v in spec['bindings'].items())
    assert read(EVIDENCE/'sheet-scale/decision.json')['selected']
    hist=read(HIST/'dev.json')
    grades=TARGET/'dev-grades.jsonl.gz'
    decision=TARGET/'route-dev.jsonl.gz'
    assert sha(grades)==hist['grades'] and sha(decision)==spec['scores']
    with gzip.open(grades) as f:
        raw=list(map(orjson.loads,f))
    with gzip.open(decision) as f:
        scores=list(map(orjson.loads,f))
    start=time.monotonic()
    model=Perception.load(private=TARGET)
    restore=time.monotonic()-start
    assert model.reader.sign is not None
    data=[]
    summary={}
    state={}
    all_typed=0
    balanced=0
    with torch.inference_mode():
        for i,((tag,k,image),v,z) in enumerate(zip(image_inputs('dev'),raw,scores,strict=True)):
            assert k==v['source']==z['source']
            if tag in ('line','original','typeset'):
                continue
            started=time.perf_counter()
            answer=model(image)
            elapsed=time.perf_counter()-started
            assert model(answer.text).ids==model({'ids':answer.ids}).ids==answer.ids
            assert model(answer).text==answer.text
            all_typed+=1
            if i%19==0:
                assert model(packet(answer)).text==answer.text
                balanced+=1
            used=getattr(answer,'sign',None) is not None
            goal=z['accept'] and z['score']>=spec['threshold']
            same=bool(used==goal and (not used or answer.text==v['labels'][0]))
            if tag in ('modern','multi'):
                label=v['target']
                key=tag+('_ascii' if label.isascii() else '_han')
            else:
                label=v['target']
                key=tag
            data.append(dict(image=k,case=key,observed=answer.text,accepted=used,decision=goal,
                             correct=answer.text==label,match=same,seconds=elapsed))
            ctr=state.setdefault(key,Counter())
            ctr['n']+=1
            ctr['exact']+=int(answer.text==label)
            ctr['accepted']+=int(used)
            ctr['accepted_exact']+=int(used and answer.text==label)
            ctr['different']+=int(not same)
            ctr['blank']+=int(not answer.text)
            if tag in ('modern','multi'):
                summary.setdefault(key,[]).append(match(label,answer.text))
            if (i+1)%2000==0:
                print('cases',i+1,time.monotonic()-start,flush=True)
            if len(data)==hist['history']['n']+sum(hist['negatives'][m]['total'] for m in ('multi','modern')):
                break
    assert all_typed==15305
    dest=TARGET/'isolation-dev-actual.jsonl.gz'
    key=compress(dest,data)
    elapsed=np.array([x['seconds'] for x in data])
    write(target,dict(inputs=bindings,private=[sha(SIGN),sha(SPEC)],served=sum(p.numel() for p in model.parameters()),
               actual=key,read=state,letter={k:totals(v) for k,v in summary.items()},
               typed=all_typed,balanced=balanced,restore=restore,p50=float(np.median(elapsed)),
               p95=float(np.quantile(elapsed,.95)),elapsed=float(sum(elapsed))))
    print('closed',sha(target),state,flush=True)


if __name__=='__main__':
    run()
