"""Test the secondary print head and probe robustness to modest image changes."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import hashlib
import io
import sys
import time

import cv2
import numpy as np
import orjson
from PIL import Image
import torch
from safetensors.torch import load_file

from radial.glyph_pixels import ink_field
from radial.stream_perception import Perception
from radial.glyph_script import Script,ScriptReader
from research.calibrate_stream_isolation import SPEC,TARGET,HIST,HISTORY
from research.fit_stream_script import PREV,PLAN,PUBLIC,MODEL,FIT,bindings
from research.stream_legend import ASSETS,sha,write,read
from research.evaluate_stream_sign import image_inputs,compress

DEV=PUBLIC/'dev.json'
STRESS=PUBLIC/'stress.json'
CARD=TARGET/'script.json'


def verify():
    report=read(FIT)
    assert bindings()==report['inputs'] and sha(MODEL)==report['state']
    prev=read(PREV)
    assert sha(SPEC)==prev['private'][1]
    assert all(sha(f)==h for f,h in prev['inputs'].items())
    return {str(f):sha(f) for f in (Path('research/check_stream_script.py'),PLAN,PREV,FIT,ASSETS/'vision.json',
                 HIST/'dev.json','radial/stream_vision.py','radial/stream_reader.py','radial/glyph_script.py')}


def records():
    path=TARGET/'dev-grades.jsonl.gz'
    trace=TARGET/'isolation-dev-actual.jsonl.gz'
    n=read(PREV)['typed']
    assert sha(trace)==read(PREV)['actual'] and sha(path)==read(HIST/'dev.json')['grades']
    with gzip.open(path) as targets,gzip.open(trace) as old:
        data=image_inputs('dev')
        for i in range(n):
            tag,key,im=next(data)
            target=orjson.loads(next(targets))
            reference=orjson.loads(next(old))
            assert key==target['source']==reference['image']
            assert reference['correct']==(reference['observed']==target['target'])
            yield i,tag,key,im,target['target'],reference
        assert old.read()==b''


def threshold(rows):
    curve=[]
    values=[z for z in rows if z['accepted']]
    for j in range(4097):
        t=j/4.
        a=[z for z in values if z['score']>=t]
        curve.append(dict(threshold=t,print_error=sum(x['modern'] for x in a),
                          historical=sum(not x['modern'] for x in a),
                          correct_history=sum(not x['modern'] and x['correct'] for x in a)))
        if not a:
            break
    assert not a
    return next(v for v in curve if v['print_error']<=2),curve


@torch.inference_mode()
def calibrate():
    if CARD.exists() or DEV.exists():
        raise FileExistsError(DEV)
    start=time.monotonic()
    pinned=verify()
    base=Perception.load(private=TARGET)
    head=Script()
    head.load_state_dict(load_file(str(MODEL)))
    alt=ScriptReader(base.reader.sign,head,0.).eval()
    fallback=Perception.load()
    results=[]
    for i,tag,key,im,truth,prior in records():
        row=dict(id=i,tag=tag,source=key,modern=tag not in HISTORY,correct=prior['correct'],accepted=prior['accepted'])
        # The new head has veto power only on cases the old sign path would accept.
        if prior['accepted']:
            guess,s=alt.observe(ink_field(im))
            if guess is None or guess.prediction!=prior['observed']:
                raise RuntimeError(f'pre-decision altered on {key}')
            row['score']=s
            if row['modern']:
                out=fallback(im)
                row['fallback']=out.text
                row['recovered']=out.text==truth
        elif i%17==0:
            assert alt.observe(ink_field(im))[0] is None
        results.append(row)
        if (i+1)%3000==0:
            print('observations',i+1,round(time.monotonic()-start,2),flush=True)
    selected,curve=threshold(results)
    p=selected['threshold']
    hist=sum(not v['modern'] and v['accepted'] and v['correct'] for v in results)
    gains=sum(v.get('recovered',False) and v['score']<p for v in results)
    losses=sum(v['modern'] and v['accepted'] and v['correct'] and v['score']<p and not v['recovered']
               for v in results)
    previous=sum(v['modern'] and v['correct'] for v in results)
    assert hist==10330 and previous==1526
    chosen=selected['correct_history']*100>=hist*99 and gains>losses
    logits=compress(TARGET/'script-development.jsonl.gz',results)
    metadata=dict(inputs=pinned,logits=logits,selected=selected,previous_correct_history=hist,
                  previous_correct_print=previous,correct_print=previous+gains-losses,gains=gains,losses=losses,
                  chosen=chosen,curve=curve,seconds=time.monotonic()-start)
    write(DEV,metadata)
    write(CARD,dict(enabled=chosen,files={'script.safetensors':sha(MODEL),'isolation.json':sha(SPEC)},
                    threshold=p,dev=sha(DEV)))
    print('decision',selected,chosen,gains,losses,sha(DEV),sha(CARD),flush=True)


def degrade(im,k):
    rng=np.random.default_rng(int(k[:16],16))
    arr=np.asarray(im.convert('L'))
    h,w=arr.shape
    side=int(rng.integers(48,147))
    a,b=round(w*side/max(h,w)),round(h*side/max(h,w))
    pic=cv2.resize(arr,(a,b),interpolation=cv2.INTER_AREA if max(h,w)>side else cv2.INTER_CUBIC)
    pad=side//5
    m=cv2.getRotationMatrix2D((a/2,b/2),float(rng.uniform(-8,8)),1)
    m[:,2]+=pad
    pic=cv2.warpAffine(pic,m,(a+2*pad,b+2*pad),borderValue=255)
    pic=cv2.GaussianBlur(pic,(5,5),sigmaX=float(rng.uniform(.3,1.1)))
    y,x=np.mgrid[-1:1:complex(0,pic.shape[0]),-1:1:complex(0,pic.shape[1])]
    angle=float(rng.uniform(0,2*np.pi))
    plane=np.sin(angle)*x+np.cos(angle)*y
    arr=np.clip(pic*.72+54+plane*rng.uniform(10,34)+rng.normal(0,2,pic.shape),0,255).round().astype('u1')
    ok,data=cv2.imencode('.jpg',arr,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(48,90))])
    assert ok
    return data.tobytes()


@torch.inference_mode()
def stress():
    if STRESS.exists():
        raise FileExistsError(STRESS)
    start=time.monotonic()
    inputs=verify()
    dev=read(DEV)
    assert read(CARD)['dev']==sha(DEV) and dev['inputs']==inputs
    inputs[str(DEV)]=sha(DEV)
    vision=Perception.load(private=TARGET)
    enhanced=ScriptReader.load(TARGET,vision.reader.sign)
    plain=Perception.load()
    result=[]
    tally=defaultdict(lambda:defaultdict(Counter))
    seen=set()
    for i,tag,key,im,truth,prior in records():
        if key in seen or (tag in HISTORY and i%7):
            continue
        seen.add(key)
        updated=degrade(im,key)
        row=dict(tag=tag,source=key,modified=hashlib.sha256(updated).hexdigest(),modes={})
        for kind,pic in [('clean',im),('augmented',updated)]:
            enhanced_result=enhanced(ink_field(pic if kind=='clean' else Image.open(io.BytesIO(pic))))
            if kind=='clean':
                text=prior['observed']
                old=prior['accepted']
            else:
                out=vision(pic)
                text=out.text
                old=getattr(out,'sign',None) is not None
            active=enhanced_result is not None
            if active:
                assert old and text==enhanced_result.prediction
            current=plain(pic).text if old and not active else text
            group=tag if tag in HISTORY else prior['case']
            record=dict(n=1,old_exact=int(text==truth),new_exact=int(current==truth),old_sign=int(old),
                        new_sign=int(active),old_sign_right=int(old and text==truth),
                        new_sign_right=int(active and current==truth),gain=int(text!=truth and current==truth),
                        loss=int(text==truth and current!=truth))
            tally[group][kind].update(record)
            row['modes'][kind]=dict(old=text,new=current,**record)
        result.append(row)
        if len(result)%1000==0:
            print('images',len(result),time.monotonic()-start,flush=True)
    data=compress(TARGET/'script-stress.jsonl.gz',result)
    write(STRESS,dict(inputs=inputs,card=sha(CARD),data=data,records=len(result),by_source=tally,seconds=time.monotonic()-start))
    print('complete',sha(STRESS),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {'dev':calibrate,'stress':stress}[sys.argv[1]]()
