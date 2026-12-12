"""A paired camera-roll simulation on sealed real book and reprint inputs."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from radial.glyph_pixels import ink_field
from radial.glyph_prefix import JointCamera
from research.check_stream_spelling import TARGET,ASSET,FIT,FILE,RECEIPT
from research.stream_probe import sources,match,totals
from research.stream_series import compress
from research.stream_legend import ROOT,EVIDENCE,read,sha,write
from research.stream_whole_dev import assess


HERE=ROOT/'roll'
PUB=EVIDENCE/'roll'
PLAN=EVIDENCE/'roll-plan.md'


def load(camera=JointCamera):
    return camera.load(mode='spelling',private=TARGET,stencil=ASSET,expected=read(FIT)['model'],
                       prior=FILE,prior_sha=read(RECEIPT)['quantized'])


def tilt(array,theta,paper):
    h,w=array.shape
    matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),theta,1.)
    a,b=np.abs(matrix[0,:2])
    x,y=int(np.ceil(a*w+b*h)+8),int(np.ceil(a*h+b*w)+8)
    matrix[:,2]+=((x-w)/2,(y-h)/2)
    return cv2.warpAffine(array,matrix,(x,y),borderValue=paper,flags=cv2.INTER_CUBIC)


def challenge(key,pic):
    """Roll is in the coordinates of np.rot90. Expand the field before resampling."""
    gen=np.random.Generator(np.random.PCG64(int(key,16)))
    theta=float(gen.uniform(3.,12.)*gen.choice([-1,1]))
    turns=int(gen.integers(4))
    canvas=tilt(1.-ink_field(pic),theta,1.).clip(0.,1.)
    h,w=canvas.shape
    illumination=gen.uniform(-30,30,size=(2,2)).astype('f')
    paper=cv2.resize(illumination,(w,h))+214.
    scene=paper-(1.-canvas)*gen.uniform(120.,200.)+gen.normal(0,2.,(h,w)).astype('f')
    soft=cv2.GaussianBlur(scene,(3,3),float(gen.uniform(.28,.75)))
    page=np.ascontiguousarray(np.rot90(soft.clip(0,255).astype(np.uint8),turns))
    ok,buf=cv2.imencode('.jpg',page,[cv2.IMWRITE_JPEG_QUALITY,int(gen.integers(65,94))])
    assert ok
    return buf.tobytes(),theta,turns


def undo(data,theta,turns):
    from PIL import Image
    a=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return Image.fromarray(tilt(np.rot90(a,-turns),-theta,214))


def trial(net,image,meta,theta,turns,digest):
    t=time.monotonic()
    stream=net(image)
    dt=time.monotonic()-t
    return dict(**meta,text=stream.text,roll=theta,turns=turns,challenge=digest,
                elapsed=dt,frame=stream.payload())


def scores(rows):
    cats=defaultdict(list)
    for row in rows:
        cats[row['group']].append(row)
        cats['all'].append(row)
    by={}
    for name,group in cats.items():
        by[name]=dict(**totals([match(g['label'],g['text']) for g in group]),
                 orientation=sum(r['frame']['orientation']['turns']==r['turns'] for r in group),
                 lines=sum(len(r['frame']['rows']) for r in group),
                 median_seconds=float(np.median([r['elapsed'] for r in group])))
    return dict(groups=by,merged=assess(rows))


def run(net,mode,part):
    path=PUB/(part+'-'+mode+'.json')
    if path.exists():
        raise FileExistsError(path)
    t=time.monotonic()
    clean,altered,known=[],[],[]
    for i,(item,pic) in enumerate(sources(part)):
        jpg,theta,k=challenge(item['png'],pic)
        digest=sha256(jpg).hexdigest()
        clean.append(trial(net,pic,item,0.,0,item['png']))
        altered.append(trial(net,jpg,item,theta,k,digest))
        if not i%100:
            print(mode,part,'position',i,round(time.monotonic()-t,1),flush=True)
    hits=lambda v:np.asarray([match(g['label'],g['text'])['correct'] for g in v])
    losses=int((hits(clean)>hits(altered)).sum())
    gains=int((hits(clean)<hits(altered)).sum())
    if mode=='joint' and losses>=.1*len(clean):
        for row,(item,pic) in zip(altered,sources(part),strict=True):
            jpg,theta,k=challenge(item['png'],pic)
            assert sha256(jpg).hexdigest()==row['challenge']
            known.append(trial(net,undo(jpg,theta,k),item,0.,0,row['challenge']))
    HERE.mkdir(parents=True,exist_ok=True)
    branches={'clean':clean,'altered':altered}
    if known:
        branches['known']=known
    outcome=dict(losses=losses,gains=gains,
        data={b:compress(HERE/f'{part}-{mode}-{b}.jsonl.gz',v) for b,v in branches.items()},
        by={b:scores(v) for b,v in branches.items()},seconds=time.monotonic()-t,
        inputs={str(p):sha(p) for p in [Path(__file__),PLAN,FIT,FILE,RECEIPT,
                   EVIDENCE/'optical-panel.json','radial/glyph_prefix.py','radial/glyph_series.py']})
    write(path,outcome)
    print(losses,gains,{k:v['groups']['all'] for k,v in outcome['by'].items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('part',choices=['dev','test'])
    args=ap.parse_args()
    if args.part!='dev' and not (EVIDENCE/'optical-lock.json').exists():
        raise RuntimeError('Complete the optical selection first')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(load(),'joint',args.part)
