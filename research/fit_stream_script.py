"""Fit a small print test on four scales of frozen historical features."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import string
import time

import cv2
import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from radial.stream_perception import Perception
from radial.glyph_script import D,Script,features,H,center
from research.calibrate_stream_isolation import SPEC,TARGET,HIST,DEV
from research.stream_legend import BANK,EVIDENCE,CJK,LATIN,read,write,sha


PUBLIC=EVIDENCE/'script'
PREV=DEV.parent/'full-dev.json'
FIT=PUBLIC/'fit.json'
MODEL=TARGET/'script.safetensors'
PLAN=EVIDENCE/'print-plan.md'
SEED=172239


def bindings():
    return {str(f):sha(f) for f in (PLAN,HIST/'inventory.json',PREV,HIST/'fit.json',
            'research/fit_stream_script.py','radial/glyph_script.py','radial/glyph_sign.py',
            'radial/stream_perception.py',EVIDENCE/'legend.json')}


def vary(image,rng):
    if rng.random()<.25:
        return image
    width=int(rng.integers(32,89))
    ink=cv2.resize(image,(width,width),interpolation=cv2.INTER_AREA if width<=H else cv2.INTER_CUBIC)
    angle=float(np.clip(rng.normal(0.,3.),-12,12))
    m=cv2.getRotationMatrix2D((width/2.,width/2.),angle,float(rng.uniform(.85,1.01)))
    m[0,0]*=rng.uniform(.86,1.06)
    m[0,-1]+=width*(1-m[0,0])*.35
    ink=cv2.warpAffine(ink,m,(width,width),flags=cv2.INTER_LINEAR)
    if rng.random()<.6:
        ink=cv2.GaussianBlur(ink,(5,5),float(rng.uniform(.4,1.2)))
    if rng.random()<.35:
        _,encoded=cv2.imencode('.jpg',ink,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(35,90))])
        ink=cv2.imdecode(encoded,cv2.IMREAD_GRAYSCALE)
    tile=center(ink.astype('f')/255.)
    return tile[0] if tile is not None else image


def sample(rng):
    """Each shape comes from the training table. Preserve actual advances within groups."""
    inv=read(HIST/'inventory.json')
    assert inv['files']['fit.u8']==sha(TARGET/'fit.u8')
    bank=np.memmap(TARGET/'fit.u8',np.uint8,'r').reshape(-1,H,H)
    assert len(bank)==inv['counts']['fit']['images']
    for j,i in enumerate(rng.permutation(len(bank))[:65536]):
        yield 'old',bank[i] if j%3==0 else vary(bank[i],rng),1
    meta=read(EVIDENCE/'legend.json')
    assert all(sha(BANK/f)==h for f,h in meta['files'].items())
    fontmap=np.load(BANK/'index.npy')
    atlas=np.memmap(BANK/'atlas.bin',np.uint8,'r').reshape(-1,H,H)
    alphabet=read(BANK/'alphabet.json')['alphabet']
    latin=np.array([alphabet.index(c) for c in string.ascii_letters+string.digits])
    han=np.array([j for j,c in enumerate(alphabet) if '\u4e00'<=c<='\u9fff'])
    assert meta['codepoints']==len(alphabet)
    m=len(CJK)
    for i in range(49152):
        if i<36864:
            face=int(rng.integers(m,m+len(LATIN)))
            idx=latin
            n=1 if i>=32768 else int(rng.choice([2,3,4],p=[.55,.35,.10]))
            tag='latin'
        else:
            face=int(rng.integers(m))
            idx=han
            n=1 if i>=45056 else int(rng.choice([2,3]))
            tag='han'
        seq=rng.choice(idx,n)
        pad=int(rng.integers(-2,6))
        strip=np.zeros((H,H*(2*n)),np.uint8)
        k=0
        for j in seq:
            tile,advance=fontmap[:,face,j]
            part=strip[:,k:k+H]
            np.maximum(part,atlas[tile],out=part)
            k+=int(advance)+pad
        shape=center(strip.astype('f')/255.)
        if shape is None:
            raise ValueError('Empty print')
        yield tag+'-'+str(n),vary(shape[0],rng),0


def extract(net):
    digest=hashlib.sha256()
    rng=np.random.default_rng(SEED)
    counts=Counter()
    labels=[]
    samples=[]
    all_states=[]
    for kind,tile,y in sample(rng):
        digest.update(tile.tobytes())
        counts[kind]+=1
        labels.append(y)
        samples.append(tile)
        if len(samples)==128:
            with torch.no_grad():
                _,state=features(net,np.stack(samples))
            all_states.append(state)
            samples.clear()
        if len(labels)%8192==0:
            print('processed',len(labels),flush=True)
    assert not samples and len(labels)==114688
    return torch.cat(all_states),torch.tensor(labels,dtype=torch.float32),digest.hexdigest(),counts


def main():
    if FIT.exists() or MODEL.exists():
        raise FileExistsError(FIT)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    t=time.perf_counter()
    inputs=bindings()
    prev=read(PREV)
    assert all(sha(f)==h for f,h in prev['inputs'].items())
    assert sha(SPEC)==prev['private'][1]
    vision=Perception.load(private=TARGET)
    X,y,digest,counts=extract(vision.reader.sign.detector.encoder)
    extract_seconds=time.perf_counter()-t
    assert X.shape==(len(y),D) and torch.isfinite(X).all()
    print('features',counts,extract_seconds,flush=True)
    head=Script()
    head.shift.copy_(X.mean(0))
    head.scale.copy_(X.std(0).clamp(min=.02).reciprocal())
    size=sum(p.numel() for p in head.parameters())
    assert size<=32000
    opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.02)
    curve=[]
    for epoch in range(20):
        opt.param_groups[0]['lr']=.00025+.00175*(1+math.cos(epoch*math.pi/19))*.5
        loss_total,bad=0.,0
        for s in torch.randperm(len(y)).split(512):
            out=head(X[s])
            loss=F.binary_cross_entropy_with_logits(out,y[s])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_total+=float(loss.detach())*len(s)
            bad+=int(((out.detach()>=0)!=y[s].bool()).sum())
        assert math.isfinite(loss_total)
        curve.append(dict(epoch=epoch+1,mean_loss=loss_total/len(y),errors=bad))
    save_file(head.state_dict(),str(MODEL))
    assert inputs==bindings()
    write(FIT,dict(inputs=inputs,state=sha(MODEL),bytes=MODEL.stat().st_size,parameters=size,
                  pixels=digest,examples=counts,seed=SEED,curve=curve,extract_seconds=extract_seconds,
                  seconds=time.perf_counter()-t))
    print('complete',curve[-1],sha(FIT))


if __name__=='__main__':
    main()
