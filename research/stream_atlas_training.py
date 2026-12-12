"""Training-only handwriting episodes. No challenge inputs or class labels."""
from __future__ import annotations
import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_atlas import SIZE,STYLES,normalize
from research.stream_alphabets import background


PIN='be79f4e76fe88a825f078d8765ed662f2aa81be352479768d7ffc68c67e43da4'
UPDATES=8192
PER=12
TASKS=8
DRAW=522012
DEV=522013
SEED=622017
VIEWS=(1,4)


def load(split,pin=PIN):
    rows=[]
    count=[]
    alphabet=None
    for parent,key,images in background(pin,split):
        if alphabet!=parent:
            count.append(0)
            alphabet=parent
        count[-1]+=1
        for a in images:
            rows.append(normalize(a))
    assert (split,len(count),sum(count)) in (('fit',25,827),('dev',5,137))
    a=np.stack(rows)
    if not a.any(axis=(1,2)).all():
        raise ValueError('Blank normalized mark')
    return torch.from_numpy(a),tuple(count)


def hash_array(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def schedule(count,steps=UPDATES):
    """All choices made before loading weights, one schedule for both widths."""
    sizes=np.asarray(count)
    start=np.cumsum(sizes)-sizes
    if sizes.min()<PER or len(sizes)<TASKS:
        raise ValueError('Need enough independent alphabets and classes')
    rng=np.random.default_rng(DRAW)
    alphabets=rng.random((steps,len(sizes))).argsort(-1)[:,:TASKS]
    selected=np.empty((steps,TASKS,PER),dtype='i8')
    for t in range(0,steps,256):
        g=alphabets[t:t+256]
        r=rng.random((*g.shape,sizes.max()))
        r[np.arange(sizes.max())[None,None,:]>=sizes[g,None]]=2.
        selected[t:t+len(g)]=start[g,None]+r.argsort(-1)[...,:PER]
    offset=rng.integers(0,20,selected.shape)
    gap=rng.integers(1,20,selected.shape)
    indices=selected*20
    # Each step contains all the support images followed by all the queries.
    pair=np.stack([indices+offset,indices+(offset+gap)%20],axis=1)
    q=rng.integers(4,size=alphabets.shape)
    angles=np.broadcast_to(q[:,None,:,None],pair.shape).copy()
    return pair.reshape(steps,-1),angles.reshape(steps,-1)


def episodes(count):
    rng=np.random.default_rng(DEV)
    start=0
    for i,n in enumerate(count):
        m=min(20,n)
        for j in range(40):
            g=start+rng.choice(n,m,replace=False)
            x=rng.integers(0,20,m)
            y=(x+rng.integers(1,20,m))%20
            # Support order fixed, query order independent.
            p=rng.permutation(m)
            yield i,j,20*g+x,(20*g+y)[p],p
        start+=n


def frames(device):
    v=((torch.arange(SIZE,device=device)+.5)/SIZE-.5)*2.
    x=v[None,:].expand(SIZE,SIZE)
    y=x.T
    return torch.stack((x,y),dim=-1)[None]


def augment(pixels,groups,base,generator):
    if pixels.shape[1:]!=(SIZE,SIZE) or len(pixels)!=len(groups):
        raise ValueError('Malformed training image')
    a=pixels.float().unsqueeze(1)/255.
    sample=torch.rand((len(a),8,1,1),device=a.device,generator=generator)*2.-1.
    angle,sx,sy,skew,x,y,stroke,contrast=sample.unbind(1)
    angle=groups[:,None,None]*(math.pi*.5)+angle*.28
    s,c=angle.sin(),angle.cos()
    u,v=base.unbind(-1)
    u0=(u+x*.12)*(1.+sx*.13)
    v0=(v+y*.12)*(1.+sy*.13)
    u0=u0+skew*.15*v0
    grid=torch.stack((c*u0-s*v0,c*v0+s*u0),-1)
    warped=F.grid_sample(a,grid,mode='bilinear',align_corners=False)
    pad=stroke[:,None]
    outer=F.max_pool2d(warped,3,1,1)
    inner=-F.max_pool2d(-warped,3,1,1)
    varied=warped+pad.relu()*.59*(outer-warped)+(-pad).relu()*.49*(inner-warped)
    return (varied*(1.+.22*contrast[:,None])).clamp_(0,1).contiguous(memory_format=torch.channels_last)


def loss(h,*,per=PER):
    """Two directions and two distractor pools, sharing all computations."""
    if h.ndim!=2 or len(h)%(2*per):
        raise ValueError('Expected paired episodes')
    keys,queries=h.chunk(2)
    all_scores=queries.float()@keys.float().T
    n=len(keys)
    labels=torch.arange(n,device=h.device)
    true=torch.eye(n,device=h.device)
    scores=18*(all_scores-.065*true)
    group=labels//per
    within=scores.masked_fill(group[:,None]!=group[None,:],-1e4)
    def both(d):
        return .5*(F.cross_entropy(d,labels)+F.cross_entropy(d.T,labels))
    return .7*both(within)+.3*both(scores),within.argmax(1).eq(labels).float().mean()


def learning_rate(step):
    if not 1<=step<=UPDATES:
        raise ValueError('Invalid training step')
    if step<=256:
        return .002*step/256
    return .00002+.00198*.5*(1+math.cos(math.pi*(step-256)/(UPDATES-256)))


def validate(desc,events):
    # A full independent support set per episode, never global assignment.
    a=desc.cpu().numpy().astype('float64')
    per=[]
    maxima=[]
    wrong=[]
    accepted=[]
    for i,t,k,q,labels in events:
        scores=a[q]@a[k].T
        correct=np.argmax(scores,axis=1)==labels
        best=scores.max(axis=1)
        scores[np.arange(len(q)),labels]=-np.inf
        absent=scores.max(axis=1)
        per.append([i,t,len(q),int(correct.sum())])
        maxima.extend(best)
        wrong.extend(absent)
        accepted.extend(correct)
    result=calibrate(maxima,wrong,accepted)
    return dict(accuracy=float(np.mean([h/m for i,t,m,h in per])),
            hits=sum(v[3] for v in per),n=len(accepted),episodes=per,**result)


def calibrate(best,absent,correct):
    if not len(best) or not len(best)==len(absent)==len(correct):
        raise ValueError('Need matched controls')
    all_best=np.asarray(best,dtype=np.float64)
    hits=np.sort(all_best[np.array(correct,dtype=bool)])
    omit=np.sort(np.asarray(absent,dtype=np.float64))
    options=np.unique(np.r_[all_best,omit,1.0001])
    ok=len(hits)-np.searchsorted(hits,options,side='left')
    declines=np.searchsorted(omit,options,side='left')
    values=ok+declines
    at=np.where(values==values.max())[0][-1]
    return dict(threshold=float(options[at]),correct_and_accepted=int(ok[at]),
                 rejected_absent=int(declines[at]),balanced=float(values[at]/(2*len(best))))


def name(style,n):
    return f'{style}-{n}'


def choose(stats):
    order=[name(style,n) for style in STYLES for n in VIEWS]
    if set(stats)!=set(order):
        raise ValueError('Missing model or view count')
    peak=max(r['accuracy'] for r in stats.values())
    return next(k for k in order if stats[k]['accuracy']>=peak-.005)
