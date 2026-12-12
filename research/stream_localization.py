"""A full-frame test with one-to-one matches and a paired wrong-image control."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.optimize import linear_sum_assignment


OVERLAP=(.3,.5,.7)
CUTS=tuple(i/100 for i in range(5,61,2))
SEED=710223
DRAWS=10000


def record(name,image,spots):
    return dict(name=name,size=list(image.size),rects=[asdict(p) for p in spots])


def rescale(proposals,size):
    a=np.asarray([p['box'] for p in proposals['rects']],dtype=np.float64).reshape(-1,4)
    return a*(np.tile(np.divide(size,proposals['size']),2))


def retained(boxes,views):
    x,y,r,b=boxes.T
    mask=np.zeros(len(boxes),bool)
    for a,d,e,f in views.values():
        mask |= (2*a<=x+r) & (2*e>=x+r) & (2*d<=y+b) & (2*f>=y+b)
    return mask


def overlap(x,y):
    x=np.asarray(x,dtype=np.float64).reshape(-1,4)
    y=np.asarray(y,dtype=np.float64).reshape(-1,4)
    if any(not np.isfinite(u).all() or (u[:,2:]<=u[:,:2]).any() for u in (x,y)):
        raise ValueError('Malformed rectangles')
    lo=np.maximum(x[:,None,:2],y[None,:,:2])
    hi=np.minimum(x[:,None,2:],y[None,:,2:])
    common=np.prod(np.maximum(hi-lo,0.),axis=2)
    union=(np.prod(x[:,2:]-x[:,:2],axis=1)[:,None]+np.prod(y[:,2:]-y[:,:2],axis=1)[None,:]-common)
    return common/union


def pairing(iou,at=.5):
    """Reward for a match exceeds the most that all overlaps together could add."""
    if not (0<at<=1 and np.isfinite(iou).all() and iou.min(initial=0)>=0 and iou.max(initial=1)<=1+1e-9):
        raise ValueError('Unexpected IoU')
    # Skip isolated vertices to keep dense assignment small.
    live=iou>=at
    rows,cols=np.flatnonzero(live.any(1)),np.flatnonzero(live.any(0))
    sub=iou[rows][:,cols]
    first=min(len(rows),len(cols))+1
    x,y=linear_sum_assignment(np.where(sub>=at,first+sub,0.),maximize=True)
    keep=sub[x,y]>=at
    return rows[x[keep]],cols[y[keep]]


def ratios(n,inside,matches):
    return dict(recall=matches/n if n else 0.,precision=matches/inside if inside else 0.,
                f1=2*matches/(n+inside) if n+inside else 0.)


class Measure:
    """Reference views are introduced here, after inference on original composites."""
    def __init__(self,reference,data,other=None):
        if data['name']!=reference[0]:
            raise ValueError('Unmatched source')
        boxes=[k['box'] for k in reference[1]['boxes']]
        proposal=data if other is None else other
        preds=rescale(proposal,data['size'])
        self.name=data['name']
        self.n=len(boxes)
        self.scores=np.array([z['score'] for z in proposal['rects']])
        self.mask=retained(preds,reference[1]['views'])
        self.iou=overlap(boxes,preds[self.mask])
        self.donor=proposal['name']

    def __call__(self,cut,at=.5):
        on=self.scores>=cut
        matrix=self.iou[:,on[self.mask]]
        x,y=pairing(matrix,at)
        k,m=len(x),matrix.shape[1]
        return dict(source=self.name,donor=self.donor,n=self.n,inside=m,
                    outside=int(on.sum())-m,matches=k,**ratios(self.n,m,k),
                    sum_iou=float(matrix[x,y].sum()))


def pooled(rows):
    totals={k:sum(r[k] for r in rows) for k in ('n','inside','outside','matches')}
    return dict(**totals,**ratios(totals['n'],totals['inside'],totals['matches']),
                macro=float(np.mean([r['f1'] for r in rows])),
                spread=[float(x) for x in np.quantile([r['f1'] for r in rows],[0,.25,.5,.75,1])])


def select(reference,raw):
    if len(reference)!=len(raw) or len(raw)==0 or len(set(d['name'] for d in raw))!=len(raw):
        raise ValueError('Incomplete selection')
    stats=[Measure(r,p) for r,p in zip(reference,raw)]
    candidates=[dict(cut=t,**pooled([m(t) for m in stats])) for t in CUTS]
    best=max(candidates,key=lambda g:(g['f1'],g['precision'],g['cut']))
    return dict(selected=best,candidates=candidates,rows=[m(best['cut']) for m in stats])


def evaluate(reference,raw,threshold):
    if [k for k,v in reference]!=sorted(set(z['name'] for z in raw)) or len(reference)!=len(raw):
        raise ValueError('Incomplete assessment')
    m=[Measure(r,p) for r,p in zip(reference,raw)]
    wrong=[Measure(r,p,d) for r,p,d in zip(reference,raw,raw[1:]+raw[:1])]
    result={}
    for how in OVERLAP:
        keep=[z(threshold,how) for z in m]
        control=[z(threshold,how) for z in wrong]
        result[str(how)]=dict(rows=keep,control=control,pooled=pooled(keep),exchanged=pooled(control))
    return result


def samples(rows,indices):
    numerator=np.asarray([2*r['matches'] for r in rows],dtype=float)
    denominator=np.asarray([r['n']+r['inside'] for r in rows],dtype=float)
    return numerator[indices].sum(-1)/np.maximum(1.,denominator[indices].sum(-1))


def paired(first,second):
    """Paired, common draws across methods, including identical random seeds."""
    if not first or len(first)!=len(second) or not first[0]:
        raise ValueError('Empty or unequal comparisons')
    ref=[(r['source'],r['n']) for r in first[0]]
    if any([(r['source'],r['n']) for r in rows]!=ref for rows in first+second):
        raise ValueError('Unaligned evaluation draws')
    draws=np.random.default_rng(SEED).integers(0,len(ref),(DRAWS,len(ref)))
    point=[]
    dist=[]
    for x,y in zip(first,second):
        point.append(pooled(x)['f1']-pooled(y)['f1'])
        dist.append(samples(x,draws)-samples(y,draws))
    return dict(seeds=point,mean=float(np.mean(point)),
                ci=np.quantile(np.mean(dist,axis=0),[.025,.975]).tolist())
