"""Generate paired random crops, preserving the real annotation boundaries.

The training source is the precommitted 31-tablet partition. No test data
accessor is needed in this module. Geometry uses image edges as coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import cv2
import numpy as np

from research.stream_tablets import training, ROOT, PUBLIC

PIN='d7f622a8bdd8d1e6ad6167d200aec53292adcb1f90292f4ff64a09050fa83282'
SEEDS=(713,1327)
CONDITIONS=('plain','aligned','shuffled')
BATCH=16
WIDTH=256
OBJECTS=96
UPDATES=4096
NEG_DIR=ROOT.parent/'heritage'
WORK=ROOT/'study'
STUDY=PUBLIC/'study'


@dataclass
class Board:
    name: str
    gray: np.ndarray
    annotated: np.ndarray
    rect: np.ndarray
    indices: np.ndarray
    labels: np.ndarray

    @classmethod
    def packing(cls,name,image,rows,base):
        boxes=np.array([r['box'] for r in rows['boxes']],dtype='f')
        a,b,c,d=boxes.T
        frame=np.stack(((a+c)*.5,(b+d)*.5,c-a,d-b),axis=1)
        data=np.asarray(image.convert('L'))
        mask=np.zeros_like(data)
        for l,t,r,u in rows['views'].values():
            mask[t:u,l:r]=255
        # A few individual boxes are assigned to no full view.
        for l,t,r,u in boxes.astype(int):
            mask[t:u,l:r]=255
        return cls(name,data,mask,frame,np.arange(base,base+len(frame),dtype=np.int32),
                   np.array([r['label'] for r in rows['boxes']],dtype=int))


def boards():
    out=[]
    n=0
    for name,image,rows in training('fit',PIN):
        packed=Board.packing(name,image,rows,n)
        out.append(packed)
        n+=len(packed.rect)
    if len(out)!=31 or n!=3080:
        raise ValueError('Training source changed')
    return out


def shift(labels,seed=752):
    """Randomize within classes and shift by a valid offset across classes."""
    rng=np.random.default_rng(seed)
    n=len(labels)
    if n<2:
        raise ValueError('A shuffle needs two objects')
    labels=np.asarray(labels)
    idx=rng.permutation(n)
    idx=idx[np.argsort(labels[idx],kind='stable')]
    top=int(np.unique(labels,return_counts=True)[1].max())
    amount=int(rng.integers(top,n-top+1)) if 2*top<=n else n//2
    assign=np.empty(n,dtype=np.int64)
    assign[idx]=np.roll(idx,amount)
    assert len(set(assign))==n and (assign!=np.arange(n)).all()
    if 2*top<=n:
        assert not (labels[assign]==labels).any()
    return assign


def marks():
    from research.stream_heritage import original,roster
    samples=[]
    with (NEG_DIR/'fit.bits').open('rb') as fp:
        for i,r in enumerate(roster('fit')):
            if i%89:
                continue
            samples.append(np.asarray(original(fp,r)))
            if len(samples)>=1536:
                break
    if len(samples)!=1536:
        raise ValueError('Missing historical negatives')
    return samples


def make_negative(images,rng,side=WIDTH):
    gray=np.full((side,side),rng.integers(183,256),dtype='u1')
    stride=int(rng.integers(20,99))
    if rng.random()<.6:
        for y in range(0,side-stride+1,stride):
            for x in range(0,side-stride+1,stride):
                im=images[rng.integers(len(images))]
                mark=cv2.resize(im,(stride,stride),interpolation=cv2.INTER_AREA)
                region=gray[y:y+stride,x:x+stride]
                np.minimum(region,mark,out=region)
    else:
        for y in range(stride,side,stride):
            text=bytes(rng.integers(41,123,size=32,dtype='u1')).decode('ascii')
            cv2.putText(gray,text,(0,y),cv2.FONT_HERSHEY_SIMPLEX,
                        stride/48.,int(rng.integers(0,132)),int(rng.integers(1,4)),cv2.LINE_AA)
    if rng.random()<.25:
        gray=255-gray
    return gray


def placement(center,move,sx,sy,angle):
    """Affine on edges and an OpenCV map on pixel centres."""
    c,s=math.cos(angle),math.sin(angle)
    rotation=np.array([[c*sx,-s*sy],[s*sx,c*sy]],dtype='f')
    dest=np.asarray(move,dtype='f')
    offset=dest-rotation@center
    warp=np.column_stack((rotation,offset+rotation@np.array([.5,.5])-.5))
    return rotation,offset,warp


def transformed(board,rot,offset):
    p=board.rect[:,:2]@rot.T+offset
    sizes=board.rect[:,2:]@np.abs(rot.T)
    # The full object may extend beyond the crop. Ignore outlying centres.
    away=np.min(np.minimum(p,WIDTH-p),axis=1)
    ok=np.flatnonzero((away>=1)&(sizes.min(axis=1)>=6)&(sizes.max(axis=1)<=300))
    if len(ok)>OBJECTS:
        ok=ok[np.argsort(-away[ok],kind='stable')[:OBJECTS]]
    arr=np.zeros((OBJECTS,5),'f')
    arr[:len(ok),:2]=p[ok]
    arr[:len(ok),2:4]=sizes[ok]
    arr[:len(ok),4]=board.indices[ok]
    return arr


class Sequence:
    """Each seed has one sampler. The auxiliary targets never affect sampling."""
    def __init__(self,tablets,negative,seed):
        self.items=tablets
        self.negative=negative
        self.seed=seed
        self.rng=np.random.default_rng(seed+7083)
        self.by_sign=np.repeat(np.arange(len(tablets)),[len(q.rect) for q in tablets])
        self.digest=hashlib.sha256()
        self.positives=0
        self.patches=0

    def crop(self):
        rng=self.rng
        j=rng.integers(len(self.items)) if rng.random()<.5 else rng.choice(self.by_sign)
        page=self.items[j]
        cx,cy,bw,bh=page.rect[rng.integers(len(page.rect))]
        target=math.exp(rng.uniform(math.log(21),math.log(73)))
        s=float(np.clip(target/bh,.26,1.96))
        aspect=math.exp(rng.uniform(-.16,.16))
        rot,off,warp=placement(np.array([cx,cy]),rng.uniform(24,WIDTH-24,2),
                                  s*aspect,s/aspect,rng.uniform(-.093,.093))
        im=cv2.warpAffine(page.gray,warp,(WIDTH,WIDTH),flags=cv2.INTER_LINEAR)
        ok=cv2.warpAffine(page.annotated,warp,(WIDTH,WIDTH),flags=cv2.INTER_NEAREST)
        return im,ok,transformed(page,rot,off)

    def __call__(self,batch=BATCH):
        rng=self.rng
        frames=np.empty((batch,WIDTH,WIDTH),dtype='u1')
        mask=np.ones((batch,WIDTH//4,WIDTH//4),dtype='u1')
        coords=np.zeros((batch,OBJECTS,5),'f')
        for i in range(batch):
            if i%16==15:
                img=self.negative[int(rng.integers(len(self.negative)))].copy()
            else:
                img,ok,coords[i]=self.crop()
                mask[i]=ok[2::4,2::4]>0
            # Photometric changes paired across all conditions.
            if rng.random()<.35:
                img=cv2.GaussianBlur(img,(5,5),float(rng.uniform(.4,1.35)))
            if rng.random()<.12:
                img=cv2.addWeighted(img,1.8,cv2.GaussianBlur(img,(7,7),1.4),-.8,0)
            a=float(rng.uniform(.65,1.38))
            luma=np.clip((np.arange(256)/255.)**rng.uniform(.68,1.5)*255.*a+
                         rng.uniform(-26,32),0,255).astype('u1')
            img=cv2.LUT(img,luma)
            if rng.random()<.35:
                arr=rng.normal(0,rng.uniform(.4,9.),size=img.shape).astype('i2')
                img=cv2.add(img,arr,dtype=cv2.CV_8U)
            frames[i]=img
        for x in (coords,mask,frames):
            self.digest.update(x.data)
        self.positives+=int((coords[:,:,2]>0).sum())
        self.patches+=batch
        return frames,mask,coords
