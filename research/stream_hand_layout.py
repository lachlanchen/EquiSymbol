"""Compose label-free photographs. Only the scorer receives the rectangles."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from PIL import Image

from radial.stream_hand_page import Interval,extent,observations
from research.stream_alphabets import background
from research.stream_atlas_training import PIN


MODES=('spaced','compact')


def hull(arr):
    y,x=np.where(arr<128)
    if not len(x):
        raise ValueError('Empty drawing')
    return int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1


@dataclass(frozen=True)
class Layout:
    photo:Image.Image
    ink:tuple[Interval,...]

    def align(self,positions,lines=False):
        keys={p if lines else p.box:i for i,p in enumerate(self.ink)}
        return [keys.get(p if lines else p.box,-1) for p in positions]

    @property
    def raster(self):
        return hashlib.sha256(np.array(self.photo).tobytes()).hexdigest()


def layout(rng,images,mode):
    if mode not in MODES or not images:
        raise ValueError('Unknown layout or empty roster')
    def draw(a,b):
        return int(rng.integers(a,b+1))
    compact=mode=='compact'
    pads=[draw(6,70) for _ in range(4)]
    ink=[]
    photos=[]
    w,top,i,line=1,pads[1],0,0
    while i<len(images):
        j=min(len(images),i+draw(3,8))
        band=[]
        for arr in images[i:j]:
            x,y,r,b=hull(arr)
            band.append(arr[y:b,x:r] if compact else arr)
        left=pads[0]
        height=max(k.shape[0] for k in band)
        for k,arr in enumerate(band):
            if k:
                left+=draw(5,26) if compact else draw(0,34)
            h,m=arr.shape
            t=top+3+draw(-3,3)+(height-h)//2
            x,y,r,b=hull(arr)
            photos.append((arr,left,t))
            ink.append(Interval((left+x,t+y,left+r,t+b),line))
            left+=m
        w=max(w,left+pads[2])
        top+=height+6
        if j<len(images):
            top+=draw(9,36) if compact else draw(12,46)
        i=j
        line+=1
    raw=np.full((top+pads[3],w),255,np.uint8)
    for arr,x,y in photos:
        raw[y:y+arr.shape[0],x:x+arr.shape[1]]=arr
    assert np.count_nonzero(raw<128)==sum(np.count_nonzero(x<128) for x in images)
    return Layout(Image.fromarray(raw),tuple(ink))


def learn_examples(page):
    """All nonempty projection gaps. Lower-level examples use true line groups."""
    mask=np.asarray(page.photo)<128
    d=extent(mask)
    lines={}
    for item in page.ink:
        lines.setdefault(item.line,[]).append(item.box)
    rows=[(min(b[1] for b in line),max(b[3] for b in line)) for line in lines.values()]
    def event(mask,lines,starts):
        g=observations(mask.T if lines else mask,d,lines)
        if not np.isin(starts,g.starts).all():
            raise ArithmeticError('Base projections cannot cover all boundaries')
        return g.features,np.isin(g.starts[1:],starts)
    yield event(mask,True,[k[0] for k in rows])
    for (y,b),cells in zip(rows,lines.values()):
        yield event(mask[y:b],False,[k[0] for k in cells])


def pages(part,qty=1500):
    if part not in ('fit','dev'):
        raise ValueError('Use the background archive only')
    grouped={}
    for a,_,imgs in background(PIN,part):
        grouped.setdefault(a,[]).extend(imgs)
    all_images=[arr for images in grouped.values() for arr in images]
    if part=='fit':
        rng=np.random.default_rng(522015)
        for ep in range(qty):
            n=int(rng.integers(1,36))
            src=(all_images if rng.random()<.5 else
                 list(grouped.values())[int(rng.integers(len(grouped)))])
            mode=MODES[ep%2]
            drawn=[src[int(i)] for i in rng.integers(len(src),size=n)]
            yield mode,layout(rng,drawn,mode)
    else:
        rng=np.random.default_rng(522016)
        for mode in MODES:
            for _ in range(100):
                drawn=[all_images[int(i)] for i in rng.integers(len(all_images),size=20)]
                yield mode,layout(rng,drawn,mode)
