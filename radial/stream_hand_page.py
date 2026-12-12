"""A small learned gap model for separated drawings.

The only observations at inference are the pixels of a page. Returned
rectangles cover all retained foreground, including disconnected strokes.
The network sees no Unicode, crop boxes, target width, names or examples.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps

from radial.stream_atlas import mark
from radial.stream_folio import Folio,Glyph,size_ok
from radial.stream_shelf import file_hash
from radial.stream_symbols import CAP


GAP_FORMAT='hand-boundaries/1'


def plane(photo):
    """Keep the original RGBA plane. Threshold only the optical input."""
    if not isinstance(photo,Image.Image) or not size_ok(*photo.size):
        raise ValueError('Expected a bounded page')
    page=ImageOps.exif_transpose(photo).convert('RGBA')
    gray=Image.new('L',page.size,255)
    gray.paste(page.convert('L'),mask=page.getchannel('A'))
    return page,mark(np.asarray(gray))>0


def runs(active):
    """Half-open intervals of true values."""
    z=np.diff(np.r_[False,active,False].astype(np.int8))
    return np.flatnonzero(z>0),np.flatnonzero(z<0)


def extent(mask):
    """Extent of the upper half of the occupied horizontal bands."""
    a,b=runs(mask.any(1))
    if not a.size:
        return 1.
    # In an alphabet with detached marks, short bands tend to be diacritics.
    return float(np.percentile(b-a,85))


@dataclass(frozen=True)
class Projection:
    starts:np.ndarray
    ends:np.ndarray
    distance:np.ndarray
    features:np.ndarray

    def groups(self,boundary):
        if len(boundary)!=max(0,len(self.starts)-1):
            raise ValueError('Unexpected boundary count')
        inc=np.flatnonzero(boundary)
        if not len(self.starts):
            return []
        return list(zip(self.starts[np.r_[0,inc+1]].tolist(),
                        self.ends[np.r_[inc,len(self.ends)-1]].tolist()))


def observations(pixels,scale,lines):
    """Treat either axis as the progression. Describe only visible gaps."""
    a,b=runs(pixels.any(0))
    gap=(a[1:]-b[:-1])/scale
    if len(gap)==0:
        return Projection(a,b,gap,np.empty((0,DIM),np.float32))
    if len(gap)>4*CAP:
        raise ValueError('Too many components')
    width=b-a
    h,w=pixels.shape
    count=pixels.sum(0)
    lo=pixels.argmax(0)
    hi=h-pixels[::-1].argmax(0)
    # Empty columns must not determine the neighboring ink extents.
    lo[count==0]=h
    hi[count==0]=0
    lower=np.minimum.reduceat(lo,a)
    upper=np.maximum.reduceat(hi,a)
    area=np.add.reduceat(count,a)
    raw=[np.full_like(gap,float(lines)),np.log1p(gap*8),gap,
         np.full_like(gap,h/scale),np.full_like(gap,np.median(gap))]
    def pair(x):
        raw.extend((x[:-1],x[1:],np.minimum(x[:-1],x[1:]),np.maximum(x[:-1],x[1:])))
    height=upper-lower
    for data in (width/scale,height/scale,
                 np.sqrt(area)/scale,(lower+upper)/(2*h),
                 area/(height*width),height/(height+width)):
        pair(data)
    prev=np.r_[2.,gap[:-1]]
    after=np.r_[gap[1:],2.]
    def joint(left,right):
        raw.extend((left,right,np.minimum(left,right),np.maximum(left,right)))
    joint(prev,after)
    joint((gap+.01)/(prev+.01),(gap+.01)/(after+.01))
    overlap=np.minimum(upper[:-1],upper[1:])-np.maximum(lower[:-1],lower[1:])
    raw.extend((overlap/scale,overlap/np.minimum(height[:-1],height[1:]),
                abs(np.diff(upper+lower))/(2*scale),
                (width[:-1]+width[1:])/scale+gap))
    # For each side, find the amount of ink near the gap relative to a line.
    cum=np.r_[0,count.cumsum()]
    for ratio in (.25,.65,1.15):
        delta=max(1,round(ratio*scale))
        left=cum[b[:-1]]-cum[np.maximum(b[:-1]-delta,0)]
        right=cum[np.minimum(a[1:]+delta,w)]-cum[a[1:]]
        joint(np.sqrt(left)/scale,np.sqrt(right)/scale)
    data=np.stack(raw,axis=1).clip(-4,4).astype(np.float32)
    if data.shape!=(len(gap),DIM) or not np.isfinite(data).all():
        raise ValueError('Invalid boundary features')
    return Projection(a,b,gap,data)


DIM=53
WIDTHS=(DIM,48,24,1)


@dataclass(frozen=True)
class Interval:
    box:tuple[int,int,int,int]
    line:int


class Splitter:
    def __init__(self,threshold,parameters=None):
        self.threshold=float(threshold)
        self.parameters=parameters
        if not math.isfinite(self.threshold):
            raise ValueError('Invalid decision threshold')
        if parameters is not None:
            expected=[(DIM,),(DIM,)]
            for i,j in zip(WIDTHS,WIDTHS[1:]):
                expected.extend(((i,j),(j,)))
            if ([k.shape for k in parameters]!=expected or
                    not all(np.isfinite(k).all() for k in parameters)):
                raise ValueError('Invalid gap model')
            if np.any(parameters[1]<=0):
                raise ValueError('Invalid feature scale')

    @classmethod
    def load(cls,path,*,expected):
        path=Path(path)
        if not expected or file_hash(path)!=expected or path.stat().st_size>65536:
            raise ValueError('Unknown page splitter')
        with np.load(path,allow_pickle=False) as z:
            if str(z['schema'])!=GAP_FORMAT:
                raise ValueError('Unrecognized page splitter')
            params=(tuple(z[f'p{i}'] for i in range(2*len(WIDTHS)))
                     if bool(z['learned']) else None)
            return cls(float(z['cut']),params)

    def evidence(self,g):
        if self.parameters is None:
            return g.distance
        mean,sd,*params=self.parameters
        x=(g.features-mean)/sd
        for k in range(0,len(params),2):
            x=x@params[k]+params[k+1]
            if k+2<len(params):
                x=x/(1+np.exp(np.clip(-x,-80,80)))
        return x[:,0]

    def partition(self,mask,scale,lines):
        g=observations(mask.T if lines else mask,scale,lines)
        return g.groups(self.evidence(g)>=self.threshold)

    def locate(self,mask):
        if mask.ndim!=2 or mask.dtype!=np.bool_ or not size_ok(*reversed(mask.shape)):
            raise ValueError('Expected a bounded binary mask')
        records=[]
        d=extent(mask)
        for line,(y,b) in enumerate(self.partition(mask,d,True)):
            row=mask[y:b]
            for x,r in self.partition(row,d,False):
                ids=np.flatnonzero(row[:,x:r].any(1))
                if len(records)>=CAP:
                    raise ValueError('Too many cells on the page')
                records.append(Interval((x,y+int(ids[0]),r,y+int(ids[-1])+1),line))
        return records

    def __call__(self,photo):
        page,mask=plane(photo)
        boxes=self.locate(mask)
        return Folio(tuple(Glyph.from_image(page.crop(p.box),box=p.box,line=p.line,
                         method='handwriting') for p in boxes))
