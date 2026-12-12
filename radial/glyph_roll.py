"""Estimate small-angle camera roll before deciding which end of a strip is up."""
from dataclasses import replace
import math

import cv2
import numpy as np
import torch

from radial.glyph_orientation import identify,centered_patches,pool_views
from radial.glyph_prefix import JointCamera,JointReader
from radial.glyph_pixels import read_strips,whole_line
from radial.glyph_columns import vertical_regions
from radial.stream_vision import infer_regions,line_record


def projection(field):
    """Maximize concentration on parallel lines using linear voting in both bins."""
    h,w=field.shape
    if max(h,w)<86 or min(h,w)<10 or max(h,w)<1.65*min(h,w) or field.size>2400000:
        return None
    y,x=np.nonzero(field>.53)
    if len(x)<72:
        return None
    stride=max(1,len(x)//12000)
    a=(x[::stride]-.5*(w-1)).astype(np.float32)
    b=(y[::stride]-.5*(h-1)).astype(np.float32)
    if h>w:
        a,b=b,-a
    span=max(h,w)
    if np.ptp(a)<.46*span or np.ptp(a)<72:
        return None
    # One effective pixel for small text, decimate uniformly over the long side.
    width=max(1.,span/970.)
    a=a/width
    b=b/width
    shift=int(np.ceil(span/width))+2
    def score(angle):
        u=(b+a*math.tan(math.radians(angle)))+shift
        ix=u.astype(np.int32)
        d=u-ix
        v=np.bincount(ix,1.-d,minlength=2*shift)+np.bincount(ix+1,d,minlength=2*shift)
        v=v[:-2]+v[2:]+2*v[1:-1]
        return float(v@v)
    origin=score(0.)
    coarse=max(range(-14,15),key=score)
    if abs(coarse)<=1:
        return None
    fine=max((coarse+i*.1 for i in range(-7,8)),key=score)
    if abs(fine)<1.75 or score(fine)<origin*1.09:
        return None
    return float(fine)


def rotate(field,angle):
    """One resampling pass. The unpadded field keeps the same pixel centre."""
    h,w=field.shape
    matrix=cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),-angle,1.)
    straight=cv2.warpAffine(field,matrix,(w,h),flags=cv2.INTER_CUBIC)
    # Suppress the residual grey of bright paper around a narrow strip.
    straight-=.14
    straight/= .81
    return np.clip(straight,0.,1.,out=straight)


def crop(field):
    x,y,w,h=cv2.boundingRect((field>.38).astype(np.uint8))
    if h==0 or w==0:
        return field,0,0
    pad=max(4,round(min(h,w)*.14))
    a,b=max(x-pad,0),max(y-pad,0)
    return field[b:y+h+pad,a:x+w+pad],a,b


def move(row,x,y):
    a,b,c,d=row.box
    delta=y if row.direction=='vertical' else x
    return replace(row,box=(a+x,b+y,c+x,d+y),positions=tuple(
        (lo+delta,hi+delta,p) for lo,hi,p in row.positions))


def line_like(strip):
    """A single narrow band may cover several disjoint words."""
    h,w=strip.shape
    if w<2.35*h:
        return False
    counts=np.sum(strip>.38,1)
    active=np.flatnonzero(counts>=max(1,.01*w))
    return len(active)>3 and np.diff(active).max()<=max(3.,.12*h)


class RollingReader(JointReader):
    @torch.inference_mode()
    def optical(self,ink):
        angle=projection(ink)
        if angle is None or self.compass is None:
            return super().optical(ink)
        field=rotate(ink,angle)
        strip,_,_=crop(field)
        patches=centered_patches(strip)
        if len(patches)<2:
            return super().optical(ink)
        # For long strips the writing direction constrains the rotation,
        # without prescribing the script or overriding strong glyph evidence.
        logits=pool_views(self.compass,patches).copy()
        if max(strip.shape)>=2.3*min(strip.shape):
            odd=int(strip.shape[0]>strip.shape[1])
            logits[0,odd::2]+=2.5
            logits[1,1-odd::2]+=2.5
        orientation=identify(logits,threshold=0.)
        upright=np.rot90(field,-orientation.turns)
        strip,x,y=crop(upright)
        strip=np.ascontiguousarray(strip)
        regions=vertical_regions(strip) if orientation.vertical else []
        if not regions:
            regions=[whole_line(strip)] if line_like(strip) else infer_regions(self.layout,strip)
        rows=tuple(move(line_record(r,t),x,y) for r,t in
                   zip(regions,read_strips(self.line,self.alphabet,regions),strict=True) if t['text'])
        return rows,orientation,angle


class RollingCamera(JointCamera):
    reader_class=RollingReader
