"""Propose a run of separated historical drawings and retain individual locations."""
from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np
import torch

from radial.glyph_orientation import Orientation
from radial.glyph_script import ScriptReader, features, decisions
from radial.glyph_sign import PRINT, Reading, CATEGORIES, center
from radial.glyph_small import SmallCamera, SmallReader
from radial.stream_vision import Row, Stream


@dataclass(frozen=True)
class Sequence(Stream):
    signs: tuple = ()

    def payload(self):
        return dict(**super().payload(), signs=[asdict(v) for v in self.signs])


def positions(ink):
    """Propose counts by pitch, then seek visible gaps near each internal division.

    Return a small number of competing partitions. No glyph count is supplied.
    Whitespace within a compound character need not be a true division.
    """
    height,width=ink.shape
    upright=height>width
    short,long=sorted(ink.shape)
    if not (16<=short<=640 and 1.44*short<=long<=min(15.*short,5200)):
        return
    mask=(ink>.38)
    a=mask.any(axis=1 if upright else 0)
    if not a.any():
        return
    span=np.flatnonzero(a)
    if span[-1]-span[0]<short*1.02:
        return
    changes=np.flatnonzero(np.diff(a.astype(np.int8)))+1
    starts=changes[~a[changes]]
    ends=changes[a[changes]]
    starts=starts[starts<span[-1]]
    ends=ends[ends>span[0]]
    wide=ends-starts>=max(2,short*.044)
    if not np.any(wide):
        return
    centers=(ends[wide]+starts[wide])/2
    widths=(ends[wide]-starts[wide])/short
    count=len(widths)
    for n in range(2,min(12,count+1)+1):
        size=long/n
        ratio=size/short
        if not .61<=ratio<=1.50:
            continue
        cuts=[0]
        q=0.
        for boundary in range(1,n):
            diff=(centers/size-boundary)
            quality=widths.clip(0,.65)-1.8*diff**2
            index=int(quality.argmax())
            cut=int(centers[index])
            if abs(diff[index])>.44 or cut-cuts[-1]<.36*size:
                break
            cuts.append(cut)
            q+=quality[index]
        if len(cuts)==n and long-cuts[-1]>=size*.36:
            cuts.append(long)
            yield upright,cuts,q/(n-1)-1.25*abs(math.log(ratio))


def crops(field):
    """Extract evidence once per proposed span."""
    rects={}
    paths=[]
    for vertical,cuts,q in positions(field):
        ids=[]
        widths=[]
        for s,t in zip(cuts,cuts[1:]):
            strip=field[s:t,:] if vertical else field[:,s:t]
            checked=center(strip)
            if checked is None:
                break
            tile,(a,b,c,d)=checked
            x,y=(0,s) if vertical else (s,0)
            box=(a+x,b+y,c+x,d+y)
            # A locator cannot use the underlying label or assumption of equal box size.
            if min(c-a,d-b)<2 or max(c-a,d-b)<.22*min(field.shape):
                break
            widths.append(max(c-a,d-b)/min(field.shape))
            if box not in rects:
                rects[box]=(tile,len(rects))
            ids.append(rects[box][1])
        if len(ids)==len(cuts)-1:
            paths.append((vertical,ids,q-1.5*np.std(widths)))
    return rects,paths


@torch.inference_mode()
def series(detector,field):
    """Optical evidence must support *several* separate sign images."""
    if not isinstance(detector,ScriptReader):
        return None
    if detector.training:
        raise RuntimeError('Historical recognition requires frozen evaluation statistics')
    rects,paths=crops(field)
    if not paths:
        return None
    checked=detector.checked
    net=checked.detector
    boxes=list(rects)
    zs,summary=features(net.encoder,np.stack([v[0] for v in rects.values()]))
    script=detector.head(summary).cpu().numpy()
    score,index,prob,kinds=decisions(net.encoder,zs)
    confidence=score.cpu().numpy()
    history=kinds[:,:PRINT].sum(1).cpu().numpy()
    votes={}
    best=None
    for vertical,ids,layout in paths:
        n=len(ids)
        if history[ids].min()<.5 or history[ids].mean()<.90:
            continue
        if (script[ids]>=detector.threshold).sum()<max(2,math.ceil(.7*n)):
            continue
        if (confidence[ids]>=net.threshold).sum()<max(2,math.ceil(.67*n)):
            continue
        for i in ids:
            if i not in votes:
                x,y,z,t=boxes[i]
                votes[i]=checked.gate.measure(field[y:t,x:z])>=checked.cut
        if sum(votes[i] for i in ids)<max(2,math.ceil(.8*n)):
            continue
        quality=layout+.4*np.log(confidence[ids].clip(1e-7,1.)).mean()
        if best is None or quality>best[0]:
            best=(quality,vertical,ids)
    if best is None:
        return None
    _,vertical,ids=best
    readings=[]
    for i in ids:
        names=tuple(net.letters[k] for k in index[i].tolist())
        readings.append(Reading(names[0],CATEGORIES[int(kinds[i,:PRINT].argmax())],
            float(confidence[i]),names,tuple(prob[i].tolist()),tuple(kinds[i].tolist()),boxes[i]))
    return tuple(readings),vertical


def observed(codec,readings,vertical):
    """Keep the top-five evidence and location of each constituent drawing."""
    text=''.join(r.prediction for r in readings)
    stream=codec.project(text)
    axis=int(vertical)
    loc=tuple((r.box[axis],r.box[axis+2],r.score) for r in readings)
    x,y,z,t=zip(*(r.box for r in readings))
    center=sum(r.score for r in readings)/len(readings)
    score=sum(sum(r.category_scores[:PRINT]) for r in readings)/len(readings)
    row=Row(text,(min(x),min(y),max(z),max(t)),center,loc,score,
            'vertical' if vertical else 'horizontal')
    return Sequence(text,stream.ids,stream.spans,(row,),'image',codec.sha,Orientation(vertical=vertical),
                    signs=readings)


class SeriesReader(SmallReader):
    @torch.inference_mode()
    def from_field(self,pixels):
        if self.training:
            raise RuntimeError('Set eval mode first')
        run=series(self.sign,pixels)
        if run is not None:
            return observed(self.codec,*run)
        return super().from_field(pixels)


class SeriesCamera(SmallCamera):
    reader_class=SeriesReader
