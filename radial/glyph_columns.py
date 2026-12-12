"""Preserve upright glyphs while rearranging regularly spaced vertical columns."""
import math
import cv2
import numpy as np
from radial.glyph_pixels import Region


def straighten(ink,vertical=False):
    """Find the slope that makes the ink most concentrated on parallel baselines."""
    h,w=ink.shape
    along=h if vertical else w
    if along<144:
        return ink,0.
    # Work with a downsampled set of physical centers, then sample the input once.
    stride=max(1,round(math.sqrt(h*w/700000)))
    yy,xx=np.nonzero(ink[::stride,::stride]>.34)
    if len(xx)<100:
        return ink,0.
    step=max(1,len(xx)//32000)
    u=xx[::step].astype(np.float32)*stride-w*.5
    v=yy[::step].astype(np.float32)*stride-h*.5
    if vertical:
        u,v=v,-u
    delta=max(1,along/800.)
    off=int(max(h,w)/delta)
    def score(angle):
        r=math.tan(math.radians(angle))
        indices=(v+u*r)/delta+off
        floor=np.floor(indices).astype(int)
        a=indices-floor
        hist=np.bincount(floor,weights=1-a,minlength=off*2+2)+np.bincount(floor+1,weights=a,minlength=off*2+2)
        m=hist[1:-1]*2+hist[:-2]+hist[2:]
        return float(m@m)
    base=score(0.)
    coarse=max(range(-60,61,5),key=lambda i:score(i/10))/10
    best=max((coarse+.05*i for i in range(-5,6)),key=score)
    if abs(best)<.30 or score(best)<base*(1.055 if vertical else 1.11):
        return ink,0.
    transform=cv2.getRotationMatrix2D((w*.5,h*.5),-best,1.)
    return cv2.warpAffine(ink,transform,(w,h)),best


def runs(binary):
    a=np.flatnonzero(np.diff(np.r_[0,binary.astype(np.int8),0]))
    return [tuple(map(int,pair)) for pair in a.reshape(-1,2)]


def pitch_for(profiles,width):
    """Find a common pitch from the power spectrum, allowing column-specific phase."""
    h=len(profiles[0])
    n=2**math.ceil(math.log2(max(64,6*h)))
    k=np.arange(max(1,math.floor(n/(1.77*width))),math.ceil(n/(.94*width))+1)
    if not len(k):
        return float(width*1.21)
    coeff=np.array([np.abs(np.fft.rfft(v,n)[k]) for v in profiles])
    score=coeff.sum(0)
    return float(n/k[score.argmax()])


def vertical_regions(ink):
    """One output strip per column, ordered from right to left.

    Punctuation and short marks occupy their original cells. Column context
    sets the scale, so a single horizontal stroke need not fill its cell.
    """
    h,w=ink.shape
    hard=ink>.30
    active=hard.sum(0)
    valid=active>max(1,active.max()*.025)
    groups=runs(valid)
    if not groups:
        return []
    # Bridge small gaps inside a character but preserve the gutter.
    lim=max(1,np.percentile([r-l for l,r in groups],80)*.20)
    spans=[]
    for l,r in groups:
        if spans and l-spans[-1][1]<=lim:
            spans[-1]=(spans[-1][0],r)
        else:
            spans.append((l,r))
    width=float(np.median([r-l for l,r in spans]))
    spans=[(l,r) for l,r in spans if r-l>=max(4,.5*width)]
    if not spans or len(spans)>140:
        return []
    width=float(np.median([r-l for l,r in spans]))
    if width>h*.42 or width<5:
        return []
    profiles=[np.minimum(hard[:,l:r].sum(1),max(1,.25*width)) for l,r in spans]
    pitch=pitch_for(profiles,width)
    if pitch<5 or h/pitch>238:
        return []
    result=[]
    for (l,r),v in reversed(list(zip(spans,profiles))):
        if r-l>width*1.65:
            continue
        y=np.arange(len(v))+.5
        z=np.sum(v*np.exp(2j*math.pi*y/pitch))
        # Phase gives the densest part of a cell. Cut opposite that phase.
        center=np.angle(z)*pitch/(2*math.pi)
        mids=center+np.arange(-1,math.ceil(h/pitch)+2)*pitch
        windows=[]
        cs=[]
        bw=max(5,round(max(r-l+2,min(width*1.15,pitch*.9))))
        bh=max(6,round(pitch))
        for mid in mids:
            mask=v[max(0,round(mid-.5*pitch)):max(0,round(mid+.5*pitch))]
            if mask.sum()<max(2,.005*width**2):
                continue
            cs.append(mid)
            t=cv2.getRotationMatrix2D((0,0),0,1)
            t[:,2]=[(l+r-bw)/2,mid-bh*.5]
            window=cv2.warpAffine(ink,t,(bw,bh),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            windows.append(window)
        if not windows:
            continue
        strip=np.concatenate(windows,axis=1)
        strip=cv2.copyMakeBorder(strip,1,1,bw//6,bw//6,cv2.BORDER_CONSTANT,value=0)
        result.append(Region(strip,l,cs[0]-bh*.5,r,cs[-1]+bh*.5,1.,"vertical"))
    return result
