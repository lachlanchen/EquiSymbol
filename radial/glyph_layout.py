"""Learned line-band proposals and automatic reading order for photographed text."""
import math
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.glyph_line import conv,Residual
from radial.glyph_pixels import Region


class Bands(nn.Module):
    """At half resolution regress a line interior and distances to its top and bottom."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(1,16,(2,2)), Residual(16))
        self.level1 = nn.Sequential(conv(16,32,(2,2)),Residual(32))
        self.level2 = nn.Sequential(conv(32,48,(2,2)),Residual(48))
        self.level3 = nn.Sequential(conv(48,64,(2,2)),Residual(64),Residual(64))
        self.up2 = conv(112,48)
        self.up1 = conv(80,32)
        self.up0 = nn.Sequential(conv(48,24),conv(24,16),nn.Conv2d(16,3,1))

    def forward(self,ink):
        h0=self.stem((ink-.25)*2)
        h1=self.level1(h0)
        h2=self.level2(h1)
        h3=self.level3(h2)
        def mix(small,skip):
            return torch.cat((F.interpolate(small,size=skip.shape[-2:],mode="nearest"),skip),1)
        v=self.up2(mix(h3,h2))
        v=self.up1(mix(v,h1))
        return self.up0(mix(v,h0))

    @staticmethod
    def loss(prediction,expected):
        logits,geo=prediction.float().split([1,2],dim=1)
        band,dist=expected.split([1,2],dim=1)
        bce=F.binary_cross_entropy_with_logits(logits,band,reduction="none")
        overlap=(logits.sigmoid()*band).sum((1,2,3))
        dice=1-(2*overlap+1)/((logits.sigmoid()+band).sum((1,2,3))+1)
        regression=F.smooth_l1_loss(geo,dist,beta=.16,reduction="none")
        return (bce*(1+2*band)).mean()+.65*dice.mean()+(regression*band).sum()/band.sum().clamp_min(1)


def order_by_columns(regions):
    """Recursive separator cut, with a single-band left-to-right fallback."""
    if len(regions)<=1:
        return list(regions)
    height=float(np.median([r.bottom-r.top for r in regions]))
    by_x=sorted(regions,key=lambda r:r.left)
    edge=by_x[0].right
    for j,r in enumerate(by_x[1:],1):
        if r.left-edge > 1.1*height:
            return order_by_columns(by_x[:j])+order_by_columns(by_x[j:])
        edge=max(edge,r.right)
    by_y=sorted(regions,key=lambda r:(r.top+r.bottom)*.5)
    starts=[0]
    for i,r in enumerate(by_y[1:],1):
        prev=by_y[i-1]
        dy=(r.top+r.bottom-prev.top-prev.bottom)*.5
        if dy>min(r.bottom-r.top,prev.bottom-prev.top)*.48:
            starts.append(i)
    starts.append(len(regions))
    return [r for a,b in zip(starts,starts[1:]) for r in sorted(by_y[a:b],key=lambda r:r.left)]


def rectify(ink,lo,hi,ref_y,slope,height,score):
    """Extract from the original gray input rather than magnifying the layout map."""
    margin=.14*height
    lo,hi=lo-.24*height,hi+.24*height
    out_h=max(4,round(height+2*margin))
    out_w=max(3,round(hi-lo))
    center=(lo+hi)*.5
    lo,hi=center-out_w*.5,center+out_w*.5
    gx=(np.arange(out_w,dtype=np.float32)+.5+lo).astype(np.float32)
    gy=np.arange(out_h,dtype=np.float32)[:,None]+.5-out_h*.5+ref_y+slope*(gx[None]-(lo+hi)*.5)
    grid=np.broadcast_to(gx,(out_h,out_w))
    patch=cv2.remap(ink,(grid-.5).astype(np.float32),(gy-.5).astype(np.float32),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return Region(patch,lo,ref_y-out_h*.5,hi,ref_y+out_h*.5,float(score))


def recover(ink,pred,scale,threshold=.48):
    """Connected interiors vote for a line, its skew and its source-pixel height."""
    probability=pred[0]
    mask=(probability>=threshold).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    result=[]
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area<5:
            continue
        v,u=np.nonzero(labels[y:y+h,x:x+w]==i)
        v+=y
        u+=x
        p=probability[v,u]
        upper,lower=pred[1:,v,u]
        ht=np.median(upper+lower)
        if ht<4 or 2*w<.13*ht or not np.isfinite(ht):
            continue
        xs=(u+.5)*2
        ys=(v+.5)*2+(lower-upper)*.5
        xmid=2*x+w
        slope=0.
        if w*2>ht*1.75:
            a=xs-np.average(xs,weights=p)
            slope=float(np.clip(np.sum(a*ys*p)/max(.01,np.sum(p*a*a)),-.21,.21))
        center=np.median(ys-slope*(xs-xmid))
        result.append(rectify(ink,x*2/scale,(x+w)*2/scale,center/scale,slope,ht/scale,p.mean()))
    return order_by_columns(result)


@torch.inference_mode()
def locate(model,ink,device=None,longest=1600):
    if device is None:
        device=next(model.parameters()).device
    h,w=ink.shape
    if not np.any(ink):
        return []
    scale=min(longest/max(h,w),max(min(2.,46/min(h,w)),1. if max(h,w)<longest else 0.))
    hh,ww=max(1,round(h*scale)),max(1,round(w*scale))
    pixels=cv2.resize(ink,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.zeros(((hh+15)//16*16,(ww+15)//16*16),np.float32)
    canvas[:hh,:ww]=pixels
    fields=model(torch.from_numpy(canvas)[None,None].to(device))[0].float()
    maps=torch.cat((fields[:1].sigmoid(),fields[1:].clamp(-3.,3.).exp()*12))
    return recover(ink,maps[:,:math.ceil(hh/2),:math.ceil(ww/2)].cpu().numpy(),scale)
