"""Overlapping boxes, centre localization and optional training-only alignment."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_locator import Locator, STRIDE


def distances(boxes, cx, cy):
    """Distances in a radius measured relative to each sign's dimensions."""
    x,y,w,h,_=boxes.unbind(-1)
    f=lambda v:v.unsqueeze(-1)
    rx=f(w.mul(.155).clamp(4.,10.))
    ry=f(h.mul(.155).clamp(4.,10.))
    delta=(f(x)-cx).square()/rx.square()+(f(y)-cy).square()/ry.square()
    delta.masked_fill_(f(w<=0),1e5)
    return delta


def overlap(dist,truth):
    """Each point lies in both predicted and reference rectangles."""
    a,b,c,d=dist.unbind(-1)
    l,t,r,s=truth.unbind(-1)
    inter=(torch.minimum(a,l)+torch.minimum(c,r))*(torch.minimum(b,t)+torch.minimum(d,s))
    union=(a+c)*(b+d)+(l+r)*(t+s)-inter
    return inter/union.clamp_min(1e-6)


@torch.no_grad()
def truth_maps(boxes,mask):
    """Targets for each lattice point and the corresponding positive weights."""
    batch,ht,wd=mask.shape
    dev=mask.device
    y,x=torch.meshgrid(torch.arange(ht,device=dev),torch.arange(wd,device=dev),indexing='ij')
    x=x.flatten().float()*STRIDE+STRIDE*.5
    y=y.flatten().float()*STRIDE+STRIDE*.5
    d,index=distances(boxes,x,y).min(1)
    owner=boxes.gather(1,index.unsqueeze(-1).expand(-1,-1,5))
    a,b,w,h,_=owner.unbind(-1)
    truth=torch.stack((x-a+.5*w,y-b+.5*h,a-x+.5*w,b-y+.5*h),dim=-1)
    # Some isolated positives sit near a partially supervised segment edge.
    valid=(mask.flatten(1)>0)|(d<1)
    peak=torch.exp(-d)
    positive=(d<=1.7)&(truth.min(-1).values>0)
    weights=positive.float()*torch.exp(-.7*d)
    return peak,valid.float(),truth.clamp_min(.01),weights


class TrainNetwork(nn.Module):
    def __init__(self,width=2048):
        super().__init__()
        self.net=Locator()
        self.project=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,width))

    def forward(self,gray,mask,coords,vectors,gain):
        center,sides,quality,h=self.net(gray,latent=True)
        return objectives(center,sides,quality,h,mask,coords,vectors,self.project,gain)


def objectives(center,sides,quality,h,mask,coords,vectors,project,gain):
    peak,valid,truth,w=truth_maps(coords,mask)
    n=w.sum().clamp_min(1.)
    logits=center.flatten(1)
    score=torch.sigmoid(logits)
    error=F.binary_cross_entropy_with_logits(logits,peak,reduction='none')
    location=(error*(score-peak).square()*valid).sum()/n
    distances=sides.flatten(2).transpose(1,2)
    iou=overlap(distances,truth)
    metric=1.-iou
    offset=F.smooth_l1_loss(torch.log(distances),torch.log(truth),reduction='none',beta=.25)
    geometry=((metric+.25*offset.mean(-1))*w).sum()/n
    confidence=F.binary_cross_entropy_with_logits(quality.flatten(1),iou.detach(),reduction='none')
    calibrated=(confidence*w).sum()/n
    # Only a training rule. No target feature is fed to the detector.
    centers=coords[:,:,:2]
    rows,columns=h.shape[-2:]
    plane=centers*coords.new_tensor([2./(STRIDE*columns),2./(STRIDE*rows)])-1.
    at=F.grid_sample(h.float(),plane.unsqueeze(2),align_corners=False,
                     padding_mode='border')[:,:,:,0].transpose(1,2)
    visual=F.normalize(project(at).float(),dim=-1)
    desired=vectors[coords[:,:,4].long()]
    exist=(coords[:,:,2]>0).float()
    distance=(1.-(visual*desired).sum(-1))
    aux=(distance*exist).sum()/exist.sum().clamp_min(1.)
    total=location+1.25*geometry+.30*calibrated+gain*aux
    return torch.stack((total,location,geometry,calibrated,aux,(w*iou).sum()/n))
