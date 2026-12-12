"""A small learned veto for pages and compound images in front of a sign reader."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

SIDE=96


def crop(ink):
    """Preserve broken strokes and the aspect ratio, independent of input resolution."""
    if ink.ndim!=2 or ink.size==0:
        raise ValueError('Expected a two-dimensional ink field')
    x,y,w,h=cv2.boundingRect((ink>.38).astype('u1'))
    if w*h==0:
        return np.zeros((SIDE,SIDE),np.float32),1.,1.
    factor=(SIDE-4)/max(w,h)
    a,b=max(1,round(w*factor)),max(1,round(h*factor))
    r=cv2.resize(ink[y:y+h,x:x+w],(a,b),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
    out=np.zeros((SIDE,SIDE),np.float32)
    i,j=(SIDE-b)//2,(SIDE-a)//2
    out[i:i+b,j:j+a]=r
    return out,a/SIDE,b/SIDE


def statistics(image):
    """Translation-normalized evidence for many thin strokes, groups and margins."""
    z,w,h=crop(image)
    values=[w,h,min(w,h),w*h]
    for v in (z, cv2.resize(z,(32,32),interpolation=cv2.INTER_AREA)):
        values.extend([v.mean(),v.std(),v.max(),(v>.2).mean(),(v>.65).mean(),(v>.9).mean()])
        for a in (v,v.T):
            delta=np.abs(np.diff(a,axis=1))
            n=a.shape[0]
            values.extend([delta.mean(),delta.std(),delta.max(),(delta>.20).mean()])
            for r in (a.mean(0),a.max(0),delta.mean(1)):
                p=r.reshape(8,-1).mean(1)
                values.extend([r.max(),r.std(),(r>.04).mean(),np.abs(np.diff(r)).mean()])
                values.extend(p.tolist())
            # How deep is the central gap when the image is divided into two objects?
            s=a[:,n//3:2*n//3]
            values.extend([s.mean(0).min(),s.max(0).min()])
        m=np.asarray(v>.37,dtype=np.uint8)
        count,_,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
        if count<2:
            values.extend([0.]*7)
        else:
            components=stats[1:]
            area=components[:,cv2.CC_STAT_AREA]
            dims=components[:,2:4]/len(v)
            values.extend([np.log1p(count-1),np.log1p((area>2).sum()),area.max()/area.sum(),
                           *dims.max(0).tolist(),*dims.mean(0).tolist()])
    values.extend(cv2.resize(z,(8,8),interpolation=cv2.INTER_AREA).ravel().tolist())
    return np.asarray(values,np.float32)


class Isolation(nn.Module):
    """An image-only discriminator. A low score returns to normal line recognition."""
    def __init__(self,dim):
        super().__init__()
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('inv_std',torch.ones(dim))
        self.layers=nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Dropout(.1),
                                  nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,features):
        return self.layers(((features-self.mean)*self.inv_std).clamp(-6,6)).squeeze(-1)

    @torch.inference_mode()
    def measure(self,ink):
        if self.training:
            raise RuntimeError('Observation requires frozen parameters')
        obs=torch.from_numpy(statistics(ink)).to(self.mean.device)
        return float(self(obs[None])[0])


class CheckedSign(nn.Module):
    """The veto never changes a character or its confidence."""
    def __init__(self,detector,gate,cut):
        super().__init__()
        self.detector=detector
        self.gate=gate
        self.cut=float(cut)

    @classmethod
    def load(cls,root,detector):
        root=Path(root)
        record=json.loads((root/'isolation.json').read_bytes())
        if not record['enabled']:
            return None
        for name,expected in record['files'].items():
            if name not in ('isolation.safetensors','sign.json') or hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Unexpected isolation model')
        if set(record['files'])!={'sign.json','isolation.safetensors'} or detector is None:
            raise ValueError('Missing calibrated classifier')
        gate=Isolation(record['dim'])
        gate.load_state_dict(load_file(str(root/'isolation.safetensors')))
        return cls(detector,gate.to(next(detector.parameters()).device),record['threshold']).eval()

    @torch.inference_mode()
    def forward(self,ink):
        if self.training:
            raise RuntimeError('Use eval() before reading')
        candidate=self.detector(ink)
        if candidate is not None and self.gate.measure(ink)>=self.cut:
            return candidate
        return None
