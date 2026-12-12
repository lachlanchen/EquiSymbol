"""Resolve print and historical sign ambiguity with the same visual activations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.glyph_sign import PRINT,H,CATEGORIES,Reading,center

D=2*(32+64+96+128)


def features(encoder,tiles):
    """Expose moments across four scales. The encoder runs just once."""
    x=torch.as_tensor(tiles,device=encoder.prototype.device).reshape(-1,1,H,H)
    state=(x.float()/255.-.18)*3.
    summary=[]
    for i,block in enumerate(encoder.extract):
        state=block(state)
        if i in (1,4,7,9):
            std,mean=torch.std_mean(state,dim=(-2,-1),correction=0)
            summary.extend((mean,std))
    return state,torch.cat(summary,dim=1)


def decisions(encoder,state):
    """The original sign scoring rule after computing features."""
    z=F.normalize(encoder.head(state).float())
    char=32*F.linear(z,F.normalize(encoder.prototype.float()))
    kind=encoder.category(state.mean((-2,-1)))
    types=kind.float().softmax(-1)
    prob,labels=torch.topk(char.softmax(-1),min(5,char.shape[1]),dim=-1)
    return prob[:,0]*types[:,:PRINT].sum(1),labels,prob,types


class Script(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('shift',torch.zeros(D))
        self.register_buffer('scale',torch.ones(D))
        self.body=nn.Sequential(nn.Linear(D,40),nn.SiLU(),nn.Dropout(.15),nn.Linear(40,1))

    def forward(self,x):
        return self.body(((x-self.shift)*self.scale).clamp(-6,6)).squeeze(-1)


class ScriptReader(nn.Module):
    """Use the optional trained print test *inside* the sign read."""
    def __init__(self,checked,head,threshold):
        super().__init__()
        self.checked=checked
        self.head=head
        self.threshold=threshold

    @classmethod
    def load(cls,root,checked):
        root=Path(root)
        spec=json.loads((root/'script.json').read_bytes())
        names={'script.safetensors','isolation.json'}
        if not checked or set(spec['files'])!=names:
            raise ValueError('Missing sign or print model')
        for k in names:
            if hashlib.sha256((root/k).read_bytes()).hexdigest()!=spec['files'][k]:
                raise ValueError('Print test differs from calibration')
        if not spec['enabled']:
            return checked
        threshold=float(spec['threshold'])
        if not np.isfinite(threshold):
            raise ValueError('Invalid confidence level')
        head=Script()
        head.load_state_dict(load_file(str(root/'script.safetensors')))
        return cls(checked,head.to(next(checked.parameters()).device),threshold).eval()

    @torch.inference_mode()
    def observe(self,ink):
        if self.training:
            raise RuntimeError('Expected eval()')
        h,w=ink.shape
        if not 1/3<=h/w<=3:
            return None,None
        item=center(ink)
        if item is None:
            return None,None
        tile,box=item
        detector=self.checked.detector
        net=detector.encoder
        state,summary=features(net,tile)
        score,ids,prob,types=decisions(net,state)
        k=int(types[0].argmax())
        if k>=PRINT or float(score[0])<detector.threshold or self.checked.gate.measure(ink)<self.checked.cut:
            return None,None
        chars=[detector.letters[i] for i in ids[0].tolist()]
        return (Reading(chars[0],CATEGORIES[k],float(score[0]),tuple(chars),
                        tuple(prob[0].tolist()),tuple(types[0].tolist()),tuple(box)),
                float(self.head(summary)[0]))

    def forward(self,ink):
        result,score=self.observe(ink)
        return result if result is not None and score>=self.threshold else None
