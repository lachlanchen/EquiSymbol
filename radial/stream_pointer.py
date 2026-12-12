"""Marginalize compatible symbol addresses before generation or feedback."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


def stable(x):
    return x.float() if x.dtype in (torch.bfloat16,torch.float16) else x


def log_total(scores,mask):
    """A finite differentiable placeholder for an empty set, plus its indicator."""
    present = mask.any(dim=-1)
    masked = scores.masked_fill(~mask,-torch.inf)
    value = torch.where(present[...,None],masked,0.).logsumexp(-1)
    return value,present


def combine(nll,gate,scores,available,match):
    """Per-target mixture NLL. Empty memory must have exactly zero gate gradient."""
    scores = stable(scores)
    all_mass, active = log_total(scores,available)
    hit_mass, hit = log_total(scores,available & match)
    g = stable(gate)
    generate = F.logsigmoid(-g)-nll
    address = (F.logsigmoid(g)+hit_mass-all_mass).masked_fill(~hit,-torch.inf)
    return torch.where(active,-torch.logaddexp(generate,address),nll)


@dataclass
class Distribution:
    # Shape (B,V), (B,), (B,T). Each contribution includes its gate factor.
    probability: torch.Tensor
    gate: torch.Tensor
    positions: torch.Tensor

    def contributions(self,inputs,tokens):
        """Mass assigned by copied positions and the most likely copy address."""
        picked = self.probability.gather(1,tokens[:,None]).squeeze(1)
        mass = self.positions.masked_fill(inputs!=tokens[:,None],0.)
        peak, location = mass.max(-1)
        loc = torch.where(peak>0,location,-1)
        valid = picked.clamp_min(torch.finfo(picked.dtype).tiny)
        return (mass.sum(1)/valid).clamp(0.,1.),loc,(peak/valid).clamp(0.,1.)


def distribute(logits,gate,scores,tokens,available):
    """Complete next-symbol distribution; multiple matches share feedback."""
    p = stable(logits).softmax(-1)
    active = available.any(dim=-1)
    g = torch.where(active,stable(gate).sigmoid(),0.)
    scores = stable(scores)
    a = scores.masked_fill(~available,-torch.inf)
    a = torch.where(active[:,None],a,0.).softmax(-1)*g[:,None]
    result = (p * (1.-g[:,None])).scatter_add(1,tokens.long(),a)
    return Distribution(result,g,a)


class AddressHead(nn.Module):
    """Causal content addressing. The decoder provides all text and image states."""
    def __init__(self,width,rank=64):
        super().__init__()
        self.rank = rank
        self.query = nn.Linear(width,rank,bias=False)
        self.key = nn.Linear(width,rank,bias=False)
        self.gate = nn.Linear(width,1)
        for mod in (self.query,self.key,self.gate):
            nn.init.normal_(mod.weight,std=.02)
        nn.init.constant_(self.gate.bias,-2.)

    def step(self,hidden,keys,logits,ids,available):
        """Batch of single decisions after absorbing the entire preceding input."""
        q = self.query(hidden)
        g = self.gate(hidden).squeeze(-1)
        a = torch.bmm(keys,q[:,:,None]).squeeze(-1)/math.sqrt(self.rank)
        return distribute(logits,g,a,ids,available)

    def reference(self,hidden,logits,labels,tokens,eligible):
        """Exact unfused reference on a batch of independent causal examples."""
        _,n,_ = hidden.shape
        positions = torch.arange(n,device=hidden.device)
        past = positions[None,:,None]>=positions[None,None,:]
        allowed = past & eligible[:,None,:]
        scores = (self.query(hidden) @ self.key(hidden).transpose(-2,-1))/math.sqrt(self.rank)
        ordinary = -stable(logits).log_softmax(-1).gather(2,labels.clamp_min(0)[...,None]).squeeze(-1)
        mixture = combine(ordinary,self.gate(hidden).squeeze(-1),scores,allowed,
                          labels[:,:,None]==tokens[:,None,:])
        missing = labels==-100
        return mixture.masked_fill(missing,0.),ordinary.masked_fill(missing,0.)
