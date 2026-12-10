"""A normalized radial group/slot head with lexical corrections in tail slots."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import Model


def partition(prior, shortlist, slots=32):
    ranked = np.argsort(-np.asarray(prior), kind="stable").tolist()
    common = min(shortlist, len(ranked)//2)
    return [[i] for i in ranked[:common]] + [
        ranked[i:i+slots] for i in range(common, len(ranked), slots)]


class LexicalRadial(Model):
    def __init__(self, n, groups, prior, width, context, layers, rank):
        super().__init__(n, groups, np.empty((n,0), np.float32), prior, width,
                         context, layers, "radial", True)
        self.shortlist = next(i for i, group in enumerate(groups) if len(group) > 1)
        if not all(len(group) == 1 for group in groups[:self.shortlist]):
            raise ValueError("Invalid shortlist")
        del self.b, self.mod, self.slot_gain
        self.code = nn.Parameter(torch.empty(self.G-self.shortlist, self.R, rank))
        self.shared_slot = nn.Parameter(torch.empty(self.R, rank))
        self.projection = nn.Linear(rank, width, bias=False)
        self.tail_bias = nn.Parameter(torch.zeros(self.G-self.shortlist, self.R))
        nn.init.normal_(self.code,std=.12)
        nn.init.normal_(self.shared_slot,std=.02)
        nn.init.normal_(self.projection.weight,std=1/math.sqrt(width))
        nn.init.ones_(self.root_gain)

    def hidden(self, x, visual_features=None):
        group, slot = self.address[x].unbind(-1)
        tail = (group-self.shortlist).clamp_min(0)
        code = self.code[tail,slot] + self.shared_slot[slot]
        z = self.a(group) + self.projection(code) * (group>=self.shortlist).unsqueeze(-1)
        return self.norm(self.blocks(z + self.pos(torch.arange(x.shape[1],device=x.device))))

    def root(self, hidden):
        return F.log_softmax(self.root_gain * F.linear(hidden,self.a.weight,self.root_bias) + self.root_prior,dim=-1)

    def local(self, hidden, group):
        tail = (group-self.shortlist).clamp_min(0)
        query = hidden @ self.projection.weight
        logits = (self.code[tail] @ query.unsqueeze(-1)).squeeze(-1)
        logits = logits + F.linear(query,self.shared_slot,self.slot_bias) + self.tail_bias[tail]
        return F.log_softmax(logits + self.slot_prior[group], dim=-1)

    def gen_target(self, hidden, target):
        group, slot = self.address[target].unbind(-1)
        root = self.root(hidden).gather(-1,group.unsqueeze(-1)).squeeze(-1)
        tail = group >= self.shortlist
        local = self.local(hidden[tail],group[tail]).gather(-1,slot[tail].unsqueeze(-1)).squeeze(-1)
        return (root + torch.zeros_like(root).masked_scatter(tail,local)).exp()
