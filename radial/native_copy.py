"""A learned probability mixture over the native vocabulary and visible input addresses."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from radial.native_glyph import Config, NativeGlyphLM, codec


class SourceCopyHead(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.rank = rank
        self.key = nn.Linear(width, rank, bias=False)
        self.query = nn.Linear(width, rank, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.)
        self.assistant_tail = len(codec().encode("assistant\n",add_special_tokens=False).ids) + 2

    def memory(self, states, ids, prefix_lengths):
        locations = torch.arange(ids.size(1), device=ids.device)[None, :]
        mask = (locations < prefix_lengths[:, None] - self.assistant_tail) & (ids > 2)
        return self.key(states), ids, mask

    def attention(self, states, memory):
        keys, _, mask = memory
        scores = torch.matmul(self.query(states), keys.transpose(1,2)).float()/math.sqrt(self.rank)
        has_source = mask.any(-1)
        safe = mask.clone()
        safe[:,0] |= ~has_source
        weights = scores.masked_fill(~safe[:,None,:], -torch.inf).softmax(-1)
        weights = weights.masked_fill(~mask[:,None,:], 0)
        logits = self.gate(states).squeeze(-1).float().masked_fill(~has_source[:,None], -torch.inf)
        return weights, logits

    def generation(self, model, state, memory):
        weights, logits = self.attention(state[:,None], memory)
        gate = logits[:,0].sigmoid()
        copy = torch.zeros((state.size(0),6400),dtype=torch.float32,device=state.device)
        copy.scatter_add_(1, memory[1], weights[:,0] * gate[:,None])
        p = model.distribution(state).exp() * (-logits[:,0]).sigmoid()[:,None] + copy
        return p, copy, gate

    def target_loss(self, model, states, ids, labels):
        keep = labels >= 0
        first = keep.long().argmax(-1)
        memory = self.memory(states, ids, first+1)
        weights, logits = self.attention(states, memory)
        copied = (weights * (ids[:,None,:] == labels[:,:,None])).sum(-1)[keep]
        gate = logits[keep]
        h = states[keep]
        y = labels[keep]
        group, slot = y//64, y%64
        root = model.root(h).float().log_softmax(-1).gather(1,group[:,None]).squeeze(1)
        leaf = model.conditional(h,group).float().log_softmax(-1).gather(1,slot[:,None]).squeeze(1)
        copy_log = copied.clamp_min(torch.finfo(copied.dtype).tiny).log().masked_fill(copied==0,-torch.inf)
        return -torch.logaddexp(root+leaf+F.logsigmoid(-gate),copy_log+F.logsigmoid(gate)).mean()


class NativeCopyLM(NativeGlyphLM):
    def __init__(self, cfg=Config(), rank=96):
        super().__init__(cfg)
        self.copy_head = SourceCopyHead(cfg.width,rank)

    def loss(self, ids, labels, image=None):
        states = self.hidden(ids,image)
        nll = self.copy_head.target_loss(self,states,ids,labels)
        keep = labels>=0
        ink = self.alphabet[labels[keep][::4]].float()/255
        visible = ink.sum(-1)>0
        aux = F.binary_cross_entropy_with_logits(self.ink_head(states[keep][::4]).float(),ink,reduction="none").mean(-1)
        return nll, (aux*visible).sum()/visible.sum().clamp(min=1)

    def reply(self, tok, messages, image=None, limit=64):
        from radial.native_decode import generate_cached
        out, ink = generate_cached(self,tok,messages,image,limit)
        return {k:out[k] for k in ("text","ids","stop")}, ink
