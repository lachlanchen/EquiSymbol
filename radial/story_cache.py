"""Incremental CPU inference for the released full-size common-exit model."""
import torch
from torch.nn import functional as F

from radial.story import CONTEXT
from radial.story_common import COMMON
from research.story.data import BOUNDARY


class Continuation:
    """Keep keys and values for one caller and one absolute-position window."""

    def __init__(self, model):
        if model.arm != "common-exit" or model.training:
            raise ValueError("A restored full-size common-exit model in evaluation mode is required")
        self.model = model
        self.device = model.pos.weight.device
        self.ids = []
        self.cache = []

    @torch.inference_mode()
    def start(self, ids):
        if not ids:
            raise ValueError("The initial prefix must contain at least the beginning symbol")
        self.ids = list(ids[-CONTEXT:])
        self.cache.clear()
        return self._forward(self.ids, 0)

    @torch.inference_mode()
    def advance(self, token):
        if not self.ids:
            raise ValueError("Call start before advancing")
        if len(self.ids) == CONTEXT:
            # Every retained token moves to another learned absolute position.
            return self.start(self.ids[1:] + [token])
        position = len(self.ids)
        self.ids.append(token)
        return self._forward([token], position)

    def _forward(self, ids, start):
        model = self.model
        addr = model.address[torch.tensor([ids], device=self.device)]
        root, group, slot = model.routes(addr)
        embedded = model.root(root) + model.proj(model.code[group,slot] + model.slot[slot]) * (addr >= COMMON).unsqueeze(-1)
        h = embedded + model.pos(torch.arange(start,start+len(ids), device=self.device))
        prefill = start == 0
        for i,block in enumerate(model.blocks):
            batch, length, width = h.shape
            q,k,v = block.qkv(block.ln(h)).reshape(batch,length,3,block.heads,width//block.heads).permute(2,0,3,1,4).unbind(0)
            if prefill:
                self.cache.append((k.contiguous(),v.contiguous()))
            else:
                k = torch.cat((self.cache[i][0], k), dim=2)
                v = torch.cat((self.cache[i][1], v), dim=2)
                self.cache[i] = (k,v)
            attention = F.scaled_dot_product_attention(q,k,v,is_causal=prefill)
            h = h + block.proj(attention.transpose(1,2).reshape(batch,length,width))
            h = h + block.ff(block.ln2(h))
        x = model.norm(h[:, -1])
        root = model.root_scores(x).float().log_softmax(-1)
        query = x @ model.proj.weight
        local = torch.einsum("br,gsr->bgs",query,model.code+model.slot)+model.local_bias
        tail = root[:,COMMON:,None] + local.float().log_softmax(-1)
        return torch.cat((root[:,:COMMON],tail.flatten(1)),dim=1)[:,model.address]


@torch.inference_mode()
def generate_cached(model, codec, prompt, seed=23, limit=100, temperature=.8):
    if limit < 1 or temperature <= 0:
        raise ValueError("A positive token limit and temperature are required")
    session = Continuation(model)
    rng = torch.Generator(device=session.device).manual_seed(seed)
    distribution = session.start([BOUNDARY,*codec.encode(prompt)])
    emitted = []
    for step in range(limit):
        scores,ids = distribution[0].topk(40)
        index = torch.multinomial((scores/temperature).softmax(0),1,generator=rng)
        token = int(ids[index])
        if token == BOUNDARY: break
        emitted.append(token)
        if step+1 < limit:
            distribution = session.advance(token)
    return dict(text=codec.decode(emitted),ids=emitted,stop="eos" if token==BOUNDARY else "limit")
