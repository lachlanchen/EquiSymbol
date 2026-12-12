"""One causal backbone for typed, photographed and intermediate glyph streams."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_codec import V


@dataclass(frozen=True)
class LanguageConfig:
    width: int = 512
    heads: int = 8
    kv: int = 4
    hidden: int = 1408
    depth: int = 14
    context: int = 1024
    vocabulary: int = V
    # All nonzero widths below 'width' constrain only the infrequent rows.
    tail: int = 0
    tail_rank: int = 0
    # Recycle the middle third of the blocks once. Endpoint blocks are independent.
    repeat: int = 0
    base: float = 10000.

    def __post_init__(self):
        if self.width%(2*self.heads) or self.heads%self.kv:
            raise ValueError("Each K/V head needs a whole number of even-width query heads")
        if not 0<=self.tail<=self.vocabulary or not 0<=self.tail_rank<=self.width:
            raise ValueError("Invalid tail shape")
        if bool(self.tail)!=bool(self.tail_rank) or self.repeat<0 or self.repeat*2>self.depth:
            raise ValueError("Invalid compression")


class Dictionary(nn.Module):
    """An exact categorical readout with one shared key for both directions.

    The identity of a symbol is its one-hot coordinate. Reordering does not
    merge symbols. Only the learned projection of rare columns has lower rank.
    """
    def __init__(self,c,permutation=None):
        super().__init__()
        self.tail=c.tail
        self.main=nn.Parameter(torch.empty(c.vocabulary-c.tail,c.width))
        nn.init.normal_(self.main,std=.02)
        if c.tail:
            self.small=nn.Parameter(torch.empty(c.tail,c.tail_rank))
            self.projection=nn.Parameter(torch.empty(c.tail_rank,c.width))
            nn.init.normal_(self.small,std=.02)
            nn.init.orthogonal_(self.projection,gain=math.sqrt(c.width/c.tail_rank))
            if permutation is None:
                permutation=torch.arange(c.vocabulary)
            if not torch.equal(permutation.cpu().long().sort().values,torch.arange(c.vocabulary)):
                raise ValueError("Permutation is not bijective")
            self.register_buffer("unpack",permutation.long().argsort())

    def forward(self):
        if not self.tail:
            return self.main
        tail=self.small@self.projection
        return torch.cat((self.main,tail)).index_select(0,self.unpack)


def frequencies(dim,maximum,base):
    inv=base**(-torch.arange(0,dim,2,dtype=torch.float32)/dim)
    a=torch.arange(maximum,dtype=torch.float32)[:,None]*inv
    return torch.stack([a.cos(),a.sin()],dim=0)[:,:,None,:]


def rotate(v,cs):
    x,y=v.chunk(2,dim=-1)
    return torch.cat((x*cs[0]-y*cs[1],x*cs[1]+y*cs[0]),-1)


class Layer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.heads,self.kv,self.dim=c.heads,c.kv,c.width//c.heads
        self.attention_norm=nn.LayerNorm(c.width,bias=False)
        self.qkv=nn.Linear(c.width,(c.heads+2*c.kv)*self.dim,bias=False)
        self.output=nn.Linear(c.width,c.width,bias=False)
        self.ff_norm=nn.LayerNorm(c.width,bias=False)
        self.gate_and_value=nn.Linear(c.width,2*c.hidden,bias=False)
        self.down=nn.Linear(c.hidden,c.width,bias=False)
        for layer in (self.qkv,self.gate_and_value):
            nn.init.normal_(layer.weight,std=.02)
        for layer in (self.output,self.down):
            nn.init.normal_(layer.weight,std=.02/math.sqrt(2*c.depth))

    def forward(self,x,cs,cache=None,index=0):
        batch,length,width=x.shape
        projections=self.qkv(self.attention_norm(x)).view(batch,length,-1,self.dim)
        q,k,v=projections.split([self.heads,self.kv,self.kv],2)
        # Geometry is computed at the precision of the projected features.
        cs=cs.to(projections.dtype)
        q=rotate(q,cs).transpose(1,2)
        k=rotate(k,cs).transpose(1,2)
        v=v.transpose(1,2)
        causal=True
        if cache is not None:
            if index in cache:
                if length!=1:
                    raise ValueError("Append one token per cached step")
                previous=cache[index]
                k=torch.cat([previous[0],k],dim=2)
                v=torch.cat([previous[1],v],dim=2)
                causal=False
            cache[index]=(k,v)
        attn=F.scaled_dot_product_attention(q,k,v,is_causal=causal,enable_gqa=self.heads!=self.kv)
        x=x+self.output(attn.transpose(1,2).reshape(batch,length,width))
        gate,value=self.gate_and_value(self.ff_norm(x)).chunk(2,-1)
        return x+self.down(F.silu(gate)*value)


class StreamLM(nn.Module):
    def __init__(self,c=LanguageConfig(),permutation=None):
        super().__init__()
        self.cfg=c
        self.layers=nn.ModuleList([Layer(c) for _ in range(c.depth-c.repeat)])
        self.out_norm=nn.LayerNorm(c.width,bias=False)
        self.dic=Dictionary(c,permutation)
        self.register_buffer("cs",frequencies(c.width//c.heads,c.context,c.base),persistent=False)
        order=list(range(len(self.layers)))
        offset=(c.depth-2*c.repeat)//2
        self.route=tuple(order[:offset]+order[offset:offset+c.repeat]+order[offset:])

    def states(self,ids,keys=None,cache=None,extra=None):
        if ids.ndim!=2 or ids.size(1)==0:
            raise ValueError("Use [batch, positive sequence] token IDs")
        first=0 if not cache else cache[0][0].shape[2]
        if first+ids.size(1)>self.cfg.context:
            raise ValueError("Sequence exceeds the supported context")
        if keys is None:
            keys=self.dic()
        x=F.embedding(ids,keys)
        if extra is not None:
            x=x+extra
        cs=self.cs[:,first:first+ids.size(1)]
        for i,j in enumerate(self.route):
            x=self.layers[j](x,cs,cache,i)
        return self.out_norm(x)

    def forward(self,ids,labels=None,*,cache=None,last=False,extra=None):
        keys=self.dic()
        h=self.states(ids,keys,cache,extra)
        if last:
            if labels is not None:
                raise ValueError("Last-step logits cannot score multiple labels")
            h=h[:,-1:]
        ll=F.linear(h,keys)
        if labels is None:
            return ll
        return F.cross_entropy(ll.flatten(0,1).float(),labels.reshape(-1),ignore_index=-100)

    def parameters_by_part(self):
        language=sum(x.numel() for x in self.parameters())
        coding=sum(x.numel() for x in self.dic.parameters())
        return dict(total=language,symbol=coding,residual=language-coding)
