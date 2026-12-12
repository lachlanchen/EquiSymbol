"""Full-precision grouped greedy decoding of independent glyph streams.

Each prompt has its own rotary origin, availability mask, UTF-8 state,
generation budget and cache. No reference, task code or evaluation harness
is needed. Larger matrix shapes can change rounding near a tie.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn.functional as F

from radial.stream_codec import END, FORM, READ, LIMIT, V
from radial.stream_decoding import Decoder, Emission, Step
from radial.stream_language import rotate
from radial.stream_output import through_prefix
from radial.stream_pointer import stable


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int,...]
    available: tuple[bool,...]=()

    def __post_init__(self):
        if not self.ids or any(type(k)!=int or not 0<=k<V for k in self.ids):
            raise ValueError('Expected a nonempty prompt of model symbols')
        if self.available and (len(self.ids)!=len(self.available) or
                any(type(f)!=bool or (f and k>=LIMIT)
                    for k,f in zip(self.ids,self.available))):
            raise ValueError('Only content may supply addresses')

    @classmethod
    def make(cls,ids,flags=()):
        return cls(tuple(ids),tuple(flags))


def pack(items,device):
    """Left pad so a single step appends a contiguous cache column."""
    if not items or not all(isinstance(p,Prompt) for p in items):
        raise ValueError('Invalid batch')
    n=max(len(p.ids) for p in items)
    if n*len(items)>32768:
        raise ValueError('Split large batches at the prompt boundary')
    ids=[]
    masks=[]
    starts=[]
    for p in items:
        extra=n-len(p.ids)
        starts.append(extra)
        ids.append((0,)*extra+p.ids)
        masks.append((False,)*extra+(p.available or (False,)*len(p.ids)))
    return (torch.tensor(ids,dtype=torch.long,device=device),
            torch.tensor(masks,dtype=torch.bool,device=device),
            torch.tensor(starts,dtype=torch.long,device=device))


def positions(config,base,n,start):
    x=torch.arange(base,base+n,device=start.device)
    j=x[None,:]-start[:,None]
    # Clamping acts only on padding or rows that have already stopped.
    pos=j.clamp(0,config.context-1)
    k=torch.arange(base+n,device=start.device)
    mask=(k[None,:]>=start[:,None])[:,None,None,:]
    if n!=1:
        left=x[:,None]>=k[None,:]
        mask=mask&left[None,None]
        # Give each padded query a single expendable key. Real positions
        # can never attend to these keys, even at subsequent cache steps.
        mask=mask|((j<0)[:,None,:,None] & (k==0))
    return pos,mask


def layer_step(block,x,cs,mask,cache,i):
    b,t,_=x.shape
    parts=block.qkv(block.attention_norm(x)).view(b,t,-1,block.dim)
    q,k,v=parts.split([block.heads,block.kv,block.kv],2)
    cs=cs.to(parts.dtype)
    q=rotate(q,cs).transpose(1,2)
    k=rotate(k,cs).transpose(1,2)
    v=v.transpose(1,2)
    if i in cache:
        k0,v0=cache[i]
        k=torch.cat((k0,k),dim=2)
        v=torch.cat((v0,v),dim=2)
    cache[i]=(k,v)
    # Some devices only support grouped-query attention with no custom
    # mask. Expanding the two short projections avoids a quadratic fallback.
    if q.size(1)!=k.size(1):
        rep=q.size(1)//k.size(1)
        k=k.repeat_interleave(rep,1)
        v=v.repeat_interleave(rep,1)
    out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
    x=x+block.output(out.transpose(1,2).reshape(b,t,-1))
    gate,value=block.gate_and_value(block.ff_norm(x)).chunk(2,-1)
    return x+block.down(F.silu(gate)*value)


def finish(codec,tokens,state,length,history):
    content=[i for i in tokens if i<LIMIT]
    try:
        text,valid=codec.decode(content),True
    except UnicodeError:
        text,valid=codec.decode(content,errors='replace'),False
    return Emission(text,tuple(tokens),state,valid,length,tuple(history))


class Parallel(Decoder):
    """Generate greedily in groups. Accept only internal, already framed prompts."""

    def __init__(self,model,codec,address=None,*,channel=None):
        if hasattr(model.dic,'basis') or hasattr(model.dic.main,'q'):
            raise ValueError('Use the original full-precision weights')
        super().__init__(model,codec,address,compact=True)
        self.channel=channel

    def _pass(self,ids):
        if self.channel is None:
            return ids
        return ids.new_tensor(through_prefix(ids.reshape(-1).tolist(),self.channel)).reshape_as(ids)

    def fold(self,ids,starts,state):
        n=ids.shape[1]
        first=state[0][0].size(2) if state else 0
        if first and n!=1:
            raise ValueError('Expected a single cached column')
        pos,mask=positions(self.model.cfg,first,n,starts)
        x=self.embed(self._pass(ids))
        cs=self.model.cs[:,pos]
        for i,j in enumerate(self.model.route):
            x=layer_step(self.model.layers[j],x,cs,mask,state,i)
        return self.model.out_norm(x)

    @torch.inference_mode()
    def many(self,items:Sequence[Prompt],*,limit=128,requests=False,wire=False):
        if type(limit)!=int or not 1<=limit<=self.model.cfg.context:
            raise ValueError('Invalid generation length')
        ids,ava,starts=pack(items,self.device)
        if ids.size(1)>self.model.cfg.context:
            raise ValueError('A prompt exceeds the context')
        b=len(items)
        room=[self.model.cfg.context-len(p.ids)+1 for p in items]
        end=[min(m,limit) for m in room]
        events=['cap' if limit<=r else 'context' for r in room]
        stop=[False]*b
        tokens=[[] for _ in items]
        logs=[[] for _ in items]
        boundary=[None]*b
        dfa=[0]*b
        cache={}
        h=self.fold(ids,starts,cache)
        head=self.address
        keys=None if head is None else head.key(h)
        z=torch.zeros(b,device=self.device)
        rows=torch.arange(b,device=self.device)
        for j in range(max(end)):
            current=h[:,-1,:]
            raw=self.readout(current)
            if head is None:
                lp=stable(raw).log_softmax(-1)
            else:
                probs=head.step(current,keys,raw,ids,ava)
                lp=probs.probability.log()
                # Preserve the ordinary branch's log-softmax for empty input.
                lp=torch.where(ava.any(1,keepdim=True),lp,stable(raw).log_softmax(-1))
            unaltered=lp.argmax(1)
            pick=unaltered
            if wire:
                legal=torch.stack([self.wire.legal(dfa[i],end[i]-j,tokens[i],requests,boundary[i])
                         if not stop[i] else self.wire.legal(0,1,(),False,None) for i in range(b)])
                pick=lp.masked_fill(~legal,-torch.inf).argmax(1)
            if head is None:
                gate=share=peak=z
                loc=z-1
            else:
                gate=probs.gate
                share,loc,peak=probs.contributions(ids,pick)
            data=torch.stack([pick,lp[rows,pick],unaltered,gate,share,loc,peak],1).tolist()
            for i,(letter,value,original,g,p,index,top) in enumerate(data):
                if stop[i]:
                    continue
                if not math.isfinite(value):
                    raise ArithmeticError('Nonfinite selected log-probability')
                k=int(letter)
                logs[i].append(Step(k,value,int(original),g,p,int(index)-int(ids.size(1)-len(items[i].ids))
                                    if index>=0 else -1,top))
                tokens[i].append(k)
                if k==END:
                    events[i]='eos'
                    stop[i]=True
                elif k==FORM and requests and tokens[i][0]==READ:
                    boundary[i]=j
                elif k<LIMIT:
                    if wire:
                        dfa[i]=self.wire.table[dfa[i]][k]
                elif not (requests and j==0 and k==READ):
                    events[i]='control'
                    stop[i]=True
                if j+1>=end[i]:
                    stop[i]=True
            if all(stop):
                break
            h=self.fold(pick[:,None],starts,cache)
        return [finish(self.codec,tokens[i],events[i],len(item.ids),logs[i])
                for i,item in enumerate(items)]
