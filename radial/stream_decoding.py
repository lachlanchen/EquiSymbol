"""Autoregressive predictions with inspectable word and copy probabilities.

The basic path is unconstrained greedy generation. An optional UTF-8 wire guard
allows only complete scalar strings and a well-formed request envelope. It has
no word list or admissible answers. Both choices retain unmodified model scores.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch.nn import functional as F

from radial.stream_codec import END, LIMIT, READ, FORM, V
from radial.stream_pointer import AddressHead, stable


def utf8_after(state: int, part: bytes) -> int:
    """DFA for incomplete UTF-8 scalars. -1 rejects, 0 accepts a boundary."""
    for n in part:
        if state == 0:
            if n < 128:
                continue
            if 194 <= n <= 223:
                state = 1
            elif n == 224:
                state = 4
            elif 225 <= n <= 239:
                state = 5 if n==237 else 2
            elif n == 240:
                state = 6
            elif 241 <= n <= 244:
                state = 7 if n==244 else 3
            else:
                return -1
        elif not 128 <= n <= 191:
            return -1
        elif 1 <= state <= 3:
            state -= 1
        elif (state == 4 and n>=160) or (state==5 and n<=159):
            state = 1
        elif (state == 6 and n>=144) or (state==7 and n<=143):
            state = 2
        else:
            return -1
    return state


class Wire:
    """Fixed, context-free output alphabet for serving. No semantic repair."""
    def __init__(self,codec,device='cpu'):
        table = [[utf8_after(s,b) for b in codec.vocabulary]+[-1]*(V-LIMIT) for s in range(8)]
        self.table = table
        t = torch.tensor(table,dtype=torch.int8,device=device)
        # Every single byte exists. Reserve enough future positions for the
        # worst case where all remaining continuations need singletons.
        needed = torch.tensor([0,1,2,3,2,2,3,3],device=device)[t.clamp_min(0).long()]
        self.content = torch.stack([(t>=0)&(needed<n) for n in range(5)])

    def legal(self,state,remaining,tokens,can_read,field):
        request = bool(can_read and tokens and tokens[0]==READ)
        reserve = (3 if field is None else 1) if request else 0
        result = self.content[max(0,min(4,remaining-reserve)),state].clone()
        if state==0:
            if request and field is None:
                result[FORM]=len(tokens)>1 and remaining>=3
            elif request:
                result[END]=len(tokens)>field+1
            else:
                result[END]=True
                result[READ]=can_read and not tokens and remaining>=5
        return result


@dataclass(frozen=True)
class Step:
    token: int
    logp: float
    unconstrained: int
    gate: float
    copy_share: float
    address: int
    address_share: float


@dataclass(frozen=True)
class Emission:
    text: str
    ids: tuple[int,...]
    stop: str
    valid_utf8: bool
    prompt_length: int
    trace: tuple[Step,...]

    @property
    def nats(self):
        return -math.fsum(s.logp for s in self.trace)


class Decoder:
    """A frozen fast path for weights with a shared vocabulary and optional address head."""
    def __init__(self,model,codec,address:AddressHead|None=None,*,compact=False):
        if model.training or (address is not None and address.training):
            raise ValueError('Use evaluation weights for inference')
        if model.cfg.vocabulary != V:
            raise ValueError('Incompatible symbol space')
        self.model=model
        self.codec=codec
        self.address=address
        self.device=next(model.parameters()).device
        self.compact=compact and bool(model.cfg.tail)
        # In compact mode never materialize the expanded rare subtable.
        with torch.no_grad():
            self.keys=None if self.compact else model.dic()
        self._wire=None

    @property
    def wire(self):
        if self._wire is None:
            self._wire=Wire(self.codec,self.device)
        return self._wire

    def embed(self,ids):
        d=self.model.dic
        if not self.compact:
            return F.embedding(ids,self.keys)
        j=d.unpack[ids]
        common=d.main.shape[0]
        a=F.embedding(j.clamp(max=common-1),d.main)
        b=F.embedding((j-common).clamp_min(0),d.small) @ d.projection
        return torch.where((j<common).unsqueeze(-1),a,b)

    def readout(self,h):
        if not self.compact:
            return F.linear(h,self.keys)
        d=self.model.dic
        a=F.linear(h,d.main)
        b=F.linear(F.linear(h,d.projection),d.small)
        return torch.cat((a,b),dim=-1).index_select(-1,d.unpack)

    def hidden(self,ids,cache):
        if not self.compact:
            return self.model.states(ids,self.keys,cache)
        first=0 if not cache else cache[0][0].size(2)
        if first+ids.shape[1]>self.model.cfg.context:
            raise ValueError('Prompt exceeds the model window')
        x=self.embed(ids)
        cs=self.model.cs[:,first:first+ids.shape[1]]
        for i,j in enumerate(self.model.route):
            x=self.model.layers[j](x,cs,cache,i)
        return self.model.out_norm(x)

    @torch.inference_mode()
    def generate(self,prefix,available=None,*,limit=128,temperature=0.,top_p=.92,seed=0,
                 wire=False,requests=False,notify:Callable|None=None):
        """One exact unpadded input. Memory never includes generated symbols."""
        room=self.model.cfg.context-len(prefix)+1
        if not prefix or room<1:
            raise ValueError('Prompt must fit in the available model window')
        if type(limit) is not int or limit<=0 or not 0<=temperature<=3 or not 0<top_p<=1:
            raise ValueError('Invalid stopping or sampling settings')
        if any(type(i) is not int or not 0<=i<V for i in prefix):
            raise ValueError('Invalid input symbol')
        if available is not None and (len(available)!=len(prefix) or
                any(f and a>=LIMIT for a,f in zip(prefix,available))):
            raise ValueError('Only ordinary input symbols may be copied')
        rng=torch.Generator(device=self.device).manual_seed(seed)
        src=torch.tensor([prefix],device=self.device,dtype=torch.long)
        history={}
        h=self.hidden(src,history)
        pointer=self.address if available is not None and any(available) else None
        if pointer is not None:
            addresses=pointer.key(h)
            flags=torch.tensor([available],device=self.device,dtype=torch.bool)
        tokens=[]
        trace=[]
        event='cap' if limit<=room else 'context'
        state=0
        boundary=None
        n=min(limit,room)
        for j in range(n):
            logits=self.readout(h[:,-1])
            if pointer is not None:
                d=pointer.step(h[:,-1],addresses,logits,src,flags)
                p=d.probability[0]
                lp=p.log()
            else:
                lp=stable(logits[0]).log_softmax(-1)
            raw=lp.argmax()
            score=lp
            if wire:
                legal=self.wire.legal(state,n-j,tokens,requests,boundary)
                score=lp.masked_fill(~legal,-torch.inf)
            if temperature>0.:
                weights,order=(score/temperature).softmax(-1).sort(descending=True)
                mass=weights.cumsum(0)-weights
                rank=torch.multinomial(weights.masked_fill(mass>=top_p,0.),1,generator=rng)
                pick=order.gather(0,rank)[0]
            else:
                pick=score.argmax() if wire else raw
            i=pick.item()
            if pointer is None:
                gate,share,pos,top=0.,0.,-1,0.
            else:
                part,pos,top=d.contributions(src,pick.view(1))
                gate,share,pos,top=d.gate.item(),part.item(),pos.item(),top.item()
            item=Step(i,lp[i].item(),raw.item(),gate,share,pos,top)
            if not math.isfinite(item.logp):
                raise ArithmeticError('Non-finite symbol distribution')
            tokens.append(i)
            trace.append(item)
            if notify is not None:
                notify(item)
            if i==END:
                event='eos'
                break
            if i==FORM:
                boundary=j
            if i<LIMIT:
                if wire:
                    state=self.wire.table[state][i]
            elif not (requests and (i==READ and j==0 or i==FORM and tokens[0]==READ)):
                event='control'
                break
            if j+1<n:
                h=self.hidden(pick.reshape(1,1),history)
        ordinary=[i for i in tokens if i<LIMIT]
        try:
            text=self.codec.decode(ordinary)
            valid=True
        except UnicodeError:
            text=self.codec.decode(ordinary,errors='replace')
            valid=False
        return Emission(text,tuple(tokens),event,valid,len(prefix),tuple(trace))
