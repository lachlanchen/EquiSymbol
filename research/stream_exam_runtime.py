"""Frozen native and MiniMind inference. No reference answers or metric functions."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import math
import torch
from torch.nn import functional as F

from radial.stream_batch import Parallel,Prompt
from radial.stream_decoding import Decoder
from radial.stream_codec import LIMIT
from research.stream_exam_kit import MINI


def bounded(lengths,*,positions=12288,max_batch=64):
    """Stable length buckets. Every input is scored, including final partials."""
    order=sorted(range(len(lengths)),key=lengths.__getitem__)
    batch=[]
    for i in order:
        n=lengths[i]
        if n<1 or n>positions:
            raise ValueError('Outside batch budget')
        if (len(batch)+1)*n>positions or len(batch)>=max_batch:
            yield batch
            batch=[]
        batch.append(i)
    if batch:
        yield batch


def mini_answers(system,prompts,limit):
    """The original model has a different template, vocabulary and KV layout."""
    net=system.net
    codec=system.codec
    device=next(net.parameters()).device
    size=len(prompts)
    n=max(map(len,prompts))
    x=torch.tensor([[0]*(n-len(p))+list(p) for p in prompts],device=device,dtype=torch.long)
    mask=torch.arange(n,device=device)[None,:]>=torch.tensor([n-len(p) for p in prompts],device=device)[:,None]
    ids=[[] for _ in prompts]
    logps=[[] for _ in prompts]
    closed=[False]*size
    past=None
    for step in range(limit):
        r=net(x,attention_mask=mask,past_key_values=past,use_cache=True,logits_to_keep=1)
        lp=r.logits[:,-1].float().log_softmax(1)
        values,pick=lp.max(1)
        for i,(k,u) in enumerate(zip(pick.tolist(),values.tolist())):
            if closed[i]:
                continue
            if not math.isfinite(u):
                raise ArithmeticError('Nonfinite MiniMind response')
            ids[i].append(k)
            logps[i].append(u)
            closed[i]=k==codec.end
        if all(closed):
            break
        x=pick[:,None]
        past=r.past_key_values
        mask=F.pad(mask,(0,1),value=True)
    out=[]
    for k,done,s in zip(ids,closed,logps):
        text=codec.decode(k[:-1] if done else k)
        out.append(dict(text=text,valid_utf8='\ufffd' not in text,
                         stop='eos' if done else 'cap',ids=k,logps=s))
    return out


def prompt(ids):
    return Prompt.make(ids,[k<LIMIT for k in ids])


def native_reply(h,details):
    v=dict(text=h.text,valid_utf8=h.valid_utf8,stop=h.stop,ids=list(h.ids),
           logps=[g.logp for g in h.trace])
    if details:
        v['trace']=[asdict(t) for t in h.trace]
    return v


class Evaluation:
    def __init__(self,system,channel=None):
        self.system=system
        self.net=system.net
        self.device=next(self.net.parameters()).device
        self.external=system.name==MINI
        if self.net.training:
            raise ValueError('Evaluation mode required')
        if self.external:
            self.decoder=None
        else:
            self.decoder=Parallel(self.net,system.codec,system.head,channel=channel)

    def run(self,items,n,*,requests=False,details=False):
        if self.external:
            if requests:
                raise ValueError('MiniMind has no address protocol')
            return mini_answers(self.system,items,n)
        data=[x if isinstance(x,Prompt) else prompt(x) for x in items]
        emitted=self.decoder.many(data,limit=n,requests=requests,wire=False)
        return [native_reply(h,details) for h in emitted]

    @torch.inference_mode()
    def free(self,rows,n,*,requests=False,details=False,positions=8192,max_batch=48):
        out=[None]*len(rows)
        widths=[len(i.ids if isinstance(i,Prompt) else i) for i in rows]
        for ids in bounded(widths,positions=positions,max_batch=max_batch):
            replies=self.run([rows[i] for i in ids],n,requests=requests,details=details)
            for j,u in zip(ids,replies,strict=True):
                out[j]=u
        return out

    @torch.inference_mode()
    def continued(self,inputs):
        """Plain language scores with no addressable positions or role cues."""
        base=[len(x) for x,y in inputs]
        seq=[x+y[:-1] for x,y in inputs]
        n=max(map(len,seq))
        if not all(base) or any(not y for x,y in inputs) or n>1024:
            raise ValueError('Missing context or answer')
        z=torch.tensor([q+[0]*(n-len(q)) for q in seq],device=self.device,dtype=torch.long)
        # Right padding can never enter a scored causal prefix.
        starts=torch.tensor(base,device=self.device)-1
        ends=torch.tensor([len(p) for p in seq],device=self.device)
        j=torch.arange(n,device=self.device)
        take=(j[None,:]>=starts[:,None]) & (j[None,:]<ends[:,None])
        if self.external:
            h=self.net.model(z,use_cache=False)[0]
            project=self.net.lm_head
        else:
            d=self.net.dic()
            h=self.net.states(z,keys=d)
            def project(x):
                return F.linear(x,d)
        h=h[take]
        truth=torch.tensor([k for x,y in inputs for k in y],device=self.device)
        if len(truth)!=len(h):
            raise ValueError('Wrong number of scored suffixes')
        parts=[]
        for u,w in zip(h.split(4096),truth.split(4096),strict=True):
            parts.append(F.cross_entropy(project(u).float(),w,reduction='none'))
        scores=torch.cat(parts)
        if not scores.isfinite().all():
            raise ArithmeticError('Nonfinite continuation')
        return [math.fsum(t.tolist()) for t in scores.cpu().split([len(y) for x,y in inputs])]

    @torch.inference_mode()
    def plain(self,records):
        indexed=[(i,row['base'],option) for i,row in enumerate(records) for option in row['parts']]
        found=[None]*len(indexed)
        lengths=[len(x)+len(y)-1 for i,x,y in indexed]
        for seq in bounded(lengths,positions=24576,max_batch=128):
            values=self.continued([(indexed[j][1],indexed[j][2]) for j in seq])
            for j,v in zip(seq,values,strict=True):
                found[j]=v
        tree=[[] for _ in records]
        for (i,_,_),score in zip(indexed,found,strict=True):
            tree[i].append(score)
        return tree

    @torch.inference_mode()
    def single_cost(self,x,y):
        seq=torch.tensor([x+y[:-1]],dtype=torch.long,device=self.device)
        out=self.net(seq,use_cache=False).logits if self.external else self.net(seq)
        lp=out[0,len(x)-1:].float().log_softmax(-1)
        return -math.fsum(lp[torch.arange(len(y),device=self.device),y].tolist())

    @torch.inference_mode()
    def single(self,prefix,n):
        if self.external:
            v=[]
            for j in range(n):
                z=torch.tensor([list(prefix)+v],device=self.device,dtype=torch.long)
                next_id=int(self.net(z,use_cache=False,logits_to_keep=1).logits[0,-1].argmax())
                v.append(next_id)
                if next_id==self.system.codec.end:
                    break
            return v
        pack=prefix if isinstance(prefix,Prompt) else prompt(prefix)
        independent=Decoder(self.net,self.system.codec,self.system.head,compact=True)
        reply=independent.generate(pack.ids,pack.available,limit=n,wire=False)
        return list(reply.ids)
