"""Causal variable-length training with explicit episode boundaries and no teacher model."""
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_language import rotate
from radial.stream_pointer import combine,stable
from research.stream_packs import Packed


CHUNK=64


def packed_hidden(net,batch,keys,*,fused=True):
    """Return final states in packed order. Use ordinary PyTorch on CPU."""
    x=F.embedding(batch.ids,keys)
    n=len(x)
    cs=net.cs.index_select(1,batch.positions).contiguous()
    flash=x.is_cuda and fused
    if flash:
        from torch.nn.attention.varlen import varlen_attn
        from research.stream_kernels import _SwiGLU,_Rotary
    if not flash:
        # Dense on a small CPU example. For large reference runs use
        # separate() below to avoid a dense square matrix over the pack.
        ix=torch.arange(n,device=x.device)
        shifted=(ix[:,None]-ix[None,:])
        mask=(shifted>=0)&(shifted<=batch.positions[:,None])
    for j in net.route:
        layer=net.layers[j]
        qkv=layer.qkv(layer.attention_norm(x)).reshape(1,n,-1,layer.dim)
        sizes=(layer.heads,layer.kv,layer.kv)
        if flash:
            z=_Rotary.apply(qkv,cs,layer.heads+layer.kv)
            q,k,v=z[0].split(sizes,1)
            attn=varlen_attn(q,k,v,batch.cumulative,batch.cumulative,net.cfg.context,
                            net.cfg.context,window_size=(-1,0))
        else:
            q,k,v=qkv[0].split(sizes,1)
            angles=cs.to(q.dtype)
            q=rotate(q,angles).transpose(0,1)
            k=rotate(k,angles).transpose(0,1)
            v=v.transpose(0,1)
            attn=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                        enable_gqa=layer.kv!=layer.heads).transpose(0,1)
        x=x+layer.output(attn.reshape(n,-1))
        pair=layer.gate_and_value(layer.ff_norm(x))
        if flash:
            activation=_SwiGLU.apply(pair)
        else:
            gate,val=pair.chunk(2,-1)
            activation=F.silu(gate)*val
        x=x+layer.down(activation)
    return net.out_norm(x)


def blocked_similarity(query,keys,context,chunk=CHUNK):
    """For row i, columns are [block_start-context, block_start+chunk)."""
    n,rank=keys.shape
    if n%chunk or query.shape!=keys.shape:
        raise ValueError('A pack needs a whole number of address blocks')
    previous=F.pad(keys,(0,0,context,0)).unfold(0,context+chunk,chunk)
    return torch.bmm(query.reshape(-1,chunk,rank),previous).reshape(n,context+chunk)


def open_memory(scores,gate,nll,batch,context,chunk,rank):
    n=len(nll)
    y=batch.targets
    row=torch.arange(n,device=scores.device)
    col=torch.arange(context+chunk,device=scores.device)
    distance=context+(row%chunk)[:,None]-col[None,:]
    index=row[:,None]-distance
    in_bounds=(distance>=0)&(distance<=batch.positions[:,None])
    eligible=in_bounds & batch.available[index.clamp_min(0)] & (y>=0)[:,None]
    match=batch.ids[index.clamp_min(0)]==y[:,None]
    result=combine(nll,gate,stable(scores)*(rank**-.5),eligible,match)
    return result.masked_fill(y<0,0.)


def costs(net,address,batch,*,fused=True,chunk=CHUNK):
    keys=net.dic()
    states=packed_hidden(net,batch,keys,fused=fused)
    fast=states.is_cuda and fused
    if fast:
        from research.stream_address_kernels import categorical,marginal
        nll=categorical(states,keys,batch.targets)
    else:
        nll=F.cross_entropy(stable(F.linear(states,keys)),batch.targets,ignore_index=-100,reduction='none')
    if address is None:
        return nll,nll
    gate=address.gate(states).squeeze(1).contiguous()
    scores=blocked_similarity(address.query(states),address.key(states),net.cfg.context,chunk)
    args=(scores,gate,nll,batch,net.cfg.context,chunk,address.rank)
    return (marginal(*args) if fast else open_memory(*args)),nll


def separate(net,address,batch):
    """Unpadded independent teacher forcing. No blocked scores or fused losses."""
    bounds=batch.cumulative.tolist()
    keys=net.dic()
    assisted=[]
    conventional=[]
    hs=[]
    for a,b in zip(bounds,bounds[1:]):
        ids=batch.ids[a:b].long().unsqueeze(0)
        labels=batch.targets[a:b].unsqueeze(0)
        hidden=net.states(ids,keys)
        hs.append(hidden.squeeze(0))
        logits=F.linear(hidden,keys)
        if address is None:
            plain=F.cross_entropy(stable(logits[0]),labels[0],ignore_index=-100,reduction='none')
            assisted.append(plain)
            conventional.append(plain)
        else:
            mix,plain=address.reference(hidden,logits,labels,ids,batch.available[a:b][None])
            assisted.append(mix[0])
            conventional.append(plain[0])
    return torch.cat(assisted),torch.cat(conventional),torch.cat(hs)


def weighted(mixture,plain,weights,divisor,enabled):
    raw=(.8*mixture+.2*plain) if enabled else plain
    return (raw*weights).sum()/divisor


class AssistantFit(nn.Module):
    def __init__(self,language,address,*,fast=True):
        super().__init__()
        self.language=language
        self.address=address
        self.fast=fast

    def forward(self,batch:Packed,divisor):
        mix,raw=costs(self.language,self.address,batch,fused=self.fast)
        obj=weighted(mix,raw,batch.weight,divisor,self.address is not None)
        return obj,torch.stack((mix.detach().sum(),raw.detach().sum()))
