"""Schedule-invariant CPU projections for the packed glyph assistant."""
from __future__ import annotations

import ctypes
from pathlib import Path
import tempfile
import subprocess
import torch
from torch import nn
import torch.nn.functional as F

from radial.stream_language import rotate
from radial.stream_precision import PackedLM,PackedDecoder,SOURCES,FLAG
from radial.stream_shelf import file_hash


def _inputs(*arrays):
    if any(a.device.type!='cpu' or a.dtype!=torch.float32 or a.is_neg() or a.requires_grad
            for a in arrays):
        raise ValueError('Expected CPU inference tensors in float32')
    return tuple(x.contiguous() for x in arrays)


class Causal:
    """One compiled handle. Closes over no model or recorded prompt."""
    def __init__(self):
        with tempfile.TemporaryDirectory(prefix='es-causal-') as out:
            path=Path(out)/'causal.so'
            subprocess.run(['g++',*FLAG,str(SOURCES/'stream_causal.cpp'),'-o',str(path)],
                          check=True,timeout=90)
            self.sha256=file_hash(path)
            self.lib=ctypes.CDLL(str(path))
            for name,i,t in (('stream_project',4,3),('stream_attn',6,4)):
                func=getattr(self.lib,name)
                func.argtypes=[ctypes.c_int]*i+[ctypes.c_void_p]*t
                func.restype=ctypes.c_int

    def project(self,x,table,reverse=False):
        if table.ndim!=2 or not x.ndim:
            raise ValueError('Invalid projection shape')
        r,d=table.shape
        k,m=(d,r) if reverse else (r,d)
        if x.shape[-1]!=k or not k or not 1<=x.numel()//k<=131072 or r>2048 or d>4096:
            raise ValueError('Projection shape mismatch')
        x,table=_inputs(x,table)
        out=x.new_empty((*x.shape[:-1],m))
        if self.lib.stream_project(x.numel()//k,r,d,int(reverse),x.data_ptr(),table.data_ptr(),out.data_ptr()):
            raise ValueError('Unsupported projection')
        return out

    def attention(self,q,k,v):
        if q.ndim!=4 or k.ndim!=4 or k.shape!=v.shape:
            raise ValueError('Invalid attention shape')
        b,h,n,d=q.shape
        t,g,m,r=k.shape
        if t!=b or r!=d or not g or h%g or n>m or max(m,n)>8192:
            raise ValueError('Attention dimensions do not agree')
        q,k,v=_inputs(q,k,v)
        out=torch.empty_like(q,memory_format=torch.contiguous_format)
        if self.lib.stream_attn(b,h,g,n,m,d,q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr()):
            raise ValueError('Unsupported attention configuration')
        return out


def step(x,cs,cache,i,layer,causal):
    batch,n,width=x.shape
    projection=layer.qkv(layer.attention_norm(x)).view(batch,n,-1,layer.dim)
    q,k,v=projection.split([layer.heads,layer.kv,layer.kv],2)
    q=rotate(q,cs).transpose(1,2)
    k=rotate(k,cs).transpose(1,2)
    v=v.transpose(1,2)
    if cache is not None:
        if i in cache:
            old_k,old_v=cache[i]
            k=torch.cat((old_k,k),2)
            v=torch.cat((old_v,v),2)
        cache[i]=(k,v)
    y=causal.attention(q,k,v)
    x=x+layer.output(y.transpose(1,2).reshape(batch,n,width))
    gate,value=layer.gate_and_value(layer.ff_norm(x)).chunk(2,-1)
    return x+layer.down(F.silu(gate)*value)


class ConsistentDecoder(PackedDecoder):
    def __init__(self,model,codec,address=None,*,causal=None,projection=True,attention=True):
        super().__init__(model,codec,address)
        if not isinstance(model,PackedLM):
            raise ValueError('Only use a packed model')
        self.ops=causal or Causal()
        self.projection=projection
        self.attention=attention

    def embed(self,ids):
        if not self.projection:
            return super().embed(ids)
        d=self.model.dic
        idx=d.unpack[ids]
        j=d.main.m
        a=d.main.embed(idx.clamp(max=j-1))
        # Project only actually requested rare keys.
        rare=idx>=j
        if rare.any():
            a[rare]=self.ops.project(d.small.embed(idx[rare]-j),d.projection)
        return a

    def readout(self,h):
        if not self.projection:
            return super().readout(h)
        d=self.model.dic
        low=self.ops.project(h,d.projection,reverse=True)
        scores=torch.cat((d.main(h),d.small(low)),-1)
        return scores.index_select(-1,d.unpack)

    def hidden(self,ids,cache,trace=None):
        start=0 if not cache else cache[0][0].size(2)
        if ids.ndim!=2 or ids.size(1)<=0 or start+ids.shape[1]>self.model.cfg.context:
            raise ValueError('Invalid prompt for the model context')
        x=self.embed(ids)
        if trace is not None:
            trace('input',x)
        cs=self.model.cs[:,start:start+ids.shape[1]]
        for i,j in enumerate(self.model.route):
            layer=self.model.layers[j]
            x=step(x,cs,cache,i,layer,self.ops) if self.attention else layer(x,cs,cache,i)
            if trace is not None:
                trace('block_'+str(i),x)
        x=self.model.out_norm(x)
        if trace is not None:
            trace('out',x)
        return x
