"""Single-thread CPU serving with packed int8 or mixed int8/int4 matrices.

All quantized layers have integer buffers and float32 scale buffers. The
matrix-vector kernel consumes the packed bytes without restoring dense
weights. Only the selected inputs are unpacked when looking up embeddings.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import subprocess
import tempfile

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from safetensors import safe_open

from radial.stream_decoding import Decoder
from radial.stream_language import StreamLM,LanguageConfig,frequencies
from radial.stream_shelf import file_hash

SOURCES=Path(__file__).resolve().parent/'cpu'
FRACTIONS=(1.,.94,.88,.82,.76)
TYPES=('int8','mixed')
NAMES=('scalar','avx2','avx-vnni')
FLAG=('-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared')
LINEAR=('qkv','output','gate_and_value','down')


class Dot:
    """Trusted local product code only. No caller-controlled library paths."""
    def __init__(self):
        with tempfile.TemporaryDirectory(prefix='es-dot-') as tmp:
            lib=Path(tmp)/'stream_dot.so'
            subprocess.run(['g++',*FLAG,str(SOURCES/'stream_dot.cpp'),'-o',str(lib)],
                           timeout=90,check=True)
            self.sha256=hashlib.sha256(lib.read_bytes()).hexdigest()
            self.lib=ctypes.CDLL(str(lib))
            self.lib.stream_cpu.argtypes=[]
            self.lib.stream_cpu.restype=ctypes.c_int
            self.kernel=self.lib.stream_dot
            self.kernel.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*5
            self.kernel.restype=ctypes.c_int
        self.cpu=self.lib.stream_cpu()
        if not 0<=self.cpu<len(NAMES):
            raise RuntimeError('Unknown CPU path')
        self.backend=NAMES[self.cpu]

    def __call__(self,x,sx,w,sw,bits,*,cpu=None):
        if cpu is None:
            cpu=self.cpu
        if type(cpu)!=int or not 0<=cpu<=self.cpu or bits not in (4,8):
            raise ValueError('Invalid CPU selection or weight bit width')
        if x.ndim!=2 or w.ndim!=2:
            raise ValueError('Expected activation and weight matrices')
        n,k=x.shape
        m,l=w.shape
        g=k//64 if bits==4 else 1
        if (not 1<=k<=65536 or k%64 or l*8!=k*bits or not 1<=n<=131072 or
                not 1<=m<=131072 or n*m>128*1024*1024 or sx.shape!=(n,g) or sw.shape!=(m,g)):
            raise ValueError('Invalid kernel shape')
        xs=(x,sx,w,sw)
        types=(torch.int8,torch.float32,torch.uint8 if bits==4 else torch.int8,torch.float32)
        if any(t.dtype!=dtype or t.device.type!='cpu' or not t.is_contiguous() or t.is_neg()
               for t,dtype in zip(xs,types,strict=True)):
            raise ValueError('Expected contiguous CPU weights, scales and activations')
        out=torch.empty((n,m),dtype=torch.float32,device='cpu')
        code=self.kernel(cpu,bits,n,m,k,*(t.data_ptr() for t in (*xs,out)))
        if code!=0:
            raise ValueError('CPU kernel rejected arguments')
        return out


def matrix_size(m,k):
    if not 1<=m<=131072 or not 1<=k<=65536 or k%64:
        raise ValueError('Packed matrices use whole groups of 64')


def quantize(x,magnitude=127,clip=1.):
    """Symmetric quantization over the final axis. Zero groups have unit scale."""
    scale=x.abs().amax(-1,keepdim=True)*clip/magnitude
    scale.masked_fill_(scale==0,1.)
    values=(x/scale).round_().clamp_(-magnitude,magnitude).to(torch.int8)
    return values,scale


def codes4(x):
    """Return two biased signed nibbles per byte, first 32 in the low halves."""
    if x.ndim!=2:
        raise ValueError('Expected a weight matrix')
    m,k=x.shape
    matrix_size(m,k)
    blocks=x.reshape(m,-1,64)
    selected=None
    for a in FRACTIONS:
        codes,scale=quantize(blocks,7,a)
        err=(blocks-codes*scale).square().mean(-1,keepdim=True)
        if selected is None:
            selected=codes,scale,err
        else:
            old,r,loss=selected
            take=err<loss
            selected=torch.where(take,codes,old),torch.where(take,scale,r),torch.minimum(loss,err)
    data,scales,_=selected
    lo,hi=(data+8).to(torch.uint8).chunk(2,dim=-1)
    return (lo|(hi<<4)).reshape(m,k//2).contiguous(),scales.reshape(m,k//64).contiguous()


def packed(weight,bits):
    if (weight.ndim!=2 or weight.dtype!=torch.float32 or weight.device.type!='cpu'
            or bits not in (4,8) or not torch.isfinite(weight).all()):
        raise ValueError('Expected a finite CPU weight matrix')
    matrix_size(*weight.shape)
    x=weight.detach().contiguous()
    if bits==4:
        return codes4(x)
    return quantize(x)


class Packed(nn.Module):
    def __init__(self,m,k,bits,dot,*,source=None):
        super().__init__()
        matrix_size(m,k)
        if bits not in (4,8):
            raise ValueError('Unknown weight format')
        self.bits=bits
        self.m,self.k=m,k
        self.dot=dot
        if source is None:
            q=torch.empty((m,k*bits//8),dtype=torch.int8 if bits==8 else torch.uint8,device='meta')
            s=torch.empty((m,1 if bits==8 else k//64),dtype=torch.float32,device='meta')
        else:
            if tuple(source.shape)!=(m,k):
                raise ValueError('Wrong source matrix')
            q,s=packed(source,bits)
        self.register_buffer('q',q)
        self.register_buffer('scale',s)

    def check(self):
        if (self.q.device.type!='cpu' or not self.q.is_contiguous()
            or not self.scale.is_contiguous() or not torch.isfinite(self.scale).all()
            or (self.scale<=0).any()):
            raise ValueError('Invalid packed data')
        if self.bits==8:
            if (self.q==-128).any():
                raise ValueError('Unexpected weight outside symmetric range')
        elif ((self.q&15)==0).any() or (self.q<16).any():
            raise ValueError('Invalid signed nibble')

    def forward(self,x):
        if (x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim<1
                or x.shape[-1]!=self.k):
            raise ValueError('Expected floating CPU activations')
        axes=(*x.shape[:-1],self.m)
        if self.bits==4:
            a,s=quantize(x.reshape(-1,self.k//64,64))
        else:
            a,s=quantize(x.reshape(-1,self.k))
        return self.dot(a.reshape(-1,self.k),s.reshape(len(a),-1),self.q,self.scale,self.bits).view(axes)

    def embed(self,idx):
        if self.bits!=8:
            raise ValueError('Lookup requires int8 weights')
        return F.embedding(idx,self.q)*F.embedding(idx,self.scale)


class PackedKeys(nn.Module):
    def __init__(self,c,dot,source=None):
        super().__init__()
        self.tail=c.tail
        self.main=Packed(c.vocabulary-c.tail,c.width,8,dot,
                         source=None if source is None else source.main)
        self.small=Packed(c.tail,c.tail_rank,8,dot,
                          source=None if source is None else source.small)
        self.register_buffer('unpack',torch.empty(c.vocabulary,device='meta',dtype=torch.long)
                             if source is None else source.unpack.clone())
        self.register_buffer('projection',torch.empty(c.tail_rank,c.width,device='meta')
                             if source is None else source.projection.detach().clone())

    def embed(self,ids):
        idx=self.unpack[ids]
        j=self.main.m
        a=self.main.embed(idx.clamp(max=j-1))
        b=self.small.embed((idx-j).clamp_min(0))@self.projection
        return torch.where((idx<j).unsqueeze(-1),a,b)

    def forward(self,h):
        scores=torch.cat((self.main(h),self.small(F.linear(h,self.projection))),-1)
        return scores.index_select(-1,self.unpack)


class PackedDecoder(Decoder):
    def __init__(self,model,codec,address=None):
        if not isinstance(model.dic,PackedKeys):
            raise ValueError('Expected a packed dictionary')
        super().__init__(model,codec,address,compact=True)

    def embed(self,ids):
        return self.model.dic.embed(ids)

    def readout(self,h):
        return self.model.dic(h)


class PackedLM(StreamLM):
    def __init__(self,c,mode,dot,source=None):
        if not c.tail or mode not in TYPES or (source is not None and (
                source.cfg!=c or source.training or hasattr(source.dic,'basis') or
                isinstance(source.dic,PackedKeys))):
            raise ValueError('Expected a frozen compact corpus model')
        # Construct original layer identities on meta, then install packed
        # buffers. No allocation of full-weight placeholders at restore time.
        with torch.device('meta'):
            super().__init__(replace(c,tail=0,tail_rank=0))
        self.cfg=c
        self.cs=frequencies(c.width//c.heads,c.context,c.base)
        self.mode=mode
        self.dic=PackedKeys(c,dot,None if source is None else source.dic)
        for i,layer in enumerate(self.layers):
            for label in LINEAR:
                before=getattr(layer,label)
                bits=4 if mode=='mixed' and label in ('gate_and_value','down') else 8
                data=None if source is None else getattr(source.layers[i],label).weight
                setattr(layer,label,Packed(before.out_features,before.in_features,bits,dot,source=data))
        if source is not None:
            base=dict(source.named_parameters())
            self.load_state_dict({k:base[k].detach().clone() for k,_ in self.named_parameters()},
                                 strict=False,assign=True)
        self.eval().requires_grad_(False)

    def states(self,ids,keys=None,cache=None,extra=None):
        if (ids.ndim!=2 or ids.shape[1]==0 or keys is not None
                or extra is not None or self.training):
            raise ValueError('Expected ordinary packed inference')
        start=0 if not cache else cache[0][0].size(2)
        if start+ids.shape[1]>self.cfg.context:
            raise ValueError('Prompt exceeds model window')
        x=self.dic.embed(ids)
        cs=self.cs[:,start:start+ids.shape[1]]
        for i,j in enumerate(self.route):
            x=self.layers[j](x,cs,cache,i)
        return self.out_norm(x)

    def forward(self,ids,*,cache=None,last=False):
        h=self.states(ids,cache=cache)
        return self.dic(h[:,-1:] if last else h)

    def check(self):
        if not torch.equal(self.dic.unpack.sort().values,torch.arange(self.cfg.vocabulary)):
            raise ValueError('Malformed frequency ordering')
        for t in self.state_dict().values():
            if (t.device.type!='cpu' or (t.dtype.is_floating_point and not torch.isfinite(t).all())
                    or not t.is_contiguous()):
                raise ValueError('Corrupt serialized tensor')
        for u in self.modules():
            if isinstance(u,Packed):
                u.check()
        return self

    def save(self,path):
        import json
        self.check()
        meta=dict(format='equisymbol-cpu/1',mode=self.mode,cfg=json.dumps(asdict(self.cfg),sort_keys=True))
        save_file(self.state_dict(),str(path),metadata=meta)

    @classmethod
    def restore(cls,path,expected,dot):
        import json
        if not expected or file_hash(path)!=expected:
            raise ValueError('Wrong packed file digest')
        with safe_open(str(path),framework='pt',device='cpu') as f:
            meta=f.metadata()
        if not meta or meta.get('format')!='equisymbol-cpu/1':
            raise ValueError('Missing format')
        obj=cls(LanguageConfig(**json.loads(meta['cfg'])),meta['mode'],dot)
        tensors=load_file(str(path),device='cpu')
        shape=obj.state_dict()
        if set(tensors)!=set(shape) or any(tensors[k].dtype!=v.dtype or
                tensors[k].shape!=v.shape for k,v in shape.items()):
            raise ValueError('Unexpected serialized tensors')
        obj.load_state_dict(tensors,strict=True,assign=True)
        return obj.check()
