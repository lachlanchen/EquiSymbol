"""A padded group transform for a pretrained tied vocabulary.

Rows are grouped only for computation. Adjacent addresses have the same
orthogonal distance as any other pair. Missing groups are never selected.
"""
from __future__ import annotations
import math

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_field import walsh


class PartnerField(nn.Module):
    """An inspectable readout without a second learned vocabulary."""
    def __init__(self,table,slots=128):
        super().__init__()
        if (table.ndim!=2 or not table.dtype.is_floating_point or type(slots)!=int
                or slots<2 or slots>1024 or slots&(slots-1) or table.shape[0]%slots
                or not 0<table.shape[0]<=1048576 or not 0<table.shape[1]<=8192):
            raise ValueError('Expected complete equal-sized power-of-two groups')
        self.entries,self.width=table.shape
        self.slots=slots
        self.groups=self.entries//self.slots
        self.padded=1<<(self.groups-1).bit_length()
        self.dimension=self.slots*self.padded
        self.dtype=table.dtype
        self.precision=torch.float64 if self.dtype==torch.float64 else torch.float32
        # Convert only one chunk at a time. There are no trainable rows for
        # the padding, and no path to the source matrix after this constructor.
        z=torch.empty_like(table,dtype=self.precision,memory_format=torch.contiguous_format)
        with torch.no_grad():
            for block,b in zip(z.split(32*slots),table.split(32*slots),strict=True):
                x=b.reshape(-1,slots,self.width).transpose(1,2).double()
                block.copy_(walsh(x).transpose(1,2).reshape_as(block))
        # This is frozen storage. It represents the original vocabulary.
        self.register_buffer('coeff',z)
        self.register_buffer('phase',torch.tensor([1-2*(i.bit_count()&1) for i in range(slots)],
            device=z.device,dtype=z.dtype))
        self.register_buffer('col',torch.arange(slots,device=z.device))

    def field(self,h):
        if not h.ndim or h.shape[-1]!=self.width:
            raise ValueError('Incompatible decoder width')
        first=F.linear(h.to(self.precision),self.coeff)
        grouped=first.reshape(*first.shape[:-1],self.groups,self.slots)
        full=F.pad(grouped,(0,0,0,self.padded-self.groups))
        return walsh(full.transpose(-1,-2)).transpose(-1,-2).flatten(-2)

    def scores(self,x,*,cast=True):
        if not x.ndim or x.shape[-1]!=self.dimension:
            raise ValueError('Incorrect field shape')
        v=walsh(x)[...,:self.entries]
        return v.to(self.dtype) if cast else v

    def forward(self,h,*,edit=None):
        z=self.field(h)
        if edit is not None:
            altered=edit(z)
            if (not isinstance(altered,torch.Tensor) or altered.shape!=z.shape
                or altered.dtype!=z.dtype or altered.device!=z.device or not altered.isfinite().all()):
                raise ValueError('Expected a finite replacement field')
            z=altered
        return self.scores(z)

    def embed(self,indices):
        if (indices.ndim==0 or not indices.numel() or indices.dtype not in (torch.long,torch.int32)
                or indices.device!=self.coeff.device or (indices<0).any() or (indices>=self.entries).any()):
            raise ValueError('Untrained or invalid address')
        table=self.coeff.reshape(self.groups,self.slots,self.width)
        out=[]
        for batch in indices.reshape(-1).split(96):
            sign=self.phase[batch.unsqueeze(1)&self.col]*(1/math.sqrt(self.slots))
            # Deterministic successive sums avoid a matrix backend reducing
            # a different number of mantissa bits for a one-symbol query.
            values=table.index_select(0,batch//self.slots)
            y=(values*sign.unsqueeze(-1)).sum(1)
            out.append(y.to(self.dtype))
        return torch.cat(out).reshape(*indices.shape,self.width)

    def code(self,idx):
        """One unit-norm branch. Its negative is the paired branch."""
        if type(idx)!=int or not 0<=idx<self.entries:
            raise ValueError('Address outside trained vocabulary')
        w=self.coeff.new_zeros(self.dimension)
        w[idx]=1.
        return walsh(w)


class InputSide(nn.Module):
    """Use the inverse of the same table for model input without a float shadow."""
    def __init__(self,head):
        super().__init__()
        self.head=head
        self.embedding_dim=head.width
        self.num_embeddings=head.entries

    def forward(self,ids):
        return self.head.embed(ids)
