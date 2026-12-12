"""Direct prediction and feedback through balanced Walsh coordinates.

Within each of four blocks the stored rows are Walsh coefficients. The
four-way mixing is applied after the two linear maps. The tied decoder
therefore keeps the original infrequent-key factorization. Coordinate j
of this internal field refers to packed address j; public action addresses
use the saved permutation. The redundant minus partner is implicit.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from radial.stream_actions import Alphabet,Spellings
from radial.stream_codec import V
from radial.stream_decoding import Decoder

N=V//4


def walsh(x):
    """Normalized self-adjoint Walsh transform on the final axis."""
    n=x.shape[-1]
    if n<=0 or n&(n-1) or not torch.is_floating_point(x):
        raise ValueError('Expected a nonempty power-of-two floating dimension')
    result=x
    stride=1
    while stride<n:
        a,b=result.reshape(-1,2,stride).unbind(1)
        result=torch.stack((a+b,a-b),1)
        stride*=2
    return result.reshape(x.shape)*(1/math.sqrt(n))


def mix(x):
    if x.shape[-1]!=V:
        raise ValueError('Invalid code dimension')
    a,b,c,d=x.chunk(4,dim=-1)
    p,q,r,s=a+b,a-b,c+d,c-d
    return torch.cat((p+r,q+s,p-r,q-s),-1)*.5


def _pack(x):
    n,m=x.shape
    blocks=x.reshape(n//N,N,m).transpose(1,2)
    return walsh(blocks.double()).to(x).transpose(1,2).contiguous().reshape(n,m)


def _rows(index,within,signs):
    return signs[index.reshape(-1,1)&within]*(1/math.sqrt(N))


class FieldDecoder(Decoder):
    """Inference-only change of basis. Owns its dictionary in the new basis.

    Conversion consumes an otherwise unused model. To keep a reference
    decoder, make a separate restore or pass a shallow copy of its trunk
    with a private dictionary. No second set of dictionary weights remains.
    """
    def __init__(self,model,codec,tiles,address=None,*,edit=None,observe=None):
        super().__init__(model,codec,address,compact=True)
        d=model.dic
        if (not self.compact or d.main.shape[0]!=N or d.small.shape[0]!=3*N
                or hasattr(d,'basis') or d.main.dtype not in (torch.float32,torch.float64)):
            raise ValueError('A fresh 4096/12288 dictionary at inference precision is required')
        with torch.no_grad():
            for w in (d.main,d.small):
                w.copy_(_pack(w))
        d.basis='packed-orthogonal-v1'
        self.signs=torch.tensor([1-2*(j.bit_count()&1) for j in range(N)],
                                dtype=d.main.dtype,device=self.device)
        self.index=torch.arange(N,device=self.device)
        self.spellings=Alphabet.native(Spellings(tiles),codec)
        self.edit=edit
        self.observe=observe

    def embed(self,ids):
        """Project just the requested Walsh words. No full key matrix."""
        d=self.model.dic
        shape=(*ids.shape,d.main.shape[-1])
        packed=d.unpack[ids].flatten()
        out=d.main.new_empty((len(packed),d.main.shape[-1]))
        tables=(d.main,*d.small.chunk(3))
        for block,arr in enumerate(tables):
            active=torch.where((packed//N)==block)[0]
            if not len(active):
                continue
            v=_rows(packed[active]%N,self.index,self.signs)@arr
            out[active]=v if block==0 else v@d.projection
        return out.reshape(shape)

    def hidden(self,ids,cache):
        # The first call accepts the encoded prompt. The model writes each
        # feedback action in ink and reads it again before the next state.
        if cache:
            ids=torch.tensor([[self.spellings.feedback(a) for a in row]
                              for row in ids.tolist()],device=ids.device,dtype=ids.dtype)
        return super().hidden(ids,cache)

    def field(self,h):
        """Compute coefficients directly. No intermediate array of token logits."""
        d=self.model.dic
        return mix(torch.cat((F.linear(h,d.main),
                   F.linear(F.linear(h,d.projection),d.small)),dim=-1))

    def scores(self,field):
        if field.shape[-1]!=V:
            raise ValueError('Incorrect field width')
        return walsh(field).index_select(-1,self.model.dic.unpack)

    def readout(self,h):
        raw=self.field(h)
        if self.edit is not None:
            replacement=self.edit(raw)
            if (not isinstance(replacement,torch.Tensor) or replacement.shape!=raw.shape
                or replacement.dtype!=raw.dtype or replacement.device!=raw.device
                or not torch.isfinite(replacement).all()):
                raise ValueError('Invalid replacement field')
            raw=replacement
        return self.scores(raw)

    def generate(self,*args,notify=None,**kwargs):
        def record(step):
            # Include the final action which might have no subsequent cache entry.
            image=self.spellings.action(step.token)
            if self.spellings.address(image,internal=True)!=step.token:
                raise RuntimeError('Irreversible generated action')
            if self.observe is not None:
                self.observe(step,image)
            if notify is not None:
                notify(step)
        return super().generate(*args,notify=record,**kwargs)
