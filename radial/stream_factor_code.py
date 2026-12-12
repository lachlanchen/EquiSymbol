"""An exact, factored carrier for large orthogonal alphabets.

An address a = u*n + v selects the outer product H[u] x H[v] of two signed
Walsh rows of length n. Pair each product with its negative. The expanded row
is balanced and has the usual equal distance. Only the two factors cross the
wire, with a bounded-distance decoder on each. The concatenated factors alone
do *not* have constant distance. Channels for public content exclude roles.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import isqrt

import numpy as np


@dataclass(frozen=True)
class Recovery:
    ids: tuple[int,...]
    errors: tuple[tuple[int,int],...]


def spectrum(x):
    """Unnormalized row transform on the last axis using exact signed sums."""
    n=x.shape[-1]
    if n<2 or n&(n-1):
        raise ValueError('Transform width must be a power of two')
    z=np.array(x,dtype='i4',order='C',copy=True)
    step=1
    while step<n:
        t=z.reshape(-1,n//(2*step),2,step)
        a=t[:,:,0].copy()
        t[:,:,0]+=t[:,:,1]
        np.subtract(a,t[:,:,1],out=t[:,:,1])
        step*=2
    return z


class Factors:
    """Two explicit bit strings, recovered before an address can be used."""
    def __init__(self,legal,extent=None):
        if type(legal)!=int or not 1<=legal<=2**20:
            raise ValueError('Unsupported alphabet')
        size=1 << max(6,((legal-1).bit_length()+1)//2*2) if extent is None else extent
        if type(size)!=int or not max(legal,64)<=size<=2**20 or size&(size-1) or isqrt(size)**2!=size:
            raise ValueError('Use a power of four large enough for the trained vocabulary')
        self.legal=legal
        self.extent=size
        self.side=isqrt(size)
        self.columns=np.arange(self.side,dtype='i4')
        self.parity=np.array([n.bit_count()&1 for n in range(self.side)],dtype='u1')
        self.stride=self.side//4

    def pack(self,ids):
        ids=tuple(ids)
        if len(ids)>131072 or any(type(x)!=int or x<0 or x>=self.legal for x in ids):
            raise ValueError('Unassigned or protected action')
        if not ids:
            return b''
        out=bytearray()
        for i in range(0,len(ids),1024):
            addresses=np.asarray(ids[i:i+1024],dtype='i4')
            digits=np.stack((addresses//self.side,addresses%self.side),axis=1)
            rows=self.parity[digits[:,:,None]&self.columns]
            out.extend(np.packbits(rows,axis=-1,bitorder='big').tobytes())
        return bytes(out)

    def recover(self,data):
        if (not isinstance(data,bytes) or len(data)%self.stride or
                len(data)>131072*self.stride):
            raise ValueError('Malformed orthogonal carrier')
        holders=np.frombuffer(data,'u1').reshape(-1,2,self.side//8)
        result=[]
        errors=[]
        for i in range(0,len(holders),256):
            group=np.unpackbits(holders[i:i+256],axis=-1,bitorder='big')
            m=spectrum(1-2*group.astype('i4'))
            estimated=m.argmax(-1)
            changes=(self.side-m.max(-1))//2
            idx=estimated[:,0]*self.side+estimated[:,1]
            # Distinct factors differ in n/2 places. Reject at equality.
            if (changes*4>=self.side).any() or (idx>=self.legal).any():
                raise ValueError('Too many errors or unassigned code')
            result.extend(idx.tolist())
            errors.extend(map(tuple,changes.tolist()))
        return Recovery(tuple(result),tuple(errors))

    def expanded(self,idx):
        parts=np.unpackbits(np.frombuffer(self.pack((idx,)),'u1')).reshape(2,self.side)
        terms=np.bitwise_xor.outer(*parts).reshape(-1)
        return np.stack((terms,1-terms),axis=1).reshape(-1)

    def pass_through(self,ids):
        sent=tuple(ids)
        packet=self.pack(sent)
        got=self.recover(packet)
        if got.ids!=sent or any(a or b for a,b in got.errors):
            raise RuntimeError('Local address carrier corrupted')
        return got.ids,packet


@dataclass(frozen=True)
class PublicWire:
    addresses: tuple[int,...]
    packed: bytes
    alphabet: int
    extent: int

    def summary(self):
        return dict(legal=self.alphabet,extent=self.extent,count=len(self.addresses),
                    packed_bytes=len(self.packed),packed_sha256=hashlib.sha256(self.packed).hexdigest())


class VisualChannel:
    """A generated action is a glyph sequence before it becomes a feedback ID."""
    def __init__(self,alphabet):
        self.alphabet=alphabet
        self.factors=Factors(len(alphabet.words))

    def text(self,s):
        visual=self.alphabet.spelling.render(s.encode())
        return self.input(visual)

    def input(self,visual):
        s=self.alphabet.spelling.bytes(visual).decode(errors='strict')
        return self.relay(self.alphabet.encode(s))

    def relay(self,ids):
        restored,packet=self.factors.pass_through(ids)
        return PublicWire(restored,packet,self.factors.legal,self.factors.extent)

    def feedback(self,i):
        image=self.alphabet.action(i)
        # A visible user-provided control cannot cross this boundary.
        id_from_ink=self.alphabet.address(image)
        return self.relay((id_from_ink,)).addresses[0]
