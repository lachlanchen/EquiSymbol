"""Balanced orthogonal sign streams for inspection, intervention and error correction.

The sign matrix is implicit. The ordinary path applies its exact inverse by
symbol address. The opt-in binary format is intentionally redundant.
"""
import base64
import binascii
from dataclasses import dataclass

import numpy as np

from radial.stream_codec import V,LIMIT

if V<2 or V&(V-1) or V%4:
    raise ValueError('Balanced binary symbols need a power of two, at least four')
SIZE=2*V
BYTES=SIZE//8
CAP=1024
CODE='walsh-pairs-14/v1'
PARITY=np.array([n.bit_count()&1 for n in range(V)],dtype=np.uint8)
COLS=np.arange(V,dtype=np.uint16)


@dataclass(frozen=True)
class Restored:
    ids: tuple
    changes: tuple


def codewords(addresses):
    """A 0 bit denotes +1. Successive pairs have opposite signs."""
    if any(type(i)!=int or i<0 or i>=V for i in addresses):
        raise ValueError('Invalid codeword index')
    index=np.asarray(addresses,dtype=np.uint16).reshape(-1,1)
    bits=PARITY[index&COLS]
    return np.stack([bits,1-bits],axis=2).reshape(len(index),SIZE)


def correlate(bits):
    """All V signed correlations with a word in O(V log V) integer operations."""
    n=len(bits)
    if bits.shape!=(n,SIZE) or np.any((bits!=0)&(bits!=1)):
        raise ValueError('Expected binary rows')
    x=bits.astype(np.int32)
    x=2*(x[:,1::2]-x[:,::2])
    # A butterfly stage sums and differences rows at distance d.
    d=1
    while d<V:
        pair=x.reshape(n,V//(2*d),2,d)
        a=pair[:,:,0].copy()
        pair[:,:,0]+=pair[:,:,1]
        np.subtract(a,pair[:,:,1],out=pair[:,:,1])
        d*=2
    return x


def encode(ids):
    """Ordinary content only. Roles are controlled by the surrounding model."""
    values=list(ids)
    if len(values)>CAP or any(type(i)!=int or i<0 or i>=LIMIT for i in values):
        raise ValueError('Expected at most 1,024 content symbols')
    return b''.join(np.packbits(codewords(values[i:i+32]),axis=1).tobytes()
                    for i in range(0,len(values),32))


def decode(packed):
    """Bounded-distance decode. Only accept a word strictly inside a decoding ball."""
    if not isinstance(packed,(bytes,bytearray)) or len(packed)%BYTES or len(packed)>CAP*BYTES:
        raise ValueError('Corrupt symbol packet')
    ids=[]
    corrections=[]
    records=np.frombuffer(packed,np.uint8).reshape(-1,BYTES)
    for i in range(0,len(records),32):
        values=correlate(np.unpackbits(records[i:i+32],axis=1))
        who=values.argmax(1)
        d=(SIZE-values[np.arange(len(who)),who])//2
        if (2*d>=V).any() or (who>=LIMIT).any():
            raise ValueError('Uncorrectable symbol or reserved index')
        ids.extend(who.tolist())
        corrections.extend(d.tolist())
    return Restored(tuple(ids),tuple(corrections))


def packet(stream):
    return {'format':CODE,'alphabet':stream.alphabet,
            'words':base64.b64encode(encode(stream.ids)).decode('ascii')}


def unpack(obj,codec):
    if not isinstance(obj,dict) or set(obj)!={'format','alphabet','words'}:
        raise ValueError('Expected one complete symbol packet')
    if obj['format']!=CODE or obj['alphabet']!=codec.sha:
        raise ValueError('Different code or symbol table')
    if not isinstance(obj['words'],str) or len(obj['words'])>4*((CAP*BYTES+2)//3):
        raise ValueError('Oversized symbol packet')
    try:
        return decode(base64.b64decode(obj['words'],validate=True))
    except binascii.Error as e:
        raise ValueError('Malformed base64') from e
