"""Assemble short conversations in independent causal segments on one or two ranks."""
from __future__ import annotations
from dataclasses import dataclass
import mmap
from typing import NamedTuple

from numba import njit
import numpy as np
import torch

from radial.stream_codec import PAD
from radial.stream_dialogue import ID_MASK,ADDRESS,SUPERVISE
from research.stream_episodes import RELEASE,rows,symbols
from research.stream_legend import read,sha
from research.stream_assistant_order import (SCHEDULE,input_files,files,LM,PACK,ACC,L,boundaries,labels)
from research.stream_mixture import PUBLIC as BASE_CARD,authenticate as corpus_check,batch as corpus_batch,data as corpora


class Packed(NamedTuple):
    ids:torch.Tensor
    targets:torch.Tensor
    available:torch.Tensor
    positions:torch.Tensor
    cumulative:torch.Tensor
    weight:torch.Tensor


WEIGHT=np.r_[0.,labels(np.arange(1,L+1))].astype(np.float32)


@dataclass
class Material:
    """Packed representations of the episode index and the original symbols in host memory."""
    bodies:np.ndarray
    offsets:np.ndarray
    widths:np.ndarray
    costs:np.ndarray


def authenticate(schedule):
    if schedule['inputs']!=input_files():
        raise ValueError('Unbound episode preparation')
    for s in read(RELEASE)['sources']:
        for path,digest in s['files'].items():
            if sha(path)!=digest:
                raise ValueError('Modified episode file')
    corpus_check(read(BASE_CARD/'mixture.json'))


def original_blocks(start):
    """Read only the selected starts from the filtered training data."""
    collections=corpora()
    for segment in collections:
        segment.data._mmap.madvise(mmap.MADV_RANDOM)
    raw=np.load(LM,mmap_mode='r')
    raw._mmap.madvise(mmap.MADV_RANDOM)
    given=raw.ravel()[start]
    # Sorted reads are for locality only. Restore the original sampling order.
    index=np.argsort(given)
    values=np.empty((len(start),L+1),np.uint16)
    for section in np.array_split(index,max(1,(len(index)+2047)//2048)):
        values[section]=corpus_batch(collections,given[section])
    assert int(values.max())<=ID_MASK
    values[:,1:] |= SUPERVISE
    return values


def cache_sources(aset,book,blocks=None):
    """Keep one contiguous uint16 view per worker. Do not make another on-disk dataset."""
    fields=np.unique(aset['file'])
    base=np.zeros(len(book['sources']),np.int64)
    q=0
    for j in fields:
        base[j]=q
        q+=len(symbols(book['sources'][int(j)]))
    more=0 if blocks is None else len(blocks)
    bodies=np.empty(q+more*(L+1),np.uint16)
    for j in fields:
        x=symbols(book['sources'][int(j)])
        bodies[base[j]:base[j]+len(x)]=x
    if more:
        bodies[q:]=original_blocks(blocks).ravel()
    offsets=base[aset['file']]+aset['offset']
    widths=aset['n']-1
    costs=aset['loss']
    if more:
        offsets=np.r_[offsets,q+np.arange(more,dtype=np.int64)*(L+1)]
        widths=np.r_[widths,np.full(more,L,np.uint16)]
        costs=np.r_[costs,np.full(more,L,np.uint16)]
    assert np.all(widths<=L) and np.all(costs<=widths) and np.all(costs)
    assert int((offsets+widths).max())<len(bodies)
    return Material(bodies,offsets,widths,costs)


@njit(cache=True)
def assemble(index,bodies,offsets,widths,costs,lookup,length,context):
    """The final item in each segment is a target. Never introduce a boundary label."""
    z=np.empty((5,length),np.int32)
    cu=np.empty(len(index)+length//context+3,np.int32)
    scales=z[4].view(np.float32)
    at=0
    intervals=0
    cu[0]=0
    for num in index:
        p=offsets[num]
        use=widths[num]
        assert num>=0 and p+use<len(bodies) and use<=context and at+use<=length
        w=lookup[costs[num]]
        for j in range(use):
            x=bodies[p+j]
            y=bodies[p+j+1]
            learn=y&SUPERVISE
            z[0,at]=x&ID_MASK
            z[1,at]=(y&ID_MASK) if learn else -100
            z[2,at]=int(bool(x&ADDRESS))
            z[3,at]=j
            scales[at]=w if learn else 0.
            at+=1
        intervals+=1
        cu[intervals]=at
    while at<length:
        use=min(context,length-at)
        for j in range(use):
            z[0,at]=PAD
            z[1,at]=-100
            z[2,at]=0
            z[3,at]=j
            scales[at]=0.
            at+=1
        intervals+=1
        cu[intervals]=at
    return z,cu[:intervals+1].copy()


def pack(index,memory,device,width=PACK,context=L):
    if not 1<=len(index)<=width or not 1<=context<=L:
        raise ValueError('Invalid pack')
    z,cu=assemble(index,memory.bodies,memory.offsets,memory.widths,memory.costs,
                  WEIGHT,width,context)
    # A blocking transfer does not require pinning pages or retaining host
    # references until the next backward pass. Only small integer arrays move.
    data=torch.from_numpy(z).to(device)
    return Packed(data[0],data[1].long(),data[2].bool(),data[3],torch.from_numpy(cu).to(device),
                  data[4].view(torch.float32))


class StreamPacks:
    def __init__(self,stage,*,check=True):
        schedule=read(SCHEDULE)
        if check:
            authenticate(schedule)
        self.card=schedule['stages'][stage]
        self.schedule=files(stage,schedule)
        self.episodes=rows('fit')
        self.memory=cache_sources(self.episodes,read(RELEASE),self.schedule['replay'])
        self.steps=self.card['steps']
        self.parts=ACC
        self.order=self.schedule['order']
        self.where=self.schedule['where']
        if len(self.where)!=self.steps*ACC+1 or len(self.order)!=self.where[-1]:
            raise ValueError('Incorrect number of packs')

    def addresses(self,i):
        return self.order[self.where[i]:self.where[i+1]]

    def selection(self,step,rank,world):
        if world not in (1,2) or not 0<=rank<world or not 0<=step<self.steps:
            raise ValueError('Invalid training coordinates')
        return range(step*ACC+rank,(step+1)*ACC,world)

    def get(self,i,device):
        return pack(self.addresses(i),self.memory,device)

    def divisor(self,step,world):
        # The distributed reducer averages gradients over workers.
        return float(self.schedule['denominator'][step])/world


class Validation:
    def __init__(self):
        self.rows=rows('dev')
        book=read(RELEASE)
        sources=book['sources']
        self.groups={}
        for i in np.unique(self.rows['file']):
            key=sources[int(i)]['task'].split('/')[0]
            self.groups.setdefault(key,[]).append(np.flatnonzero(self.rows['file']==i))
        self.groups={k:np.concatenate(parts) for k,parts in self.groups.items()}
        self.expected={k:int(self.rows['loss'][ix].sum()) for k,ix in self.groups.items()}
        self.memory=cache_sources(self.rows,book)
        assert sum(self.expected.values())==book['partitions']['dev']['total']['loss']

    def batches(self,name,device,size=PACK):
        ix=self.groups[name]
        lengths=self.memory.widths[ix]
        where=boundaries(lengths,size)
        for a,b in zip(where[:-1],where[1:]):
            yield pack(ix[a:b],self.memory,device,size)
