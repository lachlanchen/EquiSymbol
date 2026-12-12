"""A small learned evidence locator for long streams, with exact character offsets.

It predicts where to read, never what to answer. The same code processes
Unicode input, inspected model symbols and the recognized image surface.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file


STEP=64
SPAN=640
RADIUS=(0,1,3)
FIELDS=('term','bigram','trigram')
N_FEATURES=len(FIELDS)*len(RADIUS)*7
_CJK='\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af'
_ATOM=re.compile('['+_CJK+r']|\d|[^\W\d_'+_CJK+']+')


@dataclass(frozen=True)
class Excerpt:
    text:str
    # Half-open codepoint addresses in the unmodified stream.
    start:int
    stop:int
    tokens:int
    original:int
    method:str
    share:float|None=None


@dataclass
class Evidence:
    features:np.ndarray
    length:int
    # Cumulative counts for fixed single-term lexical comparisons.
    hits:np.ndarray
    idf:np.ndarray


def words(text):
    local=unicodedata.normalize
    return [(m.start(),local('NFKC',m.group()).casefold()) for m in _ATOM.finditer(text)]


def grams(items,kind):
    if kind=='term':
        return items
    if kind=='bigram':
        return [(x,(a,b)) for (x,a),(_,b) in zip(items,items[1:])]
    if kind=='trigram':
        # Character overlap survives a missing interword space or a letter error.
        # Map each match back to the word containing its first character.
        letters=[(x,c) for x,s in items for c in s]
        return [(x,a+b+c) for (x,a),(_,b),(_,c) in zip(letters,letters[1:],letters[2:])]
    raise ValueError('Unknown lexical channel')


def cumulative(doc,query,ends,n):
    index={k:i for i,k in enumerate(dict.fromkeys(k for _,k in query))}
    count=min(len(index),512)
    shape=(n,max(1,count))
    wanted=[(p,index[s]) for p,s in doc if s in index and index[s]<count]
    matrix=np.zeros(shape,dtype=np.int32)
    if wanted:
        positions,terms=zip(*wanted)
        steps=np.searchsorted(ends,positions,side='right')//STEP
        np.add.at(matrix,(np.minimum(steps,n-1),terms),1)
    cells=(matrix>0).sum(0)
    idf=np.log((n+1.)/(cells+.5))
    return np.concatenate((np.zeros_like(matrix[:1]),matrix.cumsum(axis=0,dtype=np.int32))),idf


def channels(sums,idf):
    n,width=sums.shape
    n-=1
    grid=np.arange(n)
    weights=idf/idf.sum()
    active=np.where(sums[-1]>0,idf,0.)
    active/=max(.001,active.sum())
    for r in RADIUS:
        total=sums[np.minimum(grid+r+1,n)]-sums[np.maximum(grid-r,0)]
        hit=total>0
        overlap=hit.sum(axis=1)
        weighted=hit@weights
        strength=(total/(1.+total))@weights
        yield overlap/width
        yield weighted
        yield hit@active
        yield strength
        yield weighted/max(.001,float(weighted.max()))
        yield np.log1p(overlap)*.4
        yield (np.log1p(total)@weights)*.5


def describe(stream,q):
    if not stream.ids or len(stream.spans)!=len(stream.ids):
        raise ValueError('Expected a complete, nonempty glyph stream')
    n=math.ceil(len(stream.ids)/STEP)
    end=np.fromiter((b for _,b in stream.spans),dtype=np.int64)
    if n>4096 or len(q)>16384:
        raise ValueError('The evidence selector accepts at most 262,144 document tokens and 16,384 query characters')
    doc,question=words(stream.text),words(q)
    out=[]
    for kind in FIELDS:
        counts,idf=cumulative(grams(doc,kind),grams(question,kind),end,n)
        if kind=='term':
            raw,weights=counts,idf
        out.extend(channels(counts,idf))
    return Evidence(np.stack(out,axis=1).astype('f4'),len(stream.ids),raw,weights)


def starts(n,limit):
    """Windows on an evenly spaced lattice, including both endpoints."""
    if n<=limit:
        return np.array([0],dtype=np.int64)
    a=np.arange(0,n-limit,STEP,dtype=np.int64)
    return np.r_[a,n-limit]


def lexical(view,limit,rule):
    if rule not in ('overlap','idf'):
        raise ValueError('Unknown lexical baseline')
    offsets=starts(view.length,limit)
    lo=(offsets+STEP//2)//STEP
    hi=(offsets+limit+STEP//2)//STEP
    hi[-1]=len(view.hits)-1
    counts=view.hits[hi]-view.hits[lo]
    scores=((counts>0).sum(1) if rule=='overlap' else
            (2.2*counts/(1.2+counts))@view.idf)
    return int(offsets[scores.argmax()])


def select(values,n,limit):
    """Choose the window containing the greatest posterior mass.

    The network predicts a distribution over 64-symbol blocks. Treat the
    mass as uniform within each block, including the last partial one.
    """
    if n<1 or limit<1 or len(values)!=math.ceil(n/STEP):
        raise ValueError('Unexpected posterior length')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite evidence scores')
    weights=np.exp(values.astype('f8')-float(values.max()))
    cdf=np.r_[0.,weights.cumsum()]
    cdf/=cdf[-1]
    edges=np.r_[np.arange(0,n,STEP),n]
    offsets=starts(n,limit)
    mass=np.interp(offsets+limit,edges,cdf)-np.interp(offsets,edges,cdf)
    peak=int(np.argmax(mass))
    return int(offsets[peak]),float(mass[peak])


def extract(codec,stream,offset,limit,method,share=None):
    """Retokenize after cropping to handle tokens straddling a Unicode boundary."""
    if not 0<limit or not 0<=offset<=max(0,len(stream.ids)-limit):
        raise ValueError('Window outside the stream')
    n=len(stream.ids)
    if n<=limit:
        return Excerpt(stream.text,0,len(stream.text),n,n,'full')
    lo,hi=stream.spans[offset][0],stream.spans[offset+limit-1][1]
    while hi>lo:
        s=stream.text[lo:hi]
        count=len(codec.encode(s))
        if count<=limit:
            return Excerpt(s,lo,hi,count,n,method,share)
        if offset+limit==n:
            lo+=1
        else:
            hi-=1
    raise ValueError('Window too short for any complete glyph')


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(N_FEATURES,48),nn.SiLU(),
                                  nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1,bias=False))
        self.register_buffer('mean',torch.zeros(N_FEATURES))
        self.register_buffer('scale',torch.ones(N_FEATURES))

    def forward(self,x):
        return self.layers((x-self.mean)/self.scale).squeeze(-1)

    @classmethod
    def load(cls,path,expected):
        if not expected or hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('Unverified evidence weights')
        state=load_file(str(path),device='cpu')
        model=cls()
        model.load_state_dict(state,strict=True)
        if (model.scale<=0).any() or not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError('Invalid evidence weights')
        return model.eval()

    @torch.inference_mode()
    def locate(self,codec,stream,question,limit=SPAN,*,method='learned'):
        if limit<1:
            raise ValueError('Empty context allowance')
        n=len(stream.ids)
        if n<=limit or method in ('first','last'):
            return extract(codec,stream,max(0,n-limit) if method=='last' else 0,limit,method)
        if not question.strip():
            raise ValueError('A question is required for page selection')
        view=describe(stream,question)
        if method=='learned':
            z=torch.from_numpy(view.features).to(self.mean)
            values=self(z).float().cpu().numpy()
            start,posterior=select(values,n,limit)
        else:
            start,posterior=lexical(view,limit,method),None
        return extract(codec,stream,start,limit,method,posterior)
