"""Learn a location from a stream's layout and question interactions.

All geometric features refer to the original text. No article identifier,
publisher metadata, language flag, or answer is part of a query.
"""
from __future__ import annotations
import re
import numpy as np
import torch
from torch import nn

from radial.stream_focus import (N_FEATURES,STEP,SPAN,Locator,describe,
                                 select,extract,words,_CJK)


_SPACE=re.compile(r'\s')
_DIGIT=re.compile(r'\d')
_MARK=re.compile(r'[^\w\s]')
_STOPS=re.compile(r'[.。!?！？；;]')
_HAN=re.compile('['+_CJK+']')
_LINES=re.compile(r'[\r\n]+')
_ADJACENT=np.array([0,1,2,3,4,21,22,23,24,25,42,43,44,45,46])
AUGMENTED=N_FEATURES+9+9+9+2*len(_ADJACENT)


def geometry(stream,view,question):
    """Concatenate position, paragraph, local ink classes and adjacent relevance."""
    total=view.length
    n=len(view.features)
    text=stream.text
    blocks=np.arange(n)
    last=n-1-blocks
    positions=[blocks/max(1,n-1),np.exp(-blocks/3),np.exp(-last/3),
               np.log1p(blocks),np.log1p(last),
               (blocks==0),(last==0),np.full(n,np.log1p(total)),
               np.full(n,np.log1p(len(question)))]
    # Collapse blank lines. Count paragraph extent excluding line breaks.
    # Lookup uses the start of the midpoint character, even for split UTF-8.
    begin=np.fromiter((stream.spans[k][0] for k in range(0,total,STEP)),dtype=int)
    end=np.array([stream.spans[min(total,int(i)+STEP)-1][1] for i in range(0,total,STEP)])
    center=(begin+end-1)//2
    edges=np.fromiter((m.end() for m in _LINES.finditer(text)),dtype=int)
    start=np.r_[0,edges]
    stop=np.r_[edges,len(text)]
    p=np.searchsorted(edges,center,side='right')
    length=np.maximum(1,stop-start)
    shift=(center-start[p])/length[p]
    s=np.maximum(0,start[p]-begin)
    remainder=np.maximum(0,end-stop[p])
    para=[np.log1p(length[p]),shift,np.log1p(p),
          np.exp(-p/2),np.log1p(center-start[p]),
          np.log1p(stop[p]-center),s/(end-begin),remainder/(end-begin)]
    # Purely local unigram coverage for the paragraph including the current block.
    query=set(x for _,x in words(question))
    overlap={}
    for i in np.unique(p):
        paragraph=text[start[i]:stop[i]]
        overlap[i]=len(query.intersection(x for _,x in words(paragraph)))/max(1,len(query))
    para.append(np.array([overlap[i] for i in p]))
    chunks=[text[i:j] for i,j in zip(begin,end)]
    width=end-begin
    content=[width/STEP,
             np.array([len(set(x)) for x in chunks])/width,
             np.array([x.count('\n') for x in chunks])/width,
             np.array([x.count('：')+x.count(':') for x in chunks])/width]
    for pattern in (_SPACE,_DIGIT,_MARK,_STOPS,_HAN):
        content.append(np.array([len(pattern.findall(x)) for x in chunks])/width)
    near=view.features[:,_ADJACENT]
    prev=np.vstack([np.zeros_like(near[:1]),near[:-1]])
    following=np.vstack([near[1:],np.zeros_like(near[:1])])
    geom=np.asarray(positions+para+content,dtype='f4').T
    augmented=np.concatenate([view.features,geom,prev,following],axis=1)
    assert augmented.shape==(n,AUGMENTED) and np.isfinite(augmented).all()
    return np.ascontiguousarray(augmented)


class Structure(Locator):
    def __init__(self):
        nn.Module.__init__(self)
        self.layers=nn.Sequential(nn.Linear(AUGMENTED,48),nn.SiLU(),
                                  nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1,bias=False))
        self.register_buffer('mean',torch.zeros(AUGMENTED))
        self.register_buffer('scale',torch.ones(AUGMENTED))

    def forward(self,x):
        z=(x-self.mean)/self.scale
        # Bound the extrapolation of rare layout marks on unfamiliar pages.
        return self.layers(torch.cat((z[...,:N_FEATURES],z[...,N_FEATURES:].clamp(-8,8)),-1)).squeeze(-1)

    @torch.inference_mode()
    def locate(self,codec,stream,question,limit=SPAN,*,method='structure'):
        if limit<1:
            raise ValueError('Empty context allowance')
        if len(stream.ids)<=limit:
            return extract(codec,stream,0,limit,method)
        if method!='structure' or not question.strip():
            raise ValueError('Expected a question for structure-aware reading')
        view=describe(stream,question)
        z=torch.from_numpy(geometry(stream,view,question)).to(self.mean)
        start,share=select(self(z).float().cpu().numpy(),len(stream.ids),limit)
        return extract(codec,stream,start,limit,method,share)
