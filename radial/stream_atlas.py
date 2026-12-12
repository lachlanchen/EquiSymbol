"""Local visual words. A new alphabet is a stream of examples, not a model update.

The first stream contains the keys, each a real picture. An optional second
stream contains the values. A value can itself be a picture. A rejected query
keeps its own original pixels. File names, boxes and readings are never features.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.stream_folio import Folio,Glyph
from radial.stream_capture import physical
from radial.stream_symbols import CAP
from radial.stream_field import walsh
from radial.stream_codec import LIMIT
from radial.stream_shelf import file_hash


FORMAT='equisymbol-references/1'
SIZE=48
STYLES={'small':16,'standard':32}


def luminance(g):
    """Composite transparent ink on white before optical processing."""
    rgba=g.original()
    im=Image.new('L',rgba.size,255)
    im.paste(rgba.convert('L'),mask=rgba.getchannel('A'))
    return np.array(im)


def mark(gray):
    if (not isinstance(gray,np.ndarray) or gray.ndim!=2
            or gray.dtype!=np.uint8 or not gray.size):
        raise ValueError('A single byte plane is required')
    # Otsu estimates relative contrast on the observed patch. Polarity
    # follows the border when its background is dark.
    z=cv2.threshold(gray,0,255,cv2.THRESH_OTSU|cv2.THRESH_BINARY_INV)[1]
    border=np.concatenate((z[0],z[-1],z[:,0],z[:,-1]))
    if int(np.count_nonzero(border))*2>len(border):
        z=255-z
    return z


def normalize(gray):
    """Return a bounded foreground plane and preserve the uncropped source."""
    z=mark(gray)
    # Input to the network uses high values for ink, low for background.
    y,x=np.nonzero(z)
    blank=np.zeros((SIZE,SIZE),dtype=np.uint8)
    if not x.size:
        return blank
    x0,y0=int(x.min()),int(y.min())
    w=int(x.max())-x0+1
    h=int(y.max())-y0+1
    a=39/max(w,h)
    u,v=max(1,round(a*w)),max(1,round(a*h))
    x1,y1=(SIZE-u)//2,(SIZE-v)//2
    blank[y1:y1+v,x1:x1+u]=cv2.resize(z[y0:y0+h,x0:x0+w],(u,v),
                               interpolation=cv2.INTER_AREA if a<=1 else cv2.INTER_LINEAR)
    return blank


class StrokeBlock(nn.Module):
    def __init__(self,d,width):
        super().__init__()
        def conv(r):
            return nn.Sequential(nn.Conv2d(r,width,3,padding=1,bias=False),nn.BatchNorm2d(width))
        self.trunk=nn.Sequential(conv(d),nn.SiLU(),conv(width),nn.SiLU(),conv(width))
        self.side=nn.Sequential(nn.Conv2d(d,width,1,bias=False),nn.BatchNorm2d(width))
        self.pool=nn.MaxPool2d(2)

    def forward(self,x):
        return F.silu(self.pool(self.trunk(x)+self.side(x)))


class StrokeEncoder(nn.Module):
    """Four compact residual stages and one normalized spatial descriptor."""
    def __init__(self,style):
        super().__init__()
        if style not in STYLES:
            raise ValueError('Unknown stroke encoder')
        d=STYLES[style]
        self.style=style
        self.output=8*d
        w=(1,d,d*2,d*3,d*4)
        self.blocks=nn.Sequential(*(StrokeBlock(a,b) for a,b in zip(w[:-1],w[1:])))
        self.projection=nn.Sequential(nn.Flatten(),nn.Linear(w[-1]*9,self.output,bias=False),
                                      nn.BatchNorm1d(self.output))
        for layer in self.modules():
            if isinstance(layer,nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight,mode='fan_out',nonlinearity='relu')

    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(1,SIZE,SIZE):
            raise ValueError('Expected a batch of 48-pixel ink tiles')
        h=self.blocks((x.float()-.15)*3.)
        return F.normalize(self.projection(h).float(),dim=-1)


@torch.inference_mode()
def features(model,images,views=1,cap=128):
    if model.training or images.ndim!=3 or images.shape[-2:]!=(SIZE,SIZE) or not len(images):
        raise ValueError('Supply preprocessed ink and an evaluation encoder')
    if views not in (1,4) or not 1<=cap<=1024 or images.dtype!=torch.uint8:
        raise ValueError('Invalid number of views, batch or dtype')
    device=next(model.parameters()).device
    seq=[]
    for slab in images.split(cap):
        raw=slab.to(device=device,dtype=torch.float32)[:,None]/255.
        parts=[]
        for r in range(views):
            t=raw.rot90(r,(-2,-1)).contiguous(memory_format=torch.channels_last)
            parts.append(model(t))
        seq.append(torch.cat(parts,-1)/math.sqrt(views))
    out=torch.cat(seq,0)
    if not torch.isfinite(out).all():
        raise ArithmeticError('Nonfinite stroke response')
    return out


def measure(model,folio,views):
    if not isinstance(folio,Folio) or not 1<=len(folio)<=LIMIT:
        raise ValueError('Use a nonempty bounded stream')
    z=np.stack([normalize(luminance(x)) for x in folio.cells])
    return features(model,torch.from_numpy(z),views),np.any(z,axis=(1,2))


@dataclass(frozen=True)
class Assignment:
    """Active IDs index the value stream. Negative IDs preserve the query."""
    query: Folio
    surface: Folio
    source_hash: str
    value_hash: str
    best: tuple[int,...]
    runner: tuple[int,...]
    used: tuple[int,...]
    score: tuple[float,...]
    margin: tuple[float,...]
    words: bytes
    raw_field: torch.Tensor
    scores: torch.Tensor

    def receipt(self):
        return dict(query=self.query.fingerprint,reference=self.source_hash,
             values=self.value_hash,output=self.surface.fingerprint,best=self.best,
             runner=self.runner,used=self.used,cosine=self.score,margin=self.margin,
             words_sha256=hashlib.sha256(self.words).hexdigest(),
             field=hashlib.sha256(self.raw_field.numpy().tobytes()).hexdigest(),
             field_dimensions=tuple(self.raw_field.shape))


class Keys:
    """Ephemeral coefficients. Only the visible reference examples determine them."""
    def __init__(self,rows):
        if rows.ndim!=2 or not 1<=len(rows)<=LIMIT or not rows.is_floating_point():
            raise ValueError('Expected one descriptor per visible key')
        x=rows.detach().cpu().double()
        if not torch.isfinite(x).all():
            raise ArithmeticError('Nonfinite key')
        self.size=len(rows)
        self.padded=1<<(self.size-1).bit_length()
        if self.padded==1:
            self.padded=2
        full=F.pad(x,(0,0,0,self.padded-self.size))
        self.basis=walsh(full.T).T.contiguous()
        # Identical reference vectors are the same mathematical score even
        # when a butterfly rounds them differently in another group.
        first={}
        self.alias=torch.tensor([first.setdefault(v.tobytes(),i)
                                 for i,v in enumerate(x.numpy())],dtype=torch.long)

    def code(self,i):
        if type(i)!=int or not 0<=i<self.size:
            raise ValueError('No corresponding reference')
        one=self.basis.new_zeros(self.padded)
        one[i]=1.
        return walsh(one)

    def predict(self,x,edit=None):
        """Return the actual emitted field before any glyph address is selected."""
        if x.ndim!=2 or not 1<=len(x)<=CAP or x.shape[1]!=self.basis.shape[1]:
            raise ValueError('Descriptor shape mismatch')
        z=F.linear(x.detach().cpu().double(),self.basis)
        if edit is not None:
            z=edit(z)
        if (not isinstance(z,torch.Tensor) or z.shape!=(len(x),self.padded)
             or z.dtype!=self.basis.dtype or z.device!=self.basis.device or not z.isfinite().all()):
            raise ValueError('Expect finite changes in the physical field')
        scores=walsh(z)[:,:self.size]
        return z,scores.index_select(1,self.alias) if edit is None else scores


def place(folio,values,ids):
    """Transport active addresses before reading any output pixels."""
    if len(ids)!=len(folio) or any(type(i)!=int or i< -1 for i in ids):
        raise ValueError('Need one decision per query')
    bound,raw=values.pointers(i for i in ids if i>=0)
    chosen,changes=values.dereference(bound,raw)
    if any(changes):
        raise RuntimeError('Address transfer error')
    out=iter(chosen.cells)
    result=Folio(tuple(next(out) if i>=0 else g for g,i in zip(folio.cells,ids)))
    return result,raw


class Atlas:
    def __init__(self,reader,source,values=None):
        self.reader=reader
        self.source=source.strip_labels()
        self.values=(source if values is None else values).strip_labels()
        if len(self.source)!=len(self.values):
            raise ValueError('Expected one output cell per reference')
        keys,valid=measure(reader.model,self.source,reader.views)
        if not valid.all():
            raise ValueError('Blank reference')
        self.keys=Keys(keys)

    def __call__(self,query,*,reject=True,edit=None):
        if len(query)>CAP:
            raise ValueError('Split large collections at a visual page boundary')
        z,valid=measure(self.reader.model,query,self.reader.views)
        field,scores=self.keys.predict(z,edit=edit)
        return self.resolve(query,field,scores,valid,reject)

    def resolve(self,query,field,scores,valid,reject):
        if reject and self.reader.threshold is None:
            raise ValueError('A rejection threshold must be calibrated')
        order=scores.argsort(dim=-1,descending=True,stable=True)
        first=order[:,0].tolist()
        second=order[:,1].tolist() if scores.shape[1]>1 else [-1]*len(query)
        selected=[float(s[a]) for s,a in zip(scores,first)]
        margin=[float(s[a]-s[b]) if b>=0 else 0. for s,a,b in zip(scores,first,second)]
        take=tuple(a if ok and (not reject or val>=self.reader.threshold) else -1
                   for a,val,ok in zip(first,selected,valid))
        result,raw=place(query.strip_labels(),self.values,take)
        if self.reader.tiles is not None:
            result=physical(result,self.reader.tiles)
        return Assignment(query,result,self.source.fingerprint,self.values.fingerprint,
             tuple(first),tuple(second),take,tuple(selected),tuple(margin),raw,field,scores)


class Reader:
    def __init__(self,model,views=1,threshold=None,tiles=None):
        if model.training or views not in (1,4) or (threshold is not None and
                              (not math.isfinite(threshold) or not -1.001<=threshold<=1.001)):
            raise ValueError('Expected a frozen optical model and calibrated settings')
        self.model=model
        self.views=views
        self.threshold=threshold
        self.tiles=tiles

    @classmethod
    def load(cls,manifest,*,expected,tiles=None,device='cpu'):
        path=Path(manifest)
        if file_hash(path)!=expected:
            raise ValueError('Unexpected visual transfer weights')
        cfg=json.loads(path.read_bytes())
        if cfg['format']!=FORMAT:
            raise ValueError('Unsupported visual release')
        weights=path.with_name(cfg['file'])
        if file_hash(weights)!=cfg['weights']:
            raise ValueError('Missing or changed optical weights')
        m=StrokeEncoder(cfg['style'])
        m.load_state_dict(load_file(str(weights),device='cpu'),strict=True)
        if sum(p.numel() for p in m.parameters())!=cfg['parameters']:
            raise ValueError('Unexpected detector size')
        return cls(m.eval().requires_grad_(False).to(device),cfg['views'],cfg['threshold'],tiles)

    def bind(self,keys,values=None):
        if isinstance(values,str):
            if self.tiles is None:
                raise ValueError('A text reference requires the signed character palette')
            values=Folio.typed(values,self.tiles)
        return Atlas(self,keys,values)
