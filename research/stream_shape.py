"""A visual parameterization which folds exactly into the production predictor."""
import hashlib
from pathlib import Path
import re

import cv2
import numpy as np
import torch
from torch import nn
from radial.stream_codec import LIMIT,V,StreamCodec
from research.stream_legend import ROOT,EVIDENCE,ASSETS,BANK,H,read,write,sha

FOLDER=ROOT/"shape"
PUB=EVIDENCE/"shape"
SETS=("minimind","wikipedia-zh","wikipedia-en")
DOC=ROOT/"documents"


def ranking(groups):
    count=np.zeros(V,np.int64)
    for name in groups:
        data=np.memmap(DOC/name/"fit.u16",dtype="<u2",mode="r")
        for j in range(0,len(data),2000000):
            count+=np.bincount(data[j:j+2000000],minlength=V)
    return np.concatenate([np.arange(LIMIT,V),np.argsort(-count[:LIMIT],kind="stable")]),count


def build():
    cv2.setNumThreads(1)
    output=PUB/"assets.json"
    if output.exists():
        raise FileExistsError(output)
    FOLDER.mkdir(parents=True,exist_ok=True)
    codec=StreamCodec.load(ASSETS/"bytes.json")
    alphabet=read(BANK/"alphabet.json")["alphabet"]
    pos={c:i for i,c in enumerate(alphabet)}
    for k,key in read(EVIDENCE/"legend.json")["files"].items():
        assert sha(BANK/k)==key
    for collection in SETS:
        q=read(EVIDENCE/"documents"/(collection+".json"))
        assert q["codec"]==codec.sha
        assert all(sha(DOC/collection/k)==d for k,d in q["files"].items())
    perm,cnt=ranking(SETS)
    alphabet_map,widths=np.load(BANK/"index.npy")
    ink=np.memmap(BANK/"atlas.bin",dtype=np.uint8,mode="r").reshape(-1,H,H)
    raw=np.zeros((V,16*32),np.float32)
    han=np.zeros(V,bool)
    for i,token in enumerate(codec.vocabulary):
        try:
            text=token.decode()
        except UnicodeDecodeError:
            continue
        han[i]=bool(re.fullmatch(r"[\u3400-\u9fff]",text))
        if not text.strip() or not all(s in pos for s in text):
            continue
        imgs=[]
        for f in (0,1):
            cells=[ink[alphabet_map[f,pos[c]],:,:widths[f,pos[c]]] for c in text]
            x=np.concatenate(cells,axis=1).astype(np.float32)/255.
            imgs.append(cv2.resize(x,(32,16),interpolation=cv2.INTER_AREA))
        raw[i]=np.mean(imgs,axis=0).ravel()
    covered=raw.sum(1)>0
    signals=raw[covered].astype(np.float64)
    signals-=signals.mean(0,keepdims=True)
    values,vecs=np.linalg.eigh(signals.T@signals)
    vectors=vecs[:,::-1][:,:128]
    y=signals@vectors
    y/=np.linalg.norm(y,axis=1,keepdims=True)
    shape=np.zeros((V,128),np.float32)
    shape[covered]=y
    rng=np.random.default_rng(826139)
    control=np.arange(V)
    rows=np.argsort(perm)
    strata={}
    for is_han in (False,True):
        for rare in (False,True):
            g=np.flatnonzero((han==is_han)&((rows>=4096)==rare)&covered)
            control[g]=rng.permutation(g)
            strata[f"{is_han}-{rare}"]=len(g)
    assert np.array_equal(np.sort(control),np.arange(V))
    np.savez(FOLDER/"atlas.npz",shape=shape,control=control,han=han,covered=covered,order=perm,count=cnt)
    info=dict(inputs={k:sha(EVIDENCE/"documents"/(k+".json")) for k in SETS},codec=codec.sha,
        protocol=sha(EVIDENCE/"shape-plan.md"),train_code=sha(Path(__file__)),legend=sha(EVIDENCE/"legend.json"),
        svg_free=True,covered=int(covered.sum()),strata=strata,weights=sha(FOLDER/"atlas.npz"),
        norm_drift=float(abs(np.linalg.norm(shape[covered],axis=1)-1).max()),
        variance=float(values[-128:].sum()/values.sum()))
    write(output,info)
    print(info)


class ShapeDictionary(nn.Module):
    def __init__(self,base,vectors):
        super().__init__()
        self.base=base
        ranks=base.unpack.argsort()
        self.register_buffer("visual",vectors[ranks].contiguous(),persistent=False)
        self.common=nn.Parameter(torch.zeros(128,base.main.size(1)))
        self.rare=nn.Parameter(torch.zeros(128,base.small.size(1)))

    def keys(self):
        with torch.autocast(device_type=self.common.device.type,enabled=False):
            a,b=self.visual.split([len(self.base.main),len(self.base.small)])
            return (self.base.main+.25*(a@self.common),self.base.small+.25*(b@self.rare))

    def forward(self):
        main,small=self.keys()
        return torch.cat([main,small@self.base.projection]).index_select(0,self.base.unpack)

    @torch.no_grad()
    def fold(self):
        a,b=self.keys()
        self.base.main.copy_(a)
        self.base.small.copy_(b)
        return self.base


if __name__=="__main__":
    build()
