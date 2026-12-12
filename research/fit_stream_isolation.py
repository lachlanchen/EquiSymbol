"""Learn page rejection from the training fonts, training signs and eight book editions."""
from collections import Counter,defaultdict
import hashlib
import math
from pathlib import Path
import sys
import time

import cv2
import fitz
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.glyph_isolation import Isolation,statistics
from radial.glyph_pixels import ink_field
from research.stream_heritage import PUBLIC as HIST,TARGET,TEMP,EVIDENCE,read,write,sha,roster,original
from research.train_stream_sign import DERIVED
from research.stream_line_data import split,NATIVE,SCANS
from research.stream_optical_panel import PDF,jin,scan
from research.stream_legend import SHELF


PUBLIC=EVIDENCE/'isolation'
TRAIN=PUBLIC/'training.json'
FIT=PUBLIC/'fit.json'
ARRAY=TARGET/'isolation.npz'
MODEL=TARGET/'isolation.safetensors'
PLAN=EVIDENCE/'routing-plan.md'
SEED=40191


def authorized(book):
    out=defaultdict(list)
    if book=='ayto':
        # The training sheets alone supply legitimate multi-line negatives.
        for n in range(15,565):
            if split(n)=='fit':
                out[n]=[]
        return out
    if book in NATIVE:
        extra={}
        q=jin(book,extra)
        assert all(read(EVIDENCE/'optical-panel.json')['files'][k]==v for k,v in extra.items())
    else:
        q=scan(book)
    for n,box,text,index in q:
        if split(n)=='fit' and n>10 and (book,n)!=('evolution-supplement',590):
            out[n].append(box)
    return out


def page_crops(rng,book,source,summary):
    """Read only fit pages. All original boxes used in scoring are excluded by page."""
    groups=authorized(book)
    ordinals=sorted(map(int,rng.choice(sorted(groups),size=min(36,len(groups)),replace=False)))
    assert ordinals
    summary[book]=ordinals
    with fitz.open(source) as doc:
        for n in ordinals:
            assert split(n)=='fit' and (book,n)!=('evolution-supplement',590)
            page=doc[n-1]
            width=1600 if book in NATIVE else 1100
            s=width/page.rect.width
            pix=page.get_pixmap(matrix=fitz.Matrix(s,s),colorspace=fitz.csGRAY)
            W,H=pix.width,pix.height
            gray=np.frombuffer(pix.samples,np.uint8).reshape(H,W)
            # Preserve a complete page and large areas of text at reduced scales.
            for div in (1,3,8):
                i=gray if div==1 else cv2.resize(gray,(W//div,H//div),interpolation=cv2.INTER_AREA)
                yield 'sheet/'+book,np.rot90(i,int(rng.integers(4)))
            for _ in range(6):
                w=int(rng.uniform(.20,.55)*W)
                h=int(rng.uniform(.12,.52)*H)
                x,y=rng.integers(W-w),rng.integers(H-h)
                yield 'excerpt/'+book,gray[y:y+h,x:x+w]
            if book=='ayto':
                for b in page.get_text('dict',flags=0)['blocks']:
                    for line in b.get('lines',[]):
                        if sum(len(v['text'].strip()) for v in line['spans'])>=5:
                            groups[n].append([int(u*s) for u in line['bbox']])
            boxes=groups[n]
            if boxes:
                for i in rng.permutation(len(boxes))[:20]:
                    a,b,c,d=boxes[i]
                    if book.startswith('jin-'):
                        a,b,c,d=a*W,b*H,c*W,d*H
                    z=gray[max(0,int(b)-1):int(d)+1,max(0,int(a)-2):int(c)+2]
                    if min(z.shape)>7:
                        yield 'region/'+book,z


def print_group(rng,bank,cols,rows):
    cells=bank[rng.integers(len(bank),size=cols*rows)]
    h,w=rng.integers(42,69),rng.integers(41,62)
    out=np.zeros((rows*h+6,cols*w+8),np.uint8)
    for i,item in enumerate(cells):
        y,x=(i//cols)*h,(i%cols)*w
        place=out[y:y+48,x:x+48]
        np.maximum(place,item,out=place)
    return np.rot90(out,int(rng.integers(4)))


def perturb(rng,ink):
    p=rng.random()
    if p<.30:
        return ink
    width=int(rng.integers(28,153))
    h,w=ink.shape
    k=width/max(h,w)
    scale=rng.uniform(.86,1.14)
    z=cv2.resize(ink,(max(2,round(w*k*scale)),max(2,round(h*k/scale))),interpolation=cv2.INTER_LINEAR)
    if p<.75:
        return z
    return cv2.GaussianBlur(z,(3,3),sigmaX=float(rng.uniform(.35,1.1)))


def train_inputs(rng,info):
    hist=list(roster('fit'))
    assert len(hist)==info['counts']['fit']['images']
    with (TARGET/'fit.bits').open('rb') as f:
        for j,i in enumerate(rng.permutation(len(hist))[:32000]):
            z=hist[i]
            ink=ink_field(original(f,z))
            if j%2==0:
                ink=perturb(rng,ink)
            yield z['source'],ink,1
    bank=np.load(DERIVED)['ink']
    for i in range(12288):
        if i<6144:
            rows,cols=1,int(rng.integers(2,6))
        else:
            rows,cols=rng.integers(2,8,2)
        z=print_group(rng,bank,cols,rows)
        yield 'group' if rows==1 else 'lines',perturb(rng,z).astype('f')/255.,0
    for i in range(2048):
        z=bank[rng.integers(len(bank))]
        yield 'print',perturb(rng,z).astype('f')/255.,0


def pins():
    return {str(f):sha(f) for f in (Path('research/fit_stream_isolation.py'),'radial/glyph_isolation.py',
        'radial/glyph_pixels.py','research/stream_heritage.py','research/stream_optical_panel.py',
        TEMP,HIST/'printed.json',HIST/'fit.json',HIST/'dev.json',EVIDENCE/'optical-panel.json',PLAN)}


def build():
    if TRAIN.exists():
        raise FileExistsError(TRAIN)
    start=time.monotonic()
    inv=read(TEMP)
    spec=pins()
    for file in ('fit.bits','fit.jsonl'):
        assert sha(TARGET/file)==inv['files'][file]
    assert sha(DERIVED)==read(HIST/'printed.json')['output']
    rng=np.random.default_rng(SEED)
    counts=Counter()
    pages={}
    X,Y=[],[]
    raw=hashlib.sha256()
    def add(tag,data,label):
        if min(data.shape)<2 or data.max()<.38:
            return
        raw.update(np.asarray(data.shape,dtype='<i4'))
        raw.update(np.ascontiguousarray(data))
        X.append(statistics(data))
        Y.append(label)
        counts[tag]+=1
    for tag,z,y in train_inputs(rng,inv):
        add(tag,z,y)
    print('synthetic groups and original signs',counts,round(time.monotonic()-start,3),flush=True)
    for book in NATIVE+SCANS:
        path=Path.home()/'Downloads'/PDF[book]
        digest=read(EVIDENCE/'optical-panel.json')['files'][book]
        assert sha(path)==digest
        for tag,g in page_crops(rng,book,path,pages):
            add(tag,ink_field(Image.fromarray(np.ascontiguousarray(g))),0)
        print(book,len(pages[book]),counts['region/'+book],round(time.monotonic()-start,3),flush=True)
    x=np.stack(X)
    y=np.array(Y,dtype=np.float32)
    assert np.isfinite(x).all()
    np.savez(ARRAY,x=x,y=y)
    record=dict(inputs=spec,rows=dict(counts),positive=int(y.sum()),negative=int(len(y)-y.sum()),
          training_pages=pages,dimension=x.shape[1],pixels=raw.hexdigest(),features=sha(ARRAY),
          seed=SEED,seconds=time.monotonic()-start)
    write(TRAIN,record)
    print('done',x.shape,sha(TRAIN),flush=True)


def fit():
    if FIT.exists():
        raise FileExistsError(FIT)
    meta=read(TRAIN)
    assert meta['inputs']==pins() and meta['features']==sha(ARRAY)
    t=time.perf_counter()
    data=np.load(ARRAY)
    x,y=torch.from_numpy(data['x']),torch.from_numpy(data['y'])
    torch.manual_seed(SEED)
    net=Isolation(x.shape[1])
    net.mean.copy_(x.mean(0))
    net.inv_std.copy_(x.std(0).clamp_min(.02).reciprocal())
    params=sum(p.numel() for p in net.parameters())
    assert params<=100000
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.04)
    curve=[]
    for epoch in range(24):
        opt.param_groups[0]['lr']=.0003+.0027*(1+math.cos(math.pi*epoch/23))/2
        total,mistakes=0.,0
        for ix in torch.randperm(len(y)).split(256):
            pred=net(x[ix])
            loss=F.binary_cross_entropy_with_logits(pred,y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            mistakes+=int(((pred.detach()>=0)!=y[ix].bool()).sum())
            total+=float(loss.detach())*len(ix)
        assert math.isfinite(total)
        curve.append(dict(epoch=epoch+1,nll=total/len(y),errors=mistakes))
    save_file(net.state_dict(),str(MODEL))
    card=dict(input=sha(TRAIN),weights=sha(MODEL),bytes=MODEL.stat().st_size,params=params,
             dim=x.shape[1],seed=SEED,history=curve,seconds=time.perf_counter()-t)
    write(FIT,card)
    print('fit',card['params'],card['bytes'],card['seconds'],sha(FIT))


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {'prepare':build,'fit':fit}[sys.argv[1]]()
