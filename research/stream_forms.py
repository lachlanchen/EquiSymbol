"""Read every original scan before opening annotation records and score page transfer."""
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import argparse
import gzip
import hashlib
import math
import re
import time
import unicodedata
import zipfile

import cv2
import numpy as np
import orjson
from PIL import Image
import torch

from radial.glyph_light import Camera
from radial.glyph_pixels import ink_field
from research.evaluate_stream_sign import TARGET, compress
from research.stream_legend import ROOT, EVIDENCE, read, sha, write

PLAN=EVIDENCE/'forms-plan.md'
PUBLIC=EVIDENCE/'forms'
STASH=ROOT/'forms'
ZIP=STASH/'dataset.zip'
SHA='c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f'


def tokens(text):
    return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold())


def examples(part):
    assert part in ('training','testing')
    assert sha(ZIP)==SHA
    with zipfile.ZipFile(ZIP) as z:
        prefix='dataset/'+part+'_data/'
        names=sorted([p[len(prefix+'images/'):-4] for p in z.namelist()
                     if p.startswith(prefix+'images/') and p.endswith('.png')])
        assert len(set(names))==len(names)==dict(training=149,testing=50)[part]
        for name in names:
            pic=z.read(prefix+'images/'+name+'.png')
            label=prefix+'annotations/'+name+'.json'
            assert label in z.namelist()
            yield name,pic,label


def place(frame,shape):
    """Map reference boxes to the model's reading coordinate system."""
    t=frame['orientation']['turns']
    h,w=shape
    if t%2:
        h,w=w,h
    # The quarter turn uses exact boundary coordinates.
    m=cv2.getRotationMatrix2D((shape[1]/2,shape[0]/2),-90*t,1.)
    m[:,2]+=((w-shape[1])/2,(h-shape[0])/2)
    if frame['deskew']:
        r=cv2.getRotationMatrix2D((w/2,h/2),-frame['deskew'],1.)
        m=r@np.vstack([m,[0,0,1]])
    def box(bounds):
        a,b,c,d=bounds
        xx,yy=m@np.array([[a,c,a,c],[b,d,d,b],[1,1,1,1]])
        return (xx.min(),yy.min(),xx.max(),yy.max())
    return box


def intersects(a,b):
    return a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]


def located(target,observed):
    """Maximum bipartite cardinality. Only unique local edges support order checks."""
    source=defaultdict(list)
    for j,(word,box) in enumerate(observed):
        source[word].append((j,box))
    options=[[j for j,region in source[word] if intersects(bounds,region)]
             for word,bounds,_ in target]
    assignments={}
    def augment(i,visited):
        for j in options[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assignments or augment(assignments[j],visited):
                assignments[j]=i
                return True
        return False
    for i in range(len(target)):
        augment(i,set())
    reverse=Counter(j for edges in options for j in edges)
    fields=defaultdict(list)
    for i,(_,_,field) in enumerate(target):
        if len(options[i])==1 and reverse[options[i][0]]==1:
            fields[field].append(options[i][0])
    pairs=[(a,b) for v in fields.values() for k,a in enumerate(v) for b in v[k+1:]]
    return len(assignments),sum(a<b for a,b in pairs),len(pairs)


def measure(gold,guess):
    hit=sum((gold&guess).values())
    return dict(hits=hit,expected=gold.total(),emitted=guess.total(),
                precision=hit/max(1,guess.total()),recall=hit/max(1,gold.total()),
                f1=2*hit/max(1,gold.total()+guess.total()))


def grade(label,frame,other):
    transform=place(frame,frame['shape'])
    truth=[(word,transform(item['box']),k) for k,field in enumerate(label['form'])
           for item in field['words'] for word in tokens(item['text'])]
    actual=[(word,line['box']) for line in frame['rows'] for word in tokens(line['text'])]
    expected=Counter(w for w,_,_ in truth)
    count,agree,total=located(truth,actual)
    direct=measure(expected,Counter(tokens(frame['text'])))
    return dict(name=frame['name'],png=frame['png'],**direct,
        turned=frame['orientation']['turns'],vertical=frame['orientation']['vertical'],
        lines=len(frame['rows']),ink=frame['ink'],latency=frame['elapsed'],
        spatial=count,spatial_recall=count/max(1,len(truth)),order_ok=agree,order_pairs=total,
        donor=other['png'],wrong=measure(expected,Counter(tokens(other['text'])))['f1'])


def ci(v):
    v=np.asarray(v,dtype='f8')
    g=np.random.default_rng(20261212)
    draws=v[g.integers(0,len(v),size=(10000,len(v)))].mean(axis=1)
    return dict(mean=float(v.mean()),interval=np.quantile(draws,[.025,.975]).tolist())


def summary(rows):
    tot=Counter()
    for row in rows:
        tot.update({k:v for k,v in row.items() if isinstance(v,(int,float))})
    return dict(pages=len(rows),mean={k:tot[k]/len(rows) for k in ('precision','recall','f1',
        'spatial_recall','ink','lines','wrong')},micro=dict(precision=tot['hits']/max(1,tot['emitted']),
        recall=tot['hits']/tot['expected'],f1=2*tot['hits']/(tot['expected']+tot['emitted']),
        spatial_recall=tot['spatial']/tot['expected'],order=tot['order_ok']/max(1,tot['order_pairs'])),
        total={k:tot[k] for k in ('hits','emitted','expected','spatial','order_ok','order_pairs','lines','vertical')},
        directions=Counter(str(r['turned']) for r in rows),f1_over_wrong=ci([r['f1']-r['wrong'] for r in rows]),
        f1=ci([r['f1'] for r in rows]),median_seconds=float(np.median([r['latency'] for r in rows])))


@torch.inference_mode()
def collect(part,name,model,pins):
    path=PUBLIC/(part+'-'+name+'.json')
    if path.exists():
        raise FileExistsError(path)
    start=time.monotonic()
    outputs=[]
    labels=[]
    for i,(address,pic,label) in enumerate(examples(part)):
        at=time.monotonic()
        frame=model(pic).payload()
        elapsed=time.monotonic()-at
        with Image.open(BytesIO(pic)) as im:
            field=ink_field(im)
        frame.update(name=address,png=hashlib.sha256(pic).hexdigest(),shape=field.shape,
                     elapsed=elapsed,ink=float(np.mean(field>.38)))
        # Model alignment coordinates can carry NumPy scalar types.
        outputs.append(orjson.loads(orjson.dumps(frame,option=orjson.OPT_SERIALIZE_NUMPY)))
        labels.append(label)
        if i%20==19:
            print('images',len(outputs),round(time.monotonic()-start,1),flush=True)
    assert len({r['png'] for r in outputs})==len(outputs)
    raw=STASH/(part+'-'+name+'.jsonl.gz')
    freeze=compress(raw,outputs)
    assert sha(raw)==freeze and sha(ZIP)==SHA
    with gzip.open(raw) as f:
        batches=list(map(orjson.loads,f))
    with zipfile.ZipFile(ZIP) as z:
        rows=[grade(orjson.loads(z.read(label)),r,s) for label,r,s in
              zip(labels,batches,batches[1:]+batches[:1],strict=True)]
    assert all(row['png']!=row['donor'] for row in rows)
    metrics=summary(rows)
    output=path.with_suffix('.jsonl.gz')
    output.parent.mkdir(exist_ok=True,parents=True)
    ledger=compress(output,rows)
    doc=dict(part=part,model=name,source=SHA,raw=freeze,bindings=pins,ledger=ledger,
             metrics=metrics,seconds=time.monotonic()-start)
    if name!='camera':
        prior=path.with_name(part+'-camera.json')
        assert read(prior)['ledger']==sha(prior.with_suffix('.jsonl.gz'))
        with gzip.open(prior.with_suffix('.jsonl.gz')) as f:
            base=list(map(orjson.loads,f))
        assert [r['png'] for r in rows]==[r['png'] for r in base]
        doc['comparison']=dict(original=sha(prior),
              **{key:ci([r[key]-b[key] for r,b in zip(rows,base)]) for key in ('f1','spatial_recall')})
    write(path,doc)
    print('forms',name,sha(path),metrics,doc.get('comparison'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=['training','testing'])
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files=[PLAN,Path(__file__),'radial/glyph_light.py',EVIDENCE/'light/dev.json']
    if args.part=='testing':
        from research.lock_stream_input import LOCK,check
        check()
        files.append(LOCK)
    pins={str(f):sha(f) for f in files}
    collect(args.part,'camera',Camera.load(private=TARGET),pins)
