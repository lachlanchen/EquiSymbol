"""Full raster-Dice control and sign-reader decisions on original pixels."""
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import orjson
from PIL import Image
import torch
from safetensors.torch import load_file

from radial.glyph_sign import CATEGORIES,PRINT,GROUP,H,Sign,center
from radial.glyph_pixels import ink_field
from research.stream_runtime import job
from research.stream_heritage import TARGET,TEMP,PUBLIC,roster,original,read,write,sha,EVIDENCE
from research.train_stream_sign import MODEL,FIT
from research.stream_probe import sources
from research.stream_pages import pages

WEIGHT_LIMIT=0.70


def dice_scores(query,table,ink):
    overlap=(query@table.t()).float()
    size=query.float().sum(1,keepdim=True)+ink
    return overlap*2/size.clamp_min(1)


def nearest(part,device):
    def bits(pool):
        x=np.fromfile(TARGET/(pool+'.code'),np.uint8).reshape(-1,128)
        return torch.from_numpy(np.unpackbits(x,axis=1)).to(device,torch.float16)
    query=bits(part)
    table=bits('fit')
    ink=table.sum(1,dtype=torch.float32)
    out=[]
    for a in query.split(128):
        v,j=dice_scores(a,table,ink).max(1)
        out.extend(zip(j.tolist(),v.tolist()))
    return out


def image_inputs(part):
    with (TARGET/(part+'.bits')).open('rb') as f:
        for r in roster(part):
            yield r['source'],r['sha'],original(f,r)
    for r in read(TARGET/(part+'-type.json')):
        path=TARGET/(part+'-type')/(r['png']+'.png')
        if sha(path)!=r['png']:
            raise ValueError('Damaged typeset source')
        yield 'modern' if r['stage']==PRINT else 'multi',r['png'],Image.open(path)
    for src,picture in sources(part):
        yield 'line',src['png'],picture
    for kind in ('typeset','original'):
        for meta,im in pages(part,kind):
            yield kind,meta['png'],im


@torch.no_grad()
def emit(model,part,alphabet):
    """The input to the two classifiers is only the physical image."""
    tiles=[]
    meta=[]
    for tag,key,im in image_inputs(part):
        x=ink_field(im)
        item=center(x)
        tiles.append(item[0] if item is not None else np.zeros((H,H),np.uint8))
        meta.append(dict(tag=tag,source=key,admissible=(item is not None and 1/3<=im.height/im.width<=3)))
    for i in range(0,len(tiles),256):
        score,top,p,s=model.scores(np.stack(tiles[i:i+256]))
        for z,r,k,v,t in zip(meta[i:i+256],score.tolist(),top.tolist(),p.tolist(),s.tolist(),strict=True):
            cls=int(np.argmax(t))
            z.update(labels=[alphabet[j] for j in k],scores=v,confidence=r,kinds=t,cls=cls,
                eligible=z['admissible'] and cls<PRINT)
    return meta


def precision_choice(sign,typography):
    if sum(x['correct'] for x in sign)<=sum(x['basematch'] for x in sign):
        return None
    # Confidence floor in one-thousandth increments. The lowest passing floor
    # includes all items any higher cutoff would accept, ties included.
    a=np.array([x['confidence'] if x['eligible'] else -1 for x in sign])
    b=np.array([x['correct'] for x in sign])
    c=np.array([x['confidence'] if x['eligible'] else -1 for x in typography])
    for t in np.arange(1001)/1000:
        mask=a>=t
        if mask.any() and b[mask].mean()>=WEIGHT_LIMIT and (c>=t).mean()<=.01:
            return float(t)
    return None


def summarize(rows):
    counts=Counter()
    for x in rows:
        counts['n']+=1
        counts['nearest']+=int(x['basematch'])
        counts['first']+=int(x['correct'])
        counts['top5']+=int(x['contains'])
        counts['routed']+=int(x['accept'])
        counts['routed_correct']+=int(x['accept'] and x['correct'])
        if x['kind']>=0:
            counts['stage_n']+=1
            counts['stage_correct']+=int(x['kind']==x['cls'])
    return dict(**counts,coverage=counts['routed']/max(1,counts['n']),
           precision=counts['routed_correct']/counts['routed'] if counts['routed'] else None)


def compress(path,rows):
    with path.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as fp:
        for r in rows:
            fp.write(orjson.dumps(r,option=orjson.OPT_APPEND_NEWLINE))
    return sha(path)


def verify(part):
    inv=read(TEMP)
    fit=read(FIT)
    assert all(sha(f)==d for f,d in fit['pins'].items())
    assert sha(MODEL)==fit['weights']
    assert all(sha(TARGET/f)==d for f,d in inv['files'].items() if f.startswith((part,'fit.','alphabet')))
    out={str(f):sha(f) for f in (FIT,Path(__file__),TEMP,'radial/glyph_pixels.py',
                'research/stream_pages.py','research/stream_probe.py',EVIDENCE/'pages.json',
                EVIDENCE/'optical-panel.json')}
    if part=='test':
        dev=read(PUBLIC/'dev.json')
        assert dev['bindings']==out
        gate=read(EVIDENCE/'optical-lock.json')
        assert gate['sign']==sha(PUBLIC/'dev.json')
        out[str(PUBLIC/'dev.json')]=sha(PUBLIC/'dev.json')
        out[str(EVIDENCE/'optical-lock.json')]=sha(EVIDENCE/'optical-lock.json')
    return out


def main(owner,part):
    cv2.setNumThreads(1)
    assert owner.world==1 and part in ('dev','test')
    dest=PUBLIC/(part+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    start=time.perf_counter()
    pins=verify(part)
    chars=read(TARGET/'alphabet.json')
    net=Sign(len(chars))
    net.load_state_dict(load_file(str(MODEL)))
    net.to(owner.device).eval()
    pre=time.perf_counter()
    rows=emit(net,part,chars)
    print('scored-unlabelled',len(rows),time.perf_counter()-pre,flush=True)
    sealed=compress(TARGET/(part+'-raw.jsonl.gz'),rows)
    t=time.perf_counter()
    match=nearest(part,owner.device)
    comp=time.perf_counter()-t
    print('dice',len(match),comp,flush=True)
    clean=list(roster(part))
    train=[r['c'] for r in roster('fit')]
    used=set(train)
    hist=rows[:len(clean)]
    for x,truth,(near,best) in zip(hist,clean,match,strict=True):
        assert x['source']==truth['sha']
        c=truth['c']
        x.update(target=c,known=c in used,kind=truth['stage'],nearest=near,dice=best,
                 basematch=train[near]==c,correct=x['labels'][0]==c,contains=c in x['labels'])
    other=rows[len(hist):]
    typography=[x for x in other if x['tag'] in ('modern','multi')]
    for x,r in zip(typography,read(TARGET/(part+'-type.json')),strict=True):
        assert x['source']==r['png']
        x['target']=r['value']
    threshold=precision_choice(hist,typography) if part=='dev' else read(PUBLIC/'dev.json')['threshold']
    for x in rows:
        x['accept']=threshold is not None and x['eligible'] and x['confidence']>=threshold
    by_source={g:summarize([x for x in hist if x['tag']==g]) for g in ('evobc','hanziyuan','obimd')}
    by_known={g:summarize([x for x in hist if x['known']==(g=='seen')]) for g in ('seen','unseen')}
    by_stage={g:summarize([x for x in hist if x['kind']==i]) for i,g in enumerate(CATEGORIES)}
    negatives={}
    for tag in ('modern','multi','line','typeset','original'):
        sub=[x for x in other if x['tag']==tag]
        negatives[tag]=dict(total=len(sub),false_route=sum(y['accept'] for y in sub),
                print_or_group=sum(y['cls']>=PRINT for y in sub))
    ledger=compress(TARGET/(part+'-grades.jsonl.gz'),rows)
    report=dict(split=part,bindings=pins,predictions=sealed,grades=ledger,threshold=threshold,
            history=summarize(hist),by_source=by_source,by_stage=by_stage,support=by_known,
            negatives=negatives,device=owner.usage(),seconds=time.perf_counter()-start,nearest_seconds=comp)
    write(dest,report)
    print('closed',part,sha(dest),threshold,report['history'],negatives,flush=True)


if __name__=='__main__':
    with job(fraction=.607) as active:
        main(active,sys.argv[1])
