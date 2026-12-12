"""Challenge: separate, arrange and identify historical drawings in a single bitmap."""
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
import sys
import time

import cv2
import orjson
import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
import torch

from radial.glyph_series import SeriesCamera,series
from radial.glyph_pixels import ink_field
from research.check_stream_stencil import restore, FIT, RESULT as STENCIL, ASSET
from research.check_stream_light import correct
from research.check_stream_script import degrade
from research.stream_heritage import TARGET,EVIDENCE,original,roster,hashed
from research.stream_legend import read,write,sha
from research.stream_pages import pages
from research.stream_probe import sources
from research.evaluate_stream_sign import compress as save,verify


def compress(path,rows):
    # Some of the original deskewed coordinates are NumPy floating-point scalars.
    return save(path,(orjson.loads(orjson.dumps(row,option=orjson.OPT_SERIALIZE_NUMPY)) for row in rows))

PUB=EVIDENCE/'series'
ORIGINS=('hanziyuan','obimd','evobc')
LENGTHS=(2,3,4,6)


def montage(images,rng,vertical):
    """Use the original resolution as one input to scale selection. Maintain upright signs."""
    padding=rng.uniform(.045,.19)
    side=int(rng.integers(38,104))
    border=max(2,round(side*padding))
    stride=side+round(rng.uniform(.08,.30)*side)
    short=side+2*border
    long=short+stride*(len(images)-1)
    page=Image.new('L',(short,long) if vertical else (long,short),255)
    boxes=[]
    for j,pic in enumerate(images):
        size=int(rng.integers(round(side*.82),side+1))
        scaled=pic.resize((size,size),Image.Resampling.BILINEAR)
        offset=int(rng.integers(-border//2,border//2+1))
        a=j*stride+border+int(rng.integers(0,side-size+1))
        b=border+(side-size)//2+offset
        xy=(b,a) if vertical else (a,b)
        page.paste(scaled,xy)
        x,y,w,h=cv2.boundingRect((np.asarray(scaled)<158).astype('u1'))
        assert w*h
        boxes.append([xy[0]+x,xy[1]+y,xy[0]+x+w,xy[1]+y+h])
    buf=BytesIO()
    page.save(buf,format='PNG')
    return buf.getvalue(),boxes


def groups(part):
    rng=np.random.default_rng({'dev':24301,'test':24302}[part])
    buckets=defaultdict(list)
    for r in roster(part):
        buckets[r['source']].append(r)
    with (TARGET/(part+'.bits')).open('rb') as fp:
        for src in ORIGINS:
            drawn=rng.permutation(len(buckets[src]))
            at=0
            for j in range(180):
                n=LENGTHS[j%4]
                vertical=bool((j//4)%2)
                seq=[buckets[src][k] for k in drawn[at:at+n]]
                if len(seq)<n:
                    break
                at+=n
                image,boxes=montage([original(fp,x) for x in seq],rng,vertical)
                yield image,dict(group=src,number=j,order='v' if vertical else 'h',n=n,
                    inputs=[x['sha'] for x in seq],png=hashed(image),boxes=boxes,
                    target=''.join(x['c'] for x in seq))


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    def area(c):
        return (c[2]-c[0])*(c[3]-c[1])
    return x*y/(area(a)+area(b)-x*y)


def score(row,donor):
    boxes=row['boxes']
    pred=row['actual'].get('signs',[])
    current=row['actual']['text']
    base=row['baseline']['text']
    gold=row['target']
    overlaps=[iou(a,b['box']) for a,b in zip(boxes,pred)]
    return dict(n=len(gold),actual=int(current==gold),previous=int(base==gold),attempt=int(bool(pred)),
                correct_axis=int(bool(pred) and (row['order']=='v')==row['actual']['orientation']['vertical']),
                localized=int(len(gold)==len(pred) and min(overlaps)>=.5),
                covered=sum(z>=.5 for z in overlaps),changed=int(current!=base),
                emitted=len(current),right_positions=sum(x==y for x,y in zip(current,gold)),
                previous_distance=distance(gold,base),distance=distance(gold,current),
                exchange=int(donor['actual']['text']==gold),exchange_distance=distance(gold,donor['actual']['text']))


def reduction(rows):
    cnt=Counter()
    for x in rows:
        cnt.update(x['scores'])
    return dict(**cnt,cases=len(rows),cer=cnt['distance']/cnt['n'],
        prior_cer=cnt['previous_distance']/cnt['n'],exchanged_cer=cnt['exchange_distance']/cnt['n'],
        median_seconds=float(np.median([x['seconds'] for x in rows])),
        previous_seconds=float(np.median([x['previous_seconds'] for x in rows])))


def paired(rows):
    diff=np.asarray([x['scores']['actual']-x['scores']['previous'] for x in rows])
    rng=np.random.default_rng(24309)
    boot=rng.choice(diff,size=(10000,len(rows))).mean(axis=1)
    return dict(mean=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                gained=int((diff>0).sum()),lost=int((diff<0).sum()))


def load():
    assert read(STENCIL)['accepted']
    return SeriesCamera.load(private=TARGET,stencil=ASSET,expected=read(FIT)['model'])


def negatives(part):
    # A negative means "not a series of historical signs". Preserve every ordinary input.
    with (TARGET/(part+'.bits')).open('rb') as fp:
        for r in roster(part):
            yield 'single',r['sha'],r['c'],original(fp,r)
    used=set()
    for r in read(TARGET/(part+'-type.json')):
        path=TARGET/(part+'-type')/(r['png']+'.png')
        assert sha(path)==r['png']
        with Image.open(path) as im:
            yield 'type',r['png'],r['value'],im
            if r['png'] not in used:
                used.add(r['png'])
                blur=degrade(im,r['png'])
                with Image.open(BytesIO(blur)) as noisy:
                    yield 'simulated',hashed(blur),r['value'],noisy
    for meta,image in sources(part):
        yield 'line',meta['png'],meta,image
    for kind in ('original','typeset'):
        for meta,image in pages(part,kind):
            yield kind,meta['png'],meta,image


def controls(part,model,ordinary):
    groups=defaultdict(Counter)
    rows=[]
    reader=model.reader
    for tag,key,truth,im in negatives(part):
        cnt=groups[tag]
        cnt['n']+=1
        value=reader.transform(ink_field(im))
        call=series(reader.sign,value)
        if call is None:
            continue
        old=ordinary(im)
        new=model(im)
        assert tuple(new.signs)==call[0]
        def exact(out):
            return correct(tag,truth,out) if isinstance(truth,dict) else int(out.text==truth)
        cnt['calls']+=1
        delta=exact(new)-exact(old)
        cnt['gain']+=max(0,delta)
        cnt['loss']+=max(0,-delta)
        rows.append(dict(tag=tag,key=key,delta=delta,base=old.payload(),actual=new.payload()))
    ordinary=sum((g for k,g in groups.items() if k!='single'),Counter())
    limits=[groups['single'],ordinary]
    valid=all(g['calls']*1000<=g['n'] for g in limits)
    valid=valid and all((g['loss']-g['gain'])*200<=g['n'] for g in groups.values())
    return dict(groups=dict(groups),combined=ordinary,passed=valid),rows


@torch.inference_mode()
def main(part):
    started=time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest=PUB/(part+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    deps=verify(part)
    for p in (STENCIL,FIT,Path(__file__),EVIDENCE/'series-plan.md','radial/glyph_series.py',
              'radial/glyph_script.py','radial/glyph_small.py','radial/glyph_light.py',
              TARGET/'script.json','research/check_stream_script.py'):
        deps[str(p)]=sha(p)
    if part=='test':
        from research.lock_stream_input import check
        check()
        assert read(PUB/'dev.json')['selected']
        deps[str(PUB/'dev.json')]=sha(PUB/'dev.json')
    old=restore()
    net=load()
    n=sum(p.numel() for p in net.parameters())
    assert n==sum(p.numel() for p in old.parameters())
    results=[]
    for j,(data,item) in enumerate(groups(part)):
        tic=time.perf_counter()
        response=net(data)
        first=time.perf_counter()
        earlier=old(data)
        end=time.perf_counter()
        results.append(dict(**item,actual=response.payload(),baseline=earlier.payload(),
                        seconds=first-tic,previous_seconds=end-first))
        if not (j+1)%90:
            print('measured',j+1,round(time.monotonic()-started,2),flush=True)
    raw=compress(TARGET/(part+'-series-raw.jsonl.gz'),results)
    for name in ORIGINS:
        ordered=[r for r in results if r['group']==name]
        for row,donor in zip(ordered,ordered[1:]+ordered[:1]):
            row.update(donor=donor['png'],scores=score(row,donor))
    ledger=[{k:v for k,v in item.items() if k not in ('target','actual','baseline','boxes')}
            for item in results]
    per=compress(TARGET/(part+'-series-grades.jsonl.gz'),ledger)
    totals=reduction(results)
    cmp=paired(results)
    print('series',totals,cmp,flush=True)
    negatives,failures=controls(part,net,old)
    false_calls=compress(TARGET/(part+'-series-control.jsonl.gz'),failures)
    grouped={}
    for item in ('order','group','n'):
        grouped[item]={k:reduction([x for x in results if x[item]==k])
                      for k in sorted({r[item] for r in results})}
    passed=(negatives['passed'] and cmp['interval'][0]>0 and totals['cer']<=.75*totals['prior_cer']
            and totals['median_seconds']<.15)
    write(dest,dict(inputs=deps,raw=raw,ledger=per,control=negatives,negative_responses=false_calls,
            total=totals,delta=cmp,selected=passed,parts=grouped,parameters=n,
            seconds=time.monotonic()-started))
    print('decision',sha(dest),passed,negatives,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
