"""Check a camera roll change using the raw stream and prior controls."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import gzip
from io import BytesIO
from pathlib import Path
import time

import cv2
import numpy as np
import orjson
from PIL import Image
import torch

from radial.glyph_roll import RollingCamera,projection
from radial.glyph_pixels import ink_field
from research.stream_legend import ROOT,EVIDENCE,sha,read,write
from research.stream_probe import match
from research.stream_roll import run,load,HERE,PUB,PLAN,scores
from research.stream_page_dev import pages
from research.check_stream_light import correct
from research.check_stream_script import records,degrade,HISTORY
from research.stream_series import groups,compress
from research.stream_whole_dev import assess


def read_branch(part,arm,mode):
    rec=read(PUB/f'{part}-{arm}.json')
    path=HERE/f'{part}-{arm}-{mode}.jsonl.gz'
    assert sha(path)==rec['data'][mode]
    with gzip.open(path) as f:
        rows=list(map(orjson.loads,f))
    assert scores(rows)==rec['by'][mode]
    return rows


def contrast(part,arm,mode):
    a=read_branch(part,'joint',mode)
    b=read_branch(part,arm,mode)
    pairs=list(zip(a,b,strict=True))
    assert all((x['label'],x['challenge'],x['png'])==(y['label'],y['challenge'],y['png']) for x,y in pairs)
    stats=defaultdict(Counter)
    records=[]
    skew=[]
    truth=[]
    for old,new in pairs:
        group=old['group']
        x,y=(match(g['label'],g['text']) for g in (old,new))
        d=y['correct']-x['correct']
        err=float(new['frame']['deskew']-new['roll'])
        frame=new['frame']
        for k in (group,'all'):
            stats[k].update(n=1,before=x['correct'],after=y['correct'],gain=int(d>0),loss=int(d<0),
             diff=d,edits_before=x['edit'],edits_after=y['edit'],characters=y['chars'],
             changed=int(old['text']!=new['text']),turned=int(frame['orientation']['turns']==new['turns']),
             estimated=int(abs(frame['deskew'])>=1.75),within_one_degree=int(abs(err)<=1.))
        records.append(d)
        skew.append(err)
        truth.append(new['roll'])
    rng=np.random.default_rng(24312)
    resamples=rng.choice(np.asarray(records,dtype=np.int8),size=(10000,len(records)),replace=True)
    observed=float(np.mean(records))
    lo,hi=np.quantile(resamples.mean(1),[.025,.975])
    d=stats['all']
    ratio=d['edits_after']/max(d['edits_before'],1)
    latency=np.median([g['elapsed'] for g in b])
    result=dict(groups=dict(stats),average_gain=observed,interval=[float(lo),float(hi)],
        relative_cer_drop=1.-ratio,median_seconds=float(latency),
        median_absolute_degrees=float(np.median(np.abs(skew))))
    if mode=='clean':
        old,new=assess(a),assess(b)
        delta=new['all-reprints']['cer']-old['all-reprints']['cer']
        ok=(delta<=.005 and all(c['diff']>=-2 for k,c in stats.items() if k!='all'))
        result.update(reprint_cer_delta=delta)
    else:
        ok=(lo>0 and ratio<=.80 and latency<.20)
    return dict(**result,passed=bool(ok))


def items():
    for label in ('original','typeset'):
        for meta,im in pages('dev',label):
            yield label,meta['png'],im,None,meta
    for image,meta in groups('dev'):
        yield 'series-'+meta['group'],meta['png'],image,meta['target'],None
    seen=set()
    for i,k,key,im,truth,_ in records():
        yield k,key,im,truth,None
        if key not in seen and (k not in HISTORY or not i%7):
            seen.add(key)
            changed=degrade(im,key)
            yield 'degraded-'+k,sha256(changed).hexdigest(),changed,truth,None


def check_controls(arm):
    baseline=load()
    candidate=load(RollingCamera)
    groups=defaultdict(Counter)
    rows=[]
    t0=time.monotonic()
    for i,(tag,key,im,truth,meta) in enumerate(items()):
        field=ink_field(Image.open(BytesIO(im)) if isinstance(im,bytes) else im)
        estimate=projection(candidate.reader.transform(field))
        rec=groups[tag]
        rec.update(n=1,diff=0)
        row=dict(tag=tag,key=key,angle=estimate)
        rows.append(row)
        # The new branch is entered strictly after both historical gates.
        # Unselected images follow the unchanged parent code.
        if estimate is None:
            continue
        a,b=baseline(im),candidate(im)
        assert candidate({'ids':b.ids}).text==b.text
        if meta is not None:
            l,r=(int(correct(tag,meta,x)) for x in (a,b))
        else:
            l,r=(int(x.text==truth) for x in (a,b))
        rec.update(eligible=1,changed=int(a.text!=b.text),
            diff=r-l,loss=max(l-r,0),gain=max(r-l,0))
        row.update(left=a.payload(),right=b.payload(),prev=l,current=r)
        if sum(s['eligible'] for s in groups.values())%100==0:
            print('controls',i,tag,round(time.monotonic()-t0,1),flush=True)
    for k,rec in groups.items():
        rec['passed']=rec['diff']>=(0 if k in ('original','typeset') else -.005*rec['n'])
    return dict(groups=dict(groups),seconds=time.monotonic()-t0,
                passed=all(r['passed'] for r in groups.values()),
                details=compress(HERE/f'{arm}-controls.jsonl.gz',rows))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--controls',action='store_true')
    args=ap.parse_args()
    arm=args.arm
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prev=PUB/'dev-joint.json'
    start=time.monotonic()
    base=read(prev)
    assert base['losses']>=.1*base['by']['clean']['groups']['all']['examples']
    assert all(sha(k)==v for k,v in base['inputs'].items())
    if args.measure:
        run(load(RollingCamera),arm,'dev')
    result=PUB/f'{arm}-comparison.json'
    if result.exists():
        raise FileExistsError(result)
    check={}
    for k in ('clean','altered'):
        r=check[k]=contrast('dev',arm,k)
        print(k,r['groups']['all'],r['relative_cer_drop'],r['interval'],flush=True)
    if all(r['passed'] for r in check.values()) or args.controls:
        check['controls']=check_controls(arm)
        print(check['controls']['groups'],flush=True)
    check['passed']=all(v['passed'] for v in check.values())
    check['inputs']={str(p):sha(p) for p in [PLAN,prev,PUB/f'dev-{arm}.json',
          'radial/glyph_roll.py','research/stream_roll.py','research/check_stream_roll.py',
          'research/check_stream_light.py','research/check_stream_script.py','research/stream_series.py']}
    check['seconds']=time.monotonic()-start
    write(result,check)
    print('passed',check['passed'])


if __name__=='__main__':
    main()
