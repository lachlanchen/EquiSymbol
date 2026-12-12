"""Compare a plane-of-light correction with unchanged pixels on the existing sample."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import hashlib
import time

import cv2
import numpy as np
import orjson
import torch

from radial.glyph_pixels import ink_field
from radial.stream_vision import image_from
from radial.glyph_light import Camera,level
from research.check_stream_script import (CARD,TARGET,STRESS,HISTORY,records,verify,DEV,degrade)
from research.evaluate_stream_sign import compress
from research.stream_legend import EVIDENCE,sha,read,write
from research.stream_probe import sources,match
from research.stream_pages import pages
from research.stream_page_dev import contains,in_area

PLAN=EVIDENCE/'light-plan.md'
RESULT=EVIDENCE/'light'/'dev.json'


def close(result):
    m=result['modern']['augmented']
    if (m['exact']-m['previous'])*20<m['n']:
        return False
    for g in ('history','modern'):
        for v in result[g].values():
            if (v['previous']-v['exact'])*200>v['n']:
                return False
    for g in ('line','original','typeset'):
        c=result[g]['raw']
        if c['previous']>c['exact'] or c['sign']>0:
            return False
    return True


def control():
    for item,pic in sources('dev'):
        yield 'line',item,pic
    for name in ('original','typeset'):
        for item,pic in pages('dev',name):
            yield name,item,pic


def correct(tag,meta,out):
    if tag=='original':
        raw=out.payload()
        raw['size']=meta['size']
        return sum(int(contains(meta['book'],a['text'],in_area(a,raw))) for a in meta['anchors'])
    return match(meta['label' if tag=='line' else 'text'],out.text)['correct']


@torch.inference_mode()
def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    t0=time.monotonic()
    paths=verify()
    assert read(DEV)['inputs']==paths
    paths.update({str(p):sha(p) for p in (
        PLAN,DEV,STRESS,'radial/glyph_light.py','research/check_stream_light.py',
        'research/stream_page_dev.py','research/stream_probe.py','research/stream_pages.py')})
    manifest=read(STRESS)
    assert sha(CARD)==manifest['card']
    raw=TARGET/'script-stress.jsonl.gz'
    assert sha(raw)==manifest['data']
    with gzip.open(raw) as fp:
        stored={row['source']:row for row in map(orjson.loads,fp)}
    assert len(stored)==manifest['records']
    camera=Camera.load(private=TARGET)
    allrows=[]
    stats=defaultdict(lambda:defaultdict(Counter))
    bytag=defaultdict(lambda:defaultdict(Counter))
    census=defaultdict(Counter)
    checked=set()
    for i,tag,k,pic,truth,ref in records():
        group='history' if tag in HISTORY else 'modern'
        sample=k in stored and k not in checked
        for label,source in [('clean',pic),('augmented',None)]:
            if label=='augmented':
                if not sample:
                    continue
                source=degrade(pic,k)
                assert hashlib.sha256(source).hexdigest()==stored[k]['modified']
            pixels=ink_field(image_from(source))
            field=level(pixels)
            changed=field is not pixels
            census[tag][label+'_all']+=1
            census[tag][label+'_changed']+=int(changed)
            if not sample and not changed:
                continue
            if sample:
                current=stored[k]['modes'][label]
                prior=current['new']
                sign=bool(current['new_sign'])
                assert (prior==truth)==bool(current['new_exact'])
            else:
                v=camera.reader.from_field(pixels)
                prior=v.text
                sign=getattr(v,'sign',None) is not None
            if changed:
                r=camera(source)
                output=r.text
                accepted=getattr(r,'sign',None) is not None
            else:
                output=prior
                accepted=sign
            entry=dict(n=1,changed=int(changed),previous=int(prior==truth),exact=int(output==truth),
                  gain=int(output==truth and prior!=truth),loss=int(prior==truth and output!=truth),
                  sign=int(accepted),old_sign=int(sign))
            if sample:
                stats[group][label].update(entry)
                bytag[ref['case']][label].update(entry)
            else:
                assert label=='clean'
                stats[group]['extra_changed'].update(entry)
            allrows.append(dict(source=k,condition=label,sample=sample,tag=ref['case'],
                               observed=output,old=prior,**entry))
        if sample:
            checked.add(k)
        if (i+1)%3000==0:
            print('position',i+1,round(time.monotonic()-t0,2),flush=True)
    assert checked==set(stored)
    for group in ('modern','history'):
        for label in ('clean','augmented'):
            assert stats[group][label]['n']==(1595 if group=='modern' else 1959)
    print('stress',dict(stats),flush=True)
    for j,(tag,row,pic) in enumerate(control()):
        pixels=ink_field(image_from(pic))
        corrected=level(pixels)
        counter=stats[tag]['raw']
        count=len(row['anchors']) if tag=='original' else 1
        counter.update(dict(total=count,images=1,changed=int(corrected is not pixels)))
        if corrected is not pixels:
            old=camera.reader.from_field(pixels)
            new=camera(pic)
            previous,score=[correct(tag,row,v) for v in (old,new)]
            entry=dict(n=count,previous=previous,exact=score,sign=int(getattr(new,'sign',None) is not None),
                       old_sign=int(getattr(old,'sign',None) is not None))
            counter.update(entry)
            allrows.append(dict(source=row['png'],condition='raw',sample=False,tag=tag,
                                observed=new.text,old=old.text,**entry))
        if (j+1)%200==0:
            print('controls',j+1,round(time.monotonic()-t0,2),flush=True)
    assert j+1==1064
    accepted=close(stats)
    output=compress(TARGET/'light-dev.jsonl.gz',allrows)
    report=dict(bindings=paths,rows=output,totals=stats,detail=bytag,all_changes=census,accepted=accepted,
                seconds=time.monotonic()-t0)
    write(RESULT,report)
    print('decision',accepted,sha(RESULT),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
