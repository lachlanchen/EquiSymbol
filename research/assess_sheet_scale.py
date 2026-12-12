"""Development comparison at native page scale. No target is sent to the network."""
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from radial.glyph_sheet import SheetInput,detailed
from radial.glyph_pixels import ink_field
from radial.stream_reader import adaptive
from research.stream_legend import ROOT,EVIDENCE,ASSETS,sha,read,write
from research.stream_pages import pages
from research.stream_page_dev import originals
from research.stream_probe import sources
from research.stream_whole_dev import save
from research.timed_stream_reader import logged

PUBLIC=EVIDENCE/'sheet-scale'
CONTROL='deployed-ink-dev-original'
REF=EVIDENCE/'deployed-ink-dev.json'
CODE='radial/glyph_sheet.py'
PROTOCOL=EVIDENCE/'sheet-scale-plan.md'
LOCK=PUBLIC/'direction.json'
SERIES=ROOT/'sheet-scale-orient.jsonl.gz'
DEV='dev'


def load():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert sha(ROOT/(CONTROL+'.jsonl.gz'))==read(REF)['pages']['raw']
    images=read(ASSETS/'vision.json')
    assert all(sha(f)==h for f,h in images['source'].items())
    assert read(REF)['manifest']==sha(ASSETS/'vision.json')
    return SheetInput.load(ASSETS)


def estimate():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    owner=load()
    net=owner.reader
    unchanged=Counter()
    for tag,src in [('lines',sources(DEV)),('layouts',pages(DEV,'typeset'))]:
        for _,pic in src:
            assert not detailed(ink_field(pic))
            unchanged[tag]+=1
    assert unchanged==dict(lines=728,layouts=180)
    ratings=[]
    measures={'small':Counter(),'local':Counter()}
    start=time.perf_counter()
    for i,((source,pic),old) in enumerate(zip(pages(DEV,'original'),logged(CONTROL),strict=True)):
        assert source['png']==old['png']
        ink=ink_field(pic)
        for n in range(4):
            turned=np.ascontiguousarray(np.rot90(ink,n))
            grad={}
            for name,pred in [('small',adaptive(net.compass,turned,net.quick)),('local',net.direction(turned))]:
                if name=='small' and n==0:
                    assert old['orientation']['turns']==pred.turns
                    assert old['orientation']['vertical']==pred.vertical
                grad[name]=vars(pred)
                v=measures[name]
                v['total']+=1
                v['right']+=int(n==pred.turns)
                v['vertical']+=int(pred.vertical)
                if n==0:
                    v['upright_correct']+=int(n==pred.turns)
                v['turn_'+str(n)]+=int(n==pred.turns)
            ratings.append(dict(png=source['png'],book=source['book'],target=n,**grad))
        if (i+1)%16==0:
            print(i+1,measures['small']['right'],measures['local']['right'],time.perf_counter()-start,flush=True)
    paths=[str(Path(__file__)),CODE,REF,PROTOCOL,ASSETS/'vision.json',
           'research/stream_page_dev.py','research/stream_pages.py']
    result=dict(pins={str(k):sha(k) for k in paths},checks=unchanged,stats=measures,
                sha256=save(SERIES,ratings),seconds=time.perf_counter()-start)
    write(LOCK,result)
    print('done',sha(LOCK),measures,flush=True)


def changed():
    net=load()
    previous=read(LOCK)
    assert all(sha(f)==h for f,h in previous['pins'].items())
    assert sha(SERIES)==previous['sha256']
    angles={v['png']:v for v in logged('sheet-scale-orient') if v['target']==0}
    target=PUBLIC/'decision.json'
    path=ROOT/'sheet-scale-original.jsonl.gz'
    if path.exists() or target.exists():
        raise FileExistsError(target)
    start=time.perf_counter()
    rows=[]
    repeat=0
    for i,((meta,pic),prior) in enumerate(zip(pages(DEV,'original'),logged(CONTROL),strict=True)):
        key=meta['png']
        assert prior['png']==key
        r=angles[key]
        if all(r['small'][f]==r['local'][f] for f in ('turns','vertical')):
            row=dict(prior,orientation=r['local'],reused=True)
        else:
            t=time.perf_counter()
            answer=net(pic)
            row={**meta,**answer.payload(), 'seconds':time.perf_counter()-t,'reused':False}
            assert row['orientation']==r['local']
            assert net({'ids':answer.ids}).text==answer.text==net(answer.text).text
            repeat+=1
            print(i+1,repeat,time.perf_counter()-start,flush=True)
        rows.append(row)
    result=originals(rows)
    old=read(REF)['pages']['results']
    diff={book:z['area']-old[book]['area'] for book,z in result.items()}
    delta=previous['stats']['local']['right']-previous['stats']['small']['right']
    assert len(rows)==156
    ok=delta>0 and sum(diff.values())>=12 and min(diff.values())>=-2
    write(target,dict(direction=sha(LOCK),raw=save(path,rows),areas=result,gains=diff,
          reprocessed=repeat,seconds=time.perf_counter()-start,net_angle=delta,selected=ok))
    print('decision',sha(target),ok,delta,diff,sum(diff.values()),flush=True)


if __name__=='__main__':
    import sys
    {'angle':estimate,'area':changed}[sys.argv[1]]()
