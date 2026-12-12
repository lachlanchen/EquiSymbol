"""Controlled full input replay for arm selection on development only."""
from pathlib import Path
import gzip
import json
import sys
import time

import cv2
import numpy as np
import torch

from radial.stream_reader import GlyphReader
from research.stream_read_dev import restore
from research.stream_legend import ROOT,EVIDENCE,write,read,sha
from research.stream_probe import sources
from research.stream_whole_dev import assess,save
from research.stream_page_dev import inference


def logged(name):
    for row in gzip.open(ROOT/(name+'.jsonl.gz'),'rb'):
        yield json.loads(row)


def lines(reader,tag,part):
    path=ROOT/(tag+'.jsonl.gz')
    if path.exists():
        raise FileExistsError(path)
    out=[]
    times=[]
    for record,image in sources(part):
        begin=time.perf_counter()
        answer=reader(image)
        times.append(time.perf_counter()-begin)
        assert reader(answer.text).ids==answer.ids
        assert reader({'ids':answer.ids}).text==answer.text
        assert reader({'codepoints':[ord(x) for x in answer.text]}).ids==answer.ids
        out.append(dict(record,**answer.payload(),origin=record['source'],seconds=times[-1]))
        out[-1]['source']=record['source']
    digest=save(path,out)
    scores=assess(out)
    return dict(raw=digest,seconds=sum(times),p50=float(np.median(times)),
        p95=float(np.quantile(times,.95)),results=scores,inputs=len(out))


def comparisons(a,b):
    directions=0
    flow=0
    changed=0
    count=0
    for x,y in zip(logged(a),logged(b),strict=True):
        assert x['png']==y['png']
        directions+=x['orientation']['turns']!=y['orientation']['turns']
        flow+=x['orientation']['vertical']!=y['orientation']['vertical']
        changed+=x['text']!=y['text']
        count+=1
    return dict(count=count,direction=directions,flow=flow,text=changed)


def run(choice):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tag='adaptive-'+choice
    model,pins=restore('continued',True)
    pins.update({str(k):sha(k) for k in (Path(__file__),'radial/stream_reader.py','radial/glyph_sign.py',
                     'research/stream_page_dev.py',EVIDENCE/'reader-plan.md',EVIDENCE/'pages-dev-orient.json',
                     EVIDENCE/'continued-orient.json')})
    ref=read(EVIDENCE/'continued-orient.json')
    assert ref['raw']==sha(ROOT/'continued-orient.jsonl.gz')
    assert read(EVIDENCE/'pages-dev-orient.json')['typeset']['raw']==sha(ROOT/'pages-dev-orient-typeset.jsonl.gz')
    net=GlyphReader.from_model(model,quick=choice=='early',fold=True)
    line=lines(net,tag,'dev')
    print('lines',line['seconds'],line['p50'],line['p95'],flush=True)
    layout=inference(net,'dev','typeset',tag)
    diff=comparisons('continued-orient',tag)
    full=comparisons('pages-dev-orient-typeset',tag+'-typeset')
    differences={k:item['exact']-ref['results'][k]['exact'] for k,item in line['results'].items()}
    old=read(EVIDENCE/'pages-dev-orient.json')['typeset']['results']
    typed={k:item['exact']-old[k]['exact'] for k,item in layout['results'].items()}
    ok=(full['direction']==full['flow']==0 and min(differences.values())>=0
           and min(typed.values())>=0 and ref['p50']>line['p50'])
    report=dict(conditions=pins,choice=choice,lines=line,layouts=layout,diff=diff,
                full=full,exact=differences,layouts_exact=typed,passed=ok)
    write(EVIDENCE/(tag+'.json'),report)
    print('closed',choice,ok,diff,full,differences,typed,flush=True)


if __name__=='__main__':
    assert sys.argv[1] in ('early','fold')
    run(sys.argv[1])
