"""Grade only after all single-image decisions and page pictures are immutable."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import time
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from radial.stream_folio import Folio,Glyph,png
from radial.stream_hand_page import Interval
from research.stream_alphabets import (OUT,background,challenge,path,CHALLENGE,
                                        sha,read,write,identity)
from research.stream_hand_layout import layout,MODES
from research.emit_stream_atlas import (PIN,ALL,FREEZE,LEDGER,PICTURES,bind,RESULT,encode)


REPORT=OUT/'result.json'


def edit(pred,gold):
    cost=np.arange(len(gold)+1,dtype=int).tolist()
    for i,key in enumerate(pred):
        nxt=[i+1]
        for j,k in enumerate(gold):
            nxt.append(min(nxt[-1]+1,cost[j+1]+1,cost[j]+int(key!=k)))
        cost=nxt
    return cost[-1]


def correspondence(run,names,data):
    def address(x):
        normal=Path(x.replace(chr(92),'/'))
        if len(normal.parts)<2:
            raise ValueError('A paired file must have a training or test directory')
        a,b=normal.parts[-2:]
        if a not in ('training','test') or (len(normal.parts)>2 and normal.parts[-3]!=run):
            raise ValueError('Correspondence from another run')
        return a+'/'+b
    entries=[line.split() for line in data.decode('utf-8-sig').splitlines() if line.strip()]
    if len(entries)!=20 or any(len(x)!=2 for x in entries):
        raise ValueError('Expected twenty official rows')
    answers={address(row[0]):address(row[1]) for row in entries}
    refs=list(map(address,names['training']))
    q=list(map(address,names['test']))
    if (sorted(answers)!=q or sorted(answers.values())!=refs or
           len(set(refs))!=20 or len(set(q))!=20):
        raise ValueError('Unknown file assignment or unsorted source')
    return [refs.index(answers[x]) for x in q]


def verify_scores(g):
    a=np.array(g['scores'])
    h=g.get('receipt',g.get('decision'))
    if a.ndim!=2 or not np.isfinite(a).all() or not a.shape[1] or (abs(a)>1.001).any():
        raise ValueError('Invalid evidence')
    ranks=np.argsort(-a,axis=1,kind='stable')
    assert ranks[:,0].tolist()==list(h['best'])==list(h['used'])
    assert (ranks[:,1].tolist() if a.shape[1]>1 else [-1]*len(a))==list(h['runner'])
    assert a.max(1).tolist()==list(h['cosine'])
    return list(h['best'])


class Readback:
    def __init__(self,z):
        self.z=z
        self.taken=set()

    def get(self,key):
        raw=self.z.read(key+'.png')
        if identity(raw)!=key:
            raise ValueError('Corrupted picture')
        self.taken.add(key)
        return raw

    def check(self,key,reference):
        if not len(reference):
            assert key is None
        else:
            got=Folio.read(self.get(key))
            assert all((a.width,a.height,a.rgba)==(b.width,b.height,b.rgba)
                   for a,b in zip(got.cells,reference.cells,strict=True))
            assert got.fingerprint==reference.fingerprint


def original(row,images,archive,selected,threshold):
    raw=encode([z for f,z in images['training']])
    query=encode([z for f,z in images['test']])
    archive.check(row['keys'],raw)
    archive.check(row['queries'],query)
    assert set(row['models'])==set(ALL)
    h=row['modified_hausdorff']
    assert np.asarray(h['costs']).shape==(20,20)
    assert np.argmin(h['costs'],1).tolist()==list(h['best'])
    for key,model in row['models'].items():
        best=verify_scores(model)
        assert len(best)==20
        archive.check(model['returned'],raw.take(best))
        if key==selected:
            used=[i if s>=threshold else -1 for s,i in zip(model['receipt']['cosine'],best)]
            assert used==list(model['safe']['used'])
            accepted=Folio(tuple((raw.cells[i] if i>=0 else slot)
                                    for i,slot in zip(used,query.cells)))
            archive.check(model['safe_picture'],accepted)
            edited=[(best[0]+1)%20,*best[1:]]
            assert edited==list(model['changed']['used'])
            archive.check(model['edit_picture'],raw.take(edited))


def splitcheck(page,part,archive):
    raw=archive.get(part['page'])
    assert raw==png(page.photo)
    pos=[Interval(tuple(g[1:]),g[0]) for g in part['rectangles']]
    assert page.align(pos)==part['matches']
    assert page.align(pos,True)==part['matches_with_lines']
    assert (tuple(pos)==page.ink)==part['exact']
    slices=Folio(tuple(Glyph.from_image(page.photo.crop(p.box)) for p in pos))
    archive.check(part['picture'],slices)
    return slices


def verify_page(item,keys,queries,archive):
    refs=splitcheck(keys,item['keys'],archive)
    q=splitcheck(queries,item['query'],archive)
    assert (not len(refs) or not len(q))==item['empty']
    if item['empty']:
        return
    best=verify_scores(item)
    n=len(refs)
    assert len(q)==len(best)
    chosen=refs.take(best)
    archive.check(item['picture'],chosen)
    archive.check(item['shifted'],refs.take((i+1)%n for i in best))
    moved=refs.take((i+1)%n for i in item['new_order'])
    assert sum(a.digest!=b.digest for a,b in zip(moved.cells,chosen.cells,strict=True)
               )==item['changed_under_permutation']
    archive.check(item['permuted'],moved)


def authorize(external):
    if sha(FREEZE)!=external:
        raise ValueError('Need an external digest of all four trials')
    seal=read(FREEZE)
    if (bind(seal['fit'])!=seal['pins'] or sha(LEDGER)!=seal['ledger']
             or sha(PICTURES)!=seal['pictures']):
        raise ValueError('Unbound weight, code or prediction')
    rows=[json.loads(k) for k in gzip.decompress(LEDGER.read_bytes()).splitlines()]
    selected=seal['chosen']
    study=read(RESULT)
    assert study['selected']==selected and len(rows)==20
    threshold=study['development'][selected]['threshold']
    rng=np.random.default_rng(522017)
    with ZipFile(PICTURES) as z:
        archive=Readback(z)
        for (key,images),r in zip(challenge(PIN),rows,strict=True):
            assert r['run']==key
            assert r['files']=={n:[f for f,x in a] for n,a in images.items()}
            original(r,images,archive,selected,threshold)
            assert set(r['pages'])==set(MODES)
            for mode in MODES:
                keys,queries=[layout(rng,[v for _,v in images[g]],mode) for g in ('training','test')]
                assert set(r['pages'][mode])=={'threshold','deployed'}
                for item in r['pages'][mode].values():
                    verify_page(item,keys,queries,archive)
        assert len(z.namelist())==len(archive.taken)==seal['pictures_count']
    return rows,selected,threshold


def count_page(item,expected):
    kt=item['keys']['matches']
    qt=item['query']['matches']
    if item['empty']:
        outputs=[-1]*len(qt)
        wrong=list(outputs)
    else:
        outputs=[kt[j] for j in item['decision']['used']]
        wrong=[kt[(j+1)%len(kt)] for j in item['decision']['used']]
    def strict(answers):
        # A split or merged crop receives no correct alignment.
        return sum(x>=0 and y>=0 and y==expected[x] for x,y in zip(qt,answers,strict=True))
    return dict(n=len(expected),returned=len(outputs),keys=len(kt),
          key_ink=sum(x>=0 for x in kt),query_ink=sum(x>=0 for x in qt),
          key_pages=int(item['keys']['exact']),query_pages=int(item['query']['exact']),
          hits=int(strict(outputs)),shifted_hits=int(strict(wrong)),
          edits=edit(outputs,expected),shifted_edits=edit(wrong,expected),
          complete=int(outputs==expected),empty=int(item['empty']),
          moves=item.get('changed_under_permutation',0))


def metrics(row,expected,selected,threshold):
    n=len(expected)
    h=row['modified_hausdorff']
    out={'MHD':sum(a==b for a,b in zip(h['best'],expected))}
    for k,g in row['models'].items():
        out[k]=sum(a==b for a,b in zip(g['receipt']['used'],expected))
    g=row['models'][selected]
    present=g['safe']['used']
    scores=np.array(g['scores'],copy=True)
    scores[np.arange(n),expected]=-np.inf
    refusal=dict(accepted=sum(j!=-1 for j in present),
              correct_and_accepted=sum(a==b for a,b in zip(present,expected)),
              false_accept=int((scores.max(1)>=threshold).sum()))
    pages={m:{k:count_page(x,expected) for k,x in v.items()} for m,v in row['pages'].items()}
    return dict(run=row['run'],truth=expected,hits=out,safe=refusal,pages=pages)


def summarize(records,selected):
    def combine(fn):
        result=Counter()
        for d in records:
            result.update(fn(d))
        return dict(result)
    n=len(records)*20
    draws=np.random.default_rng(522014).integers(len(records),size=(10000,len(records)))
    def ci(seq):
        a=np.asarray(seq,dtype=int)
        return dict(mean=float(a.mean()/20),
                    ci95=(np.percentile(a[draws].mean(1),[2.5,97.5])/20).tolist())
    hits=combine(lambda d:d['hits'])
    accuracy={k:ci([d['hits'][k] for d in records]) for k in hits}
    gain=ci([d['hits'][selected]-d['hits']['MHD'] for d in records])
    safe=combine(lambda d:d['safe'])
    recommendation=dict(reference=bool(hits[selected]*100>=85*n and gain['ci95'][0]>0),
          reject=(safe['correct_and_accepted']*5>=4*n and safe['false_accept']*5<=n))
    pages={}
    for mode in MODES:
        pages[mode]={}
        for k in ['deployed','threshold']:
            def project(x): return x['pages'][mode][k]
            r=combine(project)
            r['paired_vs_single']=ci([project(d)['hits']-d['hits'][selected] for d in records])
            r['strict']=ci([project(d)['hits'] for d in records])
            r['edit_rate']=r['edits']/n
            pages[mode][k]=r
        g=pages[mode]['deployed']['hits']
        recommendation[mode]=bool(5*g>=4*n and (hits[selected]-g)*20<=n)
    return dict(chosen=selected,hits=hits,accuracy=accuracy,gain_vs_mhd=gain,safe=safe,
           pages=pages,n=n,recommend=recommendation)


def overlap():
    banks={k:{identity(a.tobytes()) for _,_,images in background(PIN,k)
                  for a in images} for k in ('fit','dev')}
    items=[identity(x.tobytes()) for _,group in challenge(PIN) for side in group.values() for f,x in side]
    return dict(drawings=len(items),distinct=len(set(items)),overlap={
        k:dict(occurrences=sum(i in b for i in items),distinct=len(set(items)&b)) for k,b in banks.items()})


def score(external):
    if REPORT.exists():
        raise FileExistsError('Keep the original grades')
    t=time.monotonic()
    rows,selected,threshold=authorize(external)
    grades=[]
    with ZipFile(path(CHALLENGE)) as z:
        for row in rows:
            directory=Path(row['files']['test'][0]).parent.parent
            data=z.read(str(directory/'class_labels.txt'))
            expected=correspondence(row['run'],row['files'],data)
            grades.append(metrics(row,expected,selected,threshold))
    results=summarize(grades,selected)
    cost={key:{m:sum(r['models'][key][m] for r in rows) for m in
             ('bind_s','query_s','direct_mismatch')} for key in ALL}
    for k,v in cost.items():
        v['max_drift']=max(r['models'][k]['direct_error'] for r in rows)
    cost['MHD']=dict(seconds=sum(r['modified_hausdorff']['seconds'] for r in rows))
    write(REPORT,dict(freeze=external,threshold=threshold,overlap=overlap(),results=results,
        records=grades,cost=cost,invocation=os.environ.get('INVOCATION_ID'),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed=time.monotonic()-t))
    print('scored',sha(REPORT),selected,results['hits'],results['gain_vs_mhd'],
          results['safe'],results['recommend'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('freeze')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    score(args.freeze)
