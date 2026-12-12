"""Score CTC-driven letter rectangles and byte-exact open-image transport."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import resource
import time

import cv2
import fitz
import numpy as np
import orjson
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_capture import cut
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from research.stream_legend import EVIDENCE,ROOT,ASSETS,read,sha,write
from research.stream_pages import PAGES,PUBLIC,pages,PDF
from research.stream_roll import load
from research.stream_series import groups as historical

OUT=EVIDENCE/'capture'
PRIVATE=ROOT/'capture'
LOCK=EVIDENCE/'optical-lock.json'
PANEL=EVIDENCE/'optical-panel.json'
RULES=('midpoint','ink')
BOOK=Path.home()/'Downloads'/PDF['ayto']
PLAN=EVIDENCE/'capture-plan.md'


def bindings():
    assert all(sha(k)==v for k,v in read(LOCK)['files'].items())
    assert sha(BOOK)==read(PANEL)['files']['ayto']
    return {str(p):sha(p) for p in (PLAN,LOCK,PANEL,PUBLIC,'research/check_stream_capture.py',
                   'radial/stream_capture.py','radial/stream_folio.py','radial/stream_raster.py',
                   'research/stream_series.py','research/stream_pages.py','tests/test_stream_capture.py',
                   ASSETS/'tiles/manifest.json')}


def ground(page):
    scale=1600/page.rect.width
    letters=[]
    lines=[]
    for block in page.get_text('rawdict',flags=0)['blocks']:
        for line in block.get('lines',[]):
            spans=line['spans']
            if not spans or any(s['size']<7.8 or max(s['color'].to_bytes(3,'big'))>64 for s in spans):
                continue
            chars=[z for span in spans for z in span['chars']]
            label=''.join(k['c'] for k in chars).strip()
            x,y,a,b=line['bbox']
            if (not 30<y<626 or a-x>=200 or not 11<len(label)<58 or
                    not re.fullmatch("[A-Za-z ,;:.'?!()\\-]+",label) or
                    tuple(line['dir'])!=(1.,0.)):
                continue
            selected=[(z['c'],[p*scale for p in z['bbox']]) for z in chars
                      if z['c'].isascii() and z['c'].isalpha()]
            if not selected or any(r<=l or d<=t for _,(l,t,r,d) in selected):
                continue
            lines.append((len(letters),len(letters)+len(selected),
                          [x*scale,y*scale,a*scale,b*scale]))
            letters.extend(selected)
    return dict(lines=lines,letters=letters)


def get_rows(slot):
    return [[c.suggested or '',c.box,c.line] for c in slot.folio.cells if c.box is not None]


def score(src,guess,rule):
    gt=src['ref']['letters']
    lines=src['ref']['lines']
    proposals=guess[rule]['locations']
    good=[(c,b,i) for c,b,i in proposals if c and c.isascii() and c.isalpha()]
    box=np.array([b for _,b,_ in good],dtype=float).reshape(-1,4)
    box*=np.tile(np.array(src['size'])/guess['size'],2)
    labels=np.array([c for c,b,i in good],dtype='U1')
    text=np.array([c for c,b in gt],dtype='U1')
    wx,wy,ex,ey=box.T
    cx,cy=(wx+ex)*.5,(wy+ey)*.5
    edges=[]
    exact=[]
    scopes=[]
    active=np.zeros(len(labels),bool)
    for begin,end,(l,t,r,d) in lines:
        keep=np.flatnonzero((cx>=l)&(cx<r)&(cy>=t)&(cy<d))
        scopes.append(keep)
        active[keep]=True
        relevant=np.flatnonzero((wx<=r+4)&(ex>=l-4)&(wy<=d)&(ey>=t))
        for index in range(begin,end):
            char,(x,y,u,v)=gt[index]
            m=(y+v)/2
            p=relevant
            common=np.minimum(ex[p],u)-np.maximum(wx[p],x)
            union=np.maximum(ex[p],u)-np.minimum(wx[p],x)
            for j in p[(common*2>=union)&(wy[p]<=m)&(ey[p]>=m)]:
                edges.append((index,j))
                if char==labels[j]:
                    exact.append((index,j))
    def tally(links):
        if links:
            g,p=np.array(links).T
        else:
            g=p=np.array([],dtype=np.int64)
        matrix=csr_matrix((np.ones(len(g)),(g,p)),shape=(len(text),len(labels)))
        matched=(maximum_bipartite_matching(matrix,perm_type='column')
                 if len(g) else np.full(len(text),-1))
        unique=int((matched>=0).sum())
        covered=0
        for (start,stop,_),keep in zip(lines,scopes,strict=True):
            ids=matched[start:stop]
            if np.all(ids>=0) and np.array_equal(ids,keep) and np.array_equal(text[start:stop],labels[ids]):
                covered+=1
        return dict(matched=unique,inside=int((active[matched[matched>=0]]).sum()),
                    duplicates=int((np.diff(matrix.indptr)>1).sum()),
                    omitted=int((np.diff(matrix.indptr)==0).sum()),whole=covered)
    return dict(letters=len(text),lines=len(lines),proposed=int(active.sum()),
                geometry=tally(edges),label=tally(exact))


def report(records):
    total=Counter()
    types=('geometry','label')
    for r in records:
        total.update({k:r[k] for k in ('letters','lines','proposed')})
        for key in types:
            total.update({f'{key}_{k}':v for k,v in r[key].items()})
    summary=dict(total)
    for key in types:
        summary[key+'_recall']=total[key+'_matched']/max(1,total['letters'])
        summary[key+'_precision']=total[key+'_inside']/max(1,total['proposed'])
    return summary


def pairs(records):
    a,b=(records[k] for k in RULES)
    n=len(a)
    out={}
    samples=np.random.default_rng(712250).integers(n,size=(10_000,n))
    denom=np.array([r['letters'] for r in a])
    for key in ('geometry','label'):
        change=np.array([y[key]['matched']-x[key]['matched'] for x,y in zip(a,b,strict=True)])
        boot=change[samples].sum(1)/np.maximum(1,denom[samples].sum(1))
        out[key]=dict(amount=int(change.sum()),recall=float(change.sum()/denom.sum()),
                      ci=np.quantile(boot,[.025,.975]).tolist(),gains=int((change>0).sum()),
                      losses=int((change<0).sum()))
    return out


def verify(slot,limit=None):
    slot.verify()
    cells=slot.folio
    if limit and len(cells)>limit:
        cells=cells.take(range(limit))
    if len(cells):
        transported=Folio.join(cells.pages(columns=24))
        assert transported==cells.strip_labels()
        order=list(range(len(cells)-1,-1,-1))
        for i in range(0,len(order),1024):
            picks=order[i:i+1024]
            bank,words=cells.pointers(picks)
            got,errors=transported.dereference(bank,words)
            assert got==cells.take(picks).strip_labels() and not any(errors)
    return dict(cells=len(slot.folio),checked=len(cells),fingerprint=cells.fingerprint,
                covered=slot.covered,ink=slot.foreground)


def summarize(entries):
    return {k:sum(z[k] for z in entries) for k in ('covered','ink','cells','checked')}


def pageset(camera,tiles,split):
    rows=[]
    with fitz.open(BOOK) as doc:
        for item,img in pages(split,'original'):
            if item['book']!='ayto':
                continue
            t=time.perf_counter()
            view=camera(img)
            observation=dict(png=item['png'],page=item['page'],size=img.size,read_seconds=time.perf_counter()-t)
            for rule in RULES:
                t=time.perf_counter()
                slot=cut(img,view,tiles,rule=rule)
                duration=time.perf_counter()-t
                observation[rule]=dict(seconds=duration,locations=get_rows(slot),**verify(slot,256))
            observation['ref']=ground(doc[item['page']-1])
            rows.append(observation)
            if len(rows)%4==0:
                print('pages',split,len(rows),flush=True)
    intact={k:[score(x,x,k) for x in rows] for k in RULES}
    control={k:[score(x,y,k) for x,y in zip(rows,rows[1:]+rows[:1])] for k in RULES}
    totals={}
    for k in RULES:
        totals[k]=dict(observed=report(intact[k]),exchanged=report(control[k]),
             median_seconds=float(np.median([x[k]['seconds'] for x in rows])),
             **summarize([x[k] for x in rows]))
    summary=dict(pages=len(rows),rules=totals,paired=pairs(intact),
        read_seconds=float(np.median([x['read_seconds'] for x in rows])),
        by_page=[dict(png=x['png'],page=x['page'],**{k:intact[k][i] for k in RULES}) for i,x in enumerate(rows)])
    return summary,rows


def sequences(camera,tiles,rule):
    totals={}
    private=[]
    def cases():
        for item,img in pages('test','typeset'):
            yield item['layout'],img,item['text'],item['png']
        for img,r in historical('test'):
            yield r['group'],Image.open(BytesIO(img)).copy(),r['target'],r['png']
    for name,img,target,sha256 in cases():
        rec=totals.setdefault(name,Counter())
        view=camera(img)
        local=cut(img,view,tiles,rule=rule)
        transfer=verify(local)
        projection=local.folio.project(suggestions=True)
        rec.update({k:transfer[k] for k in ('cells','checked','covered','ink')})
        rec.update(images=1,read_exact=int(target==view.text),projected_exact=int(projection==target),
                   reading_matches=int(projection==view.text))
        private.append(dict(name=name,png=sha256,actual=view.text,target=target,projection=projection,**transfer))
        if len(private)%120==0:
            print('sequences',len(private),flush=True)
    return totals,private


@torch.inference_mode()
def main(split):
    t=time.perf_counter()
    prior=OUT/'dev.json'
    dest=OUT/f'{split}.json'
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs=bindings()
    if split!='dev':
        choice=read(prior)
        if choice['bindings']!=inputs:
            raise ValueError('Development release changed')
        decision=choice['rule']
        inputs[str(prior)]=sha(prior)
    tiles=Tiles.load()
    model=load(SteadyCamera)
    if split=='sequences':
        summary,private=sequences(model,tiles,decision)
    else:
        summary,private=pageset(model,tiles,split)
        if split=='dev':
            change=summary['paired']
            decision=('ink' if change['geometry']['recall']>0 and change['label']['recall']>=-.002
                      else 'midpoint')
        print(summary['paired'])
    PRIVATE.mkdir(exist_ok=True)
    fname=PRIVATE/(split+'.json.gz')
    fname.write_bytes(gzip.compress(orjson.dumps(private,option=orjson.OPT_SERIALIZE_NUMPY),mtime=0))
    assert all(sha(k)==v for k,v in inputs.items())
    write(dest,dict(split=split,bindings=inputs,run=os.getenv('INVOCATION_ID'),summary=summary,
                    rule=decision,ledger=sha(fname),seconds=time.perf_counter()-t,
                    peak_kib=resource.getrusage(0).ru_maxrss))
    print(decision,sha(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['dev','test','sequences'])
    main(p.parse_args().split)
