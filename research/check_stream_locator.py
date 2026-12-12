"""Open the independent rectangles only after all six prediction files close."""
from __future__ import annotations

import argparse
import os
import resource
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from radial.stream_locator import Spot, order, route, surface
from radial.stream_folio import Folio, Glyph
from research.stream_impressions import PIN, WORK, STUDY, SEEDS, CONDITIONS
from research.stream_tablets import source, SOURCES, ROOT, pictures
from research.train_stream_locator import LOC, comparison, per_seed, pins
from research.stream_localization import paired, evaluate, select, DRAWS, SEED
from research.stream_legend import read, sha, write


def checked(name,digest):
    if not digest or sha(name)!=digest:
        raise ValueError(f'Unverified file {name}')
    return read(name)


def signed_rows(split):
    p=ROOT/(split+'.annotations.json')
    return checked(p,read(SOURCES)['selected'][split]['annotation_sha'])


def guard(pin):
    seal=checked(STUDY/'freeze.json',pin)
    fit=checked(STUDY/'fit.json',seal['fit'])
    assert fit['bindings']==pins()
    assert set(fit['checks'])==set(seal['files'])=={
        per_seed(s,a) for s in SEEDS for a in CONDITIONS}
    camera=checked(STUDY/'routing.json',seal['routing'])
    assert camera['name']==fit['chosen']
    assert {k:sum(t['taken'] for t in records) for k,records in camera['rows'].items()}==seal['false_routes']
    assert {k:len(v) for k,v in camera['rows'].items()}==dict(typeset=180,strips=540,original=33)
    assert checked(STUDY/'cpu.json',fit['cpu'])['bindings']==fit['bindings']
    teacher=checked(STUDY/'teacher.json',fit['teacher'])
    assert teacher['cells']==teacher['mismatched_labels']==3080
    assert sha(WORK/'teacher.safetensors')==teacher['file']
    dev=signed_rows('dev')
    raws={}
    runs=[]
    for key,p in fit['checks'].items():
        receipt=checked(STUDY/(key+'.json'),p)
        assert per_seed(receipt['seed'],receipt['arm'])==key==receipt['name']
        assert sha(WORK/key/LOC)==receipt['sha256']
        assert receipt['steps']==4096 and receipt['patches']==65536
        assert receipt['teacher_coefficient']==(0. if receipt['arm']=='plain' else .33)
        assert receipt['threshold']==receipt['dev']['selected']['cut']
        runs.append(receipt)
        for split,meta in [('dev',receipt['dev']),('test',seal['files'][key])]:
            rows=checked(WORK/key/(split+'.json'),meta['release'])
            assert [(r['name'],r['size']) for r in rows]==[
                (r['name'],r['shape']) for r in source(split,PIN)]
            for v in rows:
                for s in v['rects']:
                    item=Spot(tuple(s['box']),s['score'])
                    assert item.box[2]<=v['size'][0] and item.box[3]<=v['size'][1]
            if split=='test':
                raws[key]=rows
            else:
                check=select(list(dev.items()),rows)
                assert all(check[k]==meta[k] for k in check)
    top=comparison(runs)
    assert top['name']==fit['chosen']
    local=checked(WORK/fit['chosen']/'model.json',fit['private_release'])
    assert all(local[k]==top[k] for k in ('name','sha256','threshold'))
    return seal,runs,top,raws


def control_count(tablet,rects,reference,cut):
    """Independently count matches using a sparse graph and pixel areas."""
    W,H=tablet['size']
    w,h=rects['size']
    x=np.asarray([r['box'] for r in rects['rects'] if r['score']>=cut],float).reshape(-1,4)
    x=x*[W/w,H/h,W/w,H/h]
    a,b,c,d=x.T
    inside=np.zeros(len(x),bool)
    for l,t,r,u in reference['views'].values():
        inside |= (((a+c)/2>=l)&((a+c)/2<=r)&((b+d)/2>=t)&((b+d)/2<=u))
    area=(c-a)*(d-b)
    pairs=[]
    for i,r in enumerate(reference['boxes']):
        l,t,rgt,u=r['box']
        q=np.maximum(0,np.minimum(c,rgt)-np.maximum(a,l))*np.maximum(0,np.minimum(d,u)-np.maximum(b,t))
        mask=(q*3>=area+(rgt-l)*(u-t))&inside
        pairs.extend((i,k) for k in np.flatnonzero(mask))
    n=len(reference['boxes'])
    hits=0
    if pairs:
        g,p=np.array(pairs).T
        m=csr_matrix((np.ones(len(pairs)),(g,p)),shape=(n,len(x)))
        hits=int((maximum_bipartite_matching(m,perm_type='column')>=0).sum())
    return dict(n=n,inside=int(inside.sum()),outside=int(len(x)-inside.sum()),matches=hits)


def visual(folio,image):
    """Test recovery by content-free, positional codewords, including repeats."""
    for c in folio.cells:
        assert c.text is None and c.suggested is None and c.box is not None
        assert c.rgba==image.crop(c.box).convert('RGBA').tobytes()
    frames=list(folio.pages(columns=8,limit=128))
    bank=Folio.join(frames)
    assert bank==folio.strip_labels()
    sequence=list(range(len(folio)-1,-1,-1))
    if sequence:
        sequence.extend([0,0,len(folio)-1])
    for start in range(0,len(sequence),128):
        chosen=sequence[start:start+128]
        pin,packet=folio.pointers(chosen)
        picked,syndrome=bank.dereference(pin,packet)
        assert picked==folio.take(chosen).strip_labels() and not any(syndrome)
    return dict(cells=len(folio),frames=len(frames),reordered=len(sequence),
                sha256=folio.fingerprint,bytes=sum(len(f) for f in frames))


def score(raws,runs,top,rows):
    results={}
    for r in runs:
        key=r['name']
        data=raws[key]
        cut=r['threshold']
        total=evaluate(list(rows.items()),data,cut)
        main=total['0.5']
        for which,second in [('rows',data),('control',data[1:]+data[:1])]:
            for t,u,recount in zip(data,second,main[which]):
                scalar=control_count(t,u,rows[t['name']],cut)
                assert all(recount[k]==scalar[k] for k in scalar)
        results[key]=total
        print(key,main['pooled'],main['exchanged'],flush=True)
    def values(arm):
        return [results[per_seed(seed,arm)]['0.5']['rows'] for seed in SEEDS]
    deltas={key:paired(values('aligned'),values(key)) for key in ('plain','shuffled')}
    gain=all(min(r['seeds'])>0 and r['ci'][0]>0 for r in deltas.values())
    winner=results[top['name']]['0.5']
    effect=paired([winner['rows']],[winner['control']])
    success=winner['pooled']['f1']>=.5 and effect['ci'][0]>0
    return results,dict(transfer=gain,contrasts=deltas,selected=top['name'],
                       localization=success,wrong_photo=effect,draws=DRAWS,seed=SEED)


def run(pin):
    start=time.perf_counter()
    dest=STUDY/'result.json'
    if dest.exists():
        raise FileExistsError(dest)
    seal,runs,top,raws=guard(pin)
    # First held annotation access. Predictions for all test photos are closed.
    rows=signed_rows('test')
    results,criteria=score(raws,runs,top,rows)
    body=WORK/'metrics.json'
    write(body,results)
    reports=[]
    cut=top['threshold']
    for (name,im),d in zip(pictures('test',PIN),raws[top['name']],strict=True):
        assert name==d['name']
        spots=order([Spot(tuple(z['box']),z['score']) for z in d['rects']],cut)
        anonymous=Folio(tuple(Glyph.from_image(im.crop(z['box']),box=tuple(z['box']))
                              for z in rows[name]['boxes']))
        observed=surface(im,spots)
        reports.append(dict(name=name,automatic=route(spots,cut),
                         supplied=visual(anonymous,im),predicted=visual(observed,im)))
        print(name,len(spots),len(anonymous),reports[-1]['automatic'],flush=True)
    count=sum(int(r['automatic']) for r in reports)
    assert sum(r['supplied']['cells'] for r in reports)==2900
    checks=dict(admitted=count,composites=len(reports),overshoot=seal['false_routes'])
    criteria.update(automatic_admission=count>=.8*len(reports) and not any(seal['false_routes'].values()))
    write(STUDY/'visual.json',reports)
    tables={k:{h:{'observed':v['pooled'],'wrong':v['exchanged']} for h,v in m.items()} for k,m in results.items()}
    assert guard(pin)[0]==seal
    out=dict(native=pin,tables=tables,criteria=criteria,admission=checks,
             metrics=sha(body),visual=sha(STUDY/'visual.json'),
             seconds=time.perf_counter()-start,run=os.environ.get('INVOCATION_ID'),
             bindings={n:sha(n) for n in ('research/check_stream_locator.py',
                       'radial/stream_symbols.py','research/stream_localization.py')},
             peak_rss_kib=resource.getrusage(0).ru_maxrss)
    write(dest,out)
    print(sha(dest),criteria,checks)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('freeze')
    run(arg.parse_args().freeze)
