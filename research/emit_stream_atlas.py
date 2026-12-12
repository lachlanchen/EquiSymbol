"""Freeze the original 20 independent Omniglot runs without opening correspondences."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from zipfile import ZipFile,ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
import torch
from safetensors.torch import load_file

from radial.stream_atlas import Reader,StrokeEncoder,STYLES,measure
from radial.stream_folio import Folio,Glyph,png
from radial.stream_hand_page import Interval,Splitter
from radial.stream_hand_reader import Sheet,ReferencePage
from research.stream_atlas_training import PIN,VIEWS,choose,name
from research.stream_alphabets import (challenge,registered,CHALLENGE,OUT,ATLAS,SOURCES,
                                       sha,read,write,identity)
from research.check_stream_hand_geometry import AUDIT,GAP_PIN
from research.train_stream_hand_page import WEIGHT,REPORT,snapshot
from research.stream_hand_layout import layout,MODES
from research.train_stream_atlas import ADMIT,RESULT,TARGET,pins

CHECK='0ce5ca7d5367083816110073af03304465d816a8f7dfa25175c95677fac85be0'
PREFLIGHT='d3cb24093f917744962f4955c4c5f8be413c4fea2c370795b5dab9659c185b40'
FREEZE=OUT/'freeze.json'
LEDGER=OUT/'observations.jsonl.gz'
PICTURES=ATLAS/'emissions.zip'
ALL=[name(style,v) for style in STYLES for v in VIEWS]
FILES=[AUDIT,WEIGHT,REPORT,ADMIT,RESULT,
       Path(__file__),Path('research/check_stream_hand_geometry.py'),
       Path('research/train_stream_hand_page.py'),Path('research/grade_stream_atlas.py'),
       Path('tests/test_stream_atlas_assessment.py')]


def bind(fit):
    if (sha(RESULT)!=fit or sha(ADMIT)!=PREFLIGHT or sha(REPORT)!=GAP_PIN
             or sha(AUDIT)!=CHECK or sha(SOURCES)!=PIN):
        raise ValueError('Unverified fit or geometry decision')
    study=read(RESULT)
    dev=study['development']
    if study['admission']!=PREFLIGHT or read(ADMIT)['pins']!=pins() or study['selected']!=choose(dev):
        raise ValueError('Altered recognition trial')
    if (read(REPORT)['pins']!=snapshot() or read(REPORT)['file']!=sha(WEIGHT)
          or any(sha(Path(p))!=sig for p,sig in read(AUDIT)['pins'].items())):
        raise ValueError('Changed data or boundary code')
    if (sha(TARGET/'model.json')!=study['manifest'] or
       any(sha(TARGET/k['file'])!=k['weights'] for k in study['fits'].values())):
        raise ValueError('Changed output weights')
    winner=dev[study['selected']]
    model=read(TARGET/'model.json')
    if any(model[f]!=winner[f] for f in ('style','threshold','views')):
        raise ValueError('Reader does not match the choice')
    registered(PIN,CHALLENGE)
    return {os.path.relpath(p):sha(p) for p in FILES}


def restore(study):
    out={}
    for style in STYLES:
        k=study['fits'][style]
        net=StrokeEncoder(style)
        net.load_state_dict(load_file(str(TARGET/k['file']),device='cpu'),strict=True)
        net.eval().requires_grad_(False)
        for v in VIEWS:
            a=name(style,v)
            out[a]=Reader(net,v,study['development'][a]['threshold'])
    report=read(REPORT)
    cut={'threshold':Splitter(report['control']['cut']),
         'deployed':Splitter.load(WEIGHT,expected=report['file'])}
    return out,cut


def encode(items):
    return Folio(tuple(Glyph.from_image(Image.fromarray(gray)) for gray in items))


def cloud(a):
    u=np.column_stack(np.nonzero(a==0)).astype('f8')
    return u-u.mean(axis=0)


def mhd(u,v):
    """Dubuisson & Jain's modified Hausdorff cost on centered ink pixels."""
    d=cdist(u,v)
    return max(d.min(1).mean(),d.min(0).mean())


class Store:
    def __init__(self,z):
        self.pictures=z
        self.seen=set()

    def keep(self,data):
        key=identity(data)
        if key not in self.seen:
            self.pictures.writestr(key+'.png',data)
            self.seen.add(key)
        return key

    def folio(self,folio):
        if not len(folio):
            return None
        data=folio.framed()
        if Folio.read(data).fingerprint!=folio.fingerprint:
            raise ArithmeticError('Lossy output picture')
        return self.keep(data)


def original(reader,support,query,archive,full):
    start=time.monotonic()
    trained=reader.bind(support)
    middle=time.monotonic()
    result=trained(query,reject=False)
    finish=time.monotonic()
    direct=measure(reader.model,query,reader.views)[0].double()@measure(
                                reader.model,support,reader.views)[0].double().T
    drift=float((direct-result.scores).abs().max())
    mismatch=int((direct.argmax(1)!=result.scores.argmax(1)).sum())
    if result.used!=result.best or support.take(result.best).fingerprint!=result.surface.fingerprint:
        raise ArithmeticError('Missing a requested image')
    k=dict(scores=result.scores.tolist(),receipt=result.receipt(),
          returned=archive.folio(result.surface),direct_error=drift,
          direct_mismatch=mismatch,bind_s=middle-start,query_s=finish-middle)
    if full:
        control=trained(query,reject=True)
        assert torch.equal(result.raw_field,control.raw_field)
        # Alter only the output layer at its exposed position. This cannot
        # affect the encoder, examples or any of the taped observations.
        idx=(result.best[0]+1)%len(support)
        def do(z):
            x=z.clone()
            x[0]=trained.keys.code(idx)
            return x
        edited=trained(query,reject=False,edit=do)
        assert edited.used==(idx,*result.best[1:])
        assert edited.surface.cells[0].digest==support.cells[idx].digest
        k.update(safe=control.receipt(),safe_picture=archive.folio(control.surface),
                 changed=edited.receipt(),edit_picture=archive.folio(edited.surface))
    return k


def page_input(page,cut,store):
    sheet=Sheet.read(page.photo,cut)
    order=[Interval(c.box,c.line) for c in sheet.original.cells]
    for c in sheet.original.cells:
        if c.rgba!=page.photo.crop(c.box).convert('RGBA').tobytes():
            raise ArithmeticError('A crop differs from its recorded address')
    record=dict(page=store.keep(png(page.photo)),picture=store.folio(sheet.original),
                rectangles=[[p.line,*p.box] for p in order],matches=page.align(order),
                matches_with_lines=page.align(order,True),exact=tuple(order)==page.ink)
    return sheet,record


def automatic(reader,cut,keys,query,store):
    t=time.monotonic()
    k,a=page_input(keys,cut,store)
    q,b=page_input(query,cut,store)
    out=dict(keys=a,query=b)
    m=len(k.original)
    if not m or not len(q.original):
        out.update(empty=True,seconds=time.monotonic()-t)
        return out
    layer=ReferencePage(reader,cut,k)
    answer=layer(q,reject=False)
    assert k.original.take(answer.best).fingerprint==answer.surface.fingerprint
    # Emulate an incorrect association between the keys and a shifted value list.
    idx=list(range(1,m))+[0]
    wrong=ReferencePage(reader,cut,k,k.original.take(idx))(q,reject=False)
    assert torch.equal(answer.raw_field,wrong.raw_field)
    assert wrong.surface.fingerprint==k.original.take(idx[j] for j in wrong.used).fingerprint
    change=Sheet(k.original.take(idx),k.optical.take(idx))
    moved=ReferencePage(reader,cut,change)(q,reject=False)
    diffs=sum(g.digest!=v.digest for g,v in zip(answer.surface.cells,moved.surface.cells))
    out.update(empty=False,scores=answer.scores.tolist(),decision=answer.receipt(),
        picture=store.folio(answer.surface),shifted=store.folio(wrong.surface),
        permuted=store.folio(moved.surface),new_order=moved.best,
        changed_under_permutation=diffs,seconds=time.monotonic()-t)
    return out


def run(run_id,images,store,rng,models,cuts,selected):
    # The two trays are made from whole original PNGs in filename order.
    refs=[p for f,p in images['training']]
    requests=[p for f,p in images['test']]
    support=encode(refs)
    queries=encode(requests)
    record=dict(run=run_id,files={g:[k for k,v in items] for g,items in images.items()},
                keys=store.folio(support),queries=store.folio(queries))
    record['models']={n:original(m,support,queries,store,n==selected) for n,m in models.items()}
    start=time.monotonic()
    k=[cloud(i) for i in refs]
    q=[cloud(i) for i in requests]
    costs=np.array([[mhd(p,x) for x in k] for p in q])
    record['modified_hausdorff']=dict(costs=costs.tolist(),best=costs.argmin(1).tolist(),
                                       seconds=time.monotonic()-start)
    record['pages']={}
    for style in MODES:
        keys=layout(rng,refs,style)
        query=layout(rng,requests,style)
        record['pages'][style]={arm:automatic(models[selected],cut,keys,query,store)
                               for arm,cut in cuts.items()}
    return record


def emit(fit):
    if any(p.exists() for p in (FREEZE,LEDGER,PICTURES)):
        raise FileExistsError('Refuse to overwrite observations')
    start=time.monotonic()
    bound=bind(fit)
    study=read(RESULT)
    models,cuts=restore(study)
    rng=np.random.default_rng(522017)
    rows=[]
    with ZipFile(PICTURES,'x',compression=ZIP_DEFLATED,compresslevel=5) as z:
        store=Store(z)
        for run_id,images in challenge(PIN):
            item=run(run_id,images,store,rng,models,cuts,study['selected'])
            rows.append(item)
            print('captured',run_id,round(time.monotonic()-start,3))
    assert len(rows)==20 and bound==bind(fit)
    data=b''.join(json.dumps(item,separators=(',',':'),allow_nan=False).encode()+b'\n' for item in rows)
    LEDGER.write_bytes(gzip.compress(data,compresslevel=6,mtime=0))
    write(FREEZE,dict(pins=bound,fit=fit,chosen=study['selected'],cases=400,runs=len(rows),
          ledger=sha(LEDGER),pictures=sha(PICTURES),pictures_count=len(store.seen),
          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          elapsed=time.monotonic()-start,invocation=os.environ.get('INVOCATION_ID')))
    print('frozen',sha(FREEZE))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fit')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    emit(args.fit)
