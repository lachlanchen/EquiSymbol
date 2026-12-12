"""Check the open visual path against recorded native CPU computations."""
from __future__ import annotations

import gc
import hashlib
import os
import resource
import time

import cv2
import torch

from radial.stream_open_model import OpenModel
from radial.stream_small import package
from radial.stream_folio import Folio
from research.stream_legend import ROOT, EVIDENCE, sha, write, read
from research.stream_tablets import training
from research.stream_impressions import PIN

OUT=EVIDENCE/'interface'
BASE=EVIDENCE/'preview'
CAL=EVIDENCE/'precision'
INPUTS=('radial/stream_output.py','radial/stream_open_model.py','radial/stream_engine.py',
        'radial/stream_small.py','radial/stream_causal.py','radial/stream_precision.py',
        'radial/stream_factor_code.py','radial/stream_symbols.py','radial/stream_folio.py',
        'radial/stream_capture.py','radial/stream_weave.py','radial/stream_actions.py',
        'research/check_stream_interface.py',BASE/'camera.json',BASE/'result.json',
        CAL/'8192.json',CAL/'causal/8192.json')


def pins():
    return {str(x):sha(x) for x in INPUTS}


@torch.inference_mode()
def replay(mode,card,ref):
    start=time.perf_counter()
    model,spec=OpenModel.load(card,expected=sha(card),basis=mode,with_shelf=False)
    restored=time.perf_counter()-start
    rows=[]
    for index,sample in enumerate(read(BASE/'result.json')['cases']):
        image=(BASE/f'prefix-{index+1}.png').read_bytes()
        assert hashlib.sha256(image).hexdigest()==sample['png']
        source=sample['text']
        observations=[]
        query=model.see(image)
        query.seen.verify()
        assert query.seen.view.text==source
        marks=Folio.typed(source,model.model.tiles)
        before=marks.framed()
        for key,item in [('camera',query),('keyboard',model.see(source)),('ink',model.see(before)),
                         ('symbols',model.see(model.model.symbols(source)))]:
            t=time.perf_counter()
            ans=model.native(item,limit=32)
            spent=time.perf_counter()-t
            receipt=ans.output.receipt()
            item_ref=ref[index]
            direct=[x.logp for x in ans.raw.reply.trace]
            diff=max([abs(float(x)-float(y)) for x,y in zip(direct,item_ref['scores'])]+[0.])
            assert tuple(item_ref['ids'])==ans.output.actions and len(direct)==len(item_ref['scores'])
            assert item_ref['stop']==ans.output.stop and item_ref['utf8']==ans.output.valid_utf8
            assert item_ref['prompt']==list(ans.raw.prefix)
            assert ans.output.text==item_ref['text'] if item_ref['utf8'] else ans.output.text is None
            assert diff<.0001
            assert Folio.join(ans.visual.pages())==ans.visual.strip_labels()
            observations.append(dict(source=key,elapsed=spent,logp_max_difference=diff,
                                     sha=ans.visual.fingerprint))
        assert len({r['sha'] for r in observations})==1
        rows.append(dict(case=index+1,image_sha=sample['png'],checks=observations,receipt=receipt))
        print(mode,index+1,observations[-1],flush=True)

    # An unfamiliar first training crop, deliberately unlabelled in its frame.
    from radial.stream_folio import Glyph
    n,pic,details=next(training('fit',PIN))
    anon=Folio((Glyph.from_image(pic.crop(details['boxes'][0]['box']),suggested='x'),))
    seen=model.see(anon.framed())
    assert seen.seen.view.text=='\ufffc' and seen.seen.folio.cells[0].rgba==anon.cells[0].rgba
    test=model.see(anon)
    assert seen.seen.folio==test.seen.folio
    query=test.seen.view
    artifact=dict(name=n,wire=anon.fingerprint,projection=[ord(x) for x in query.text],
                  native_ids=query.ids,raw_equal=True)
    model.close()
    return dict(mode=mode,parameters=spec['parameters'],bytes=spec['weight_bytes'],
                load_seconds=restored,unknown=artifact,checks=rows,seconds=time.perf_counter()-start)


def main():
    start=time.perf_counter()
    if torch.cuda.is_available() or torch.get_num_threads()!=1:
        raise ValueError('Use one CPU core with CUDA hidden')
    cv2.setNumThreads(1)
    seal=pins()
    dest=OUT/'replay.json'
    if dest.exists():
        raise FileExistsError(dest)
    card=BASE/'camera.json'
    a=read(CAL/'causal/8192.json')['results']
    trial=[]
    trial.append(replay('direct',card,a['float']['examples']))
    gc.collect()
    file=ROOT/'precision/8192-int8.safetensors'
    assert sha(file)==read(CAL/'8192.json')['results']['int8']['sha256']
    compact=package(file,read(card),reference=sha(card))
    label=OUT/'preview-int8.json'
    write(label,compact)
    trial.append(replay('int8',label,a['int8']['examples']))
    assert pins()==seal
    write(dest,dict(run=os.environ.get('INVOCATION_ID'),inputs=seal,int8=sha(label),
                    checks=trial,seconds=time.perf_counter()-start,
                    peak_kib=resource.getrusage(0).ru_maxrss))
    print(sha(dest))


if __name__=='__main__':
    main()
