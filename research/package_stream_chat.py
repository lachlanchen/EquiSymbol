"""Package exactly one selected language model for private inference."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import resource
import time

import cv2
from safetensors.torch import save_file
import torch

from radial.stream_open_model import OpenModel
from radial.stream_precision import PackedLM,Dot
from radial.stream_small import package
from research.stream_legend import EVIDENCE,ROOT,read,write,sha
from research.bundle_stream_agent import card_for,UPDATED
from research.select_stream_assistant import RESULT,verify,decide
from research.train_stream_assistant import receipt,exported

DEST=EVIDENCE/'assistant'
DEPLOY=DEST/'model.json'
SMALL=DEST/'int8.json'
CERT=DEST/'package.json'
PRIVATE=ROOT/'assistant'/'package'
CAMERA='801ea2a03bb5b0243d4fd244fae727d638da44bace2d44f32a3c23c38462015c'
PRELIM=EVIDENCE/'precision/decision.json'


def definition(pin):
    if sha(RESULT)!=pin or sha(UPDATED)!=CAMERA:
        raise ValueError('Unexpected selection or camera card')
    inputs,values=verify()
    decision=decide(values)
    if read(RESULT)!=dict(inputs=inputs,**decision):
        raise ValueError('Recomputed selection differs')
    arm=decision['selected']
    spec=read(receipt(arm))
    step=values[arm]['step']
    f=exported(arm,step)
    card=card_for(dict(config=spec['config'],file=str(f)),decision['weights'],step,'dialogue',
                  read(UPDATED)['library'],level='research')
    if bool(card['components']['address'])!=(arm=='address'):
        raise ValueError('Address head inventory mismatch')
    return dict(card,selection=pin,arm=arm)


def compact(agent,base):
    plan=read(PRELIM)
    if plan['selected']!='int8' or any(sha(k)!=v for k,v in plan['inputs'].items()):
        raise ValueError('Unverified compression trial')
    PRIVATE.mkdir(parents=True,exist_ok=False)
    m=agent.model
    path=PRIVATE/'int8.safetensors'
    aux=None
    pack=PackedLM(m.language.cfg,'int8',Dot(),m.language)
    pack.save(path)
    if m.address is not None:
        aux=PRIVATE/'pointer.safetensors'
        save_file(m.address.state_dict(),str(aux))
    return package(path,base,address=aux,reference=sha(DEPLOY))


def check(path,basis):
    a,card=OpenModel.load(path,basis=basis,expected=sha(path))
    assert a.mode=='dialogue' and a.model.shelf.identity==card['library']['index']
    for key in ('Latin typography','口日','\ufffc','𓄿 𒀀'):
        seen=a.see(key)
        if a._wire(seen.seen).addresses!=tuple(a.model.codec.encode(key)):
            raise ValueError('Wrong public input layer')
    return a,card


@torch.inference_mode()
def main(external):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if any(f.exists() for f in [CERT,SMALL,PRIVATE,DEPLOY]):
        raise FileExistsError('Preserve prior package')
    start=time.monotonic()
    full=definition(external)
    write(DEPLOY,full)
    model,original=check(DEPLOY,'direct')
    assert original==full
    mid=time.monotonic()
    cpu=compact(model,original)
    write(SMALL,cpu)
    model.close()
    del model
    gc.collect()
    packed,restored=check(SMALL,'int8')
    assert restored==cpu
    packed.close()
    file=full['language']['file']
    assert cpu['parent_language']==full['bindings'][file]
    sizes={kind:dict(deployed=spec['weight_bytes'],
             language=Path(spec['language']['file']).stat().st_size,
             copy_file=Path(spec['pointer']['file']).stat().st_size if 'pointer' in spec else 0)
             for kind,spec in (('original',full),('packed',cpu))}
    ledger=dict(selected=full['arm'],parameters=full['components'],sizes=sizes,
        decision=external,weights=full['bindings'][file],package=sha(DEPLOY),int8=sha(SMALL),
        library_bytes=sum(Path(full['library'][k]).stat().st_size for k in ('file','pictures')),
        pins={str(p):sha(p) for p in (PRELIM,UPDATED,Path('research/package_stream_chat.py'),
              Path('research/bundle_stream_agent.py'),Path('radial/stream_engine.py'),
              Path('radial/stream_small.py'),Path('radial/stream_open_model.py'),
              Path('radial/stream_precision.py'),Path('radial/cpu/stream_dot.cpp'))},
        dense_seconds=mid-start,seconds=time.monotonic()-start,invocation=os.environ.get('INVOCATION_ID'),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(CERT,ledger)
    print('packaged',ledger['weights'],sha(CERT),sizes)


def checked(external):
    if not external or sha(CERT)!=external:
        raise ValueError('External package digest required')
    r=read(CERT)
    if (sha(DEPLOY)!=r['package'] or sha(SMALL)!=r['int8'] or
          sha(RESULT)!=r['decision'] or read(RESULT)['weights']!=r['weights'] or
          any(sha(k)!=v for k,v in r['pins'].items())):
        raise ValueError('Changed package evidence')
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('selection')
    main(p.parse_args().selection)
