"""CPU replay of a mixed-length batch against independent prefixes."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import resource
import time

import torch

from radial.stream_batch import Prompt,Parallel,pack
from radial.stream_actions import Alphabet,Spellings
from radial.stream_factor_code import VisualChannel
from radial.stream_raster import Tiles
from radial.stream_codec import StreamCodec,START
from radial.stream_decoding import Decoder
from research.stream_legend import sha,read,write,ASSETS,EVIDENCE
from research.check_stream_slim import load,sample


def digest(ids):
    return hashlib.sha256(torch.tensor(ids,dtype=torch.int16).numpy().tobytes()).hexdigest()


def pins():
    files=[Path(__file__),'tests/test_stream_batch.py','research/check_stream_slim.py',
          'radial/stream_batch.py','radial/stream_output.py','radial/stream_decoding.py',
          ASSETS/'bytes.json',EVIDENCE/'precision/causal/32768.json']
    return {str(x):sha(x) for x in files}


@torch.inference_mode()
def main():
    start=time.perf_counter()
    assert torch.get_num_threads()==1 and not torch.cuda.is_available()
    plan=pins()
    path=EVIDENCE/'interface/batch.json'
    if path.exists():
        raise FileExistsError(path)
    model,weight=load(32768)
    codec=StreamCodec.load(ASSETS/'bytes.json')
    channel=VisualChannel(Alphabet.native(Spellings(Tiles.load()),codec))
    ref=Decoder(model,codec,compact=True)
    group=Parallel(model,codec,channel=channel)
    # One prefix per source, with a real document window. Keep the privacy
    # boundary by reporting aggregate probes and digests only.
    data,offsets=sample()
    examples=[Prompt(tuple(x[0,:n].tolist())) for x,n in zip(data['dev'].values(),
           [1,3,6,9,11,17,19,21,23,31,32,45,64],strict=True)]
    probes=read(EVIDENCE/'precision/causal/32768.json')['results']['float']['examples']
    items=examples+[Prompt(tuple(r['prompt'])) for r in probes]
    x,_,beg=pack(items,'cpu')
    bound=time.perf_counter()
    h=group.fold(x,beg,{})
    first=group.readout(h[:,-1])
    per=[]
    for i,v in enumerate(items):
        z=ref.hidden(torch.tensor([v.ids]),{})
        y=ref.readout(z[:,-1])[0]
        per.append(dict(length=len(v.ids),source_sha=digest(v.ids),
             hidden_max=float((h[i,-len(v.ids):]-z[0]).abs().max()),
             score_max=float((first[i]-y).abs().max()),winner=bool(y.argmax()==first[i].argmax())))
    grouped=[]
    # Both timings use the same actual visual relay.
    class Ordinary(Decoder):
        def hidden(self,ids,cache):
            return super().hidden(group._pass(ids),cache)
    native=Ordinary(model,codec,compact=True)
    t=time.perf_counter()
    a=group.many(items,limit=32)
    duration=time.perf_counter()-t
    print('batch',duration,flush=True)
    t=time.perf_counter()
    b=[native.generate(p.ids,limit=32) for p in items]
    singleton=time.perf_counter()-t
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        if i>=len(examples):
            assert list(v.ids)==probes[i-len(examples)]['ids']
        same=0
        for x,y in zip(u.ids,v.ids):
            if x!=y:
                break
            same+=1
        m=max((abs(u.trace[k].logp-v.trace[k].logp) for k in range(same)),default=None)
        grouped.append(dict(serial=digest(v.ids),parallel=digest(u.ids),positions=len(v.ids),
                serial_stop=v.stop,parallel_stop=u.stop,serial_utf8=v.valid_utf8,parallel_utf8=u.valid_utf8,
                exact=u.ids==v.ids and u.stop==v.stop,common=same,max_logp_delta=m))
    assert pins()==plan
    write(path,dict(invocation=os.environ.get('INVOCATION_ID'),pins=plan,step=32768,weights=weight,
         sources=offsets['dev'],prefix=per,replies=grouped,serial=singleton,parallel=duration,
         exact=sum(r['exact'] for r in grouped),ratio=singleton/duration,
         elapsed=time.perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(sha(path),len(items),sum(r['exact'] for r in grouped),singleton,duration,flush=True)


if __name__=='__main__':
    main()
