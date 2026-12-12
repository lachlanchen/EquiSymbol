"""Check entire train and development schedules from the sealed source arrays."""
import gc
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from radial.stream_dialogue import ID_MASK,ADDRESS,SUPERVISE
from radial.stream_codec import PAD
from research.stream_assistant_order import SCHEDULE,LM,L,PUBLIC
from research.stream_legend import read,sha,write
from research.stream_episodes import RELEASE,symbols
from research.stream_packs import PACK,ACC,StreamPacks,Validation
from research.stream_mixture import batch,data


def check(d,ii,ids):
    # Unpack a complete assembled item through ordinary Python offsets.
    mem=d.memory
    cols=d.get(ii,'cpu')
    cursor=0
    for i,r in enumerate(ids):
        p=int(mem.offsets[r])
        n=int(mem.widths[r])
        v=mem.bodies[p:p+n+1]
        assert cols.cumulative[i]==cursor
        assert cols.cumulative[i+1]==cursor+n
        dest=slice(cursor,cursor+n)
        assert np.array_equal(cols.ids[dest].numpy(),v[:-1]&ID_MASK)
        assert np.array_equal(cols.available[dest].numpy(),(v[:-1]&ADDRESS)!=0)
        assert np.array_equal(cols.positions[dest].numpy(),np.arange(n))
        y=v[1:].astype(np.int32)
        l=(y&SUPERVISE)>0
        assert np.array_equal(cols.targets[dest].numpy(),np.where(l,y&ID_MASK,-100))
        w=min(4.,max(.5,math.sqrt(96./np.count_nonzero(l))))
        assert np.allclose(cols.weight[dest].numpy(),l*w,rtol=1e-7,atol=0)
        cursor+=n
    assert cols.cumulative[-1]==PACK
    assert np.all(cols.ids[cursor:].numpy()==PAD)
    assert np.all(cols.targets[cursor:].numpy()==-100) and not cols.weight[cursor:].sum()
    return cursor


def confirm(name):
    t0=time.monotonic()
    d=StreamPacks(name,check=name=='shared')
    chosen=d.schedule['replay']
    n=len(d.episodes)
    book=read(RELEASE)
    bases=0
    # Every dialogue input including repeated appearances shares these original files.
    for i in np.unique(d.episodes['file']):
        x=symbols(book['sources'][int(i)])
        assert np.array_equal(x,d.memory.bodies[bases:bases+len(x)])
        positions=np.flatnonzero(d.episodes['file']==i)
        assert np.array_equal(d.memory.offsets[positions],d.episodes['offset'][positions]+bases)
        bases+=len(x)
    assert bases==d.memory.offsets[n]
    probes=np.unique(np.linspace(0,len(chosen)-1,1024,dtype=np.int64))
    starts=np.load(LM,mmap_mode='r').ravel()[chosen[probes]]
    compare=batch(data(),starts)
    h=d.memory.bodies[bases:].reshape(len(chosen),L+1)[probes]
    assert np.array_equal(compare,h&ID_MASK)
    assert np.all(h[:,1:]&SUPERVISE) and not np.any(h&ADDRESS)
    count=np.bincount(d.order,minlength=len(d.memory.offsets))
    assert count[n:].min()==1 and count[n:].max()==1
    if name=='shared':
        assert count[:n].min()>=1
    visited=int(np.count_nonzero(count[:n]))
    assert visited==sum(q['distinct'] for q in d.card['groups'].values())
    samples=np.unique(np.r_[0,len(d.where)-2,d.schedule['used'].argmin(),
                               np.linspace(0,len(d.where)-2,17,dtype=np.int64)])
    for ii in samples:
        assert check(d,ii,d.addresses(ii))==d.schedule['used'][ii]
    pre=time.monotonic()-t0
    fingerprint=hashlib.sha256()
    positions=0
    labels=0
    scale=0.
    deviate=0.
    t=time.monotonic()
    for j in range(d.steps):
        current=0.
        for k in range(j*ACC,(j+1)*ACC):
            b=d.get(k,'cpu')
            y=b.targets.numpy()
            w=b.weight.numpy()
            assert np.array_equal(w>0,y!=-100)
            assert int(np.count_nonzero(y!=-100))==d.schedule['labels'][k]
            assert b.cumulative[-1].item()==PACK
            current+=float(w.sum(dtype=np.float64))
            fingerprint.update(b.ids.numpy())
            fingerprint.update(y)
            fingerprint.update(b.cumulative.numpy())
            fingerprint.update(b.available.numpy())
            fingerprint.update(b.positions.numpy())
            fingerprint.update(w)
            positions+=int(d.schedule['used'][k])
            labels+=int(d.schedule['labels'][k])
        plain=d.divisor(j,1)
        assert 2*d.divisor(j,2)==plain
        deviate=max(deviate,abs(current/plain-1.))
        scale+=current
    assert deviate<1e-7 and abs(scale/d.card['weighted']-1.)<1e-7
    seconds=time.monotonic()-t
    assert positions==d.card['training_positions'] and labels==d.card['labels']
    return dict(positions=positions,labels=labels,distinct_episodes=visited,plain_probes=len(probes),
                packs=len(d.where)-1,independent_packs=len(samples),max_relative_weight_difference=deviate,
                packed_sha256=fingerprint.hexdigest(),seconds_per_pack=seconds/(ACC*d.steps),
                prepare_and_probe_seconds=pre,seconds=seconds)


def validate():
    v=Validation()
    result={}
    for k in v.groups:
        n=0
        for b in v.batches(k,'cpu'):
            n+=int((b.targets>=0).sum())
        assert n==v.expected[k]
        result[k]=n
    return result


def main():
    result=PUBLIC/'packs.json'
    if result.exists():
        raise FileExistsError(result)
    paths=[Path('research/stream_packs.py'),Path('research/verify_stream_packs.py'),SCHEDULE]
    links={str(p):sha(p) for p in paths}
    values={}
    for name in ('shared','matched'):
        values[name]=confirm(name)
        print(name,values[name],flush=True)
        gc.collect()
    validation=validate()
    assert all(sha(p)==v for p,v in links.items())
    write(result,dict(inputs=links,stages=values,dev=validation))
    print(sha(result),flush=True)


if __name__=='__main__':
    main()
