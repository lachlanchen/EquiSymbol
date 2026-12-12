"""Read each selected original address again. Recompute all assistant prompt intersections."""
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np

from radial.stream_codec import ASSISTANT,READ,START,END,LIMIT
from research.stream_turns import TABLE,LOCAL,PUBLIC,ADDRESS,SUPERVISE,ID_MASK
from research.stream_legend import read,sha,write
from research.stream_episodes import RELEASE,ROWS


def direct(blob):
    return hashlib.blake2b(blob,digest_size=16,person=b'EqChat-1').digest()


def unique(v):
    x=np.sort(v)
    return int(np.count_nonzero(x[1:]!=x[:-1]))+int(bool(len(x)))


def verify(mode,book,held):
    sources=book['sources']
    release=book['partitions'][mode]
    assert sha(release['file'])==release['sha']
    rows=np.load(release['file'],mmap_mode='r',allow_pickle=False)
    assert rows.dtype==ROWS
    a=rows['file']
    assert (a[:-1]<=a[1:]).all()
    assert int(a[-1])<len(sources)
    prompts=np.empty(int(rows['parts'].sum()),dtype='V16')
    finals=np.empty(len(rows),dtype='V16')
    families=np.empty(len(rows),dtype='V16')
    used=0
    stats=Counter()
    first=0
    task_counts={}
    for f in np.unique(a):
        source=sources[int(f)]
        base=LOCAL/source['task']/source['part']
        table=np.memmap(base.with_suffix('.idx'),dtype=TABLE,mode='r')
        data=np.memmap(base.with_suffix('.u16'),dtype='<u2',mode='r')
        end=np.searchsorted(a,f,side='right')
        ix=rows[first:end]['row']
        assert (ix[:-1]<ix[1:]).all()
        for start in range(first,end,8192):
            chosen=rows[start:min(end,start+8192)]
            values=table[chosen['row']]
            for k in ('offset','n','loss'):
                assert np.array_equal(values[k],chosen[k])
            left=int(values[0]['offset'])
            right=int(values[-1]['offset'])+int(values[-1]['n'])
            # Identify boundaries from the actual token stream, independently
            # of the producer's flag scanner and the retained episode lengths.
            raw=data[left:right]
            clean=raw & ID_MASK
            begins=np.flatnonzero(clean==START)
            j=np.searchsorted(begins,(values['offset']-left))
            pos=begins[j]
            n=np.diff(np.r_[begins,len(raw)])[j]
            assert np.array_equal(pos+left,values['offset'])
            assert np.array_equal(n,values['n'])
            assert np.all(raw[pos+n-1]==(END|SUPERVISE))
            counts=np.add.reduceat(((raw&SUPERVISE)>0).astype(np.int16),begins)
            assert np.array_equal(counts[j],chosen['loss'])
            assert not np.any((raw&ADDRESS!=0)&((raw&SUPERVISE!=0)|(clean>=LIMIT)))
            marks=np.flatnonzero(clean==ASSISTANT)+1
            slots=np.searchsorted(marks,begins)
            parts=np.diff(np.r_[slots,len(marks)])[j]
            assert np.array_equal(parts,chosen['parts'])
            assert np.all(parts>=1)
            # Gather every prefix whose episode is in this selected batch.
            keep=np.zeros(len(begins),dtype=bool)
            keep[j]=True
            selected=marks[keep[np.searchsorted(begins,marks-1,side='right')-1]]
            body=clean.tobytes()
            p=[direct(body[l:r]) for l,r in zip((np.repeat(pos,parts)*2).tolist(),
                                                (selected*2).tolist(),strict=True)]
            if mode=='fit' and any(addr in held for addr in p):
                raise ValueError('Earlier prompt overlap')
            pv=np.array(p,dtype='V16')
            assert np.array_equal(pv[np.cumsum(parts)-1],values['context'])
            prompts[used:used+len(p)]=pv
            used+=len(p)
            finals[start:start+len(values)]=values['context']
            families[start:start+len(values)]=values['family']
            stats['supervised']+=int(counts[j].sum())
            stats['positions']+=int(n.sum())
            stats['episodes']+=len(chosen)
            stats['assistant_roles']+=int(parts.sum())
            stats['history_roles']+=int(np.count_nonzero((raw[selected]&SUPERVISE)==0))
            stats['lookup_roles']+=int(np.count_nonzero(clean[selected]==READ))
            block=task_counts.setdefault(source['task'],Counter())
            block.update(positions=int(n.sum()),loss=int(counts[j].sum()),rows=len(chosen),prompts=int(parts.sum()))
        first=end
    assert used==len(prompts) and first==len(rows)
    assert task_counts==release['by_task']
    nf=unique(finals)
    assert nf==len(rows)
    dist=np.unique(families)
    counts=dict(**stats,distinct_prompts=unique(prompts),distinct_finals=nf,distinct_families=len(dist))
    return counts,dist,(set(bytes(p) for p in prompts) if mode=='dev' else None)


def main():
    start=time.monotonic()
    path=PUBLIC/'audit.json'
    if path.exists():
        raise FileExistsError(path)
    config=read(RELEASE)
    inputs={str(p):sha(p) for p in [RELEASE,Path(__file__)]}
    for k,digest in config['inputs'].items():
        assert sha(k)==digest
    for s in config['sources']:
        assert all(sha(k)==v for k,v in s['files'].items())
    dev,first,prompts=verify('dev',config,set())
    print(dev,flush=True)
    fit,second,_=verify('fit',config,prompts)
    assert not len(np.intersect1d(first,second,assume_unique=True))
    print(fit,flush=True)
    assert all(sha(k)==v for k,v in inputs.items())
    write(path,dict(inputs=inputs,dev=dev,fit=fit,common_families=0,common_assistant_prefixes=0,
                    seconds=time.monotonic()-start))
    print(sha(path))


if __name__=='__main__':
    main()
