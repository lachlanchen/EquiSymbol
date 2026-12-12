"""Check coverage geometrically and reconstruct actual training windows without the sampler."""
import hashlib

import numpy as np

from radial.stream_codec import V,LIMIT
from research.stream_mixture import PUBLIC,BASE,STORE,SEED,L,B,STEPS,FIRST,SOURCES,data,batch
from research.stream_legend import sha,write,read


def check():
    mixture=PUBLIC/'mixture.json'
    info=read(mixture)
    for file,h in info['files'].items():
        assert sha(BASE/file)==h
    exclusions=read(BASE/'excluded.json')
    plan=np.load(BASE/'positions.npy',mmap_mode='r')
    assert plan.shape==(STEPS,B)
    stats=info['statistics']
    languages={}
    addresses=data()
    freq=np.zeros(V,np.int64)
    probed=0
    unique=0
    for j,g in enumerate(SOURCES):
        z=stats[g]
        original=np.memmap(STORE/g/'fit.u16','<u2',mode='r')
        # Independent reconstruction, including the first, last and all
        # cross-cut windows when this source has filtered documents.
        if exclusions[g]:
            keep=np.ones(len(original),bool)
            for left,size in exclusions[g]:
                keep[left:left+size]=False
            stream=original[keep]
            del keep
        else:
            stream=original
        n=len(stream)
        assert n==z['unique_tokens']
        unique+=n
        for offset in range(0,n,2**20):
            v=stream[offset:offset+2**20]
            freq+=np.bincount(v,minlength=V)
        block_start=plan[:FIRST].reshape(-1)
        block_start=block_start[(block_start>>32)==j].astype('<u4').astype(np.int64)
        b=plan[FIRST:].reshape(-1)
        tail=b[(b>>32)==j].astype('<u4').astype(np.int64)
        assert len(block_start)*L==z['first'] and len(tail)*L==z['last']
        assert block_start.max()<n and tail.max()<n
        # A start pos predicts the next L symbols. The largest uncovered gap
        # between successive circular positions therefore cannot exceed L.
        t=np.sort(block_start)
        gap=int(np.diff(np.append(t,t[0]+n)).max())
        assert gap<=L
        assert set(np.arange(0,n,L,dtype=np.int64)).issubset(set(t))
        ids={int(k) for k in np.linspace(0,n-1,131)}
        ids.update([0,n-L,n-L-1,n-1])
        removed=0
        for left,size in exclusions[g]:
            ids.add((left-removed-L//2)%n)
            removed+=size
        chosen=np.array(sorted(ids),dtype='<i8')
        digest=hashlib.sha256()
        for i in range(0,len(chosen),256):
            where=chosen[i:i+256]
            stored=batch(addresses,(where+(j<<32)).astype(np.uint64))
            witness=stream[(where[:,None]+np.arange(L+1))%n]
            assert np.array_equal(witness,stored)
            digest.update(stored)
            probed+=len(where)*(L+1)
        languages[g]=dict(windows=len(block_start)+len(tail),checked_starts=len(chosen),max_gap=gap,
               checked_sha256=digest.hexdigest(),all_covered=True)
        print(g,gap,len(chosen),flush=True)
        del original,stream
    stored=np.load(BASE/'ranking.npz')
    order=list(range(LIMIT,V))+sorted(range(LIMIT),key=lambda t:(-freq[t],t))
    assert np.array_equal(stored['rank'],order) and np.array_equal(stored['count'],freq)
    assert sum(x['windows'] for x in languages.values())==STEPS*B
    assert int(freq.sum())==unique==info['distinct_stream_tokens']
    assert info['training_targets']==STEPS*B*L
    summary=dict(source=sha(mixture),code=sha(__file__),sources=languages,checked_symbols=probed,
        different_documents=info['documents'],distinct_stream_tokens=unique,actual_plan_positions=STEPS*B*L,
        common_share=float(freq[order[:4096]].sum()/unique))
    dest=PUBLIC/'coverage.json'
    write(dest,summary)
    print('complete',sha(dest),unique,probed)


if __name__=='__main__':
    check()
