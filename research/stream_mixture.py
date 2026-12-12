"""Causal training mixture with exact per-record exclusion and replayable data order."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np

from radial.stream_codec import LIMIT,V
from research.stream_documents import GROUPS,STORE,CARDS
from research.stream_extra import EXTRA,DONE
from research.stream_legend import EVIDENCE,ROOT,read,write,sha

BASE=ROOT/'corpus-training'
PUBLIC=EVIDENCE/'pretrain'
SOURCES=(*GROUPS,'library',*EXTRA)
INDEX=np.dtype([('position','<u8'),('key','V16'),('size','<u4')])
SEED=166661
L=1024
B=128
FIRST=73728
STEPS=90112
# Relative preference for additional examples after coverage in the first mix.
BROAD={'library':5.,'early-books':4.,'minimind':.84,'stories':.20,'fineweb':1.15,
    'cosmopedia':1.40,'textbooks':1.40,'csg':1.25,'more-csg':1.25,'finemath':.74,
    'wikipedia-zh':.78,'wikipedia-en':1.,'more-wiki':1.}
# Absolute proportions in the closing mix.
LATE={'library':.045,'early-books':.015,'minimind':.07,'stories':.035,'fineweb':.135,
    'cosmopedia':.08,'textbooks':.08,'csg':.12,'more-csg':.12,'finemath':.05,
    'wikipedia-zh':.13,'wikipedia-en':.06,'more-wiki':.06}


def allocation(total,weights):
    weights=np.array(weights,dtype=np.float64)
    assert total>=0 and min(weights)>=0 and weights.sum()>0
    raw=total*weights/weights.sum()
    result=np.floor(raw).astype(np.int64)
    residue=total-int(result.sum())
    result[np.argsort(result-raw,kind='stable')[:residue]]+=1
    assert int(result.sum())==total
    return result


def mixture(lengths):
    # The first tour is mandatory. All later tours use different boundary phases.
    q=np.array([math.ceil(lengths[g]/L) for g in SOURCES])
    broad=allocation(FIRST*B-int(q.sum()),[BROAD[g]*lengths[g] for g in SOURCES])
    late=allocation((STEPS-FIRST)*B,[LATE[g] for g in SOURCES])
    return [dict(zip(SOURCES,map(int,row))) for row in (q+broad,late)]


def positions(length,n,rng,width=L):
    """Circular windows. The first input predicts the next token, including at wrap."""
    if not length>=width+1:
        raise ValueError('Collection smaller than one full context')
    windows=math.ceil(length/width)
    start=np.arange(windows,dtype=np.int64)*width
    out=np.empty(n,dtype=np.uint32)
    for k in range(0,n,windows):
        take=min(n-k,windows)
        offset=0 if k==0 else int(rng.integers(width))
        out[k:k+take]=(rng.permutation(start)[:take]+offset)%length
    return out


def make_schedule(lengths,mixes):
    rng=np.random.default_rng(SEED)
    packs=[]
    for counts in mixes:
        n=sum(counts.values())
        pack=np.empty(n,dtype='<u8')
        a=0
        for i,g in enumerate(SOURCES):
            assert lengths[g]<2**32
            m=counts[g]
            pack[a:a+m]=positions(lengths[g],m,rng)
            pack[a:a+m]|=np.uint64(i<<32)
            a+=m
        assert a==n
        rng.shuffle(pack)
        packs.append(pack)
    return np.concatenate(packs).reshape(-1,B)


def raw(g,part):
    return np.memmap(STORE/g/(part+'.u16'),'<i2',mode='r')


def file_rows(g,part):
    rows=np.fromfile(STORE/g/(part+'.idx'),dtype=INDEX)
    sizes=rows['size']
    assert np.array_equal(rows['position']+sizes,np.cumsum(sizes))
    data=raw(g,part)
    assert int(sizes.sum())==len(data)
    return rows,data


def fingerprint(buf):
    return hashlib.blake2b(buf,digest_size=16,person=b'equi-tokens1').digest()


class Collection:
    """Read contiguous chunks of a virtually concatenated, possibly filtered file."""
    def __init__(self,data,dropped):
        self.data=data
        self.cuts=[]
        self.extra=[0]
        last=0
        for pos,length in dropped:
            assert pos>=last and length>0 and pos+length<=len(data)
            self.cuts.append(pos-self.extra[-1])
            self.extra.append(self.extra[-1]+length)
            last=pos+length
        self.n=len(self.data)-self.extra[-1]

    def copy(self,start,buf):
        """Read a window with any number of excluded records and a single wrap."""
        from bisect import bisect_right
        if not 0<=start<self.n or len(buf)>self.n:
            raise ValueError('Out of range')
        if not self.cuts and start+len(buf)<=self.n:
            buf[:]=self.data[start:start+len(buf)]
            return
        k=0
        while k<len(buf):
            j=bisect_right(self.cuts,start)
            pos=start+self.extra[j]
            nxt=self.cuts[j] if j<len(self.cuts) else self.n
            take=min(nxt-start,len(buf)-k)
            assert take>0
            buf[k:k+take]=self.data[pos:pos+take]
            start=(start+take)%self.n
            k+=take


def data():
    excluded=read(BASE/'excluded.json')
    return [Collection(raw(g,'fit'),excluded[g]) for g in SOURCES]


def batch(collections,order,width=L):
    buf=np.empty((len(order),width+1),dtype=np.int16)
    for row,z in zip(buf,order.tolist()):
        collections[z>>32].copy(z&0xffffffff,row)
    return buf


def authenticate(card):
    for file,value in card['bindings'].items():
        if sha(file)!=value:
            raise ValueError('Changed input '+file)
    for g in SOURCES:
        report=read(CARDS/(g+'.json'))
        for path,digest in report['files'].items():
            if sha(STORE/g/path)!=digest:
                raise ValueError(g+'/'+path)
    for f,value in card['files'].items():
        assert sha(BASE/f)==value,f


def build():
    dest=PUBLIC/'mixture.json'
    if dest.exists():
        raise FileExistsError(dest)
    begin=time.perf_counter()
    BASE.mkdir(exist_ok=True,parents=True)
    sources=read(EVIDENCE/'corpus-sources.json')['shards']+read(DONE)['shards']
    original={s['name']:s['sha256'] for s in sources}
    inputs=[EVIDENCE/f for f in ('corpus-plan.md','language-reservation.json','vocabulary.json',
        'corpus-sources.json','extra-sources.json','documents/library-check.json')]
    inputs.extend([Path('research/'+name+'.py') for name in ('stream_mixture','stream_documents',
        'stream_extra','stream_library','stream_filter','stream_held','stream_corpora')])
    codec=read(EVIDENCE/'vocabulary.json')['sha256']
    protected=set()
    overlaps=0
    for g in SOURCES:
        report=CARDS/(g+'.json')
        info=read(report)
        inputs.append(report)
        assert info['collection']==g and info['codec']==codec
        assert info['screen']==sha(EVIDENCE/'language-reservation.json')
        assert info['filter']==sha('research/stream_filter.py')
        if g=='library':
            assert info['code']==sha('research/stream_library.py')
            assert read(CARDS/'library-check.json')['source']==sha(report)
        else:
            assert info['train_script']==sha('research/stream_documents.py')
            if g not in ('minimind','stories','early-books'):
                assert all(original[k]==h for k,h in info['sources'].items())
        for path,h in info['files'].items():
            assert sha(STORE/g/path)==h
        for part in ('dev','test'):
            rows,values=file_rows(g,part)
            for p,n in zip(rows['position'].tolist(),rows['size'].tolist()):
                h=fingerprint(values[p:p+n])
                overlaps+=int(h in protected)
                protected.add(h)
        print('corpus',g,info['tokens']['fit'],flush=True)
    # Resolve any full-document collisions before drawing or ranking any rows.
    # Put the addressed reference records first if a document occurs twice.
    unique=set()
    excluded={}
    stats={}
    lengths={}
    counts=np.zeros(V,dtype=np.int64)
    for g in ('library',*(g for g in SOURCES if g!='library')):
        rows,values=file_rows(g,'fit')
        skip=[]
        missing=Counter()
        for p,n in zip(rows['position'].tolist(),rows['size'].tolist()):
            h=fingerprint(values[p:p+n])
            if h in protected or h in unique:
                missing['held' if h in protected else 'training_duplicate']+=1
                skip.append((p,n))
            else:
                unique.add(h)
        lengths[g]=len(values)-sum(n for p,n in skip)
        excluded[g]=skip
        stats[g]=dict(records=len(rows)-len(skip),seen=len(rows),
            removed=dict(missing),unique_tokens=lengths[g],removed_tokens=len(values)-lengths[g])
        for offset in range(0,len(values),2**21):
            counts+=np.bincount(values[offset:offset+2**21],minlength=V)
        for p,n in skip:
            np.add.at(counts,values[p:p+n],-1)
        print('checked',g,stats[g],flush=True)
    assert len(unique)==sum(s['records'] for s in stats.values())
    assert counts.min()>=0 and counts.sum()==sum(lengths.values())
    rank=np.concatenate([np.arange(LIMIT,V),np.argsort(-counts[:LIMIT],kind='stable')])
    write(BASE/'excluded.json',excluded)
    np.savez(BASE/'ranking.npz',count=counts,rank=rank)
    mixes=mixture(lengths)
    order=make_schedule(lengths,mixes)
    np.save(BASE/'positions.npy',order)
    assert order.shape==(STEPS,B)
    for i,g in enumerate(SOURCES):
        num=sum(m[g] for m in mixes)
        stats[g].update(exposures=num*L,ratio=num*L/lengths[g],first=mixes[0][g]*L,last=mixes[1][g]*L)
    files={k:sha(BASE/k) for k in ('excluded.json','ranking.npz','positions.npy')}
    card=dict(bindings={str(f):sha(f) for f in inputs},files=files,sources=list(SOURCES),statistics=stats,
        protected_records=len(protected),duplicate_held_documents=overlaps,documents=len(unique),
        distinct_stream_tokens=int(counts.sum()),training_targets=STEPS*B*L,updates=STEPS,
        batch=B,length=L,warm_mixture=FIRST,seed=SEED,preparation_seconds=time.perf_counter()-begin)
    write(dest,card)
    print('mixture',sha(dest),card['documents'],card['distinct_stream_tokens'],card['training_targets'])


if __name__=='__main__':
    build()
