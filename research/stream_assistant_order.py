"""One complete tour of every assistant task and a paired strengthening pass."""
from pathlib import Path
import time

from numba import njit
import numpy as np

from research.stream_episodes import FOLDER,RELEASE,PUBLIC,rows,SETS
from research.stream_legend import EVIDENCE,read,sha,write
from research.stream_mixture import BASE,PUBLIC as BASE_CARD,L,SOURCES


SCHEDULE=PUBLIC/'order.json'
PACK=16384
ACC=4
SEED=183117
PLAN=EVIDENCE/'adaptation-plan.md'
LM=BASE/'positions.npy'
# Units are full passes over eligible rows, NOT task weights summing to one.
# A fractional pass is a uniform draw without replacement.
REPEATS={
    'spans':(2.,1.25),
    'passage':(1.5,.55),
    'shelf':(1.15,.45),
    'transducer':(6.,4.),
    'pictures':(1.75,.95),
    'parallel':(1.08,.36),
    'numbers':(2.2,1.1),
    'scholar':(1.55,.72),
    'curated':(1.35,.7),
    'conversation':(1.,.09),
    'instruct':(1.,.12)
}
CUSTOM={
    'spans/cmrc':(3.,1.5),
    'spans/cmrc-doc':(3.,1.5),
    'spans/cmrc-follow':(3.,1.5),
    'shelf/han-history':(2.5,1.5),
    'shelf/han-reading':(1.7,1.),
    'shelf/books':(2.,1.4),
    'shelf/affix':(2.,1.25),
    'shelf/reading-follow':(1.5,.8),
    'shelf/origin-long':(1.5,.85),
    'shelf/absent-entry':(1.5,.75),
    'shelf/absent-field':(1.5,.75),
    'curated/crosswoz':(1.8,1.),
    'curated/assistant':(2.,1.),
    'curated/everyday-conversations':(2.,1.),
    'curated/cqia-human':(1.65,.85),
    'curated/cqia-reviewed':(1.65,.85),
    'curated/dolly':(1.8,1.),
    'instruct/smol-constraints':(1.5,.5),
    'instruct/smol-summarize':(1.35,.5),
    'instruct/smol-rewrite':(1.35,.5),
    'instruct/metamathqa-50k':(1.4,.75),
    'scholar/arithmetic':(2.,1.15),
    'scholar/chinese':(2.2,1.1),
    'scholar/science-arc-challenge':(2.,1.),
    'scholar/science-arc-easy':(2.,1.),
    'scholar/boolean':(2.2,1.),
    'scholar/book':(2.,1.)
}


def pass_count(task,k):
    return CUSTOM.get(task,REPEATS[task.split('/')[0]])[k]


def labels(n):
    return np.clip(np.sqrt(96./n),.5,4.)


def input_files():
    files=[PLAN,RELEASE,PUBLIC/'audit.json',Path('research/stream_assistant_order.py'),
           Path('research/stream_episodes.py'),EVIDENCE/'address-plan.md',
           BASE_CARD/'mixture.json',Path('research/stream_mixture.py')]
    return {str(k):sha(k) for k in files}


@njit(cache=True)
def boundaries(lengths,pack_size):
    """Return the largest successive whole-episode prefix that fits each pack."""
    out=np.empty(len(lengths)+1,dtype=np.int32)
    out[0]=0
    used=1
    total=0
    for i,v in enumerate(lengths):
        assert 1<=v<=pack_size
        if total+v>pack_size:
            out[used]=i
            used+=1
            total=0
        total+=v
    if total:
        out[used]=len(lengths)
        used+=1
    return out[:used]


def pad_batches(order,lengths,losses,batch):
    """Divide the final packs if necessary, without changing the example list."""
    n=lengths[order]
    where=boundaries(n,PACK)
    extra=(-(len(where)-1))%batch
    if extra:
        # Split the longest packs at the episode boundary nearest the middle.
        # There is no duplication or token padding between examples.
        runs=np.diff(where)
        eligible=np.flatnonzero(runs>=2)
        if len(eligible)<extra:
            raise ValueError('Too few multi-example packs')
        total=np.add.reduceat(n,where[:-1],dtype=np.int64)
        selected=eligible[np.argsort(-total[eligible],kind='stable')[:extra]]
        adds=[]
        for j in selected:
            a,b=where[j:j+2]
            adds.append(a+1+int(np.argmin(abs(np.cumsum(n[a:b-1],dtype=np.int64)*2-total[j]))))
        where=np.sort(np.r_[where,np.array(adds,np.int32)])
    valid=np.add.reduceat(n,where[:-1],dtype=np.int64)
    y=losses[order]
    count=np.add.reduceat(y,where[:-1],dtype=np.int64)
    scale=np.add.reduceat(y*labels(y),where[:-1:batch],dtype=np.float64)
    assert valid.min()>0 and valid.max()<=PACK and count.min()>0
    assert (len(where)-1)%batch==0 and where[-1]==len(order) and scale.min()>0
    return where,count,scale,valid


def draws(n,passes,rng):
    if not n:
        raise ValueError('Task empty')
    whole=int(passes)
    result=[np.arange(n,dtype=np.uint32)]*whole
    fraction=round(n*(passes-whole))
    if fraction:
        result.append(rng.permutation(n)[:fraction].astype(np.uint32))
    if not result:
        raise ValueError('Task not represented')
    return np.concatenate(result)


def staging(index,rows,sources):
    rng=np.random.default_rng(SEED+index)
    table=rows['file']
    assert np.all(table[1:]>=table[:-1])
    totals={}
    draws_by_file=[]
    for number in np.unique(table):
        group=sources[int(number)]['task']
        a,b=np.searchsorted(table,[int(number),int(number)+1])
        sample=draws(int(b-a),pass_count(group,index),rng)
        assert group not in totals
        subset=rows[a:b]
        totals[group]=dict(times=pass_count(group,index),episodes=len(sample),distinct=min(len(sample),len(subset)),
                           source=len(subset),positions=int(subset['n'][sample].sum())-len(sample),
                           labels=int(subset['loss'][sample].sum()))
        draws_by_file.append(sample+np.uint32(a))
    assert set(CUSTOM)<=totals.keys() and set(REPEATS)==set(SETS)
    m=sum(k['positions'] for k in totals.values())
    n=round(.08*m/L)
    base=np.load(LM,mmap_mode='r',allow_pickle=False).ravel()
    assert len(base)<2**31
    # Select existing scheduled starts. Distinct draws can address the same
    # underlying window if rehearsed in the corpus run.
    ids=rng.choice(len(base),n,replace=False).astype(np.uint32)
    plain=base[ids]
    order=np.concatenate([*draws_by_file,np.arange(n,dtype='<u4')+np.uint32(len(rows))])
    rng.shuffle(order)
    assert len(order)<2**31 and len(rows)+len(plain)<2**31
    n_in=np.r_[rows['n']-1,np.full(n,L,dtype=np.uint16)]
    labels=np.r_[rows['loss'],np.full(n,L,dtype=np.uint16)]
    where,counts,denominator,used=pad_batches(order,n_in,labels,ACC)
    assert m+n*L==int(used.sum())
    if not index:
        assert np.all(np.bincount(order,minlength=len(n_in))>0)
    by_source=dict(zip(SOURCES,map(int,np.bincount((plain>>32).astype(np.int64),minlength=len(SOURCES)))))
    steps=len(used)//ACC
    return dict(groups=totals,packs=len(used),steps=steps,dialogue_positions=m,training_positions=int(used.sum()),
                rehearsal_positions=n*L,rehearsal_blocks=by_source,labels=int(counts.sum()),
                allocated=steps*PACK*ACC,occupancy=float(used.mean()/PACK),plain_distinct=len(np.unique(plain)),
                min_labels=int(counts.reshape(-1,ACC).sum(1).min()),weighted=float(denominator.sum())),dict(
                    order=order,where=where,replay=ids,denominator=denominator,used=used.astype('<u2'),
                    labels=counts.astype('<u2'))


def files(name,manifest):
    result={}
    for key,h in manifest['stages'][name]['files'].items():
        f=FOLDER/name/(key+'.npy')
        if sha(f)!=h:
            raise ValueError('Training schedule changed')
        result[key]=np.load(f,mmap_mode='r',allow_pickle=False)
    return result


def main():
    if SCHEDULE.exists():
        raise FileExistsError(SCHEDULE)
    start=time.monotonic()
    book=read(RELEASE)
    audit=read(PUBLIC/'audit.json')
    assert audit['inputs'][str(RELEASE)]==sha(RELEASE)
    assert audit['common_families']==audit['common_assistant_prefixes']==0
    corpus=read(BASE_CARD/'mixture.json')
    assert sha(LM)==corpus['files'][LM.name]
    train=rows('fit',book)
    result=dict(inputs=input_files(),example_map=book['partitions']['fit']['sha'],
                seed=SEED,pack=PACK,accumulation=ACC,context=L,stages={})
    for i,name in enumerate(('shared','matched')):
        fields,arrays=staging(i,train,book['sources'])
        base=FOLDER/name
        base.mkdir(exist_ok=True)
        hashes={}
        for key,v in arrays.items():
            path=base/(key+'.npy')
            np.save(path,v,allow_pickle=False)
            hashes[key]=sha(path)
        result['stages'][name]=dict(**fields,files=hashes,seed=SEED+i)
        print(name,fields['steps'],fields['training_positions'],fields['labels'],fields['occupancy'],flush=True)
    assert input_files()==result['inputs']
    result['seconds']=time.monotonic()-start
    write(SCHEDULE,result)
    print('verified',sha(SCHEDULE),flush=True)


if __name__=='__main__':
    main()
