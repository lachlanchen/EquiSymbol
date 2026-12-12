"""Cross-source prompt screening. Only offsets are retained. No duplicated token files."""
from collections import Counter
from pathlib import Path
import time

from numba import njit
import numpy as np

from radial.stream_codec import V,LIMIT,START,END,USER,ASSISTANT,SYSTEM,SOURCE,PICTURE,FORM,READ,StreamCodec
from radial.stream_dialogue import ID_MASK,ADDRESS,SUPERVISE
from research.stream_legend import ROOT,EVIDENCE,ASSETS,read,write,sha
from research.stream_turns import LOCAL,PUBLIC,INDEX,read_index,read_tokens,key


SETS=('spans','passage','shelf','transducer','pictures','parallel','numbers','scholar','curated',
      'conversation','instruct')
FOLDER=ROOT/'episodes'
PLAN=EVIDENCE/'episode-plan.md'
RELEASE=PUBLIC/'episodes.json'
ROWS=np.dtype([('file','<u2'),('row','<u4'),('offset','<u4'),('n','<u2'),('loss','<u2'),('parts','<u2')])
PAIR=np.dtype([('context','V16'),('response','V16')])


@njit(cache=True)
def flags(data,lengths,losses):
    """Check every position, including copyable content of earlier turns."""
    # Store ends of prompt prefixes as offsets within one chunk.
    ends=np.empty(len(data)//3+1,np.uint32)
    counts=np.empty(len(lengths),np.uint16)
    p=0
    a=0
    for row in range(len(lengths)):
        n=int(lengths[row])
        end=p+n
        assert 5<=n<=1025 and end<=len(data)
        assert data[p]==START
        assert data[end-1]==(END|SUPERVISE)
        p+=1
        k=0
        label=0
        users=0
        while p<end:
            role=data[p]
            p+=1
            assert p<end
            assert role==SYSTEM or role==USER or role==SOURCE or role==PICTURE or role==ASSISTANT
            users+=int(role==USER)
            j=p
            flag=0
            request=False
            if role==ASSISTANT:
                ends[a]=p
                a+=1
                k+=1
                flag=data[p]&SUPERVISE
                request=(data[p]&ID_MASK)==READ
                if request:
                    assert flag
            elif role!=SYSTEM:
                flag=ADDRESS
            split=0
            while p<end and (data[p]&ID_MASK)!=END:
                v=data[p]&ID_MASK
                assert data[p]==(v|flag)
                if v==FORM:
                    assert request and p>j+1 and split==0
                    split=p
                elif v==READ:
                    assert request and p==j
                else:
                    assert v<LIMIT
                p+=1
            assert j<p and p<end
            assert not request or (split>0 and split+1<p)
            if flag==SUPERVISE:
                label+=p+1-j
            assert data[p]==(END|(flag&SUPERVISE))
            p+=1
        assert users and k and label==int(losses[row]) and label>=2
        counts[row]=k
    assert p==len(data)
    return counts,ends[:a]


def metadata(validate=True):
    inputs={str(p):sha(p) for p in (PLAN,Path(__file__),ASSETS/'bytes.json','research/stream_turns.py',
                 'radial/stream_codec.py','radial/stream_dialogue.py')}
    codec=StreamCodec.load(ASSETS/'bytes.json')
    sources=[]
    for name in SETS:
        source=PUBLIC/(name+'.json')
        inputs[str(source)]=sha(source)
        cert=read(source)
        assert cert['alphabet']==codec.sha
        for g in sorted(cert['groups']):
            for s in ('dev','fit'):
                k=g+'/'+s
                files={str(LOCAL/name/(k+'.'+suffix)):cert['files'][k+'.'+suffix] for suffix in ('idx','u16')}
                rows=(LOCAL/name/(k+'.idx')).stat().st_size
                assert rows%INDEX.size==0 and rows//INDEX.size<2**32
                if validate:
                    assert all(sha(Path(f))==digest for f,digest in files.items())
                if rows:
                    sources.append(dict(task=name+'/'+g,part=s,rows=rows//INDEX.size,files=files))
                else:
                    assert not (LOCAL/name/(k+'.u16')).stat().st_size
    return inputs,sources,codec.sha


def table(s):
    return read_index(LOCAL/s['task'],s['part'])


def symbols(s):
    return read_tokens(LOCAL/s['task'],s['part'])


def supplement(sources):
    original={}
    for s in sources:
        if s['part']=='fit':
            continue
        families=set(bytes(x) for x in table(s)['family'])
        original[s['task']]=len(families)
    move=set()
    plan={}
    for s in sources:
        if s['part']=='fit':
            k=s['task']
            needed=4-original.get(k,0)
            if needed>0:
                eligible=np.unique(table(s)['family'])
                if len(eligible)<=4 and k not in original:
                    needed=1
                assert len(eligible)>needed
                before=set(move)
                move.update(bytes(x) for x in eligible[:needed])
                plan[k]=dict(dev=original.get(k,0),extra=needed,new_unique=len(move-before))
    return np.asarray(sorted(move),dtype='V16'),plan


def final_dedup(pairs):
    """0 keeps row, 1 removes an identical duplicate, 2 removes an entire conflict group."""
    c=pairs['context']
    r=pairs['response']
    causes=np.zeros(len(c),dtype=np.int8)
    order=np.argsort(c,kind='stable')
    a,b=order[:-1],order[1:]
    match=c[a]==c[b]
    a,b=a[match],b[match]
    causes[b]=1
    conflict=np.unique(c[a[r[a]!=r[b]]])
    if len(conflict):
        # Only values in adjacent matches can belong to a conflict.
        joint=np.unique(np.r_[a,b])
        causes[joint[np.isin(c[joint],conflict)]]=2
    return causes,len(conflict)


def selection(s,move):
    families=table(s)['family']
    dev=(np.ones(len(families),dtype=bool) if s['part']=='dev' else np.isin(families,move))
    # Recompute the original hash split before any supplementary exclusions.
    arm=np.ascontiguousarray(families).view('<u2').reshape(-1,8)[:,0]
    assert np.all((arm<128)==(s['part']=='dev'))
    return dev


def chunks(s,size=20000):
    t=table(s)
    x=symbols(s)
    offsets=t['offset']
    assert len(t)==s['rows'] and offsets[0]==0
    assert (offsets[1:]==offsets[:-1]+t['n'][:-1]).all()
    assert int(offsets[-1])+int(t['n'][-1])==len(x)<2**32
    for start in range(0,len(t),size):
        g=t[start:start+size]
        p=int(g['offset'][0])
        y=x[p:int(g['offset'][-1])+int(g['n'][-1])]
        counts,ends=flags(y,g['n'],g['loss'])
        yield start,g,p,y,counts,ends


def development(sources,move):
    """Hash *all* dev prefixes, including assistant turns without a loss."""
    protected=set()
    n=0
    groups=set()
    for s in sources:
        dev=selection(s,move)
        t=table(s)
        x=symbols(s)
        for i in np.flatnonzero(dev):
            groups.add(bytes(t[i]['family']))
            p=int(t[i]['offset'])
            row=x[p:p+int(t[i]['n'])]&ID_MASK
            for j in np.flatnonzero(row==ASSISTANT)+1:
                protected.add(key(row[:j].tobytes()))
                n+=1
            assert key(row[:j].tobytes())==bytes(t[i]['context'])
    return protected,groups,n


def scan(sources,move,protected,dev_families):
    length=sum(s['rows'] for s in sources)
    rows=np.empty(length,dtype=ROWS)
    dupe=np.empty(length,dtype=PAIR)
    partition=np.zeros(length,dtype=np.uint8)
    ledger=[]
    first=0
    prompts=0
    for number,s in enumerate(sources):
        dev=selection(s,move)
        dest=rows[first:first+s['rows']]
        t=table(s)
        dest['file']=number
        dest['row']=np.arange(len(t),dtype=np.uint32)
        for f in ('n','offset','loss'):
            dest[f]=t[f]
        for f in ('context','response'):
            dupe[f][first:first+len(t)]=t[f]
        assert not np.any(np.isin(t['family'][~dev],np.array(sorted(dev_families),'V16')))
        status=partition[first:first+len(t)]
        status[dev]=1
        for begin,g,p,y,counts,ends in chunks(s):
            dest['parts'][begin:begin+len(g)]=counts
            prompts+=len(ends)
            starts=np.repeat(g['offset']-p,counts)
            follow=np.cumsum(counts,dtype=np.int64)-1
            where=(g['offset']-p)+g['n']
            masked=(y&ID_MASK).tobytes()
            marks=ends*2
            seen=[key(masked[a:b]) for a,b in zip((starts*2).tolist(),marks.tolist(),strict=True)]
            compared=np.asarray(seen,dtype='V16')[follow]
            assert np.array_equal(compared,g['context'])
            targets=[key(masked[a:b]) for a,b in zip(marks[follow].tolist(),(where*2).tolist(),strict=True)]
            assert np.array_equal(np.asarray(targets,dtype='V16'),g['response'])
            blocked=np.logical_or.reduceat(np.fromiter((v in protected for v in seen),bool,len(seen)),
                                              np.r_[0,follow[:-1]+1])
            here=status[begin:begin+len(g)]
            assert blocked[here==1].all()
            here[blocked & (here==0)]=2
        ledger.append(dict(task=s['task'],part=s['part'],rows=len(t),
                           dev=int(dev.sum()),first=first,conflict_dev=int((status==2).sum())))
        print('checked',s['task'],s['part'],len(t),int((status==2).sum()),flush=True)
        first+=len(t)
    assert first==len(rows)
    return rows,dupe,partition,ledger,prompts


def tabulate(rows,sources):
    by_task={}
    for i in np.unique(rows['file']):
        t=rows[rows['file']==i]
        name=sources[int(i)]['task']
        agg=by_task.setdefault(name,Counter())
        agg.update(rows=len(t),positions=int(t['n'].sum()),loss=int(t['loss'].sum()),prompts=int(t['parts'].sum()))
    return dict(total=sum(by_task.values(),Counter()),by_task=by_task)


def close_partition(sources,records,dupe,partition,split):
    keep=partition==int(split=='dev')
    samples=records[keep]
    pairs=dupe[keep]
    reason,groups=final_dedup(pairs)
    valid=samples[reason==0]
    detail=tabulate(valid,sources)
    assert len(detail['by_task'])==len({s['task'] for s in sources})
    reason_by_file=[]
    for i in np.unique(samples['file']):
        reason_by_file.append(dict(file=int(i),
            counts=np.bincount(reason[samples['file']==i],minlength=3).tolist()))
    path=FOLDER/(split+'.npy')
    np.save(path,valid,allow_pickle=False)
    return dict(**detail,removed=dict(duplicates=int((reason==1).sum()),conflicts=int((reason==2).sum()),
                  prompts_in_conflict=groups),removal_codes=reason_by_file,file=str(path),sha=sha(path))


def rows(split,dataset=None):
    frame=dataset or read(RELEASE)
    case=frame['partitions'][split]
    if sha(case['file'])!=case['sha']:
        raise ValueError('Dialogue map changed')
    return np.load(case['file'],mmap_mode='r',allow_pickle=False)


def main():
    start=time.monotonic()
    if RELEASE.exists():
        raise FileExistsError(RELEASE)
    FOLDER.mkdir(parents=True,exist_ok=True)
    inputs,sources,alphabet=metadata()
    move,extra=supplement(sources)
    prefixes,groups,n=development(sources,move)
    print('held',len(prefixes),n,len(groups),len(move),extra,flush=True)
    samples,dupe,part,counts,prompts=scan(sources,move,prefixes,groups)
    result=dict(inputs=inputs,alphabet=alphabet,sources=sources,extra_by_task=extra,moved=len(move),
                dev_prefixes=len(prefixes),dev_occurrences=n,dev_families=len(groups),
                before=dict(episodes=len(samples),assistant_turns=prompts,positions=int(samples['n'].sum()),
                            dev_conflict=int((part==2).sum())),source_detail=counts,partitions={})
    for mode in ['dev','fit']:
        d=close_partition(sources,samples,dupe,part,mode)
        result['partitions'][mode]=d
        print(mode,d['total'],d['removed'],flush=True)
    assert all(sha(f)==h for f,h in inputs.items())
    result['seconds']=time.monotonic()-start
    write(RELEASE,result)
    print('released',sha(RELEASE),result['seconds'],flush=True)


if __name__=='__main__':
    main()
