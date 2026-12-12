from collections import defaultdict
import itertools
import math
import numpy as np
import pytest
from radial.glyph_prefix import load_prior, search,CODES
from research.stream_spelling import count_symbols,statistics


def enumerate_paths(p,prior):
    y=defaultdict(float)
    for path in itertools.product(range(p.shape[1]),repeat=len(p)):
        out=[]
        prev=0
        context=0
        score=1.
        for i,k in enumerate(path):
            score*=p[i,k]
            if k and prev!=k:
                out.append(k)
                if prior is not None:
                    x=CODES[k]
                    score*=math.exp(prior[context,x]*(.3/31.)) if context or x else 1.
                    context=(context*27+x)%19683 if x else 0
            prev=k
        if prior is not None and context:
            score*=math.exp(.30*prior[context,0]/31.)
        y[tuple(out)]+=score
    top=max(y,key=y.get)
    return top,y[top]


def test_prefix_matches_full_paths():
    rng=np.random.default_rng(299)
    for n in (2,3,4):
        for k in (1,2,5,7):
            p=rng.uniform(.12,1.,(k,n))
            p/=p.sum(1,keepdims=True)
            got,mass=search(np.log(p),width=n**k,symbols=n,cut=20.)
            top,score=enumerate_paths(p,None)
            assert tuple(x[0]+1 for x in got)==top
            assert math.exp(mass)==pytest.approx(score,rel=1e-11)


def test_blank_repeat_and_crossing():
    p=np.array([[.01,.99],[.05,.95],[.97,.03],[.01,.99]])
    spans,total=search(np.log(p))
    assert [(code,l,r) for code,l,r,_ in spans]==[(0,0,2),(0,3,4)]
    assert sum(np.exp([total]))==pytest.approx(enumerate_paths(p,None)[1])
    guess,_=search(np.log(np.array([[.58,.42],[.59,.41]])))
    assert len(guess)==1


def test_letter_table_only_affects_emissions(tmp_path):
    counts=count_symbols(np.frombuffer(b'aa  a!aB',dtype=np.uint8))
    assert counts[0,1]==3 and counts[1,1]==1 and counts.sum()==7
    table=statistics(counts)
    assert table.dtype==np.int8 and table.shape==(27**3,27) and max(abs(table.flatten()))<=124
    assert CODES[65-31]==CODES[97-31]==1 and CODES[46-31]==0
    # Four frames with the same letter and blank. All letter paths with
    # equal output have identical prior, irrespective of the alignment.
    x=np.full((4,96),-1e4)
    p=np.array([[.27,.73],[.35,.65],[.52,.48],[.24,.76]])
    x[:,[0,34]]=np.log(p)
    observed,total=search(x,table)
    direct=defaultdict(float)
    for seq in itertools.product([0,1],repeat=4):
        n=sum(a and (i==0 or seq[i-1]!=a) for i,a in enumerate(seq))
        direct[n]+=math.prod(p[i,c] for i,c in enumerate(seq))
    for n in (1,2):
        u=0
        for _ in range(n):
            direct[n]*=math.exp(float(table[u,1])*.3/31.)
            u=u*27+1
        direct[n]*=math.exp(float(table[u,0])*.3/31.)
    assert len(observed)==max(direct,key=direct.get)
    assert math.exp(total)==pytest.approx(max(direct.values()),rel=1e-12)
    path=tmp_path/'prior'
    path.write_bytes(table.tobytes())
    with pytest.raises(ValueError):
        load_prior(path,'unknown')
