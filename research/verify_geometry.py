"""Check finite witnesses and limiting cases separately from the analytic proofs."""
import itertools
import json
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from radial.identity import Alphabet


def sparse(p,q,s):
    active=set(s)
    while True:
        outside=[i for i in range(len(q)) if i not in active]
        a=(1-sum(p[i] for i in active))/sum(q[i] for i in outside)
        keep={i for i in active if p[i]>a*q[i]}
        if keep==active:
            return [p[i] if i in active else a*q[i] for i in range(len(p))]
        active=keep


def run():
    pairs=dest=checks=0
    for n in range(2,49):
        ab=Alphabet(n)
        for i in range(n):
            assert {k+int(k>=i) for k in range(n-1)}==set(range(n))-{i}
            dest+=1
            for j in range(n):
                assert ab.squared_distance(i,j)==(Q(2*n,n-1) if i!=j else 0)
                pairs+=1
    for raw in itertools.product(range(1,5),repeat=3):
        p=[Q(v,sum(raw)) for v in raw]
        for weights in itertools.product(range(1,4),repeat=3):
            q=[Q(v,sum(weights)) for v in weights]
            for s in itertools.chain(itertools.combinations(range(3),1),itertools.combinations(range(3),2)):
                r=sparse(p,q,s)
                assert sum(r)==1
                a=next(r[i]/q[i] for i in range(3) if i not in s)
                assert all(v==(max(p[i],a*q[i]) if i in s else a*q[i]) for i,v in enumerate(r))
                checks+=1
    rng=np.random.default_rng(18)
    U,V,b=rng.normal(size=(12,3)),rng.normal(size=(3,8)),rng.normal(size=8)
    D=U@V+b
    centered=D-D[0]
    assert np.linalg.matrix_rank(centered)==3
    u,d,v=np.linalg.svd(centered,full_matrices=False)
    error=np.max(abs((u[:,:3]*d[:3])@v[:3]+D[0]-D))
    assert error<1e-12 and np.linalg.norm((u[:,:2]*d[:2])@v[:2]-centered)>1.
    out=dict(distance_checks=pairs,skip_bijections=dest,positive_sparse_optima=checks,centered_odds_rank=3,
             rank_three_max_error=float(error),rank_two_frobenius_error=float(d[2]))
    print(json.dumps(out,indent=2))


if __name__=="__main__":run()
