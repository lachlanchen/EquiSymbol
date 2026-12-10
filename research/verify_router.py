"""Check online evidence causality and sequence-mixture normalization on a finite alphabet."""
import itertools
import math
import numpy as np
from research.transfer import score_sequence


def main():
    mass={name:0. for name in ("base","cache1","cache2","uniform","adaptive","protected")}
    largest=-math.inf
    for suffix in itertools.product(range(3),repeat=6):
        seq=[0,*suffix]
        q=[(.1,.3,.6)[token] for token in suffix]
        costs=score_sequence(seq,np.array(q))
        largest=max(largest,costs["protected"]-min(costs["base"],costs["adaptive"]))
        for name,b in costs.items():mass[name]+=2**-b
    np.testing.assert_allclose(list(mass.values()),1.,atol=1e-12,rtol=0.)
    assert largest<=1.
    print("729 complete histories",mass,"max excess bits",largest)


if __name__=="__main__":main()
