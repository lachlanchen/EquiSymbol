import unittest
import numpy as np
from research.stream_mixture import (Collection,batch,allocation,positions,make_schedule,
                   SOURCES,mixture,STEPS,L,B,LATE)


class Mixture(unittest.TestCase):
    def test_all_windows(self):
        for n in (15,16,22,31,32):
            source=np.arange(n)
            for drop in ([],[(0,1)],[(2,3)],[(2,3),(5,1),(n-1,1)],[(0,1),(n-3,3)]):
                kept=np.delete(source,[x for i,k in drop for x in range(i,i+k)])
                reader=Collection(source,drop)
                for i in range(len(kept)):
                    result=np.empty(len(kept),np.int64)
                    reader.copy(i,result)
                    self.assertTrue(np.array_equal(result,np.roll(kept,-i)))

    def test_all_targets_in_first_tour(self):
        for n in range(9,103):
            z=positions(n,(n+7)//8,np.random.default_rng(14),8)
            y=(z[:,None]+np.arange(1,9))%n
            self.assertEqual(set(y.flatten()),set(range(n)))

    def test_apportionment(self):
        self.assertEqual(list(allocation(19,[1,1,1])),[7,6,6])
        n={k:25000000+i for i,k in enumerate(SOURCES)}
        self.assertAlmostEqual(sum(LATE.values()),1)
        a,b=mixture(n)
        self.assertEqual(sum(a.values())+sum(b.values()),STEPS*B)
        for i in a:
            self.assertGreaterEqual(a[i]*L,n[i])

    def test_shuffle_and_restore(self):
        n={k:L*3+i+15 for i,k in enumerate(SOURCES)}
        m={k:10 if i<11 else 9 for i,k in enumerate(SOURCES)}
        self.assertEqual(sum(m.values()),B)
        a=make_schedule(n,[m,m])
        self.assertTrue(np.array_equal(a,make_schedule(n,[m,m])))
        packs=[Collection(np.full(n[k],i),[]) for i,k in enumerate(SOURCES)]
        out=batch(packs,a[1])
        self.assertTrue((out==(a[1]>>32)[:,None]).all())
        self.assertEqual(np.bincount(out[:,0]).tolist(),list(m.values()))
