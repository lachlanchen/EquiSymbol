import numpy as np
import pytest

from research.stream_assistant_order import PACK,boundaries,draws,labels,pad_batches


def test_passes():
    rng=np.random.default_rng(194)
    assert np.bincount(draws(323,2.5,rng)).min()==2
    assert len(np.unique(draws(323,.6,rng)))==round(323*.6)
    with pytest.raises(ValueError):
        draws(0,2,rng)
    np.testing.assert_allclose(labels(np.array([1,6,24,96,384,1024])),[4,4,2,1,.5,.5])


def test_strict_boundaries():
    assert boundaries(np.array([3,4,3,7,4],np.uint16),7).tolist()==[0,2,3,4,5]
    with pytest.raises(AssertionError):
        boundaries(np.array([4,9],np.uint16),8)


def test_pack_grouping_unchanged_after_balancing():
    rng=np.random.default_rng(555)
    for n in (805,1028,3271,6701):
        widths=rng.integers(6,1025,n,dtype=np.uint16)
        sup=rng.integers(2,widths,n,dtype=np.uint16)
        order=rng.permutation(n)
        where,y,d,used=pad_batches(order,widths,sup,4)
        assert where[0]==0 and where[-1]==n and (len(where)-1)%4==0
        for k,(a,b) in enumerate(zip(where[:-1],where[1:])):
            pick=order[a:b]
            assert used[k]==widths[pick].sum()<=PACK
            assert y[k]==sup[pick].sum()
            if k%4==0:
                z=sup[order[a:where[k+4]]]
                np.testing.assert_allclose(d[k//4],(labels(z)*z).sum(),rtol=1e-14)
