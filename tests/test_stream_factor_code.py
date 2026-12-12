import numpy as np
import pytest
import torch

from radial.stream_symbols import codewords
from radial.stream_factor_code import Factors
from radial.stream_partner_field import PartnerField


@pytest.mark.parametrize('n,d',[(16368,128),(151643,512),(256,16),(1,8)])
def test_sizes(n,d):
    f=Factors(n)
    assert f.stride==d//4
    q=(0,n//2,n-1,0,0,n//2)
    got,b=f.pass_through(q)
    assert got==q and len(b)==len(q)*d//4
    assert f.recover(b'').ids==()
    with pytest.raises(ValueError):
        f.pack((n,))
    with pytest.raises(ValueError):
        f.recover(b+b'\x10')
    if f.extent!=n:
        with pytest.raises(ValueError):
            f.recover(Factors(f.extent).pack((n,)))


def test_code_equivalence():
    f=Factors(16368)
    indices=[0,1,2,101,211,14532,16310]
    got=np.stack([f.expanded(i) for i in indices])
    assert np.array_equal(got,codewords(indices))
    assert (got.sum(1)==f.extent).all()
    signed=1-2*got.astype('i4')
    assert np.array_equal(signed@signed.T,2*f.extent*np.eye(len(indices)))
    # Directly check the coefficients of a small real field.
    p=PartnerField(torch.randn(3*64,7,dtype=torch.double),64)
    q=Factors(p.entries,extent=p.dimension)
    for i in (0,18,99,190):
        x=(1-2*q.expanded(i)[::2].astype('i4'))/q.side
        assert np.array_equal(p.code(i).numpy(),x)


def test_correction_and_boundary():
    f=Factors(151643)
    raw=np.unpackbits(np.frombuffer(f.pack((83210,)),'u1')).reshape(2,-1)
    raw[:,:127]^=1
    out=f.recover(np.packbits(raw).tobytes())
    assert out.errors==((127,127),) and out.ids==(83210,)
    raw[1,127]^=1
    with pytest.raises(ValueError):
        f.recover(np.packbits(raw).tobytes())
    with pytest.raises(ValueError):
        Factors(16368,32768)


def test_each_partner_content_key():
    f=Factors(151643)
    for i in range(0,f.legal,1024):
        w=tuple(range(i,min(f.legal,i+1024)))
        assert f.pass_through(w)[0]==w
