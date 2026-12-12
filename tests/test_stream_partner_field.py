import pytest
import torch
import torch.nn.functional as F

from radial.stream_partner_field import PartnerField,InputSide
from radial.stream_field import walsh

@pytest.mark.parametrize('groups,slots',[(1,32),(7,64),(15,8),(1187,128)])
def test_projection(groups,slots):
    torch.manual_seed(177096)
    w=torch.randn(groups*slots,8,dtype=torch.float64)
    basis=PartnerField(w,slots)
    x=torch.randn(2,2,8,dtype=w.dtype)
    z=x@w.T
    pad=basis.dimension-len(w)
    torch.testing.assert_close(basis.field(x),walsh(F.pad(z,(0,pad))),rtol=0,atol=1.e-12)
    torch.testing.assert_close(basis(x),z,rtol=0,atol=1.e-12)
    ids=torch.arange(len(w)).view(groups,slots)
    torch.testing.assert_close(InputSide(basis)(ids),w[ids],rtol=0,atol=1.e-12)
    y=basis(x,edit=lambda t:basis.code(len(w)-1).expand_as(t))
    assert y.shape[-1]==len(w) and torch.all(y.argmax(-1)==len(w)-1)
    assert abs(float(basis.code(0)@basis.code(len(w)-1)))<1e-10
    if pad:
        with pytest.raises(ValueError): basis.code(len(w))
        with pytest.raises(ValueError): basis.embed(torch.tensor([len(w)]))


def test_bf16():
    torch.manual_seed(7904)
    table=torch.randn((1024,32)).bfloat16()
    basis=PartnerField(table,128)
    ids=torch.arange(len(table))
    x=torch.randn(4,32).bfloat16()
    torch.testing.assert_close(basis.embed(ids).float(),table.float(),atol=2.e-6,rtol=.01)
    torch.testing.assert_close(basis.scores(basis.field(x),cast=False),
                               x.float()@table.float().T,atol=1.e-5,rtol=1.e-5)
    with pytest.raises(ValueError): basis(x,edit=lambda z:z[...,1:])
    with pytest.raises(ValueError): PartnerField(table,60)
