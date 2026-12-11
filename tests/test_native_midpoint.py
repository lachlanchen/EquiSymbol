import pytest
import torch

from research.native_midpoint import midpoint


def test_midpoint_rounds_once_and_preserves_the_physical_alphabet():
    a=torch.tensor([1.5,.25],dtype=torch.bfloat16)
    b=torch.tensor([3.5,-.75],dtype=torch.bfloat16)
    u=torch.tensor([255,0],dtype=torch.uint8)
    merged=midpoint({"weight":a,"alphabet":u},{"weight":b,"alphabet":u.clone()})
    assert torch.equal(merged["weight"],torch.tensor([2.5,-.25],dtype=a.dtype))
    assert torch.equal(merged["alphabet"],u)
    assert torch.equal(a,torch.tensor([1.5,.25],dtype=a.dtype))
    with pytest.raises(ValueError,match="Nontrainable"):
        midpoint({"alphabet":u},{"alphabet":u.flip((0,))})
    with pytest.raises(ValueError,match="Incompatible"):
        midpoint({"weight":a},{"weight":b.float()})
