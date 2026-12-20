import torch
import pytest

from research.paired_fields.reuse import Images


class Optical(torch.nn.Module):
    def get_image_features(self, x, g):
        return (x[:1] + g.sum(), x[1:]), [x + 1, x + 2]


def test_visual_is_independent_of_a_reference_to_the_previous_tensor():
    with pytest.raises(ValueError):
        Images(Optical())
    m = Images(Optical().eval())
    x = torch.randn(10, 2)
    g = torch.tensor([[1, 2, 5]])
    a = m.visual(x, g)
    b = m.visual(x.clone(), g.clone())
    assert a is b and m.hits == 1 and m.misses == 1
    x[0, 0] += 1
    assert m.visual(x, g) is not a
    g[0, 2] = 6
    c = m.visual(x, g)
    assert m.hits == 1 and m.misses == 3 and not torch.equal(a[0], c[0])
    assert m.visual(x.double(), g) is not c
