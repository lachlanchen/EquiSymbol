import numpy as np
import torch
import pytest

from research import grade_stream_frequency_code as g
from radial.stream_frequency_code import FrequencyCode


def test_exact_row_expansion():
    t = torch.Generator().manual_seed(101)
    direct = [125, 567, 1027]
    net = FrequencyCode(direct, n=1121)
    z = torch.randn(8, 4 * g.base.CODE + len(direct), generator=t)
    a = g.expand(z.numpy(), direct, g.base.coordinates(net.n, net.base))
    assert np.array_equal(a, net.combine(z).numpy())
    with pytest.raises(ValueError):
        g.expand(z.numpy()[:, :6], direct, g.base.coordinates(net.n, net.base))


def test_minimum_beyond_top_and_strict_margin():
    masks = dict(
        all=np.ones((256, 16), bool),
        ideograph=np.ones((256, 16), bool),
        outside=np.ones((256, 16), bool),
    )

    def acceptable():
        return dict(ci95=[0.2, 0.3], undefined=0)

    reports = {
        "frequent-" + k: {
            c: acceptable() for c in ("image_all", "image_ideograph", "name_all", "image_outside")
        }
        for k in ("dense", "raw", "shared", "random")
    }
    cost = dict(frequent=50, dense=500, random=50)
    assert g.decide(masks, reports, cost)["all_pass"]
    reports["frequent-random"]["image_ideograph"]["ci95"][0] = 0
    assert not g.decide(masks, reports, cost)["checks"]["vs_random"]
    masks["outside"][63:] = False
    assert not g.decide(masks, reports, cost)["checks"]["outside"]


def test_protected_cells_by_class():
    f = np.zeros(g.base.SIZE, dtype="<u8")
    f[4000:4002] = 7
    a = g.source.assignments(f)
    assert a["frequent"][:5] == [4000, 4001, 0, 1, 2]
    assert len(set(a["random"])) == 2048 and a["shared"] == []


def test_strata_even_when_one_group_is_tiny():
    a = g.sample(np.array(["A", "A", "B", "C", "C", "C"]))
    assert np.all(a[:, :2].sum(1) == 2) and np.all(a[:, 2] == 1)
    assert np.all(a[:, 3:].sum(1) == 3)
