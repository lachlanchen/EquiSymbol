from itertools import chain
import math
import torch
import pytest
from equisymbol import ink_pointer as ip
from research.visual_localization import batches as b


def page(n, qs):
    return dict(
        boxes=[[i * 9, 0, i * 9 + 6, 7] for i in range(n)],
        lines=[0] * n,
        scores=[0.92] * n,
        size=[7, n * 9],
        queries=[dict(targets=q) for q in qs],
    )


def group():
    return [
        page(2, [[[1, 2]], [[0, 2]]]),
        page(5, [[[0, 2], [2, 3]]]),
        page(1, [[[0, 1]]]),
    ]


def data():
    torch.manual_seed(4892)
    g = group()
    slots = b.c.tiles(g)
    table = {
        k: ip.trace.pack(torch.randn(d))
        if k != "attention"
        else torch.randint(0, 100, d, dtype=torch.uint8)
        for k, d in slots.items()
    }
    return b.Table(b.index(g), table)


def test_indexed_and_marginal():
    tab = data()
    r, t = tab.batch(6, [2, 0, 1, 3])
    assert r.valid.sum(1).tolist() == [5, 2, 2, 1]
    assert t.joint.nonzero().tolist() == [
        [0, 0, 1],
        [0, 2, 0],
        [1, 1, 0],
        [2, 0, 1],
        [3, 0, 0],
    ]
    assert t.begin.nonzero().tolist() == [[0, 0], [0, 2], [1, 1], [2, 0], [3, 0]]
    assert t.end.nonzero().tolist() == [[0, 1], [0, 2], [1, 1], [2, 1], [3, 0]]
    assert torch.equal(r.fields[0, 1, 1], tab.features["attention"][5, 1])
    assert torch.equal(r.words[0, 3], tab.features["words"][5])
    assert torch.equal(r.words[1], r.words[2])
    raw = torch.zeros(4, 6, ip.LENGTHS + 2 * ip.PAIR + 3, requires_grad=True)
    scores = ip.Scores(ip.band(raw, r.valid)[:, None], None)
    obj, exact, _ = b.loss(scores, t)
    assert torch.allclose(
        exact, torch.tensor([math.log(15 / 2), math.log(3), math.log(3), 0])
    )
    assert obj[0].item() == pytest.approx(
        math.log(15 / 2) + 0.15 * (math.log(15 / 8) + math.log(15 / 5))
    )
    assert scores.mode()[1].tolist() == [[1]] * 4
    obj.sum().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.norm() > 0
    assert not raw.grad[0, 5].any()


def test_band_reference():
    torch.manual_seed(9383)
    raw = torch.randn(1, 21, ip.LENGTHS + 2 * ip.PAIR + 3)
    good = torch.arange(21)[None, :] < 19
    scores = ip.band(raw, good)
    a, e, m, w, u, v = raw.squeeze(0).split([1, 1, 1, ip.LENGTHS, ip.PAIR, ip.PAIR], -1)
    for i in range(21):
        for j in range(ip.LENGTHS):
            if i + j >= 19:
                assert scores[0, i, j].item() == -math.inf
            else:
                y = (
                    a[i]
                    + e[i + j]
                    + m[i : i + j + 1].mean()
                    + w[i, j]
                    + u[i].dot(v[i + j]) / math.sqrt(ip.PAIR)
                )
                assert scores[0, i, j].item() == pytest.approx(y.item(), abs=1e-6)


@pytest.mark.parametrize("arm", ip.ARMS)
def test_train_and_padding_invariance(arm):
    tab = data()
    net = ip.Pointer(arm)
    r, labels = tab.batch(5, [2, 0, 1, 3])
    out = net(r)
    obj, e, aux = b.loss(out, labels)
    assert (out.prediction is not None) == (arm == "predictive")
    assert aux[-1].item() == 0
    if arm == "predictive":
        assert aux[0] > 0
    assert torch.isfinite(e).all() and torch.isfinite(obj).all()
    obj.mean().backward()
    for z in net.parameters():
        assert z.grad is not None and torch.isfinite(z.grad).all()
    net.eval()
    with torch.no_grad():
        batch = net(r).spans
        small, _ = tab.batch(2, [0])
        small.fields = small.fields[:, 1:2]
        small.question = small.question[:, 1:2]
        assert torch.allclose(batch[1, -1, :2], net(small).spans[0, 0], atol=2e-5)
        if arm == "geometry":
            assert torch.equal(batch[1], batch[2])
            assert torch.equal(batch, net(ip.Request(r.geometry, r.valid)).spans)
        else:
            assert not torch.equal(batch[1], batch[2])


def test_centering_stops_typed_gradient():
    y = torch.randn(3, 5, 4, requires_grad=True)
    source = torch.randn(3, 5, 4, requires_grad=True)
    valid = torch.tensor([[True] * 5, [True] * 3 + [False] * 2, [True] + [False] * 4])
    loss = ip.predict_distance(source, y, valid)
    loss.sum().backward()
    assert loss[-1] == 0 and source.grad.norm() > 0 and not source.grad[~valid].any()
    assert y.grad is None
    assert torch.allclose(
        loss, ip.predict_distance(source + 2, y + 1, valid), atol=1e-5
    )


def test_schedule_limits():
    x = group() * 22 + [page(1832, [[[56, 57]]] * 3)]
    plan = list(b.course([x]))
    assert plan == list(b.course([x])) and len(plan) == b.PASSES
    for _, _, epoch in plan:
        assert all(0 < n * len(ids) <= 4096 and len(ids) <= 32 for n, ids in epoch)
        assert sorted(chain.from_iterable(ids for _, ids in epoch)) == list(range(91))
