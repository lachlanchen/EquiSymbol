"""Reader invariants, recovered positions, sign training, and retention."""

from types import SimpleNamespace
import torch
import numpy as np
import pytest
from equisymbol import visual_roles as v
from equisymbol.phrase_reader import Field, Reader
from . import mixed as m, course as c, batches as b, learn as z


def test_pair_swap_letters():
    xs = [(2, 5), (6, 9), (0, 1), (10, 11)]
    assert m.shape("abcdefghijk", xs, (0, 2, 3))[0][4:7] == "ghi"
    for _, focus in m.COLLECT:
        text, index = m.shape("abcdefghijk", xs, focus)
        for i in range(2):
            a, b = xs[i]
            assert text[index[a] : index[b]] == (m.v.SLOTS[i] if i in focus else "abcdefghijk"[a:b])


def test_visible_layout_is_exact():
    tab = torch.from_numpy(b.geometry())
    for q, k in ((2, 1), (3, 19), (134, 756), (1, 959), (620, 21)):
        keys = np.resize(np.array([1, 3, 8, 11, 6, 1], np.uint16), q + k)
        keys[-1] = 0
        n = q + k
        coordinates = b.structure(
            tab,
            torch.arange(10),
            torch.tensor(c.pack_matches(keys, q))[None],
            torch.arange(n)[None],
            torch.tensor([[q]]),
            torch.tensor([[n]]),
            torch.ones((1, n), dtype=torch.bool),
        )
        ref = c.positions(np.where(keys == 0, 65535, keys), q)
        assert torch.equal(coordinates[0], torch.from_numpy(ref).float().mul_(1.0 / 255))


def test_source_sets_and_new_owners():
    page = np.arange(1, 60, dtype=np.uint16)
    a = [3 * 96 + 3, 14 * 96 + 7]
    b = [28 * 96 + 1]
    for k in range(150):
        rng = np.random.default_rng(k)
        roles, spans = c.choose([a, b], page, 12, rng)
        x, y, ids, address = c.convert(page, spans, 11191, rng)
        assert np.array_equal((x >= 11191), y == 0)
        assert int((ids[:, 0] >= 0).sum()) == len(spans)
        for j, pair in enumerate((a, b)):
            result = c.old.carry(pair, address)
            assert len(result) == len(pair)
            for g, h in zip(pair, result, strict=True):
                assert (h % 96 == 0) == (j in roles and g == pair[0])
        assert not set(c.old.carry(a, address)) & set(c.old.carry(b, address))


def test_projection_averages_cells():
    x = torch.eye(4)[None]
    owner = torch.tensor([[0, 1, 1, 1, 2, 3]])
    trace = torch.tensor([[[1, 1, 4], [2, 4, 5], [-1, -1, -1]]])
    y = z.targets(x, owner, trace, torch.tensor([[1]]))
    torch.testing.assert_close(y[0, 0], torch.tensor([0.0, 2, 1, 0]) / 5**0.5)
    assert torch.equal(y[0, 1], x[0, 3])
    assert not y[0, 2].any() and z.error(y, y, trace) < 1.0e-12


def batch():
    B = 3
    torch.manual_seed(256)
    words = torch.tensor([[0, 7, 2, 2, 3, 8, 3, 2]] * B)
    groups = torch.tensor([[1, 1, 4, 5, 5, 6]] * B)
    marks = groups.clone()
    marks[:, 2] |= v.FLAG
    marks[:, 5] |= v.FLAG
    field = Field(words, marks, torch.randn(B, 6, 384), torch.rand(B, 6, 18), torch.tensor([[2, 4]] * B))
    restored = words.clone()
    restored[:, 4] = 6
    restored[:, 6] = 9
    clean = Field(restored, groups, torch.randn_like(field.optics), field.layout, field.sizes)
    tr = torch.tensor([[[0, 0, 1], [3, 3, 4], [-1, -1, -1], [-1, -1, -1]]] * B)
    labels = torch.tensor([[0], [288], [97]])
    assert torch.equal(v.signs(field).int().sum(1), torch.tensor([2, 2, 2]))
    return field, labels, 1, torch.ones(B), tr, clean


class Fixture:
    def __init__(self):
        *inputs, old = batch()
        self.plan = list(range(4))
        self.clean = [(old, None, None)]
        self.inputs = inputs

    def __getitem__(self, i):
        return self.inputs


@pytest.mark.parametrize("arm", z.ARMS)
def test_freezing_and_prediction(arm):
    item = Fixture()
    net = Reader(13).eval().requires_grad_(False)
    writer, opt = z.start(arm, torch.device("cpu"))
    f = item.inputs[0]
    assert torch.equal(net(f), writer(net, f, item.inputs[-1])[0])
    backup = z.signature(net)
    original = z.signature(writer.adapter)
    check = z.update(writer, opt, net, item, 1, 0)
    assert check.isfinite().all() and (check[7].item() > 0) == (arm == "predict")
    assert z.signature(net) == backup and z.signature(writer.adapter) != original
    assert all(p.grad is None for p in net.parameters())
    assert sum(p.numel() for p in writer.adapter.parameters()) == 295392
    assert torch.equal(v.Adapted(net, writer.adapter)(f), writer(net, f, item.inputs[-1])[0])


def test_only_the_page_activates():
    class Toy:
        last_layout = None

        def __init__(self, bit):
            self.bit = bit

        def __call__(self, *args):
            return self.bit

    x = object.__new__(v.Reader)
    x.overlay, x.core = Toy(True), Toy(False)
    assert not x(np.array([0, 0, 6, 5]), None, None, 2)
    assert x(np.array([1, 9, 0, 5]), None, None, 2)
    assert x(np.array([0, 0, 0, 5]), None, None, 2)
    vocab = v.Vocabulary(
        SimpleNamespace(group=lambda k, p: SimpleNamespace(owners=np.zeros(8, np.uint16)))
    )
    flags = vocab.group([0, 0, 1, 0, 0, 0, 0, 0], [[2, 2], [1, 3]]).owners
    assert flags.tolist() == [0, 0, 0, v.FLAG, 0, v.FLAG, v.FLAG, v.FLAG]
