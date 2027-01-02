from types import SimpleNamespace
import numpy as np
import pytest
import torch
from equisymbol.mixed_intervals import edges, sight
from research.mixed_intervals import course, fit


def test_band_matches_all_lengths_and_gradients():
    torch.manual_seed(7)
    x = torch.randn(3, 18, 3, requires_grad=True)
    n = torch.tensor([1, 5, 18])
    b = torch.randn(11, requires_grad=True)
    out = edges.band(x, n, b)
    valid = out.isfinite()
    y = []
    for u, k in enumerate(n.tolist()):
        for i in range(k):
            for w in range(1, min(len(b), k - i) + 1):
                y.append(
                    x[u, i, 0]
                    + x[u, i + w - 1, 1]
                    + x[u, i : i + w, 2].sum() / w**0.5
                    + b[w - 1]
                )
    ref = torch.stack(y)
    assert torch.allclose(out[valid], ref, atol=2e-6)
    p = torch.autograd.grad(out[valid].square().sum(), (x, b), retain_graph=True)
    q = torch.autograd.grad(ref.square().sum(), (x, b))
    for a, d in zip(p, q, strict=True):
        assert torch.allclose(a, d, atol=4e-5, rtol=3e-5)


def test_count_tie_and_new_crop():
    for k in [1, 127, 128, 161, 300]:
        r = edges.band(torch.zeros(1, k, 3), torch.tensor([k]), torch.zeros(128))[0]
        t = edges.read(r)
        assert t.start == 0 and t.stop == 1
        assert t.count == edges.count(k) == sum(min(128, k - i) for i in range(k))
        assert abs(t.probability - 1 / t.count) < 1e-12
    with pytest.raises(ArithmeticError):
        edges.read(torch.full((2, 2), -torch.inf))


def test_inside_one_subword_and_drawing():
    paths = ((), (2,), (3,), (4,), (2, 3, 4), (5,), (3, 4))
    abc = SimpleNamespace(
        paths=paths, indices={v: i for i, v in enumerate(paths)}, count=len(paths)
    )
    book = SimpleNamespace(
        abc=abc,
        offset=7,
        first=5,
        base=SimpleNamespace(ink=SimpleNamespace(names=("", "", "A", "b", "c"))),
    )
    q = sight.Query((20, 4, 5, 30), 1, 3)
    features, indices = sight.marks(book, q, np.arange(len(paths), dtype=np.float32))
    assert indices.tolist() == [0, 0, 0, 1]
    assert features[:, 11].tolist() == [0, 0, 0, 1]
    assert features[1, 2] == 0 and features[1, 3] == 2 / 16
    x = torch.zeros(1, 4, 3)
    x[0, 1, 0] = 10
    x[0, 2, 1] = 20
    ans = edges.read(edges.band(x, torch.tensor([4]), torch.zeros(128))[0])
    assert (ans.start, ans.stop) == (1, 3)
    assert q.glyphs(book)[ans.start : ans.stop] == (3, 4)


def test_support_for_mixed_lengths():
    indices = torch.tensor([[0, 1, 1, 1, 1], [0, 1, 2, 2, 2]])
    lengths = torch.tensor([2, 5])
    z = torch.randn(2, 3, edges.HEADS)
    x = torch.randn(2, 5, edges.AUX)
    net = edges.Reader().eval()
    y, b = net(z, x, indices, lengths)
    a = net(z[:1, :2], x[:1, :2], indices[:1, :2], lengths[:1])[0]
    assert torch.allclose(a, y[:1, :2], atol=3e-6)
    loss = edges.loss((y, b), lengths, torch.tensor([1, 2]), torch.tensor([2, 4]))
    loss.sum().backward()
    assert all(
        w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters()
    )


def test_space_and_sample_offsets():
    assert course.adjusted([(2, 6), (9, 10), (15, 19)], 2) == (12, 16)
    assert course.adjusted([(2, 6), (9, 10), (15, 19)], 0) == (2, 6)
    rng = np.random.default_rng(1234)
    buf = bytearray()
    rows = []
    originals = []
    for i, k in enumerate([2, 6, 5]):
        arrays = (
            rng.integers(-127, 128, (k - 1, edges.HEADS), dtype=np.int8),
            rng.random((k, edges.AUX)).astype("f2"),
            np.arange(k, dtype="i2") % (k - 1),
        )
        offsets = []
        for a in arrays:
            offsets.append(len(buf))
            buf.extend(a.tobytes())
        rows.append((k, k - 1, *offsets, 1, k))
        originals.append(arrays)
    data = torch.frombuffer(buf, dtype=torch.int8)
    (z, x, j, lengths), starts, ends = fit.pack(data, rows, [2, 1, 0])
    for i, k in enumerate([2, 1, 0]):
        n = lengths[i]
        for p, q in zip((z[i, : n - 1], x[i, :n], j[i, :n]), originals[k], strict=True):
            assert np.array_equal(p.numpy(), q)
        assert int(starts[i]) == 1 and int(ends[i]) == n


def test_page_control_and_training_order():
    book = SimpleNamespace(prefix=(32,), boundary=(30, 31))
    a = sight.Query.from_ids(book, (32, 3, 4, 30, 31, 13, 14), 4)
    b = sight.Query.from_ids(book, (32, 3, 4, 30, 31, 9, 80), 4)
    assert a.blind(book) == b.blind(book) and a.blind(book).ids == (32, 3, 4, 30, 31)
    v = fit.schedule([1, 2, 9, 2] * 100, np.random.default_rng(17))
    assert sorted(sum(v, [])) == list(range(400)) and max(map(len, v)) <= 24
    assert fit.eta(10, 200) == 0.002 and fit.eta(200, 200) == pytest.approx(0.0002)


def test_real_record_indices_match_training(monkeypatch):
    from equisymbol.mixed_intervals import reader

    layer = edges.Reader().eval()
    rng = np.random.default_rng(548)
    z = rng.integers(-127, 128, (287, edges.HEADS), dtype=np.int8)
    x = rng.random((312, edges.AUX)).astype("f2")
    j = np.arange(312, dtype=np.int16) % 287
    query = SimpleNamespace(ids=[1, 2, 3])
    monkeypatch.setattr(sight.Query, "open", lambda *a: query)
    monkeypatch.setattr(sight, "observe", lambda *a, **kw: [(z, x, j)])
    monkeypatch.setattr(sight, "render", lambda *a: (b"", ""))
    expected = layer.predict((z, x, j.astype("i8")))
    for selected in (None, b"question"):
        out = reader.answer(
            SimpleNamespace(book=None, net=None), layer, b"page", selected
        )
        assert out["interval"] == reader.asdict(expected)
        assert out["page_marks"] == len(j)
