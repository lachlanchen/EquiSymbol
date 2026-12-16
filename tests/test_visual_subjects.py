"""The visual subject must be a real span, including on one unknown picture."""

from types import SimpleNamespace
from hashlib import sha256
from safetensors.torch import save
import pytest
import torch

from radial.stream_folio import Glyph
from equisymbol import visual_subjects as v
from equisymbol.learned_query import addresses, index
from research.visual_subjects import train


@pytest.fixture(autouse=True)
def cpu_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(456)
        yield
    torch.set_num_threads(n)


def frames(lens, width=0):
    length = int(max(lens))
    width = width or v.width(length)
    x = torch.randn(len(lens), width - 1, 128)
    f = torch.zeros(len(lens), width, v.geometry(1).shape[-1])
    for j, n in enumerate(lens):
        shape = v.geometry(n)
        f[j, : len(shape)] = torch.from_numpy(shape)
    return x, f, torch.tensor(lens)


def test_8688_count_and_complete_interval_band():
    net = v.SubjectLayer()
    assert sum(t.numel() for t in net.parameters()) == 8688
    lengths = [1, 2, 32, 96, 256]
    scores = net(*frames(lengths))
    assert scores.shape == (len(lengths), 288 * 96)
    legal = torch.isfinite(scores)
    for i, n in enumerate(lengths):
        assert legal[i].sum() == sum(min(n - j, 96) for j in range(n))
        assert legal[i, index(n - 1, n - 1)]
        assert not legal[i, :96].any()
        assert torch.allclose(scores[i].softmax(0).sum(), torch.tensor(1.0))
        assert (scores[i, ~legal[i]] == -torch.inf).all()


def test_learning_reaches_every_parameter_and_aggregates_duplicates():
    net = v.SubjectLayer()
    opt = train.optimizer(net)
    data = frames([9, 14])
    target = torch.tensor([[index(2, 2), index(4, 4)], [index(7, 9), -1]])
    z = net(*data)
    p = z.softmax(-1)
    expected = torch.stack([p[0, target[0]].sum(), p[1, target[1, 0]]])
    loss = train.t.marginal(z, target)
    assert torch.allclose(loss.exp().reciprocal(), expected)
    y = train.step(net, opt, data, target, 0.002)
    assert torch.isfinite(y).all()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
        for t in net.parameters()
    )


def test_padded_content_or_reserved_fields_are_invisible():
    net = v.SubjectLayer().eval()
    x, layout, n = frames([2, 25, 90])
    a = net(x, layout, n)
    for j, size in enumerate(n.tolist()):
        x[j, size:] = 1000
        layout[j, 0] = 50
        layout[j, size + 1 :] = 300
        layout[j, :, 8:] = 200
    assert torch.equal(a, net(x, layout, n))


def test_full_footprint_and_edges():
    x = torch.zeros(1, 139, 1)
    x[:, 69] = 1
    taps = torch.ones(5, 1)
    for d in v.DILATIONS:
        x = v.shifts(x, taps, d)
    assert torch.equal(torch.where(x.flatten() > 0)[0], torch.arange(7, 132))
    x = torch.zeros_like(x)
    x[:, 0] = 1
    assert not v.shifts(x, taps, 16)[:, -1].any()


def test_ties_and_unknown_glyph(tmp_path, monkeypatch):
    data = frames([3, 18])
    model = v.SubjectLayer()
    for t in model.parameters():
        torch.nn.init.zeros_(t)
    start, end = addresses(model(*data))
    assert start.tolist() == [0, 0] and end.tolist() == [1, 1]
    reader = SimpleNamespace(
        eye=torch.nn.Linear(2, 1),
        device="cpu",
        layer=SimpleNamespace(encoder=SimpleNamespace(optical=torch.nn.Linear(384, 128))),
    )
    keys = {k: p.detach() for k, p in model.state_dict().items()}
    keys["optics"] = torch.tensor(list(v.geometry_digest(reader)), dtype=torch.uint8)
    path = tmp_path / "head.safetensors"
    content = save(keys)
    path.write_bytes(content)
    pin = sha256(content).hexdigest()
    with pytest.raises(ValueError):
        v.Subject.load(reader, path, "x")
    head = v.Subject.load(reader, path, pin)
    glyph = Glyph(1, 1, b"\x10\x20\x33\x44")
    monkeypatch.setattr(v, "optical", lambda net, cells: torch.ones(len(cells), 384))
    page = v.Folio((glyph,))
    y = head.select(page)
    assert y.chosen == page and y.begin == 0 and y.end == 1 and y.probability == 1.0
    calls = []
    assert head.visit(page, lambda q: calls.append(q)).entry is None and calls == [page]
    with pytest.raises(ValueError):
        head.select(v.Folio((glyph,) * 257))
    with torch.no_grad():
        reader.eye.bias[0] += 1.0
    with pytest.raises(ValueError):
        v.Subject.load(reader, path, pin)


def test_illustrated_controls_and_resampling():
    from research.visual_subjects.assess import summary, requirements

    # Each family has two orders in each language. Incorrect visits are kept.
    def row(idx):
        hit = idx % 4 != 3
        return dict(
            uid=idx,
            family=idx // 4,
            language="en" if idx % 4 < 2 else "zh",
            grades={
                k: dict(main=score)
                for k, score in zip(
                    ("guided", "given", "pointer", "query", "prompt"),
                    (False, hit, True, hit, False),
                    strict=True,
                )
            },
        )

    data = [row(i) for i in range(1024)]
    report = summary(data)
    assert report["all"]["query_minus"]["prompt"]["gain"] == 768
    assert report["zh"]["query_minus"]["prompt"]["ci"] == [0.5, 0.5]
    assert requirements(report, True)["recommend"]
    assert not requirements(report, False)["recommend"]
    report["zh"]["outcomes"]["given"]["main"] += 15
    assert requirements(report, True)["recommend"]
    report["zh"]["outcomes"]["given"]["main"] += 1
    assert not requirements(report, True)["recommend"]
    report["zh"]["outcomes"]["given"]["main"] -= 16
    report["en"]["query_minus"]["prompt"]["ci"][0] = 0
    assert not requirements(report, True)["recommend"]


def test_original_pairs_restore_order_and_stop_before_references():
    import numpy as np
    from research.visual_subjects.titles import predict
    from research.asking_with_ink import train as src

    samples = np.array([[0, 17, 3, 0, 1], [17, 3, 3, 1, 1], [20, 34, 30, 2, 2]], np.int32)
    corpus = src.Corpus(np.arange(54, dtype=np.int32), samples)
    bank = src.Bank(corpus, SimpleNamespace(device="cpu"), torch.randn(54, 128), None)
    model = v.SubjectLayer()
    a = predict(bank, model)
    assert a.shape == (3, 2)
    for j, r in enumerate(samples):
        group = r[None].copy()
        group[0, 0] = 0
        small = src.Corpus(np.arange(r[0], r[0] + r[1], dtype=np.int32), group)
        assert np.array_equal(a[j], predict(src.Bank(small, bank.model, bank.view, None), model)[0])
    bank.target = torch.zeros(4, dtype=torch.long)
    bank.other = torch.arange(2)
    with pytest.raises(AssertionError):
        predict(bank, model)
